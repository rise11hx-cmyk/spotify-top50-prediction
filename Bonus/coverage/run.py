"""Identify the population scoreable on D7 and bound incomplete Top 50 outcomes."""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import sys
import tempfile
import warnings
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.exceptions import InconsistentVersionWarning
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
OUT = HERE / "results"
ONE = pd.Timedelta(days=1)


def read_table(z, suffix, **kwargs):
    name, = [n for n in z.namelist() if n.endswith(suffix)]
    return pd.read_csv(io.BytesIO(z.read(name)), float_precision="round_trip", **kwargs)


def read_inputs():
    s1 = next(WORK.glob("Top50_v2_Stage1*.zip"))
    s2 = next(WORK.glob("Spotify_Stage2*.zip"))
    for path, digest in [(s1, "c6c1f5bbad042ee95efb891585ccb523fa6bca4b22f393f70f6ee150ee9b66e4"),
                         (s2, "f951aed60ab6cda9ea79c9779f9809a1aab70c147bf7ecee550ab1cc04c8c952")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with ZipFile(s1) as z:
        # Reuse the hash-verified original feature formulas from the source archive.
        with tempfile.TemporaryDirectory() as folder:
            for script in ["common.py","stage1.py"]:
                Path(folder,script).write_bytes(z.read("Top50_v2_Stage1/src/"+script))
            sys.path.insert(0,folder)
            try:
                stage = importlib.import_module("stage1")
            finally:
                sys.path.pop(0)
        with ZipFile(io.BytesIO(z.read("Top50_v2_Stage1/data/source/Spotify_expanded_v173.zip"))) as raw_zip:
            raw = read_table(raw_zip, "global_daily.csv", parse_dates=["date"])
        official = read_table(z,"stage1/sample_index.csv").merge(read_table(z,"stage1/labels_21d.csv"),
                                                               on="track_id",validate="1:1").set_index("track_id")
        features = read_table(z,"stage1/features_25.csv").set_index("track_id")
    with ZipFile(s2) as z:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            model = joblib.load(io.BytesIO(z.read("results/models/LR_06.joblib")))
        cutoff = json.loads(z.read("results/model_config.json"))["models"]["LR_06"]["threshold"]
        predictions = read_table(z,"results/predictions_DE.csv").set_index("track_id")
    return raw, official, features, stage, model, cutoff, predictions


def role(first):
    pred, end = first + 6*ONE, first + 27*ONE
    if end < pd.Timestamp("2023-01-01"):
        return "B"
    for name, lo, hi in [("C","2023-01-01","2024-01-01"),("D","2024-01-01","2025-01-01")]:
        if pred >= pd.Timestamp(lo) and end < pd.Timestamp(hi):
            return name
    return "E" if pred >= pd.Timestamp("2025-01-01") else "boundary"


def describe(raw, official, stage):
    start, end = raw.date.min(), raw.date.max()
    assert not raw.duplicated(["date","rank"]).any() and not raw.duplicated(["date","track_id"]).any()
    assert raw["rank"].between(1,200).all()
    complete = set(raw.groupby("date").size().loc[lambda n:n.eq(200)].index)
    # Column identity matters: an absent #163 affects completeness but cannot hide a Top 50 hit.
    observed_top = raw[raw["rank"] <= 50].groupby("date")["rank"].agg(set)
    slots = {d:sorted(set(range(1,51))-observed_top.get(d,set())) for d in
             pd.date_range(start,end + 21*ONE) if d not in complete}
    damaged = {d for d in pd.date_range(start,end) if d not in complete}
    tracks = raw.groupby("track_id").date.min().rename("first_date").to_frame()
    tracks["prediction_date"] = tracks.first_date + 6*ONE
    tracks["label_end"] = tracks.first_date + 27*ONE
    tracks["role"] = tracks.first_date.map(role)
    hit_in_week = raw[raw["rank"] <= 50].join(tracks.prediction_date,on="track_id")
    blocked = set(hit_in_week.loc[hit_in_week.date.le(hit_in_week.prediction_date),"track_id"])
    prefix_bad = np.zeros(len(tracks),dtype=bool)
    for d in damaged:
        prefix_bad |= (tracks.first_date <= d) & (tracks.prediction_date >= d)
    tracks["D7_decision"] = np.select([
        tracks.first_date.lt(start + 90*ONE),tracks.prediction_date.gt(end),
        prefix_bad,tracks.index.isin(blocked)],["wash_in","D7_not_reached","prefix_chart_incomplete","first_week_hit"],
        default="enroll")
    ledger = tracks[tracks.D7_decision.eq("enroll")].drop(columns="D7_decision").copy()
    ledger["official"] = ledger.index.isin(official.index)
    orig = ledger.loc[ledger.official]
    assert set(orig.index) == set(official.index)
    assert np.array_equal(orig.role,official.loc[orig.index,"split"])
    for field in ["first_date","prediction_date","label_end"]:
        assert (orig[field] == pd.to_datetime(official.loc[orig.index,field])).all()
    ledger["mature"] = ledger.label_end <= end
    damaged_future = np.zeros(len(ledger),dtype=bool)
    for d in damaged:
        damaged_future |= (ledger.prediction_date < d) & (ledger.label_end >= d)
    ledger["coverage"] = np.select([~ledger.mature,damaged_future],["archive_end","future_chart_gap"],default="complete")
    assert (ledger.official == ledger.coverage.eq("complete")).all()
    days = ledger.reset_index()[["track_id","first_date"]].merge(pd.DataFrame({"day":range(1,29)}),how="cross")
    days["date"] = days.first_date + pd.to_timedelta(days.day - 1,unit="D")
    days = days.merge(raw,on=["track_id","date"],how="left",validate="1:1")
    future = days[days.day.ge(8)].copy()
    unresolved = future[future.date.isin([d for d,v in slots.items() if v]) & future["rank"].isna()]
    hits = future[future["rank"].le(50)].groupby("track_id").day.min()
    ledger["first_observed_hit_day"] = hits
    ledger["unresolved_days"] = unresolved.groupby("track_id").size().reindex(ledger.index,fill_value=0)
    ledger["label_status"] = np.select([ledger.first_observed_hit_day.notna(),ledger.unresolved_days.gt(0)],
                                        ["positive","unknown"],default="negative")
    ledger["days_after_snapshot"] = (ledger.label_end-end).dt.days.clip(0,21)
    assert (ledger.loc[official.index,"label_status"].eq("positive").astype(int) == official.y).all()
    assert not ledger.loc[official.index,"label_status"].eq("unknown").any()
    # Also score the late-December embargo cohort for a continuous as-of replay.
    # Its IDs retain their "boundary" role and are excluded from D/E bounds.
    risk = ledger.prediction_date.ge(pd.Timestamp("2024-01-01"))
    scoreset = ledger[risk].sort_values(["prediction_date","track_id"]).index
    prefix = days[days.day.le(7) & days.track_id.isin(scoreset)]
    x,_ = stage.make_features(prefix,raw,scoreset)
    return tracks,ledger,x.set_index("track_id"),unresolved[["track_id","date"]],slots


def max_extra(ids, edges, slots):
    """Maximum number of distinct unknown tracks that can occupy available slots."""
    edges = edges[edges.track_id.isin(ids)]
    if edges.empty:
        return 0
    id_index = {name:i for i,name in enumerate(edges.track_id.unique())}
    dates = edges.date.unique()
    slot_index = {(d,k):i for i,(d,k) in enumerate((d,k) for d in dates for k in slots[d])}
    ii,jj = [],[]
    for ident,date in edges.itertuples(index=False,name=None):
        for rank in slots[date]:
            ii.append(id_index[ident])
            jj.append(slot_index[date,rank])
    graph = csr_matrix((np.ones(len(ii)),(ii,jj)),shape=(len(id_index),len(slot_index)))
    matched = maximum_bipartite_matching(graph,perm_type="column")
    assigned = matched[matched >= 0]
    assert len(np.unique(assigned)) == len(assigned)
    return len(assigned)


def bounds(group, edges, slots):
    pos, neg, unk = (group.label_status.eq(value) for value in ["positive","negative","unknown"])
    a = group.alert.eq(1)
    k, tp = int(pos.sum()),int((pos&a).sum())
    m = max_extra(group.index[unk],edges,slots)
    ma = max_extra(group.index[unk&a],edges,slots)
    mn = max_extra(group.index[unk&~a],edges,slots)
    assert max(ma,mn) <= m <= ma+mn
    return dict(n=len(group), alerts=int(a.sum()),known_positives=k,known_negatives=int(neg.sum()),
                known_true_alerts=tp,unknown_alerted=int((unk&a).sum()),unknown_unalerted=int((unk&~a).sum()),
                max_extra_positives=m,max_extra_tp=ma,max_extra_fn=mn,prevalence_lo=k/len(group),
                prevalence_hi=(k+m)/len(group),recall_lo=tp/(k+mn),recall_hi=(tp+ma)/(k+ma))


def main():
    raw, official, ref_features, stage, model, cut, ref_pred = read_inputs()
    tracks, ledger, x, edges, slots = describe(raw,official,stage)
    common = x.index.intersection(ref_features.index)
    np.testing.assert_allclose(x.loc[common],ref_features.loc[common,x.columns],atol=1e-12,rtol=1e-12,equal_nan=True)
    assert list(x.columns) == list(model.feature_names_in_) and len(ref_pred)==1650
    assert set(ref_pred.index) == set(ledger.index[ledger.role.isin(["D","E"]) & ledger.official])
    ledger["LR_score"] = pd.Series(model.predict_proba(x)[:,1],index=x.index)
    ledger["alert"] = ledger.LR_score.ge(cut).where(ledger.LR_score.notna()).astype("Int64")
    score_diff = (ledger.loc[ref_pred.index,"LR_score"]-ref_pred.score).abs().max()
    assert score_diff < 1e-12
    assert np.array_equal(ledger.loc[ref_pred.index,"alert"],ref_pred.y_pred)
    OUT.mkdir(parents=True,exist_ok=True)
    compression = {"method":"gzip","mtime":0}
    tracks.to_csv(OUT/"enrollment_flow.csv.gz",compression=compression)
    ledger.to_csv(OUT/"track_ledger.csv.gz",compression=compression)
    x.loc[x.index.difference(common)].to_csv(OUT/"additional_features.csv")
    ledger.groupby(["role","coverage","label_status"]).size().rename("n").to_csv(OUT/"ascertainment.csv")
    slots_rows = [(d,k) for d,ks in slots.items() for k in ks]
    pd.DataFrame(slots_rows,columns=["date","open_rank"]).to_csv(OUT/"open_slots.csv",index=False)
    edges[edges.track_id.isin(ledger.index[ledger.label_status.eq("unknown")])].to_csv(OUT/"unknown_track_dates.csv",index=False)
    stats = []
    for name,g in ledger[ledger.role.isin(["D","E"])].groupby("role"):
        for pop, sub in [("original",g[g.official]),("mature_D7",g[g.mature]),("all_D7",g)]:
            stats.append(dict(split=name,population=pop,**bounds(sub,edges,slots)))
    pd.DataFrame(stats).to_csv(OUT/"bounds.csv",index=False)
    # Two tracks competing for the same single slot cannot both be newly positive.
    ds = list(pd.date_range("2026-01-01",periods=2))
    mini=pd.DataFrame([("a",ds[0]),("b",ds[0]),("b",ds[1])],columns=["track_id","date"])
    assert max_extra(["a","b"],mini.iloc[:2],{ds[0]:[46]}) == 1
    assert max_extra(["a","b"],mini,{ds[0]:[46],ds[1]:[49]}) == 2
    checks=dict(original_ids=len(official),scoreable_D7=len(ledger),recomputed_original_D_E_feature_cells=25*len(ref_pred),
                recomputed_original_boundary_feature_rows=len(common)-len(ref_pred),
                score_max_abs_diff=float(score_diff),original_D_E_changed_alerts=0,threshold=cut,
                missing_top50_dates={str(d.date()):ks for d,ks in slots.items() if d<=raw.date.max() and ks},
                verified_slot_collision=True)
    (OUT/"verification.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    with threadpool_limits(3):
        main()
