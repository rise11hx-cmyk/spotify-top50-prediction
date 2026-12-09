"""Independent cross-branch check. Run from any directory after generating results."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score

from check_originals import DAY, KEY, ROOT, get, panel, table


BONUS = ROOT / "Bonus"


def read(name):
    return pd.read_csv(BONUS / name, float_precision="round_trip")


def check_models(idx, x):
    context = np.load(BONUS / "foundation/models/B_context.npz", allow_pickle=False)
    b = idx[idx.split.eq("B")]
    np.testing.assert_array_equal(context[KEY], b.index)
    np.testing.assert_array_equal(context["y"], b.y)
    expected = SimpleImputer(strategy="median", add_indicator=True).fit_transform(x.loc[b.index])
    np.testing.assert_array_equal(context["X"], expected.astype("float32"))
    folds = read("frontier/results/development_folds.csv")
    assert (folds.last_fit_label < folds.first_cutoff_prediction).all()
    assert (folds.last_cutoff_label < folds.first_outer_prediction).all()
    seed = read("frontier/results/seed_predictions.csv.gz")
    icl = read("foundation/results/predictions.csv").assign(seed=42)
    ranks = []
    for (model, random_seed), g in pd.concat([seed,icl]).groupby(["model","seed"]):
        c = g[g.split.eq("C")]
        # Brute-force the C cutoff, evaluating every distinct score including ties.
        def objective(t):
            take = c.score >= t
            return (2 * c.loc[take, "y"].sum() / (take.sum() + c.y.sum()), t)
        chosen = max(np.unique(c.score), key=objective)
        assert (g.threshold == chosen).all()
        assert g[KEY].is_unique
        np.testing.assert_array_equal(g.alert, (g.score >= chosen))
        for split, group in g.groupby("split"):
            known = idx[idx.split.eq(split)]
            assert set(group[KEY]) == set(known.index)
            np.testing.assert_array_equal(group.y, known.loc[group[KEY], "y"])
            np.testing.assert_array_equal(group.prediction_date, known.loc[group[KEY],"prediction_date"].dt.strftime("%Y-%m-%d"))
            ranks.append(dict(model=model, seed=int(random_seed), split=split,
                              ap=average_precision_score(group.y,group.score)))
    return ranks


def check_monitor(idx):
    mon = read("monitoring/results/landmark_scores.csv.gz")
    for (split, day), p in mon.groupby(["split","landmark"]):
        risk = idx[(idx.split == split) & (idx.first_top50_day.fillna(29) > day)]
        assert set(p[KEY]) == set(risk.index) and len(p) == len(risk)
        np.testing.assert_array_equal(p.landmark_date, (risk.loc[p[KEY],"first_date"]+(day-1)*DAY).dt.strftime("%Y-%m-%d"))
    tracks = read("monitoring/results/track_policies.csv.gz")
    assert not tracks.duplicated(["split","extra_rate","policy","matched",KEY]).any()
    assert (tracks.loc[tracks.y.eq(1) & tracks.alert_day.notna(),"lead_days"] >= 1).all()
    p = tracks[tracks.extra_rate.eq(.03)]
    results = {}
    for s, g in p.groupby("split"):
        for (policy, matched), d in g.groupby(["policy","matched"]):
            assert set(d[KEY]) == set(idx.index[idx.split.eq(s)])
            assert (d.loc[d.base_alert,"alert_day"] == 7).all()
            assert d.extra_alert.equals(d.alert_day.notna() & ~d.base_alert)
        extras = g[g.extra_alert].groupby(["policy","matched","alert_day"]).size()
        if s == "C":
            assert extras.loc[("upfront",False,7)] == 20
            for m in ["rank","stale","updated"]:
                assert list(extras.loc[(m,False)]) == [10,10]
        else:
            actual = extras.loc[("updated", False)]
            for control in ["rank","stale"]:
                np.testing.assert_array_equal(actual, extras.loc[(control,True)])
            assert sum(actual) == extras.loc[("upfront",True,7)]
        u = g[(g.policy=="updated") & ~g.matched]
        results[s] = dict(extra_alerts=int(u.extra_alert.sum()), extra_tp=int(u.loc[u.extra_alert,"y"].sum()),
                          extra_fp=int(u.loc[u.extra_alert,"y"].eq(0).sum()))
    re = read("results/reallocation_tracks.csv.gz")
    summ = read("results/reallocation_summary.csv").set_index(["split","policy"])
    for (split, policy), g in re.groupby(["split","policy"]):
        assert set(g[KEY]) == set(idx.index[idx.split.eq(split)]) and g[KEY].is_unique
        alert, truth = g.alert_day.notna(), g.y.eq(1)
        assert (g.loc[alert & truth,"first_top50_day"]>g.loc[alert & truth,"alert_day"]).all()
        values = [alert.sum(), (alert&truth).sum(), (alert&~truth).sum(),
                  (alert&truth&~g.base_alert).sum(), (~alert&truth&g.base_alert).sum(), g.lead.ge(7).sum()]
        np.testing.assert_array_equal(summ.loc[(split,policy),
            ["alerts","tp","fp","newly_anticipated","original_hits_lost","hits_with_7d"]], values)
        if split == "C" and policy != "original":
            assert g.alert_day.value_counts().sort_index().tolist() == [30,8,8]
    return results


def check_barriers(raw, idx):
    dates, r, s = panel(raw, idx, range(1,29))
    cutoff = raw[raw["rank"].eq(50)].streams.droplevel(KEY)
    floor = raw[raw["rank"].eq(200)].streams.droplevel(KEY)
    h = cutoff.reindex(dates.ravel()).to_numpy().reshape(r.shape)
    lo = floor.reindex(dates[:,7:].ravel()).to_numpy().reshape(len(idx),21)
    dates, r, s = dates[:,7:], r[:,7:], s[:,7:]
    observed = np.isfinite(s)
    hits = r <= 50
    pos = hits.any(axis=1)
    assert np.array_equal(pos, idx.y.eq(1))
    first = hits.argmax(axis=1)
    p = read("barrier/results/first_hits.csv").set_index(KEY).loc[idx.index[pos]]
    refs = read("barrier/results/reference_crossings.csv.gz")
    for ref, early in [("d7_barrier", np.repeat(h[:,6:7],21,axis=1)),
                       ("weekday_barrier", np.tile(h[:,:7],(1,3)))]:
        cross = (s>=early).any(axis=1)
        indeterminate = (~observed & (lo>=early)).any(axis=1)
        g = refs[refs.reference.eq(ref)].set_index(KEY).loc[idx.index]
        np.testing.assert_array_equal(g.shadow_with_bound, np.select([cross,indeterminate],[1,-1],default=0))
        np.testing.assert_array_equal(g.shadow_no_bound, np.select([cross,(~observed).any(axis=1)],[1,-1],default=0))
        actual = s[np.arange(len(idx)),first][pos]
        past = early[np.arange(len(idx)),first][pos]
        col = "below_d7_at_hit" if ref == "d7_barrier" else "below_weekday_at_hit"
        np.testing.assert_array_equal(actual<past, p[col])
    return len(refs)


def check_final_tables(idx):
    scores = read("results/day7_scores.csv.gz")
    metrics = read("results/day7_metrics.csv").set_index(["split","model"])
    interval = read("results/day7_paired_intervals.csv")
    prior = idx.loc[idx.split.eq("C"),"y"].mean()
    for (split,model), d in scores.groupby(["split","model"]):
        assert set(d[KEY]) == set(idx.index[idx.split.eq(split)]) and d[KEY].is_unique
        np.testing.assert_array_equal(d.y, idx.loc[d[KEY],"y"])
        np.testing.assert_array_equal(d.alert, d.score>=d.threshold)
        pos, neg = d.y.mean(), 1-d.y.mean()
        ap = average_precision_score(d.y,d.score)
        std_ap = average_precision_score(d.y,d.score,sample_weight=np.where(d.y==1, prior/pos,(1-prior)/neg))
        f1 = 2*d.loc[d.alert.eq(1),"y"].sum()/(d.alert.sum()+d.y.sum())
        np.testing.assert_allclose(metrics.loc[(split,model),["ap","ap_at_C_prior","f1"]].astype(float),[ap,std_ap,f1])
    for row in interval.itertuples(index=False):
        col = row.metric.lower()
        point = metrics.loc[(row.split,row.model),col] - metrics.loc[(row.split,row.reference),col]
        np.testing.assert_allclose(point,row.delta)
        assert row.low95<=row.high95 and 0<row.valid<=row.replicates
    curves = read("results/lead_time_curves.csv").set_index(["split","policy","comparison","min_lead"]).sort_index()
    decisions = read("results/lead_time_decisions.csv.gz")
    for (split,model,comparison), g in decisions.groupby(["split","model","comparison"]):
        assert g[KEY].is_unique
        labels = idx.loc[g[KEY]]
        lead = labels.first_top50_day.to_numpy()-g.alert_day
        np.testing.assert_allclose(lead,g.lead_days,equal_nan=True)
        profile = curves.loc[(split,model,comparison)].sort_index()
        np.testing.assert_array_equal(profile.anticipated, [lead.ge(t).sum() for t in range(1,22)])
        assert profile.alerts.eq(g.alert_day.notna().sum()).all()
        assert profile.positives.eq(labels.y.sum()).all()
    return dict(day7_score_rows=len(scores), checked_interval_point_estimates=len(interval),
                fixed_workload_lead_curve_points=len(curves))


def main():
    with ZipFile(next(ROOT.glob("Top50*.zip"))) as f:
        idx = table(f,"stage1/sample_index.csv", parse_dates=["first_date","prediction_date","label_end"]).set_index(KEY)
        idx = idx.join(table(f,"stage1/labels_21d.csv").set_index(KEY))
        idx = idx[idx.split.isin(list("BCDE"))]
        x = table(f,"stage1/features_25.csv").set_index(KEY)
        with ZipFile(io.BytesIO(get(f,"data/source/Spotify_expanded_v173.zip"))) as source:
            raw = table(source, "global_daily.csv",parse_dates=["date"]).set_index([KEY,"date"])
    evidence = dict(day7_score_checks=check_models(idx, x), monitoring_counts=check_monitor(idx),
                    barrier_track_reference_rows=check_barriers(raw,idx),
                    final_tables=check_final_tables(idx),
                    original_archive_sha256=hashlib.sha256(next(ROOT.glob("Top50*.zip")).read_bytes()).hexdigest())
    (BONUS/"audit/bonus_checks.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
    print("Verified B-only context, all five fitted D7 runs, landmark workloads, reallocation, and both barrier replays.")


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
