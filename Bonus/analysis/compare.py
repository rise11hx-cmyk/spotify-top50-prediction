"""Recompute D7 results, paired uncertainty, threshold sensitivity and profile linkage."""
from __future__ import annotations

import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
KEY = ["track_id","prediction_date","split","y","model","score","threshold","alert"]
SEED, DRAWS = 4073, 3000


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def archive_table(pattern, suffix):
    (path,) = ROOT.parent.glob(pattern)
    with ZipFile(path) as z:
        (name,) = [n for n in z.namelist() if n.endswith(suffix)]
        return csv(io.BytesIO(z.read(name)))


def all_scores():
    raw = archive_table("Spotify_Stage2*.zip", "results/all_model_predictions_DE.csv")
    raw = raw.rename(columns={"y_true":"y","model_id":"model","y_pred":"alert"})
    lm = csv(ROOT/"monitoring/results/landmark_scores.csv.gz")
    lm = lm[lm.landmark.eq(7)].rename(columns={"stale":"score","base_alert":"alert"})
    c = lm[lm.split.eq("C")].copy()
    c["threshold"] = raw.loc[raw.model.eq("LR_06"),"threshold"].unique().item()
    c["model"] = "LR_06"
    rows = [raw, c, csv(ROOT/"frontier/results/predictions.csv"), csv(ROOT/"foundation/results/predictions.csv")]
    scores = pd.concat([r[KEY] for r in rows],ignore_index=True)
    scores["alert"] = scores.alert.astype(int)
    assert not scores.duplicated(["track_id","model"]).any()
    assert scores.groupby("track_id").y.nunique().max() == 1
    assert np.array_equal(scores.score >= scores.threshold, scores.alert.astype(bool))
    return scores


def metrics(g, target_prior):
    y, a = g.y.eq(1), g.alert.eq(1)
    tp, fp, fn, tn = [int(v.sum()) for v in [y&a,~y&a,y&~a,~y&~a]]
    prior = y.mean()
    # Transport only the prior; retain within-class score distributions.
    w = np.where(y, target_prior/prior, (1-target_prior)/(1-prior))
    return dict(n=len(g),positives=int(y.sum()),prevalence=prior,threshold=g.threshold.iloc[0],
        alerts=tp+fp,tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp),recall=tp/(tp+fn),
        f1=2*tp/(2*tp+fp+fn),ap=average_precision_score(y,g.score),
        ap_at_C_prior=average_precision_score(y,g.score,sample_weight=w),
        brier=np.mean((g.score-y.astype(float))**2) if g.model.iloc[0]!="RANK" else np.nan)


def block_weights(nmonths, length):
    rng = np.random.default_rng(SEED + length)
    if length == 1:
        starts = rng.integers(nmonths,size=(DRAWS,nmonths))
        draws = starts
    else:
        # Circular moving blocks retain adjacent months within each draw's pairs.
        starts = rng.integers(nmonths,size=(DRAWS,(nmonths+length-1)//length))
        draws = ((starts[:,:,None]+np.arange(length)) % nmonths).reshape(DRAWS,-1)[:,:nmonths]
    return np.stack([(draws == m).sum(axis=1) for m in range(nmonths)],axis=1)


def resampled_ap_f1(g, month_weights, month_ids):
    """AP uses distinct score cutoffs including ties; check against sklearn below."""
    order = np.argsort(-g.score.to_numpy(),kind="stable")
    s, y = g.score.to_numpy()[order], g.y.to_numpy()[order]
    a = g.alert.to_numpy()[order]
    i = np.r_[np.flatnonzero(np.diff(s) != 0),len(s)-1]
    pieces = []
    for batch in np.array_split(month_weights, max(1,len(month_weights)//100)):
        weights = batch[:,month_ids[order]]
        cumpos = np.cumsum(weights*y,axis=1)[:,i]
        total = np.cumsum(weights,axis=1)[:,i]
        hit = cumpos[:,-1]
        prec = np.divide(cumpos,total,out=np.zeros_like(total,dtype=float),where=total>0)
        with np.errstate(invalid="ignore",divide="ignore"):
            ap = (prec*np.diff(cumpos,axis=1,prepend=0)).sum(axis=1)/hit
            f1 = 2*(weights*(a*y)).sum(axis=1)/(hit+(weights*a).sum(axis=1))
        pieces.append(np.column_stack([ap,f1]))
    return np.concatenate(pieces)


def intervals(scores):
    rows = []
    for period in "DE":
        subset = scores[scores.split.eq(period)]
        by = {m:g.sort_values("track_id") for m,g in subset.groupby("model")}
        base = by["LR_06"]
        dates = pd.PeriodIndex(base.prediction_date,freq="M")
        months = pd.period_range(dates.min(),dates.max(),freq="M")
        mids = months.get_indexer(dates)
        for length in (1,2):
            w = np.vstack([np.ones((1,len(months)),dtype=int),block_weights(len(months),length)])
            base_vals = resampled_ap_f1(base,w,mids)
            for m in ["TabICLv2","TabM","MLP"]:
                g = by[m]
                assert np.array_equal(g.track_id,base.track_id)
                values = resampled_ap_f1(g,w,mids)
                assert abs(values[0,0]-average_precision_score(g.y,g.score)) < 1e-12
                diff = values-base_vals
                for j,name in enumerate(["AP","F1"]):
                    relative = diff[1:,j]
                    lo,hi = np.nanquantile(relative,[.025,.975])
                    rows.append(dict(split=period,model=m,reference="LR_06",metric=name,delta=diff[0,j],
                        low95=lo,high95=hi,months=len(months),nonempty_months=dates.nunique(),block_months=length,
                        replicates=DRAWS,valid=int(np.isfinite(relative).sum())))
    return pd.DataFrame(rows)


def threshold_sensitivity(scores):
    rows = []
    for m in ["LR_06","MLP","TabM","TabICLv2"]:
        s = scores[scores.model.eq(m)]
        c = s[s.split.eq("C")]
        month = c.prediction_date.str[:7]
        for left in sorted(month.unique()):
            train = c[month.ne(left)]
            p,r,cut = precision_recall_curve(train.y,train.score)
            p,r=p[:-1],r[:-1]
            fs = np.divide(2*p*r,p+r,out=np.zeros_like(p),where=p+r>0)
            t = cut[np.isclose(fs,fs.max(),atol=1e-14,rtol=0)][-1]
            for role in "DE":
                g=s[s.split.eq(role)].copy()
                g["alert"]=g.score.ge(t)
                summary=metrics(g,35/687)
                rows.append(dict(model=m,split=role,omitted_C_month=left,cutoff=t,C_positives=int(train.y.sum()),
                    alerts=summary["alerts"],tp=summary["tp"],fp=summary["fp"],f1=summary["f1"]))
    return pd.DataFrame(rows)


def link_tracks(scores):
    raw = archive_table("Part3*.zip","results/linkage/all_1650_predictions_with_part3.csv")
    keep = ["track_id","track_name","artist","prediction_date","split","y","y3","day7_rank","first_top50_day",
            "cluster","profile_name","possible_alternative_ID","break_Dec20_26"]
    track = raw[keep].copy()
    for m in ["LR_06","MLP","TabM","TabICLv2"]:
        subset=scores[scores.model.eq(m)&scores.split.isin(list("DE"))][["track_id","score","alert"]]
        assert len(subset) == len(track)
        track=track.merge(subset.rename(columns={"score":m+"_score","alert":m+"_alert"}),validate="1:1",on="track_id")
    policies = csv(ROOT/"monitoring/results/track_policies.csv.gz")
    updated = policies[policies.extra_rate.eq(.03)&~policies.matched&policies.policy.eq("updated")&policies.split.isin(list("DE"))]
    track = track.merge(updated[["track_id","alert_day","lead_days","extra_alert"]],on="track_id",validate="1:1")
    hit = csv(ROOT/"barrier/results/first_hits.csv")
    track = track.merge(hit[["track_id","day","below_d7_at_hit","below_weekday_at_hit","track_log_change","barrier_log_contribution"]],
                        how="left",on="track_id",validate="1:1").rename(columns={"day":"replayed_hit_day"})
    assert np.array_equal(track.y,track.replayed_hit_day.notna().astype(int))
    assert np.allclose(track.first_top50_day,track.replayed_hit_day,equal_nan=True)
    assert (track.lead_days.dropna() > 0).all()
    track.to_csv(OUT/"track_evidence_DE.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    g = track[track.y.eq(1)].copy()
    g["anticipated"] = g.alert_day.notna()
    g["recovered"] = g.anticipated & ~g.LR_06_alert.astype(bool)
    g["recovered_with_3d"] = g.recovered & g.lead_days.ge(3)
    g.groupby(["split","cluster","profile_name"]).agg(n=("y","size"),original_tp=("LR_06_alert","sum"),
        monitoring_tp=("anticipated","sum"),rescued=("recovered","sum"),
        rescued_with_3d=("recovered_with_3d","sum")).to_csv(OUT/"recovery_by_profile.csv")


def main():
    OUT.mkdir(exist_ok=True)
    scores = all_scores()
    scores.to_csv(OUT/"day7_scores.csv.gz", index=False,compression={"method":"gzip","mtime":0})
    prior=scores[scores.split.eq("C") & scores.model.eq("LR_06")].y.mean()
    summaries=[dict(split=role,model=m,**metrics(g,prior)) for (role,m),g in scores.groupby(["split","model"])]
    pd.DataFrame(summaries).to_csv(OUT/"day7_metrics.csv",index=False)
    intervals(scores).to_csv(OUT/"day7_paired_intervals.csv",index=False)
    threshold_sensitivity(scores).to_csv(OUT/"day7_threshold_sensitivity.csv",index=False)
    link_tracks(scores)
    print("Verified D/E model comparisons and joined 1,650 unique evaluation IDs.")


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
