"""Independent checks of exported probability estimates and continuous alert portfolios."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return pd.read_csv(ROOT/name,float_precision="round_trip")


def calibration():
    base=read("results/day7_scores.csv.gz")
    p=read("calibration/results/probabilities.csv.gz")
    score=read("calibration/results/scores.csv").set_index(["model","split","method"])
    bands=read("calibration/results/risk_bands.csv")
    ci=read("calibration/results/paired_uncertainty.csv")
    maps=json.loads((ROOT/"calibration/results/maps.json").read_text())
    for name,methods in maps.items():
        c=base[base.model.eq(name) & base.split.eq("C")]
        x=logit(c.score.to_numpy())
        mle=LogisticRegression(penalty=None,tol=1e-10).fit(x[:,None],c.y)
        np.testing.assert_allclose(methods["C_logistic"],[mle.intercept_[0],mle.coef_.item()],atol=2e-6)
        offset=brentq(lambda a: expit(a+x).sum()-c.y.sum(),-20,20)
        np.testing.assert_allclose(methods["C_intercept"],[offset,1.],atol=2e-6)
        for role in "DE":
            g=base[base.model.eq(name) & base.split.eq(role)].set_index("track_id")
            for method,(a,b) in methods.items():
                r=p[p.model.eq(name)&p.split.eq(role)&p.method.eq(method)].set_index("track_id").loc[g.index]
                np.testing.assert_equal(r.y.to_numpy(),g.y.to_numpy())
                q=expit(a+b*logit(g.score))
                np.testing.assert_allclose(q,r.probability,atol=1e-12)
                row=score.loc[(name,role,method)]
                np.testing.assert_allclose([q.sum(),brier_score_loss(g.y,q),log_loss(g.y,q)],
                                           [row.expected,row.brier,row.log_loss])
                bins=bands[bands.model.eq(name)&bands.split.eq(role)&bands.method.eq(method)]
                for band in bins.itertuples():
                    selected=q.ge(band.lower)&q.lt(band.upper)
                    assert selected.sum()==band.tracks and g.y[selected].sum()==band.hits
    for row in ci.itertuples():
        key=(row.model,row.split)
        est=score.loc[(*key,"C_logistic"),row.metric]-score.loc[(*key,"raw"),row.metric]
        assert np.isclose(est,row.estimate) and row.valid==row.draws and row.low95<=row.high95
    return len(p)


def continuous():
    raw_path=ROOT.parent/"Top50_v2_Stage1_Handoff.zip"
    with ZipFile(raw_path) as outer:
        source=outer.read("Top50_v2_Stage1/data/source/Spotify_expanded_v173.zip")
        with ZipFile(io.BytesIO(source)) as inner:
            raw=pd.read_csv(inner.open("global_daily.csv"),usecols=["date","rank","track_id"])
    rank=raw.set_index(["date","track_id"])["rank"].to_dict()
    raw_end=raw.date.max()
    counts=raw[raw["rank"].le(50)].groupby("date").size().to_dict()
    ledger=read("coverage/results/track_ledger.csv.gz")
    cohort=ledger[ledger.prediction_date.ge("2024-01-01")].set_index("track_id")
    decisions=read("asof/results/track_decisions.csv.gz")
    cal=read("monitoring/results/landmark_scores.csv.gz")
    cal=cal[cal.split.eq("C") & ~cal.base_alert]
    rules=read("capacity/results/rules.csv").set_index(["policy","landmark"])
    books=read("asof/results/daily_credits.csv.gz")
    summaries=read("asof/results/bounds.csv")
    for method,g in decisions.groupby("policy"):
        data=g.set_index("track_id").loc[cohort.index]
        tests={}
        for day in {"base":[],"day7_LR":[7],"weekly_rank":[14,21]}[method]:
            rule=rules.loc[(method,day)]
            reference=cal.loc[cal.landmark.eq(day),rule.score_column].to_numpy()
            for ident,r in cohort[cohort.alert.eq(0)].iterrows():
                dates=pd.date_range(r.first_date,periods=day).strftime("%Y-%m-%d")
                when=dates[-1]
                if when>raw_end or any(rank.get((d,ident),201)<=50 or
                        ((d,ident) not in rank and counts.get(d,0)<50) for d in dates):
                    continue
                value=r.LR_score if day==7 else 201-rank.get((when,ident),201)
                tie=hashlib.sha256(ident.encode()).hexdigest()
                floor_id=ident if day==7 else tie
                if value>rule.cutoff or (value==rule.cutoff and floor_id<=rule.tie_limit):
                    tests.setdefault(when,[]).append(((reference>=value).mean(),tie,ident,day))
        expected={ident:7 for ident in cohort.index[cohort.alert.eq(1)]}
        entered=cohort.prediction_date.value_counts().to_dict()
        joined=spent=0
        for row in books[books.policy.eq(method)].sort_values("date").itertuples():
            joined+=entered.get(row.date,0)
            for _,_,ident,day in sorted(tests.get(row.date,[])):
                if ident not in expected and spent < joined*3//100:
                    expected[ident]=day
                    spent+=1
            assert spent==row.cumulative_spent and joined==row.cumulative_enrollments
        np.testing.assert_allclose(data.alert_day,data.index.map(expected).to_numpy(dtype=float),equal_nan=True)
        for row in summaries[summaries.policy.eq(method)].itertuples():
            sub=data[data.mature] if row.population=="mature" else data
            assert row.alerts==sub.alert_day.notna().sum() and row.n==len(sub)
            assert row.known_true_alerts==(sub.label_status.eq("positive") & sub.alert_day.notna()).sum()
            for lead in [1,3,7]:
                assert getattr(row,f"guaranteed_hits_{lead}d")==sub.guaranteed_lead_known_positive.ge(lead).sum()
    return len(decisions)


if __name__=="__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    result={"probability_rows_checked":calibration(),"continuous_track_policy_rows_replayed":continuous()}
    (ROOT/"audit/followup_checks.json").write_text(json.dumps(result,indent=2))
    print(result)
