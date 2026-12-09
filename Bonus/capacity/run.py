"""Chronological supplemental alerts under an enrollment-funded capacity limit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
RULES = ("weekly_updated", "weekly_rank", "day7_LR", "day7_TabICLv2")
# 200 integer units buy one alert. No floating-point accumulation.
UNITS_PER_TRACK = (3, 6, 12)
UNIT_COST = 200


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def inputs():
    marks = csv(ROOT/"monitoring/results/landmark_scores.csv.gz")
    visits = marks.drop(columns=["y", "first_top50_day"]).copy()
    outcomes = marks.loc[marks.landmark.eq(7), ["split", "track_id", "first_top50_day", "y"]]
    icl = csv(ROOT/"foundation/results/predictions.csv")[["track_id", "score"]].rename(columns={"score": "icl"})
    visits = visits.merge(icl, on="track_id", validate="m:1")
    visits["tie"] = visits.track_id.map(lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
    return visits, outcomes


def make_requests(visits, policies=RULES):
    rules = json.loads((ROOT/"monitoring/results/frozen_policies.json").read_text())["rules"]
    upfront = csv(ROOT/"results/static_expansion_cutoffs.csv").set_index("model")
    records = []
    thresholds = []
    for policy in policies:
        if policy not in RULES:
            raise ValueError(f"Unknown policy {policy}")
        weekly = policy.startswith("weekly")
        for day in ([14, 21] if weekly else [7]):
            if weekly:
                rule = rules["0.03/"+policy.removeprefix("weekly_")][str(day)]
                column, floor, tie_column, tie_limit = rule["score"], rule["cutoff"], "tie", rule["tie_max"]
            else:
                model = "LR_06" if policy == "day7_LR" else "TabICLv2"
                column = "stale" if policy == "day7_LR" else "icl"
                row = upfront.loc[model]
                floor, tie_column, tie_limit = row.cutoff, "track_id", row.tie_id
            pool = visits[visits.landmark.eq(day) & ~visits.base_alert]
            reference = np.sort(pool.loc[pool.split.eq("C"), column].to_numpy())
            requests = pool[pool[column].gt(floor) | (pool[column].eq(floor) & pool[tie_column].le(tie_limit))].copy()
            requests["policy"] = policy
            requests["score"] = requests[column]
            requests["c_upper_tail_fraction"] = (len(reference)-np.searchsorted(reference, requests.score, side="left")) / len(reference)
            records.append(requests[["split", "track_id", "landmark_date", "landmark", "policy",
                                     "score", "c_upper_tail_fraction", "tie"]])
            thresholds.append(dict(policy=policy, landmark=day, score_column=column, cutoff=floor,
                                   tie_column=tie_column, tie_limit=tie_limit, C_reference_n=len(reference)))
    return pd.concat(records, ignore_index=True), pd.DataFrame(thresholds)


def schedule(enrolled, requests, dates, units):
    """Accept same-day requests only. Inputs exclude outcomes, future totals and event times."""
    day_counts = enrolled.groupby("landmark_date").size().to_dict()
    batches = dict(tuple(requests.sort_values(["c_upper_tail_fraction", "tie"]).groupby("landmark_date")))
    spent, cumulative = 0, 0
    issued = {}
    operations, ledger = [], []
    for date in dates:
        n = day_counts.get(date, 0)
        cumulative += n
        earned = cumulative * units // UNIT_COST
        allowance = earned-spent
        attempted = sent = 0
        if date in batches:
            for row in batches[date].itertuples(index=False):
                if row.track_id in issued:
                    continue
                attempted += 1
                accepted = sent < allowance
                if accepted:
                    issued[row.track_id] = row.landmark
                    sent += 1
                operations.append(dict(date=date, track_id=row.track_id, landmark=row.landmark,
                    score=row.score, c_upper_tail_fraction=row.c_upper_tail_fraction, accepted=accepted))
        spent += sent
        ledger.append(dict(date=date, enrollments=n, cumulative_enrollments=cumulative,
            cumulative_allowance=earned, requests=attempted, sent=sent, denied=attempted-sent,
            cumulative_spent=spent, available=earned-spent, fractional_units=(cumulative*units)%UNIT_COST))
    return issued, pd.DataFrame(ledger), pd.DataFrame(operations)


def write_gzip(frame, name):
    frame.to_csv(OUT/name, index=False, compression={"method":"gzip", "mtime":0})


def main():
    OUT.mkdir(exist_ok=True)
    visits, outcomes = inputs()
    requests, floors = make_requests(visits)
    floors.to_csv(OUT/"rules.csv", index=False)
    daily, operations, decisions, summaries, paired = [], [], [], [], []
    for split, stream in visits.groupby("split", sort=True):
        enrolled = stream[stream.landmark.eq(7)][["track_id", "landmark_date", "base_alert"]]
        dates = pd.date_range(stream.landmark_date.min(), stream.landmark_date.max()).strftime("%Y-%m-%d")
        labels = enrolled.merge(outcomes[outcomes.split.eq(split)], on="track_id", validate="1:1")
        for units in UNITS_PER_TRACK:
            method_leads = {}
            for policy in RULES:
                pool = requests[requests.split.eq(split) & requests.policy.eq(policy)]
                issued, ledger, log = schedule(enrolled, pool, dates, units)
                info = dict(split=split, policy=policy, extra_per100=units/2)
                operations.append(log.assign(**info))
                daily.append(ledger.assign(**info))
                d = labels.copy()
                d["alert_day"] = d.track_id.map(issued).mask(d.base_alert, 7)
                hit = d.y.eq(1)
                d["lead"] = d.first_top50_day-d.alert_day
                assert d.lead.dropna().gt(0).all()
                a = d.alert_day.notna()
                extra = a & ~d.base_alert
                tp, fp = int((hit & a).sum()), int((~hit & a).sum())
                summaries.append(dict(**info, enrolled=len(d), positives=int(hit.sum()), base_alerts=int(d.base_alert.sum()),
                    base_hits=int((d.base_alert & hit).sum()), allowance=int(ledger.iloc[-1].cumulative_allowance),
                    supplements=int(extra.sum()), unused=int(ledger.iloc[-1].available), denied_opportunities=int(ledger.denied.sum()),
                    denied_distinct_tracks=int(log.loc[~log.accepted, "track_id"].nunique()), alerts=tp+fp,
                    tp=tp, fp=fp, fn=int(hit.sum())-tp, extra_tp=int((extra & hit).sum()), extra_fp=int((extra & ~hit).sum()),
                    precision=tp/(tp+fp), recall=tp/hit.sum(), f1=2*tp/(tp+fp+hit.sum()),
                    median_extra_lead=d.loc[extra & hit, "lead"].median(),
                    **{f"hits_{k}d":int(d.lead.ge(k).sum()) for k in (1,3,7)}))
                decisions.append(d.assign(policy=policy, extra_per100=units/2))
                method_leads[policy] = d.lead
            method_leads["base"] = (labels.first_top50_day-7).where(labels.base_alert)
            for method in RULES:
                for control in ["base", "day7_LR"]:
                    for k in (1,3,7):
                        picked = method_leads[method].ge(k)
                        comp = method_leads[control].ge(k)
                        paired.append(dict(split=split,extra_per100=units/2,policy=method,control=control,
                            min_lead=k,gained=int((picked & ~comp).sum()),lost=int((~picked & comp).sum()),
                            both=int((picked & comp).sum()),delta=int(picked.sum()-comp.sum())))
    write_gzip(pd.concat(daily), "daily_budget.csv.gz")
    write_gzip(pd.concat(operations), "extra_requests.csv.gz")
    write_gzip(pd.concat(decisions), "track_decisions.csv.gz")
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT/"policy_metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT/"paired_counts.csv",index=False)
    print(summary.loc[summary.extra_per100.eq(3), ["split","policy","allowance","supplements","tp","fp","extra_tp","extra_fp","hits_3d","hits_7d"]].to_string(index=False))


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
