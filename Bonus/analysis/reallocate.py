"""Fixed C workload with some D7 capacity reserved for D14/D21."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def simulate(scores, method, allocations, cuts=None):
    frozen = {}
    alerts = {}
    for day, n in zip([7,14,21], allocations):
        column = "stale" if day == 7 else method
        pool = scores[scores.landmark.eq(day) & ~scores.track_id.isin(alerts)].sort_values(
            [column, "track_id"], ascending=[False, True])
        if cuts is None:
            row = pool.iloc[n-1]
            threshold, tie_id = float(row[column]), str(row.track_id)
        else:
            threshold, tie_id = cuts[str(day)]
        take = pool[(pool[column] > threshold) | ((pool[column] == threshold) & (pool.track_id <= tie_id))]
        if cuts is None:
            assert len(take) == n
        alerts.update(dict.fromkeys(take.track_id.tolist(), day))
        frozen[str(day)] = [threshold,tie_id]
    return alerts, frozen


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    scores = pd.read_csv(ROOT/"monitoring/results/landmark_scores.csv.gz", float_precision="round_trip")
    c = scores[scores.split.eq("C")]
    budget = int(c[c.landmark.eq(7)].base_alert.sum())
    later = int(np.floor(budget/6 + 0.5))
    allocations = [budget - 2*later, later, later]
    policies = {m: simulate(c, m, allocations)[1] for m in ["rank","updated"]}
    (out/"reallocation_cutoffs.json").write_text(json.dumps({"C_budget": budget, "C_allocations": allocations,
                                                             "cutoffs": policies}, indent=2))
    decisions, summary = [], []
    for role, s in scores.groupby("split"):
        d = s[s.landmark.eq(7)][["track_id","split","prediction_date","y","first_top50_day","base_alert"]].copy()
        for m in ["original","rank","updated"]:
            if m == "original":
                alert_day = d.base_alert.map({True:7,False:np.nan})
            else:
                alerts, _ = simulate(s, m, allocations, policies[m])
                alert_day = d.track_id.map(alerts)
            lead = d.first_top50_day-alert_day
            assert lead.dropna().gt(0).all()
            active, pos = alert_day.notna(), d.y.eq(1)
            decisions.append(d.assign(policy=m, alert_day=alert_day, lead=lead))
            summary.append(dict(split=role,policy=m,n=len(d),positives=int(pos.sum()),alerts=int(active.sum()),
                tp=int((pos & active).sum()), fp=int((~pos & active).sum()),
                newly_anticipated=int((pos & active & ~d.base_alert).sum()),
                original_hits_lost=int((pos & ~active & d.base_alert).sum()), hits_with_7d=int(lead.ge(7).sum()),
                median_lead=float(lead.median())))
    pd.DataFrame(summary).to_csv(out/"reallocation_summary.csv",index=False)
    pd.concat(decisions).to_csv(out/"reallocation_tracks.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
