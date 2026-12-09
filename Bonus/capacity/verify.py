"""Audit budget conservation and independently replay the saved policies, one date at a time."""
import gzip
import hashlib
import io
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def event_days():
    (archive,) = ROOT.parent.glob("Spotify_Stage2*.zip")
    with ZipFile(archive) as z:
        panels = read(io.BytesIO(gzip.decompress(z.read("inputs/future_daily.csv.gz"))))
    return panels[panels["rank"].le(50)].groupby("track_id").day.min()


def prefix_check():
    # Invoke the production scheduler on restricted inputs to test its temporal boundary.
    from run import inputs, make_requests, schedule
    stream, _ = inputs()
    full_requests, _ = make_requests(stream)
    checks = 0
    for split in "DE":
        visits = stream[stream.split.eq(split)]
        dates = pd.date_range(visits.landmark_date.min(),visits.landmark_date.max()).strftime("%Y-%m-%d")
        for cut in [dates[len(dates)*n//4] for n in (1,2,3)]:
            prefix = visits[visits.landmark_date.le(cut)]
            # Retain the frozen calibration source; discard later D/E visits and never load labels in the scheduler.
            requests, _ = make_requests(pd.concat([stream[stream.split.eq("C")],prefix]))
            for method in sorted(full_requests.policy.unique()):
                full_req = full_requests[full_requests.split.eq(split) & full_requests.policy.eq(method)]
                sub_req = requests[requests.split.eq(split) & requests.policy.eq(method)]
                _, ledger, op = schedule(visits[visits.landmark.eq(7)], full_req, dates, 6)
                _, pre_ledger, pre_op = schedule(prefix[prefix.landmark.eq(7)], sub_req, dates[dates <= cut], 6)
                pd.testing.assert_frame_equal(ledger[ledger.date <= cut].reset_index(drop=True), pre_ledger)
                pd.testing.assert_frame_equal(op[op.date <= cut].reset_index(drop=True),
                                              pre_op.reindex(columns=op.columns), check_dtype=False)
                checks += 1
    return checks


def main():
    visits = read(ROOT/"monitoring/results/landmark_scores.csv.gz")
    icl = read(ROOT/"foundation/results/predictions.csv").set_index("track_id")
    visits["icl"] = visits.track_id.map(icl.score)
    assert visits.icl.notna().all()
    first = event_days()
    np.testing.assert_array_equal(visits.first_top50_day, visits.track_id.map(first))
    assert visits.first_top50_day.fillna(29).gt(visits.landmark).all()
    visits["tie"] = visits.track_id.map(lambda x:hashlib.sha256(x.encode()).hexdigest())
    all_decisions = read(OUT/"track_decisions.csv.gz")
    all_daily = read(OUT/"daily_budget.csv.gz")
    all_requests = read(OUT/"extra_requests.csv.gz")
    metrics = read(OUT/"policy_metrics.csv")
    paired = read(OUT/"paired_counts.csv")
    rules = read(OUT/"rules.csv")
    tested = 0
    for spec in metrics.itertuples(index=False):
        def subset(df):
            return df[df.policy.eq(spec.policy) & df.split.eq(spec.split) & df.extra_per100.eq(spec.extra_per100)]
        d = subset(all_decisions).set_index("track_id")
        ledger = subset(all_daily).set_index("date").sort_index()
        op = subset(all_requests).set_index(["date","track_id"])
        split_visits = visits[visits.split.eq(spec.split)]
        assert not d.index.has_duplicates and not ledger.index.has_duplicates and not op.index.has_duplicates
        enrollees = split_visits[split_visits.landmark.eq(7)].set_index("track_id")
        assert set(enrollees.index) == set(d.index)
        assert enrollees.base_alert.eq(d.base_alert).all()
        assert enrollees.loc[d.base_alert,"landmark_date"].eq(d.loc[d.base_alert,"landmark_date"]).all()
        by_date = Counter(enrollees.landmark_date)
        batches = defaultdict(list)
        for rule in rules[rules.policy.eq(spec.policy)].itertuples(index=False):
            ref = visits[visits.landmark.eq(rule.landmark) & visits.split.eq("C") & ~visits.base_alert]
            ref = sorted(ref[rule.score_column])
            assert len(ref) == rule.C_reference_n
            for row in split_visits[split_visits.landmark.eq(rule.landmark) & ~split_visits.base_alert].to_dict("records"):
                score = row[rule.score_column]
                qualifies = score > rule.cutoff or (score == rule.cutoff and row[rule.tie_column] <= rule.tie_limit)
                if qualifies:
                    priority = (len(ref)-bisect_left(ref,score))/len(ref)
                    batches[row["landmark_date"]].append((priority,row["tie"],row["track_id"],row["landmark"]))
        wallet = 0
        issued = set()
        attempts = set()
        issued_on = {}
        n_seen = 0
        for date, totals in ledger.iterrows():
            n_seen += by_date[date]
            wallet += by_date[date]*int(2*spec.extra_per100)
            new = 0
            attempted = 0
            for priority, _, track, landmark in sorted(batches[date]):
                if track in issued:
                    continue
                accepted = wallet >= 200
                assert bool(op.loc[(date,track),"accepted"]) == accepted
                assert abs(op.loc[(date,track),"c_upper_tail_fraction"] - priority) < 1e-15
                assert op.loc[(date,track),"landmark"] == landmark
                assert pd.Timestamp(date)-pd.Timestamp(enrollees.loc[track,"landmark_date"]) == pd.Timedelta(days=landmark-7)
                attempts.add((date,track))
                attempted += 1
                if accepted:
                    wallet -= 200
                    issued_on[track] = landmark
                    issued.add(track)
                    new += 1
            assert (n_seen, len(issued), wallet//200, wallet%200, attempted, new) == (
                totals.cumulative_enrollments,totals.cumulative_spent,totals.available,totals.fractional_units,
                totals.requests,totals.sent)
            assert totals.cumulative_spent <= totals.cumulative_allowance == n_seen*int(2*spec.extra_per100)//200
        assert attempts == set(op.index)
        days = pd.Series(issued_on, dtype=float).reindex(d.index).mask(d.base_alert,7)
        np.testing.assert_array_equal(days, d.alert_day)
        hit_days = first.reindex(d.index)
        lead = hit_days-days
        np.testing.assert_array_equal(lead, d.lead)
        positive = hit_days.notna()
        active = days.notna()
        np.testing.assert_array_equal(d.y, positive.astype(int))
        assert int((active & positive).sum()) == spec.tp and int((active & ~positive).sum()) == spec.fp
        assert len(issued) == spec.supplements and wallet//200 == spec.unused
        assert all(lead.ge(k).sum() == getattr(spec,f"hits_{k}d") for k in [1,3,7])
        for row in subset(paired).itertuples(index=False):
            if row.control == "base":
                other_lead = (hit_days-7).where(d.base_alert)
            else:
                other = all_decisions[all_decisions.split.eq(row.split) & all_decisions.policy.eq(row.control)
                                      & all_decisions.extra_per100.eq(row.extra_per100)].set_index("track_id")
                other_lead = other.lead.reindex(d.index)
            current, other_hit = lead.ge(row.min_lead), other_lead.ge(row.min_lead)
            assert (row.gained,row.lost,row.both,row.delta) == (
                int((current & ~other_hit).sum()),int((~current & other_hit).sum()),int((current & other_hit).sum()),
                int(current.sum()-other_hit.sum()))
        tested += 1
    report = dict(policy_period_rate_combinations=tested, checked_track_decisions=len(all_decisions),
        checked_ledger_rows=len(all_daily), checked_supplemental_requests=len(all_requests), checked_paired_rows=len(paired),
        checked_prefix_replays=prefix_check(), future_panel_labels_rebuilt=True, budget_violations=0,
        alerts_on_or_after_first_hit=0)
    (OUT/"validation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
