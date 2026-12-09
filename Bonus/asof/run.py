"""Continuous replay on the cohort identifiable after publication of the daily chart for D7."""
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from capacity.run import make_requests, schedule
from coverage.run import bounds

OUT = ROOT / "asof/results"
START = "2024-01-01"
METHODS = ("day7_LR","weekly_rank")


def read_chart():
    with ZipFile(ROOT.parent / "Top50_v2_Stage1_Handoff.zip") as outer:
        with ZipFile(io.BytesIO(outer.read("Top50_v2_Stage1/data/source/Spotify_expanded_v173.zip"))) as inner:
            return pd.read_csv(inner.open("global_daily.csv"),usecols=["track_id","date","rank"])


def decision_stream(enrolled, chart, end):
    """Use observed D7 record and ranks through each visit; no outcome fields."""
    enrolled=enrolled.loc[enrolled.prediction_date.le(end)].copy()
    grid=enrolled.merge(pd.DataFrame({"landmark":range(7,22)}),how="cross")
    grid["landmark_date"]=(pd.to_datetime(grid.prediction_date)+pd.to_timedelta(grid.landmark-7,unit="D")).dt.strftime("%Y-%m-%d")
    grid=grid[grid.landmark_date.le(end)]
    visible=chart[chart.date.between(START,end)]
    complete_top=visible[visible["rank"].le(50)].groupby("date").size().eq(50)
    grid=grid.merge(visible,left_on=["track_id","landmark_date"],right_on=["track_id","date"],how="left",validate="1:1")
    incomplete=~grid.landmark_date.map(complete_top).eq(True)
    grid["unobservable"]=grid["rank"].isna() & incomplete
    grid["seen_hit"]=grid["rank"].le(50)
    grid=grid.sort_values(["track_id","landmark"])
    for key in ("unobservable","seen_hit"):
        grid[key]=grid.groupby("track_id")[key].cummax()
    scheduled=grid[grid.landmark.isin([7,14,21])].copy()
    omitted=scheduled[scheduled.unobservable & ~scheduled.seen_hit]
    visits=scheduled[~scheduled.unobservable & ~scheduled.seen_hit].copy()
    visits["rank"]=(201-visits["rank"]).fillna(0)
    visits["split"]="stream"
    visits["tie"]=visits.track_id.map(lambda x:hashlib.sha256(x.encode()).hexdigest())
    assert len(visits[visits.landmark.eq(7)])==len(enrolled)
    return visits, omitted[["track_id","landmark_date","landmark"]]


def replay(enrolled,chart,cal,end):
    visits,omitted=decision_stream(enrolled,chart,end)
    requests,_=make_requests(pd.concat([cal,visits],ignore_index=True),policies=METHODS)
    day7=visits[visits.landmark.eq(7)]
    dates=pd.date_range(START,end).strftime("%Y-%m-%d")
    ledgers,decisions=[],[]
    for policy in ("base",*METHODS):
        pool=requests[requests.split.eq("stream") & requests.policy.eq(policy)]
        extra,ledger,_=schedule(day7,pool,dates,6)
        d=day7[["track_id","prediction_date","base_alert"]].copy()
        d["alert_day"]=d.track_id.map(extra).mask(d.base_alert,7)
        d["policy"]=policy
        decisions.append(d)
        ledgers.append(ledger.assign(policy=policy))
    return pd.concat(decisions),pd.concat(ledgers),omitted


def main():
    OUT.mkdir(exist_ok=True)
    coverage=ROOT/"coverage/results"
    truth=pd.read_csv(coverage/"track_ledger.csv.gz",float_precision="round_trip").set_index("track_id")
    truth=truth[truth.prediction_date.ge(START)]
    # Restrict information crossing the enrollment/scheduler boundary.
    enroll=truth.reset_index()[["track_id","prediction_date","LR_score","alert"]].rename(
        columns={"LR_score":"stale","alert":"base_alert"})
    assert enroll[["stale","base_alert"]].notna().all().all()
    enroll["base_alert"]=enroll.base_alert.astype(bool)
    cal=pd.read_csv(ROOT/"monitoring/results/landmark_scores.csv.gz",float_precision="round_trip")
    cal=cal[cal.split.eq("C")][["split","track_id","landmark_date","landmark","base_alert","stale","rank"]].copy()
    cal["tie"]=cal.track_id.map(lambda x:hashlib.sha256(x.encode()).hexdigest())
    chart=read_chart()
    end=chart.date.max()
    decisions,ledger,skipped=replay(enroll,chart,cal,end)
    checks=[]
    for cut in ["2024-05-22","2024-12-31","2025-01-14","2026-10-30"]:
        prefix,balances,_=replay(enroll[enroll.prediction_date.le(cut)],chart[chart.date.le(cut)],cal,cut)
        later=decisions[decisions.prediction_date.le(cut)].copy()
        alerts=pd.to_datetime(later.prediction_date)+pd.to_timedelta(later.alert_day-7,unit="D")
        later.loc[alerts.gt(pd.Timestamp(cut)),"alert_day"]=np.nan
        keys=["track_id","policy"]
        pd.testing.assert_series_equal(prefix.set_index(keys).alert_day.sort_index(),later.set_index(keys).alert_day.sort_index())
        pd.testing.assert_frame_equal(balances.reset_index(drop=True),ledger[ledger.date.le(cut)].reset_index(drop=True))
        checks.append(cut)
    edges=pd.read_csv(coverage/"unknown_track_dates.csv",parse_dates=["date"])
    open_slots=pd.read_csv(coverage/"open_slots.csv",parse_dates=["date"]).groupby("date").open_rank.agg(list).to_dict()
    # Independently examine the entire observable history through every issued alert.
    g=decisions[decisions.alert_day.notna()].merge(truth[["first_date"]],on="track_id")
    prefix=g.merge(pd.DataFrame({"day":range(1,22)}),how="cross")
    prefix=prefix[prefix.day.le(prefix.alert_day)]
    prefix["date"]=(pd.to_datetime(prefix.first_date)+pd.to_timedelta(prefix.day-1,unit="D")).dt.strftime("%Y-%m-%d")
    prefix=prefix.merge(chart,how="left",on=["date","track_id"],validate="m:1")
    assert not prefix["rank"].le(50).any()
    assert not (prefix["rank"].isna() & pd.to_datetime(prefix.date).isin(open_slots)).any()
    merged=decisions.join(truth[["mature","label_status","first_observed_hit_day","role","official"]],on="track_id")
    # A known positive can also have an uncertain first day. Find the earliest
    # hidden slot it could have occupied before its first recorded Top 50 row.
    known=truth[truth.label_status.eq("positive")].reset_index()[["track_id","first_date","first_observed_hit_day"]]
    follow=known.merge(pd.DataFrame({"day":range(8,29)}),how="cross")
    follow=follow[follow.day.lt(follow.first_observed_hit_day)].copy()
    follow["date"]=(pd.to_datetime(follow.first_date)+pd.to_timedelta(follow.day-1,unit="D")).dt.strftime("%Y-%m-%d")
    follow=follow.merge(chart,on=["track_id","date"],how="left",validate="1:1")
    possible=follow[follow["rank"].isna() & pd.to_datetime(follow.date).isin(open_slots)]
    merged["earliest_feasible_hit_known_positive"]=pd.concat(
        [merged.first_observed_hit_day,merged.track_id.map(possible.groupby("track_id").day.min())],axis=1).min(axis=1)
    merged["guaranteed_lead_known_positive"]=merged.earliest_feasible_hit_known_positive-merged.alert_day
    assert merged.guaranteed_lead_known_positive.dropna().gt(0).all()
    rows=[]
    for policy,g in merged.groupby("policy"):
        base=g.set_index("track_id").copy()
        base["alert"]=base.alert_day.notna().astype(int)
        for pop,sub in [("mature",base[base.mature]),("all_as_of_snapshot",base)]:
            yields={f"guaranteed_hits_{k}d":int(sub.guaranteed_lead_known_positive.ge(k).sum()) for k in (1,3,7)}
            rows.append(dict(policy=policy,population=pop,**bounds(sub,edges,open_slots),**yields))
    pd.DataFrame(rows).to_csv(OUT/"bounds.csv",index=False)
    merged.to_csv(OUT/"track_decisions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    ledger.to_csv(OUT/"daily_credits.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    skipped.to_csv(OUT/"ambiguous_visits.csv",index=False)
    assert (ledger.cumulative_spent<=ledger.cumulative_allowance).all()
    result={"enrollments":len(enroll),"mature":int(truth.mature.sum()),"boundary":int(truth.role.eq("boundary").sum()),
            "skipped_ambiguous_visits":len(skipped),"first_date":START,"last_date":end,"prefix_replays":checks,
            "prefix_rows_checked":len(prefix),"shared_slots_accounted_for":True}
    (OUT/"checks.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
