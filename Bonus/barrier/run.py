"""Replay D8-D28 stream levels against D7 and weekday-matched first-week barriers."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GLOBAL_SHA = "e64c8a76e8eec23e9c9dde0013a595754f4a13bb2e7ba7661bdb4cb8929a59cf"


def load_panel():
    with ZipFile(HERE.parents[1] / "Top50_v2_Stage1_Handoff.zip") as z:
        prefix = "Top50_v2_Stage1/"
        def table(name):
            return pd.read_csv(io.BytesIO(z.read(prefix+"stage1/"+name+".csv")))
        index = table("sample_index").merge(table("labels_21d"), on="track_id", validate="1:1")
        with ZipFile(io.BytesIO(z.read(prefix+"data/source/Spotify_expanded_v173.zip"))) as nested:
            blob = nested.read("global_daily.csv")
            assert hashlib.sha256(blob).hexdigest() == GLOBAL_SHA
            raw = pd.read_csv(io.BytesIO(blob), parse_dates=["date"])
    raw = raw.sort_values(["date", "rank"])
    assert not raw.duplicated(["date","track_id"]).any() and not raw.duplicated(["date","rank"]).any()
    assert not raw.groupby("date").streams.diff().gt(0).any()
    assert raw.streams.min() > 0
    idx = index[index.split.isin(list("BCDE"))].copy()
    idx["first_date"] = pd.to_datetime(idx.first_date)
    marks = raw[raw["rank"].isin([50,200])].pivot(index="date", columns="rank", values="streams")
    marks = marks.rename(columns={50: "barrier", 200: "floor"})
    index_days = idx[["track_id","first_date"]].merge(pd.DataFrame({"day": range(1,29)}), how="cross")
    index_days["date"] = index_days.first_date + pd.to_timedelta(index_days.day - 1, unit="D")
    assert raw.groupby("date").size().reindex(index_days.date).eq(200).all()
    panel = index_days.merge(raw, on=["track_id","date"], how="left", validate="m:1")
    panel = panel.join(marks, on="date", validate="m:1")
    assert not panel[["barrier","floor"]].isna().any().any()
    baseline = panel[panel.day.eq(7)].set_index("track_id")[["streams","barrier"]]
    baseline.columns = ["d7_streams","d7_barrier"]
    panel["weekday"] = panel.date.dt.dayofweek
    week = panel[panel.day <= 7].set_index(["track_id","weekday"]).barrier.rename("weekday_barrier")
    panel = panel.join(baseline, on="track_id", validate="m:1").join(week, on=["track_id","weekday"], validate="m:1")
    assert panel.loc[panel.day <= 7, "rank"].dropna().gt(50).all()
    return idx, panel[panel.day >= 8].copy()


def main():
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    idx, panel = load_panel()
    panel["actual_hit"] = panel["rank"] <= 50
    first_hit = panel[panel.actual_hit].drop_duplicates("track_id").set_index("track_id").copy()
    assert first_hit.index.is_unique and len(first_hit) == idx.y.sum() == 440
    labels = idx.set_index("track_id")
    assert np.array_equal(first_hit.day.values, labels.loc[first_hit.index, "first_top50_day"].values)

    # The signs follow log(S_T/H_T) - log(S_7/H_7) = log(S_T/S_7) + log(H_7/H_T).
    first_hit["track_log_change"] = np.log(first_hit.streams / first_hit.d7_streams)
    first_hit["barrier_log_contribution"] = np.log(first_hit.d7_barrier / first_hit.barrier)
    first_hit["log_proximity_change"] = np.log(first_hit.streams/first_hit.barrier) - np.log(first_hit.d7_streams/first_hit.d7_barrier)
    residual = (first_hit.track_log_change+first_hit.barrier_log_contribution-first_hit.log_proximity_change).abs()
    assert residual.max() < 1e-12
    first_hit["split"] = labels.loc[first_hit.index, "split"]
    first_hit["below_d7_at_hit"] = first_hit.streams < first_hit.d7_barrier
    first_hit["below_weekday_at_hit"] = first_hit.streams < first_hit.weekday_barrier
    first_hit.reset_index().to_csv(out/"first_hits.csv", index=False)

    # Three states: 1 = a visible crossing; 0 = all days below; -1 = indeterminate.
    # Also give a stricter variant that assumes nothing about off-chart streams.
    per_track = []
    for ref in ["d7_barrier","weekday_barrier"]:
        panel["crossed"] = panel.streams.ge(panel[ref])
        panel["unknown_no_bound"] = panel.streams.isna()
        panel["unknown_with_bound"] = panel.streams.isna() & panel.floor.ge(panel[ref])
        agg = panel.groupby("track_id")[["crossed","unknown_no_bound","unknown_with_bound"]].any()
        for suffix in ["with_bound","no_bound"]:
            agg["shadow_"+suffix] = np.select([agg.crossed,agg["unknown_"+suffix]], [1,-1], default=0)
        agg["actual_y"] = labels.y
        agg["split"] = labels.split
        agg["reference"] = ref
        per_track.append(agg.reset_index())
    tracks = pd.concat(per_track, ignore_index=True)
    tracks.to_csv(out/"reference_crossings.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    summary = []
    for (split,ref), g in tracks.groupby(["split","reference"]):
        fh = first_hit[first_hit.split == split]
        s = g.shadow_with_bound
        y = g.actual_y
        comparable = fh.dropna(subset=["d7_streams"])
        summary.append(dict(split=split, reference=ref, tracks=len(g), actual_hits=len(fh),
            hit_day_below_reference=int((fh.streams < fh[ref]).sum()),
            both=int((y.eq(1) & s.eq(1)).sum()), only_actual=int((y.eq(1) & s.eq(0)).sum()),
            only_reference=int((y.eq(0) & s.eq(1)).sum()), neither=int((y.eq(0) & s.eq(0)).sum()),
            unknown_y1=int((y.eq(1) & s.eq(-1)).sum()), unknown_y0=int((y.eq(0) & s.eq(-1)).sum()),
            strict_unknown_no_bound=int(g.shadow_no_bound.eq(-1).sum()),
            track_change_observed=len(comparable), own_streams_nonincreasing=int((comparable.track_log_change <= 0).sum())))
    pd.DataFrame(summary).to_csv(out/"summary.csv", index=False)
    fields = ["track_id","day","date","rank","streams","barrier","floor","d7_barrier","weekday_barrier"]
    panel[fields].to_csv(out/"daily_replay.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    checks = {"original_raw_sha256": GLOBAL_SHA, "tracks": len(idx), "future_days": len(panel),
              "first_hits": len(first_hit), "D7_observed_at_hit_tracks": int(residual.notna().sum()),
              "max_identity_error": float(residual.max()),
              "onchart_stream_meets_actual_barrier_but_rank_over_50": int((panel.streams.ge(panel.barrier) & ~panel.actual_hit).sum()),
              "official_hits_below_contemporaneous_barrier": int((panel.actual_hit & panel.streams.lt(panel.barrier)).sum())}
    (out/"validation.json").write_text(json.dumps(checks, indent=2))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
