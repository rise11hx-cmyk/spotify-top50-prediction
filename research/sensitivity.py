"""Fixed-hyperparameter and rolling-feature timing sensitivity."""
import argparse
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run import HERE, ROOT, STAGE, build_inputs, compare, fit_cell, read, split_metrics, write


def rolling_features(landmark, cohort, engineered):
    sys.path.insert(0, str(ROOT / "source/stage1/src"))
    from stage1 import compute_features
    from zipfile import ZipFile

    with ZipFile(ROOT / "source/stage1/data/source/Spotify_expanded_v173.zip") as archive:
        with archive.open("global_daily.csv") as chart:
            threshold = read(chart, usecols=["date", "rank", "streams"]).query("rank == 50")
    bar = threshold.set_index("date").streams
    panel = read(STAGE / "future_daily.csv.gz")
    panel = panel.loc[panel.day.between(landmark - 6, landmark) & panel.track_id.isin(cohort.index)]
    assert panel.groupby("track_id").size().eq(7).all()
    assert panel["rank"].dropna().gt(50).all()
    rows = {}
    for track, segment in panel.groupby("track_id", sort=False):
        with warnings.catch_warnings():
            # Seven off-chart dates intentionally leave position and mean streams missing.
            warnings.filterwarnings("ignore", message="All-NaN (slice|axis) encountered", category=RuntimeWarning)
            warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
            row, _ = compute_features(segment.sort_values("day"), bar)
        rows[track] = row
    frame = pd.DataFrame.from_dict(rows, orient="index").reindex(index=cohort.index, columns=engineered.columns)
    assert frame.day7_offchart.notna().all()
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=HERE / "runs" / "timing_sensitivity")
    parser.add_argument("--models-dir", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.models_dir:
        args.models_dir.mkdir(parents=True, exist_ok=False)
        for name in ("daily", "engineered"):
            (args.models_dir / name).mkdir()
    selected = read(args.primary / "metrics.csv").query("landmark == 7 and split == 'C'")
    assert not selected.duplicated(["view", "model"]).any()
    cohort, engineered, daily = build_inputs()
    predictions, metrics, intervals, config = [], [], [], []
    for day in [14, 21]:
        risk = cohort[cohort.first_top50_day.isna() | cohort.first_top50_day.gt(day)]
        blocks = {
            "daily": {"stale": daily[7], "fresh": daily[day]},
            "engineered": {"stale": engineered, "fresh": rolling_features(day, risk, engineered)},
        }
        for representation, views in blocks.items():
            settings = selected[selected.view.eq(representation)].set_index("model").setting.to_dict()
            config.append(dict(landmark=day, representation=representation, settings=settings))
            model_dir = args.models_dir / representation if args.models_dir else None
            data = pd.concat([
                fit_cell(risk, block, day, view, [], settings, model_dir=model_dir)[0]
                for view, block in views.items()
            ])
            predictions.append(data.assign(representation=representation))
            for (view, model), p in data.groupby(["view", "model"]):
                prior = p[p.split.eq("C")].y.mean()
                for period, group in p.groupby("split"):
                    metrics.append(dict(landmark=day, representation=representation, view=view, model=model,
                                        split=period, **split_metrics(group.y, group.score, group.alert, prior)))
            contrasts = {
                f"fresh minus stale | {model}": {("fresh", model): 1, ("stale", model): -1}
                for model in ["LR", "HGB"]
            }
            contrasts["HGB minus LR | fresh"] = {("fresh", "HGB"): 1, ("fresh", "LR"): -1}
            contrasts["HGB minus LR | stale"] = {("stale", "HGB"): 1, ("stale", "LR"): -1}
            for period in ["D", "E"]:
                intervals.extend(dict(landmark=day, representation=representation, split=period, **row)
                                 for row in compare(data[data.split.eq(period)], contrasts))
            print(f"Day {day}, shared settings, {representation}: {settings}", flush=True)
    write(pd.concat(predictions), args.out / "track_scores.csv.gz", index=True)
    write(pd.DataFrame(metrics), args.out / "metrics.csv")
    write(pd.DataFrame(intervals), args.out / "paired_intervals.csv")
    text = {"status": "Sensitivity added after observing the primary follow-up point estimates.",
            "rule": "Use the original D7 B-fold setting for each representation and model in both arms.",
            "cells": config}
    (args.out / "config.json").write_text(json.dumps(text, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
