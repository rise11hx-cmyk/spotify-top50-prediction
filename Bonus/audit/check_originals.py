"""Verify the supplied STAT4073 packages in place, independently of their code.

Run with Python, NumPy, pandas and scikit-learn. Output is confined to this
directory. The root ZIPs and PDFs are opened read-only. The byte inventory
includes nested ZIPs and treats rendered documents and model files as assets.
"""

import argparse
import csv
import hashlib
import io
import json
import warnings
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from acceptance import lr_refit


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
KEY = "track_id"
DAY = pd.Timedelta(days=1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inventory(path, data, records):
    records.append((path, len(data), digest(data)))
    if not path.lower().endswith(".zip"):
        return
    with ZipFile(io.BytesIO(data)) as archive:
        for member in archive.infolist():
            if not member.is_dir():
                inventory(path + "!" + member.filename, archive.read(member), records)


def get(archive, suffix):
    names = [name for name in archive.namelist() if name == suffix or name.endswith("/" + suffix)]
    if len(names) != 1:
        raise ValueError(f"Expected one member for {suffix}, found {names}")
    return archive.read(names[0])


def csv_from(data, **kwargs):
    return pd.read_csv(io.BytesIO(data), float_precision="round_trip", **kwargs)


def table(archive, name, **kwargs):
    return csv_from(get(archive, name), **kwargs)


def longest_runs(flags):
    return np.array([
        max((sum(1 for _ in run) for val, run in groupby(row) if val), default=0)
        for row in flags
    ])


def panel(raw, index, days):
    clock = index.first_date.to_numpy()[:, None] + (np.array(days) - 1) * np.timedelta64(1, "D")
    names = np.repeat(index.index, len(days))
    keys = pd.MultiIndex.from_arrays([names, clock.ravel()], names=[KEY, "date"])
    observed = raw.reindex(keys)
    shape = clock.shape
    return clock, observed["rank"].to_numpy().reshape(shape), observed.streams.to_numpy().reshape(shape)


def validate_cohort(raw, stage1, calendar):
    g = raw.reset_index()
    first = g.groupby(KEY).date.min()
    age = (g.date - g[KEY].map(first)).dt.days + 1
    immediate = g.loc[age.le(7) & g["rank"].le(50), KEY].unique()
    last = first + 27 * DAY
    incomplete = pd.Series(False, index=first.index)
    for gap in calendar.index[~calendar]:
        incomplete |= first.le(gap) & last.ge(gap)
    reason = pd.Series(np.select(
        [first.lt(calendar.index.min() + 90 * DAY), last.gt(calendar.index.max()),
         incomplete, first.index.isin(immediate)],
        ["washout", "incomplete_followup", "incomplete_chart", "already_top50"], default="eligible"
    ), index=first.index)
    decision = table(stage1, "stage1/cohort_decisions.csv").set_index(KEY)
    assert reason.equals(decision.exclusion_reason.reindex(reason.index))
    index = table(stage1, "stage1/sample_index.csv",
                  parse_dates=["first_date", "prediction_date", "label_end"]).set_index(KEY)
    assert index.index.is_unique and set(index.index) == set(reason.index[reason.eq("eligible")])
    assert first.reindex(index.index).equals(index.first_date)
    assert (index.prediction_date == index.first_date + 6 * DAY).all()
    assert (index.label_end == index.first_date + 27 * DAY).all()
    d7, d28 = index.prediction_date, index.label_end
    recomputed_role = np.select([d28.lt("2023"), d7.ge("2023") & d28.lt("2024"),
                                 d7.ge("2024") & d28.lt("2025"), d7.ge("2025")],
                                ["B", "C", "D", "E"], default="boundary")
    assert np.array_equal(recomputed_role, index.split)
    return index


def slope(values):
    # Row-specific observed days are the independent variable for OLS.
    days = np.arange(values.shape[1], dtype=float)
    x = np.where(np.isfinite(values), days, np.nan)
    centered = x - np.nanmean(x, axis=1)[:, None]
    denominator = np.nansum(centered**2, axis=1)
    return np.divide(np.nansum(centered * values, axis=1), denominator,
                     out=np.full(len(values), np.nan), where=denominator > 0)


def first_week_features(r, s, threshold):
    seen = np.isfinite(r)
    paired = seen[:, 1:] & seen[:, :-1]
    cnt = paired.sum(axis=1)
    ls, q = np.log1p(s), s / threshold
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # Undefined slopes and sample SD are expected.
        return dict(day7_rank=r[:, -1], first_rank=r[:, 0], best_rank=np.nanmin(r, axis=1),
                    day7_log_streams=ls[:, -1], mean_log_streams=np.nanmean(ls, axis=1),
                    rank_gain=r[:, 0] - r[:, -1], rank_speed=-slope(r),
                    rank_recent_speed=-slope(r[:, -3:]), rank_acceleration=slope(r[:, :3])-slope(r[:, -3:]),
                    stream_speed=slope(ls), stream_recent_speed=slope(ls[:, -3:]),
                    stream_recent_growth=s[:, -1] / s[:, -3] - 1,
                    q_day7=q[:, -1], q_speed=slope(q), q_recent_speed=slope(q[:, -3:]),
                    day7_offchart=~seen[:, -1], improving_pair_ratio=(np.diff(r,axis=1)<0).sum(axis=1)/cnt,
                    onchart_days=seen.sum(axis=1), longest_streak=longest_runs(seen),
                    exit_count=(seen[:, :-1] & ~seen[:, 1:]).sum(axis=1),
                    rank_std=np.nanstd(r,axis=1,ddof=1), log_stream_std=np.nanstd(ls,axis=1,ddof=1),
                    early_valid_n=seen[:, :3].sum(axis=1), recent_valid_n=seen[:, -3:].sum(axis=1),
                    comparable_pairs=cnt)


def verify_panels(raw, index, stage1):
    days = np.arange(1, 29)
    dates, ranks, streams = panel(raw, index, days)
    for name, subset in [("first_week_daily", slice(0, 7)), ("future_daily", slice(7, 28))]:
        frame = table(stage1, f"stage1/{name}.csv.gz", compression="gzip", parse_dates=["date"])
        keys = pd.MultiIndex.from_product([index.index, days[subset]], names=[KEY, "day"])
        assert len(keys) == len(frame)
        ordered = frame.set_index([KEY,"day"]).loc[keys]
        assert np.array_equal(ordered.date, dates[:, subset].ravel())
        np.testing.assert_allclose(ordered["rank"], ranks[:, subset].ravel(), equal_nan=True)
        np.testing.assert_allclose(ordered.streams, streams[:, subset].ravel(), equal_nan=True)
        r = ranks[:, subset].ravel()
        state = np.select([np.isnan(r), r > 100, r > 50], [0, 1, 2], default=3)
        assert np.array_equal(state, ordered.state)
    assert not (ranks[:, :7] <= 50).any()
    hits = ranks[:, 7:] <= 50
    labels = table(stage1, "stage1/labels_21d.csv").set_index(KEY).loc[index.index]
    runs = longest_runs(hits)
    for col, value in [("y", hits.any(axis=1)), ("y3", runs >= 3), ("longest_top50_streak", runs),
                       ("top50_days_future", hits.sum(axis=1)),
                       ("first_top50_day", np.where(hits.any(axis=1), hits.argmax(axis=1)+8, np.nan))]:
        np.testing.assert_allclose(labels[col], value, equal_nan=True)
    bar = raw.loc[raw["rank"] == 50, "streams"].droplevel(KEY)
    threshold = bar.reindex(dates[:, :7].ravel()).to_numpy().reshape(len(index), 7)
    features = first_week_features(ranks[:, :7], streams[:, :7], threshold)
    official = table(stage1, "stage1/features_25.csv").set_index(KEY).loc[index.index]
    assert set(features) == set(official.columns)
    for name, value in features.items():
        np.testing.assert_allclose(official[name], value, rtol=1e-10, atol=1e-11, equal_nan=True)
    return index.join(labels)


def check_classifier(package, data):
    combined = table(package, "results/all_model_predictions_DE.csv")
    reported = table(package, "results/metrics_CDE.csv").set_index(["split", "model_id"])
    assert not combined.duplicated([KEY, "model_id"]).any()
    models = combined.model_id.unique()
    assert len(models) == 7
    for (split, model), g in combined.groupby(["split", "model_id"]):
        assert set(g[KEY]) == set(data.index[data.split.eq(split)])
        assert np.array_equal(data.loc[g[KEY], "y"], g.y_true)
        assert np.array_equal(g.score >= g.threshold, g.y_pred)
        true, pred = g.y_true.astype(bool), g.y_pred.astype(bool)
        tp, fn = (true & pred).sum(), (true & ~pred).sum()
        fp, tn = (~true & pred).sum(), (~true & ~pred).sum()
        vals = dict(tp=tp, fn=fn, fp=fp, tn=tn, alerts=tp+fp, positives=tp+fn, n=len(g),
                    f1=2*tp/(2*tp+fp+fn), ap=average_precision_score(true, g.score),
                    accuracy=(tp+tn)/len(g), recall=tp/(tp+fn), precision=tp/(tp+fp),
                    prevalence=true.mean())
        if model != "RANK":
            vals["brier"] = np.mean((g.score-g.y_true)**2)
        for field, value in vals.items():
            np.testing.assert_allclose(reported.loc[(split,model), field], value, atol=1e-14)
    return combined


def refit_main_classifier(package, data, combined):
    x = table(package, "inputs/features_25.csv").set_index(KEY).loc[data.index]
    b, c = data.split.eq("B"), data.split.eq("C")
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(), LogisticRegression(C=3.0, class_weight={0: 1, 1: 2}, random_state=42, max_iter=3000)
    )
    with threadpool_limits(limits=2):
        model.fit(x.loc[b], data.loc[b,"y"])
        score = pd.Series(model.predict_proba(x)[:, 1], index=x.index)
    precision, recall, thresholds = precision_recall_curve(data.loc[c,"y"], score.loc[c])
    quality = 2*precision[:-1]*recall[:-1]/np.maximum(1e-100, precision[:-1]+recall[:-1])
    winner = np.flatnonzero(np.isclose(quality, quality.max(), rtol=0, atol=1e-12))[-1]
    threshold = thresholds[winner]
    official = combined.loc[combined.model_id.eq("LR_06")].set_index(KEY)
    new = score.loc[official.index]
    return lr_refit(OUT / "lr06_refit_acceptance.json", official.score.to_numpy(),
                    new.to_numpy(), official.y_pred.to_numpy(), float(threshold),
                    official.threshold.unique().item(), sklearn.__version__)


def check_profiles(package, data, raw, calendar):
    p = table(package, "results/linkage/all_440_breakthrough_profiles.csv").set_index(KEY)
    assert p.index.is_unique and set(p.index) == set(data.index[data.y.eq(1) & data.split.ne("boundary")])
    fit = json.loads(get(package, "results/clustering/frozen_model.json"))
    event = data.loc[p.index, "first_date"] + (data.loc[p.index,"first_top50_day"]-1)*DAY
    dates, ranks, _ = panel(raw, event.to_frame("first_date"), range(1, 8))
    assert calendar.reindex(dates.ravel(), fill_value=False).all()
    assert (data.loc[p.index,"first_top50_day"] == p["T"]).all()
    runs = longest_runs(ranks <= 50)
    peak = np.nanmin(ranks, axis=1)
    exits = np.isnan(ranks).sum(axis=1)
    for col, vals in [("L", runs), ("P", peak), ("U", exits)]:
        np.testing.assert_equal(p[col].to_numpy(), vals)
    x = np.column_stack([(p["T"]-8)/20, runs/7, (50-peak)/49, exits/7])
    np.testing.assert_allclose(x, p[fit["feature_order"]].to_numpy())
    bc = x[p.split.isin(["B","C"])]
    np.testing.assert_allclose(bc.mean(axis=0), fit["mean"])
    np.testing.assert_allclose(bc.std(axis=0), fit["scale"])
    scaled = (x - np.array(fit["mean"]))/np.array(fit["scale"])
    centers = np.array(fit["centers_standardized"])
    closest = ((scaled[:,None,:]-centers)**2).sum(axis=2).argmin(axis=1)
    cluster = [fit["canonical_ID_mapping"][str(v)] for v in closest]
    assert np.array_equal(p.cluster, cluster)
    return len(p)


def check_extra_followup(package, data, raw, calendar):
    follow = table(package, "results/paths/exploratory_D29_D56_followup.csv").set_index(KEY)
    target = data.loc[data.split.isin(["D","E"]) & data.y.eq(0)]
    assert set(follow.index) == set(target.index) and follow.index.is_unique
    dates, ranks, _ = panel(raw, target.loc[follow.index], range(29,57))
    complete = calendar.reindex(dates.ravel(), fill_value=False).to_numpy().reshape(dates.shape).all(axis=1)
    early = np.where((ranks <= 50).any(axis=1), 29+(ranks <= 50).argmax(axis=1), np.nan)
    expected = np.where(complete, (ranks <= 50).any(axis=1), np.nan)
    np.testing.assert_equal(follow.followup_complete.to_numpy(), complete)
    np.testing.assert_allclose(follow.delayed_top50_D29_D56, expected, equal_nan=True)
    np.testing.assert_allclose(follow.first_delayed_day, np.where(complete,early,np.nan), equal_nan=True)
    return dict(eligible_negative_ids=len(follow), complete=int(complete.sum()),
                eventual_breakthroughs_in_complete=int(np.nansum(expected)))


def inspect_dependencies(data, stage1):
    catalog = table(stage1, "stage1/track_catalog.csv", keep_default_na=False).set_index(KEY)
    name = catalog.track_name.str.strip().str.casefold()
    artist = catalog.artist.str.strip().str.casefold()
    work = (name + "\t" + artist).where(name.ne("") & artist.ne(""))
    development = set(work.loc[data.index[data.split.isin(["B","C"])]].dropna())
    overlap = work.reindex(data.index).isin(development)
    hit = data.first_date + (data.first_top50_day - 1)*DAY
    december = data.prediction_date.dt.strftime("%m-%d").between("12-11", "12-31")
    result = {}
    for split, g in data.groupby("split"):
        rows = g.index
        record = dict(n=len(g), positives=int(g.y.sum()), sustained=int(g.y3.sum()),
                      prediction_dates=g.prediction_date.nunique(),
                      prediction_months=g.prediction_date.dt.to_period("M").nunique(),
                      max_same_prediction_date=int(g.groupby("prediction_date").size().max()),
                      d7_dec_11_to_31=int(december.loc[rows].sum()),
                      first_hits_dec_20_to_26=int(hit.loc[rows].dt.strftime("%m-%d").between("12-20","12-26").sum()))
        if split in ("D","E"):
            record["same_nonempty_title_and_credit_as_BC"] = int(overlap.loc[rows].sum())
            record["positives_with_same_nonempty_title_and_credit_as_BC"] = int(g.loc[overlap.loc[rows],"y"].sum())
        result[split] = record
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Independently refit the archived LR_06 and enforce score, cutoff and decision tolerances.")
    args = parser.parse_args()
    rows = []
    for path in sorted(ROOT.glob("*")):
        if path.is_file() and path.suffix.lower() in (".pdf", ".zip"):
            inventory(path.name, path.read_bytes(), rows)
    with open(OUT / "original_inventory.csv", "w", newline="", encoding="utf-8-sig") as target:
        writer = csv.writer(target)
        writer.writerow(["archive_path", "bytes", "sha256"])
        writer.writerows(rows)
    zip1, zip2, zip3 = [next(ROOT.glob(p)) for p in ("Top50*.zip","Spotify_Stage2*.zip","Part3*.zip")]
    with ZipFile(zip1) as s1, ZipFile(zip2) as s2, ZipFile(zip3) as s3:
        for archive, manifest in [(s1,"MANIFEST.json"), (s3,"manifest.json")]:
            location = next(n for n in archive.namelist() if n.endswith("/"+manifest))
            prefix = location[: -len(manifest)]
            for name, spec in json.loads(archive.read(location))["files"].items():
                assert digest(archive.read(prefix+name)) == spec["sha256"]
        source = get(s1, "data/source/Spotify_expanded_v173.zip")
        assert source == get(s2, "inputs/Spotify_expanded_v173.zip") == get(s3, "data/source/Spotify_expanded_v173.zip")
        with ZipFile(io.BytesIO(source)) as underlying:
            metadata = json.loads(underlying.read("metadata.json"))
            for name, spec in metadata["files"].items():
                assert digest(underlying.read(name)) == spec["sha256"]
            d = table(underlying, "global_daily.csv", parse_dates=["date"])
        assert not d.isna().any().any()
        assert d["rank"].between(1, 200).all() and d.streams.gt(0).all()
        assert not d.duplicated(["date","rank"]).any() and not d.duplicated(["date",KEY]).any()
        delta = d.sort_values(["date","rank"]).groupby("date").streams.diff()
        calendar = d.groupby("date").size().reindex(pd.date_range(d.date.min(),d.date.max()), fill_value=0).eq(200)
        raw = d.set_index([KEY, "date"])[["rank","streams"]]
        index = validate_cohort(raw, s1, calendar)
        data = verify_panels(raw, index, s1)
        combined = check_classifier(s2, data)
        replay = refit_main_classifier(s2, data, combined) if args.refit else {"status":"not_requested"}
        count = check_profiles(s3, data, raw, calendar)
        extra = check_extra_followup(s3, data, raw, calendar)
        # Stage 3 expanded its curated handoff, distinct from the larger Stage 2 ZIP.
        with ZipFile(io.BytesIO(get(s3, "data/Spotify_Stage3_交接包.zip"))) as handoff:
            handoff_names = [n for n in handoff.namelist() if not n.endswith("/")]
            for name in handoff_names:
                assert handoff.read(name) == get(s3, "data/part2_original/"+name)
        present = []
        for name in handoff_names:
            matches = [p for p in s2.namelist() if p in ("inputs/"+name, "results/"+name)]
            if matches:
                assert s2.read(matches[0]) == get(s3,"data/part2_original/"+name)
                present.append(name)
        assert get(s3,"audit/Project_2_Requirements_2026.pdf") == next(ROOT.glob("*_2026*.pdf")).read_bytes()
        evidence = dict(source_sha256=digest(source), raw_rows=len(d), source_ids=d[KEY].nunique(),
                        complete_days=int(calendar.sum()), partial_dates=[str(ts.date()) for ts in calendar.index[~calendar]],
                        within_date_adjacent_stream_inversions=int(delta.gt(0).sum()),
                        within_date_adjacent_stream_ties=int(delta.eq(0).sum()),
                        verified_eligible_ids=len(index), verified_panel_rows=len(data)*28,
                        independently_recomputed_core_feature_columns=25,
                        verified_models_DE=int(combined.model_id.nunique()), verified_prediction_rows=len(combined),
                        verified_fixed7_profiles=count, identical_curated_handoff_members=len(handoff_names),
                        identical_curated_members_also_in_stage2=len(present),
                        lr06_refit=replay, additional_followup=extra,
                        split_diagnostics=inspect_dependencies(data, s1), inventory_rows=len(rows))
    (OUT / "original_checks.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
    print(f"Verified {len(data):,} IDs, {len(combined):,} D/E predictions and {count} post-event profiles.")


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
