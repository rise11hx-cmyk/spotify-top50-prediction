from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import warnings
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from threadpoolctl import threadpool_limits

SEED = 42
SIZES = {"B": (5960, 302), "C": (687, 35), "D": (571, 46), "E": (1079, 57), "boundary": (149, 10)}
ORDER = ["DT", "GNB", "KNN", "LR", "RF", "HGB"]
HISTORY = ["prior_credit_tracks", "prior_credit_top50_tracks"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_table(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")


def inspect_daily(path, expected, days):
    hits, seen, unique, day7 = {}, Counter(), set(), {}
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            track, day = row["track_id"], int(row["day"])
            assert track in expected and day in days and (track, day) not in unique
            unique.add((track, day))
            assert pd.Timestamp(row["date"]) == expected[track] + offsets[day]
            seen[track] += 1
            rank = int(float(row["rank"])) if row["rank"] else None
            state = 0 if rank is None else 3 if rank <= 50 else 2 if rank <= 100 else 1
            assert state == int(row["state"]) and ((rank is None) == (not row["streams"]))
            if day == 7:
                day7[track] = rank
            if rank is not None and rank <= 50:
                hits.setdefault(track, []).append(day)
    assert len(seen) == len(expected) and all(count == len(days) for count in seen.values())
    return hits, day7, len(unique)


offsets = {day: pd.Timedelta(days=day - 1) for day in range(1, 29)}


def load_inputs(root, out, frozen=None):
    frozen = root if frozen is None else frozen
    spec = read_json(root / "feature_contract.json")
    previous = read_json(root / "provenance/Handoff_Verification.json")["stage1_artifacts_byte_identical"]
    release = read_json(root / "provenance/RELEASE.json")
    previous["data/source/Spotify_expanded_v173.zip"] = release["shared_files_sha256"]["data/source/Spotify_expanded_v173.zip"]
    hashes = {}
    for name, digest in previous.items():
        path = frozen / Path(name).name
        if path.exists():
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            assert hashes[path.name] == digest, name
    idx = pd.read_csv(root / "sample_index.csv", parse_dates=["first_date", "prediction_date", "label_end"])
    core = pd.read_csv(root / "features_25.csv", float_precision="round_trip")
    gap = pd.read_csv(root / "feature_gap_4.csv", float_precision="round_trip")
    labels = pd.read_csv(root / "labels_21d.csv")
    assert list(core) == ["track_id", *spec["ordered_25"]]
    assert list(gap) == ["track_id", *spec["optional_gap_4"]]
    assert all(set(idx.track_id) == set(frame.track_id) for frame in (core, gap, labels))
    data = idx.merge(core, validate="1:1").merge(gap, validate="1:1").merge(labels, validate="1:1")
    assert len(data) == 8446 and int(data.y.sum()) == 450
    assert (data.prediction_date - data.first_date == offsets[7]).all()
    assert (data.label_end - data.first_date == offsets[28]).all()
    by_date = idx.set_index("track_id").first_date.to_dict()
    week, rank7, week_rows = inspect_daily(root / "first_week_daily.csv.gz", by_date, range(1, 8))
    future, _, future_rows = inspect_daily(root / "future_daily.csv.gz", by_date, range(8, 29))
    assert not week
    for row in data.itertuples():
        hit = sorted(future.get(row.track_id, []))
        streak, longest, last = 0, 0, -1
        for day in hit:
            streak = streak + 1 if day == last + 1 else 1
            longest, last = max(longest, streak), day
        assert row.y == bool(hit) and row.y3 == (longest >= 3)
        assert row.top50_days_future == len(hit) and row.longest_top50_streak == longest
        assert (row.first_top50_day == hit[0]) if hit else pd.isna(row.first_top50_day)
        sampled = rank7[row.track_id]
        assert (pd.isna(row.day7_rank) if sampled is None else row.day7_rank == sampled)
    for period, expected in SIZES.items():
        sub = data[data.split.eq(period)]
        assert (len(sub), int(sub.y.sum())) == expected
    for period, lower, upper in (("B", None, "2023-01-01"), ("C", "2023-01-01", "2024-01-01"),
                                 ("D", "2024-01-01", "2025-01-01"), ("E", "2025-01-01", None)):
        sub = data[data.split.eq(period)]
        assert lower is None or sub.prediction_date.min() >= pd.Timestamp(lower)
        assert upper is None or sub.label_end.max() < pd.Timestamp(upper)
    exclusions = pd.read_csv(root / "cohort_decisions.csv")
    assert exclusions.track_id.is_unique and len(exclusions) == 12517
    membership = exclusions.exclusion_reason.eq("eligible")
    assert set(exclusions.loc[membership, "track_id"]) == set(data.track_id)
    excluded = exclusions.loc[~membership].copy()
    excluded.insert(len(excluded.columns), "exclusion_stage", "Stage 1 cohort")
    boundary = data.loc[data.split.eq("boundary"), ["track_id", "first_date", "prediction_date", "label_end"]].copy()
    boundary["exclusion_reason"] = "label_window_crosses_temporal_split"
    boundary["exclusion_stage"] = "Stage 2 temporal boundary"
    write_table(pd.concat([excluded, boundary], ignore_index=True), out / "excluded_samples.csv")
    dump(out / "input_audit.json", {"hashes_verified": hashes, "eligible": len(data), "positive": int(data.y.sum()),
         "first_week_rows_verified": week_rows, "future_rows_verified": future_rows,
         "exclusion_counts": pd.concat([excluded, boundary]).exclusion_reason.value_counts().to_dict(),
         "upstream_release_model_id_not_adopted": release.get("model_selected_on_A"),
         "split_counts": {key: {"n": size, "positives": pos} for key, (size, pos) in SIZES.items()}})
    return data, spec


def artist_history(data, root):
    from bisect import bisect_left
    import unicodedata

    catalog = pd.read_csv(root / "track_catalog.csv").set_index("track_id").artist.fillna("")
    key = {track: " ".join(unicodedata.normalize("NFKC", value).casefold().split())
           for track, value in catalog.items()}
    entry, top = {}, {}
    with zipfile.ZipFile(root / "Spotify_expanded_v173.zip") as archive:
        with archive.open("global_daily.csv") as source:
            for row in csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig")):
                track, date = row["track_id"], row["date"]
                entry[track] = min(date, entry.get(track, date))
                if int(row["rank"]) <= 50:
                    top[track] = min(date, top.get(track, date))
    by_entry, by_top = defaultdict(list), defaultdict(list)
    for source, histories in ((entry, by_entry), (top, by_top)):
        for track, date in source.items():
            if key.get(track):
                histories[key[track]].append(date)
        for history in histories.values():
            history.sort()
    result = []
    for row in data.itertuples():
        artist = key.get(row.track_id, "")
        date = row.prediction_date.strftime("%Y-%m-%d")
        if not artist:
            result.append([np.nan, np.nan])
            continue
        past_entries = bisect_left(by_entry[artist], date) - int(entry[row.track_id] < date)
        past_top = bisect_left(by_top[artist], date) - int(top.get(row.track_id, "9999") < date)
        assert 0 <= past_top <= past_entries
        result.append([past_entries, past_top])
    data[HISTORY] = result
    return data


def candidates():
    grid = {
        "DT": [dict(max_depth=depth, min_samples_leaf=leaf) for depth in (2, 4, 6) for leaf in (20, 50)],
        "GNB": [dict(var_smoothing=value) for value in (1e-9, 1e-5, .001, .01)],
        "KNN": [dict(n_neighbors=k, weights=weights) for k in (15, 35, 75) for weights in ("uniform", "distance")],
        "LR": [dict(C=power, pos_weight=weight) for power in (.1, 1., 3.) for weight in (1, 2)],
        "RF": [dict(max_depth=depth, min_samples_leaf=leaf, pos_weight=weight)
               for depth, leaf in ((5, 10), (8, 15), (None, 20)) for weight in (1, 2)],
        "HGB": [dict(max_leaf_nodes=leaves, l2_regularization=penalty, pos_weight=weight)
                for leaves, penalty in ((7, 1.), (15, 3.), (31, 10.)) for weight in (1, 2)],
    }
    return [(family, f"{family}_{number:02d}", params)
            for family, configs in grid.items() for number, params in enumerate(configs, 1)]


def pipeline(family, params):
    knobs = dict(params)
    weight = knobs.pop("pos_weight", 1)
    weights = {0: 1, 1: weight} if weight != 1 else None
    if family in ("DT", "LR", "RF", "HGB"):
        knobs["class_weight"] = weights
    models = {
        "DT": (DecisionTreeClassifier, dict(criterion="gini", random_state=SEED)),
        "GNB": (GaussianNB, {}),
        "KNN": (KNeighborsClassifier, dict(metric="euclidean", algorithm="brute", n_jobs=1)),
        "LR": (LogisticRegression, dict(max_iter=3000, random_state=SEED)),
        "RF": (RandomForestClassifier, dict(n_estimators=160, max_features="sqrt", n_jobs=1, random_state=SEED)),
        "HGB": (HistGradientBoostingClassifier, dict(max_iter=140, learning_rate=.06, min_samples_leaf=20,
                                                   early_stopping=False, random_state=SEED)),
    }
    model, defaults = models[family]
    transforms = [SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)]
    if family in ("GNB", "KNN", "LR"):
        transforms.append(StandardScaler())
    return make_pipeline(*transforms, model(**defaults, **knobs))


def fit(family, params, train, columns, target):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return pipeline(family, params).fit(train[columns], train[target])


def score(model, frame, columns):
    return model.predict_proba(frame[columns])[:, 1]


def rank_score(frame):
    return 201 - frame.day7_rank.fillna(201).to_numpy()


def threshold(y, values):
    precision, recall, lines = precision_recall_curve(y, values)
    total = precision[:-1] + recall[:-1]
    quality = np.divide(2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0)
    winner = np.flatnonzero(np.isclose(quality, quality.max(), rtol=0, atol=1e-12))[-1]
    return float(lines[winner]), float(quality[winner])


def measure(y, values, cut, probability=True):
    y = np.asarray(y, dtype=bool)
    decisions = values >= cut
    tp, fp, fn, tn = map(int, (sum(y & decisions), sum(~y & decisions), sum(y & ~decisions), sum(~y & ~decisions)))
    return dict(n=len(y), positives=tp+fn, prevalence=float(y.mean()), alerts=tp+fp,
                tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn), accuracy=(tp+tn)/len(y),
                ap=float(average_precision_score(y, values)),
                brier=float(brier_score_loss(y, values)) if probability else None)


def select(data, spec, out, columns):
    base = data[data.split.eq("B")]
    configs = candidates()
    folds = []
    for start, end in spec["forward_folds"]:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        inner_start = start - pd.Timedelta(days=180)
        train = base.loc[base.label_end.lt(start)]
        inner = train.loc[train.label_end.lt(inner_start)]
        tune = train.loc[train.prediction_date.ge(inner_start)]
        val = base.loc[base.prediction_date.ge(start) & base.label_end.lt(end)]
        assert all(group.y.nunique() == 2 for group in (train, inner, tune, val))
        folds.append((start, inner_start, inner, tune, train, val))
    write_table(pd.DataFrame([dict(fold=start.year, inner_cut=str(inner_start.date()), inner_n=len(inner),
                inner_pos=int(inner.y.sum()), threshold_n=len(tune), threshold_pos=int(tune.y.sum()),
                pre_outer_available_n=len(train), pre_outer_available_pos=int(train.y.sum()), outer_validation_n=len(val),
                outer_validation_pos=int(val.y.sum())) for start, inner_start, inner, tune, train, val in folds]),
                out / "A_fold_sizes.csv")
    rows = []
    for family, candidate_id, params in configs:
        for start, _, inner, tune, train, val in folds:
            pilot = fit(family, params, inner, columns, "y")
            cut, _ = threshold(tune.y, score(pilot, tune, columns))
            perf = measure(val.y, score(pilot, val, columns), cut)
            rows.append(dict(family=family, model_id=candidate_id, year=start.year,
                             inner_threshold=cut, **perf))
        print("A:", candidate_id, flush=True)
    logged = pd.DataFrame(rows)
    write_table(logged, out / "A_candidate_folds.csv")
    summary = logged.groupby(["family", "model_id"], sort=False).agg(
        mean_f1=("f1", "mean"), sd_f1=("f1", "std"), mean_ap=("ap", "mean")).reset_index()
    summary = summary.sort_values(["mean_f1", "mean_ap", "model_id"], ascending=[False, False, True])
    summary["params"] = summary.model_id.map({key: json.dumps(params, sort_keys=True) for _, key, params in configs})
    write_table(summary, out / "A_model_selection.csv")
    winners = summary.drop_duplicates("family")
    chosen = summary.iloc[0].model_id
    per_family = [next((name, key, params) for name, key, params in configs if key == ident)
                  for ident in winners.model_id]
    return chosen, per_family, summary


def main(root, out, frozen=None):
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    data, spec = load_inputs(root, out, frozen)
    core = spec["ordered_25"]
    chosen, per_family, selection = select(data, spec, out, core)
    B, C, D, E = [data.loc[data.split.eq(period)].copy() for period in "BCDE"]
    models, configs, results, prediction_frames = {}, {}, [], []
    dictionary = pd.read_csv(root / "feature_dictionary.csv").set_index("feature")
    fitted = []
    for family, key, params in per_family:
        model = fit(family, params, B, core, "y")
        cut, f1_c = threshold(C.y, score(model, C, core))
        names = model[0].get_feature_names_out()
        configs[key] = dict(family=family, model_class=type(model[-1]).__name__, params=params,
                            full_estimator_params=model[-1].get_params(deep=False), threshold=cut, validation_f1=f1_c,
                            features=core, transformed_features=list(names),
                            missing_indicators=[name for name in names if name.startswith("missingindicator_")],
                            preprocessing="training-only median + indicators" +
                            (" + standardization" if len(model.steps) == 3 else ""),
                            estimator_probability_note="raw predict_proba; no post-hoc calibration")
        models[key] = model
        joblib.dump(model, out / "models" / f"{key}.joblib", compress=3)
        fitted.append((family, key, cut, lambda frame, model=model: score(model, frame, core), True))
        if family == "DT":
            (out / "decision_tree_rules.txt").write_text(export_text(model[-1], feature_names=list(names)), encoding="utf-8")
        if family == "LR":
            coefficients = pd.DataFrame(dict(feature=names, standardized_log_odds_coefficient=model[-1].coef_[0]))
            write_table(coefficients, out / "LR_coefficients.csv")
    cut, f1_c = threshold(C.y, rank_score(C))
    configs["RANK"] = dict(family="RANK", threshold=cut, validation_f1=f1_c, features=["day7_rank"],
                           preprocessing="missing rank -> score 0; not an observed rank",
                           estimator_probability_note="ranking score only, no class probability")
    fitted.append(("RANK", "RANK", cut, rank_score, False))
    meta = dict(selected_model_id=chosen, selection="A mean annual F1 (inner time-tail thresholds), then mean AP, then ID",
                fit="B labels end before 2023-01-01", threshold="C 2023; maximize F1 over distinct scores; ties higher",
                threshold_comparator=">=", evaluation="D 2024 and E 2025-2026 separately; frozen B/C pipeline",
                seed=SEED, outcome="D8–D28 at least one Top50 day; D1–D7 no Top50", models=configs)
    dump(out / "model_config.json", meta)
    summary_file = out / "final_features.csv"
    final_names = configs[chosen]["transformed_features"]
    used = []
    for name in final_names:
        indicator = name.startswith("missingindicator_")
        original = name.removeprefix("missingindicator_")
        record = dictionary.loc[original]
        used.append(dict(model_id=chosen, model_input=name, source_feature=original, group=record.group,
                         definition=("1 if original value is missing" if indicator else record.definition),
                         B_missing=int(B[original].isna().sum())))
    write_table(pd.DataFrame(used), summary_file)

    for family, key, cut, predictor, probability in fitted:
        for frame in (C, D, E):
            phase = str(frame.split.iloc[0])
            scores = predictor(frame)
            results.append(dict(split=phase, family=family, model_id=key, threshold=cut,
                                **measure(frame.y, scores, cut, probability)))
            if phase == "C":
                continue
            decision = frame[["track_id", "prediction_date", "split", "y"]].rename(columns={"y": "y_true"}).copy()
            decision["model_id"], decision["p_y1"] = key, scores if probability else np.nan
            decision["score"], decision["threshold"] = scores, cut
            decision["y_pred"] = (scores >= cut).astype(int)
            decision["outcome"] = np.select(
                [(decision.y_true == 1) & (decision.y_pred == 1), (decision.y_true == 0) & (decision.y_pred == 1),
                 (decision.y_true == 1) & (decision.y_pred == 0)], ["TP", "FP", "FN"], default="TN")
            prediction_frames.append(decision)
    metrics = pd.DataFrame(results)
    write_table(metrics, out / "metrics_CDE.csv")
    all_predictions = pd.concat(prediction_frames).sort_values(["split", "prediction_date", "track_id", "model_id"])
    predictions = all_predictions[all_predictions.model_id.eq(chosen)]
    write_table(all_predictions, out / "all_model_predictions_DE.csv")
    for phase in ("D", "E"):
        write_table(predictions[predictions.split.eq(phase)], out / f"predictions_{phase}.csv")
    write_table(predictions, out / "predictions_DE.csv")
    paired_uncertainty(predictions, all_predictions, per_family, out)
    supplements(data, spec, root, out, chosen, per_family, core)
    print("Locked main model:", chosen, flush=True)
    print(metrics[metrics.split.isin(["D", "E"])][["split", "model_id", "tp", "fp", "fn", "tn", "f1", "ap"]].to_string(index=False))


def paired_uncertainty(predictions, all_preds, per_family, out):
    rng = np.random.default_rng(SEED)
    dt = next(key for family, key, _ in per_family if family == "DT")
    hgb = next(key for family, key, _ in per_family if family == "HGB")
    rows = []
    for period in ("D", "E"):
        source = all_preds[all_preds.split.eq(period)]
        dt_frame = source[source.model_id.eq(dt)].set_index("track_id")
        date = pd.to_datetime(dt_frame.prediction_date)
        blocks = [np.flatnonzero(date.dt.to_period("M").eq(month)) for month in date.dt.to_period("M").unique()]
        for challenger in dict.fromkeys([hgb, predictions.model_id.iloc[0]]):
            if challenger == dt:
                continue
            target = dt_frame.y_true.to_numpy()
            base = dt_frame.y_pred.to_numpy()
            new = source[source.model_id.eq(challenger)].set_index("track_id").loc[dt_frame.index, "y_pred"].to_numpy()
            differences = []
            for _ in range(1000):
                idx = np.concatenate([blocks[index] for index in rng.integers(0, len(blocks), len(blocks))])
                if target[idx].sum():
                    differences.append(f1_from_flags(target[idx], new[idx]) - f1_from_flags(target[idx], base[idx]))
            low, high = np.quantile(differences, [.025, .975])
            rows.append(dict(split=period, challenger=challenger, baseline=dt, blocks=len(blocks),
                             valid_replicates=len(differences), difference=f1_from_flags(target, new)-f1_from_flags(target, base),
                             low_95=low, high_95=high))
    write_table(pd.DataFrame(rows), out / "f1_month_block_intervals.csv")


def f1_from_flags(target, pred):
    return float(2*np.dot(target, pred)/max(1, target.sum()+pred.sum()))


def supplements(data, spec, root, out, chosen, per_family, core):
    data = artist_history(data, root)
    write_table(data[["track_id", *HISTORY]], out / "optional_artist_history.csv")
    B, C, D, E = [data.loc[data.split.eq(p)].copy() for p in "BCDE"]
    family, _, params = next(entry for entry in per_family if entry[1] == chosen)
    gap = spec["optional_gap_4"]
    feature_sets = {"DAY7": spec["ranking_baseline_inputs"], "CORE25": core, "CORE25_GAP": core + gap,
                    "CORE25_HISTORY": core + HISTORY, "CORE25_BOTH": core + gap + HISTORY}
    rows = []
    for version, columns in feature_sets.items():
        model = fit(family, params, B, columns, "y")
        cut, _ = threshold(C.y, score(model, C, columns))
        for frame in (C, D, E):
            rows.append(dict(split=frame.split.iloc[0], model_id=chosen, feature_set=version,
                             n_features=len(columns), threshold=cut,
                             **measure(frame.y, score(model, frame, columns), cut)))
    write_table(pd.DataFrame(rows), out / "feature_ablation_exploratory.csv")


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--inputs", type=Path, default=Path(__file__).with_name("inputs"))
    argparser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    argparser.add_argument("--frozen-inputs", type=Path, help="Original byte-verified handoff, used only after the top-level rebuild has verified its reconstructed inputs.")
    args = argparser.parse_args()
    with threadpool_limits(limits=2):
        main(args.inputs, args.out, args.frozen_inputs)
