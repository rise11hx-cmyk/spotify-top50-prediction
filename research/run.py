"""Run the controlled follow-up on the original version-173 chart cohort."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGE = ROOT / "source/stage1/stage1"
CFG = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
MODELS = {"LR": CFG["lr_C"], "HGB": CFG["hgb_max_leaf_nodes"]}
PERIODS = ["C", "D", "E"]


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def build_inputs():
    cohort = read(STAGE / "sample_index.csv", parse_dates=["prediction_date", "label_end"])
    cohort = cohort[cohort.split.isin(list("BCDE"))].set_index("track_id")
    cohort = cohort.join(read(STAGE / "labels_21d.csv").set_index("track_id"), validate="1:1")
    engineered = read(STAGE / "features_25.csv").set_index("track_id").reindex(cohort.index)
    assert cohort.groupby("split").y.agg(["size", "sum"]).values.tolist() == [
        [5960, 302], [687, 35], [571, 46], [1079, 57]
    ]
    paths = ["first_week_daily.csv.gz", "future_daily.csv.gz"]
    panels = [read(STAGE / path, usecols=["track_id", "date", "day", "rank", "streams"]) for path in paths]
    panel = pd.concat(panels, ignore_index=True)
    assert not panel.duplicated(["track_id", "day"]).any()
    assert panel["rank"].isna().equals(panel.streams.isna())
    with ZipFile(ROOT / "source/stage1/data/source/Spotify_expanded_v173.zip") as archive:
        with archive.open("global_daily.csv") as chart:
            threshold = read(chart, usecols=["date", "rank", "streams"]).query("rank == 50")
    bar = threshold.set_index("date").streams
    panel["q"] = panel.streams / panel.date.map(bar)
    assert panel.loc[panel["rank"].notna(), "q"].notna().all()
    panel["log_streams"] = np.log1p(panel.streams)
    panel["observed"] = panel["rank"].notna().astype(int)
    raw = {}
    for landmark in CFG["landmarks"]:
        block = panel[panel.day.between(landmark - 6, landmark)].copy()
        assert block.groupby("track_id").size().eq(7).all()
        block["position"] = block.day - (landmark - 7)
        matrix = block.pivot(index="track_id", columns="position", values=["rank", "log_streams", "q", "observed"])
        matrix.columns = [f"{field}_{position}" for field, position in matrix.columns]
        raw[landmark] = matrix.reindex(cohort.index)
    for field, original in [("rank_7", "day7_rank"), ("q_7", "q_day7"), ("log_streams_7", "day7_log_streams")]:
        np.testing.assert_allclose(raw[7][field], engineered[original], atol=1e-12, rtol=0)
    observed_first_hit = panel.loc[panel["rank"].le(50)].groupby("track_id").day.min()
    np.testing.assert_array_equal(cohort.first_top50_day, observed_first_hit.reindex(cohort.index))
    return cohort, engineered, raw


def estimator(model, setting):
    if model == "LR":
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=setting, max_iter=1000, solver="lbfgs", tol=1e-9),
        )
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        HistGradientBoostingClassifier(
            max_leaf_nodes=int(setting), learning_rate=0.06, max_iter=100, min_samples_leaf=20,
            l2_regularization=3, early_stopping=False, random_state=CFG["seed"],
        ),
    )


def fit(model, setting, features, cohort, positive_weight=1):
    weights = np.where(cohort.y.eq(1), positive_weight, 1)
    pipeline = estimator(model, setting)
    option = f"{pipeline.steps[-1][0]}__sample_weight"
    return pipeline.fit(features.loc[cohort.index], cohort.y, **{option: weights})


def cutoff(y, score):
    # Scores are the candidates. Group ties before forming cumulative counts.
    order = np.argsort(-score, kind="stable")
    values = score[order]
    ends = np.flatnonzero(np.r_[values[:-1] != values[1:], True])
    tp = np.cumsum(np.asarray(y)[order])[ends]
    f1 = 2 * tp / (ends + 1 + np.sum(y))
    return values[ends[np.argmax(f1)]]


def split_metrics(y, score, alert, c_prior):
    y = np.asarray(y)
    tn, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel()
    prior = y.mean()
    prior_weights = np.where(y, c_prior / prior, (1 - c_prior) / (1 - prior))
    return dict(
        n=len(y), events=int(y.sum()), tp=tp, fp=fp, fn=fn, tn=tn,
        ap=average_precision_score(y, score),
        ap_c_prior=average_precision_score(y, score, sample_weight=prior_weights),
        f1=2 * tp / (2 * tp + fp + fn), recall=tp / (tp + fn),
        precision=tp / max(1, tp + fp), brier=brier_score_loss(y, score),
    )


def archive_model(directory, name, fitted, threshold, development):
    if directory is not None:
        joblib.dump({
            "estimator": fitted, "threshold": float(threshold),
            "training_track_ids": development.index.tolist(),
        }, directory / f"{name}.joblib", compress=3)


def fit_cell(risk, features, day, view, tuning, settings=None, weight=1, model_dir=None):
    b = risk[risk.split.eq("B")]
    rows = []
    fitted_settings = {}
    for model, options in MODELS.items():
        if settings is None:
            mean_ap = []
            for option in options:
                fold_aps = []
                for year in [2019, 2020, 2021, 2022]:
                    start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
                    train = b[b.label_end.lt(start)]
                    test = b[b.prediction_date.ge(start) & b.label_end.lt(end)]
                    assert train.label_end.max() < test.prediction_date.min()
                    pred = fit(model, option, features, train).predict_proba(features.loc[test.index])[:, 1]
                    ap = average_precision_score(test.y, pred)
                    fold_aps.append(ap)
                    tuning.append(dict(landmark=day, view=view, model=model, setting=option,
                                       year=year, train_n=len(train), train_events=int(train.y.sum()),
                                       valid_n=len(test), valid_events=int(test.y.sum()), ap=ap))
                mean_ap.append(np.mean(fold_aps))
            setting = options[np.argmax(mean_ap)]
        else:
            setting = settings[model]
        fitted_settings[model] = setting
        final = fit(model, setting, features, b, weight)
        held = risk[risk.split.isin(PERIODS)].copy()
        held["score"] = final.predict_proba(features.loc[held.index])[:, 1]
        c = held[held.split.eq("C")]
        held["threshold"] = cutoff(c.y, c.score.to_numpy())
        held["alert"] = held.score.ge(held.threshold).astype(int)
        archive_model(model_dir, f"day{day}_{view}_{model}_w{weight}", final, held.threshold.iloc[0], b)
        rows.append(held.assign(model=model, setting=setting, landmark=day, view=view, weight=weight))
    return pd.concat(rows), fitted_settings


def learning_curve(cohort, features, settings, model_dir=None):
    b = cohort[cohort.split.eq("B")]
    held = cohort[cohort.split.isin(PERIODS)].copy()
    by_year_outcome = list(b.groupby([b.prediction_date.dt.year, b.y], sort=True).indices.values())
    rng = np.random.default_rng(CFG["seed"])
    frames = []
    for replicate in range(CFG["training_size_replicates"]):
        permutations = [rng.permutation(indices) for indices in by_year_outcome]
        for fraction in CFG["training_size_fractions"]:
            if fraction == 1 and replicate:
                continue
            indices = np.sort(np.concatenate([order[:max(1, round(fraction * len(order)))] for order in permutations]))
            sample = b.iloc[indices]
            for model, setting in settings.items():
                fitted = fit(model, setting, features, sample)
                prob = fitted.predict_proba(features.loc[held.index])[:, 1]
                data = held.assign(score=prob)
                c = data[data.split.eq("C")]
                cut = cutoff(c.y, c.score.to_numpy())
                archive_model(model_dir, f"learning_{fraction:g}_{replicate}_{model}", fitted, cut, sample)
                frames.append(data.assign(model=model, setting=setting, train_fraction=fraction,
                                          train_n=len(sample), train_events=int(sample.y.sum()),
                                          replicate=replicate, threshold=cut, alert=(prob >= cut).astype(int)))
    return pd.concat(frames)


def bootstrap_weights(frame, width):
    months = frame.prediction_date.dt.to_period("M")
    sequence = pd.period_range(months.min(), months.max(), freq="M")
    indices = sequence.get_indexer(months)
    size = len(sequence)
    rng = np.random.default_rng(CFG["seed"] + width)
    starts = rng.integers(size, size=(CFG["bootstrap_draws"], int(np.ceil(size / width)), 1))
    blocks = ((starts + np.arange(width)) % size).reshape(CFG["bootstrap_draws"], -1)[:, :size]
    month_weights = np.stack([np.bincount(draw, minlength=size) for draw in blocks])
    weights = month_weights[:, indices]
    count_y = weights @ frame.y.to_numpy()
    valid = (count_y > 0) & (count_y < weights.sum(axis=1))
    return weights[valid]


def weighted_metrics(y, scores, decisions, weights):
    """AP integrates stepwise precision after grouping tied scores."""
    result = {}
    for name, score in scores.items():
        order = np.argsort(-score, kind="stable")
        ends = np.flatnonzero(np.r_[score[order][:-1] != score[order][1:], True])
        sorted_weights = weights[:, order]
        tp = np.cumsum(sorted_weights * y[order], axis=1)[:, ends]
        counts = np.cumsum(sorted_weights, axis=1)[:, ends]
        precision = np.divide(tp, counts, out=np.zeros_like(tp, dtype=float), where=counts > 0)
        ap = (precision * np.diff(tp, axis=1, prepend=0)).sum(axis=1) / tp[:, -1]
        alert_tp = weights @ (y * decisions[name])
        denominator = weights @ (y + decisions[name])
        f1 = 2 * alert_tp / denominator
        result[name] = np.column_stack([ap, f1])
    return result


def compare(frame, contrasts):
    aligned = {}
    for (view, model), rows in frame.groupby(["view", "model"], sort=False):
        aligned[(view, model)] = rows.sort_index()
    anchor = next(iter(aligned.values()))
    for rows in aligned.values():
        pd.testing.assert_index_equal(rows.index, anchor.index)
        assert rows.y.equals(anchor.y)
    scores = {k: v.score.to_numpy() for k, v in aligned.items()}
    decisions = {k: v.alert.to_numpy() for k, v in aligned.items()}
    y = anchor.y.to_numpy()
    point = weighted_metrics(y, scores, decisions, np.ones((1, len(y)), dtype=int))
    for name, score in scores.items():
        np.testing.assert_allclose(point[name][0, 0], average_precision_score(y, score), atol=1e-14)
    result = []
    for width in CFG["bootstrap_block_months"]:
        weights = bootstrap_weights(anchor, width)
        resampled = weighted_metrics(y, scores, decisions, weights)
        for name, terms in contrasts.items():
            delta = sum(multiplier * resampled[key] for key, multiplier in terms.items())
            estimate = sum(multiplier * point[key][0] for key, multiplier in terms.items())
            low, high = np.percentile(delta, [2.5, 97.5], axis=0)
            for j, metric in enumerate(["AP", "F1"]):
                result.append(dict(contrast=name, metric=metric, block_months=width,
                                   n=len(y), events=int(y.sum()), valid_draws=len(weights),
                                   delta=estimate[j], low=low[j], high=high[j]))
    return result


def evidence(predictions):
    rows, intervals, overlap = [], [], []
    for (day, view, model), cell in predictions.groupby(["landmark", "view", "model"]):
        prior = cell[cell.split.eq("C")].y.mean()
        for period, p in cell.groupby("split"):
            rows.append(dict(landmark=day, view=view, model=model, split=period,
                             setting=p.setting.iloc[0], threshold=p.threshold.iloc[0],
                             **split_metrics(p.y, p.score, p.alert, prior)))
    for (day, period), cell in predictions[predictions.split.isin(["D", "E"])].groupby(["landmark", "split"]):
        views = list(cell.view.unique())
        contrasts = {f"HGB minus LR | {view}": {(view, "HGB"): 1, (view, "LR"): -1} for view in views}
        reference, changed = ("daily", "engineered") if day == 7 else ("stale", "fresh")
        for model in MODELS:
            contrasts[f"{changed} minus {reference} | {model}"] = {(changed, model): 1, (reference, model): -1}
            if day == 7:
                contrasts[f"add engineered to daily | {model}"] = {("both", model): 1, ("daily", model): -1}
                contrasts[f"add daily to engineered | {model}"] = {("both", model): 1, ("engineered", model): -1}
        contrasts["interaction"] = {(changed, "HGB"): 1, (changed, "LR"): -1,
                                    (reference, "HGB"): -1, (reference, "LR"): 1}
        intervals.extend(dict(landmark=day, split=period, **r) for r in compare(cell, contrasts))
        for view, p in cell.groupby("view"):
            score = p.pivot(columns="model", values="score")
            alpha = p.pivot(columns="model", values="alert").astype(bool)
            positive = p[p.model.eq("LR")].y.reindex(alpha.index).astype(bool)
            overlap.append(dict(landmark=day, split=period, view=view,
                                spearman=spearmanr(score.LR, score.HGB).statistic,
                                both_missed=int((positive & ~alpha.LR & ~alpha.HGB).sum()),
                                lr_only=int((positive & alpha.LR & ~alpha.HGB).sum()),
                                hgb_only=int((positive & ~alpha.LR & alpha.HGB).sum()),
                                both_found=int((positive & alpha.LR & alpha.HGB).sum())))
    return pd.DataFrame(rows), pd.DataFrame(intervals), pd.DataFrame(overlap)


def write(frame, path, index=False):
    options = {"compression": {"method": "gzip", "mtime": 0}} if path.suffix == ".gz" else {}
    frame.to_csv(path, index=index, lineterminator="\n", float_format="%.17g", **options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "runs" / "recomputed")
    parser.add_argument("--models-dir", type=Path, help="Archive fitted estimators as well as score tables.")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    if args.models_dir:
        args.models_dir.mkdir(exist_ok=False, parents=True)
    cohort, engineered, daily = build_inputs()
    forecasts, tuning = [], []
    frames = {7: {"daily": daily[7], "engineered": engineered, "both": daily[7].join(engineered)}}
    for day in [14, 21]:
        frames[day] = {"stale": daily[7], "fresh": daily[day]}
    for day, views in frames.items():
        risk = cohort[cohort.first_top50_day.isna() | cohort.first_top50_day.gt(day)]
        assert risk.y.eq(risk.first_top50_day.notna().astype(int)).all()
        for view, features in views.items():
            print(f"Day {day} / {view}: {len(risk)} at risk, {risk.y.sum()} events", flush=True)
            frame, settings = fit_cell(risk, features, day, view, tuning, model_dir=args.models_dir)
            forecasts.append(frame)
            if (day, view) == (7, "engineered"):
                engineered_settings = settings
    predictions = pd.concat(forecasts)
    metrics, intervals, overlap = evidence(predictions)
    print("Training-size and class-weight diagnostics", flush=True)
    curve = learning_curve(cohort, engineered, engineered_settings, args.models_dir)
    weighted, _ = fit_cell(cohort, engineered, 7, "engineered", [], engineered_settings, weight=2,
                           model_dir=args.models_dir)
    sensitivity = pd.concat([predictions.query("landmark == 7 and view == 'engineered'"), weighted])
    study = []
    for (fraction, replicate, model), cell in curve.groupby(["train_fraction", "replicate", "model"]):
        prior = cell[cell.split.eq("C")].y.mean()
        for period, p in cell.groupby("split"):
            study.append(dict(fraction=fraction, replicate=replicate, model=model, split=period,
                              train_n=p.train_n.iloc[0], train_events=p.train_events.iloc[0],
                              **split_metrics(p.y, p.score, p.alert, prior)))
    weights = []
    for (weight, model, period), p in sensitivity.groupby(["weight", "model", "split"]):
        prior = cohort[cohort.split.eq("C")].y.mean()
        weights.append(dict(weight=weight, model=model, split=period,
                            **split_metrics(p.y, p.score, p.alert, prior)))
    write(predictions, args.out / "track_scores.csv.gz", index=True)
    write(curve, args.out / "learning_track_scores.csv.gz", index=True)
    write(weighted, args.out / "weighted_track_scores.csv.gz", index=True)
    for name, table in {"metrics": metrics, "paired_intervals": intervals, "overlap": overlap,
                        "forward_tuning": pd.DataFrame(tuning), "learning_curve": pd.DataFrame(study),
                        "weight_sensitivity": pd.DataFrame(weights)}.items():
        write(table, args.out / f"{name}.csv")
    print(f"Saved {len(predictions)} held-period predictions and {len(intervals)} interval rows", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
