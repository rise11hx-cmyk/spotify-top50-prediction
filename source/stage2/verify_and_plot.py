from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.tree import plot_tree
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
INPUTS = ROOT / "inputs"
cfg = json.loads((RESULTS / "model_config.json").read_text(encoding="utf-8"))
primary = cfg["selected_model_id"]
all_preds = pd.read_csv(RESULTS / "all_model_predictions_DE.csv", float_precision="round_trip")
chosen = pd.read_csv(RESULTS / "predictions_DE.csv", float_precision="round_trip")
metrics = pd.read_csv(RESULTS / "metrics_CDE.csv", float_precision="round_trip")
index = pd.read_csv(INPUTS / "sample_index.csv")
features = pd.read_csv(INPUTS / "features_25.csv", float_precision="round_trip")
labels = pd.read_csv(INPUTS / "labels_21d.csv")
catalog = pd.read_csv(INPUTS / "track_catalog.csv")
source = index.merge(features, validate="1:1").merge(labels, validate="1:1")
expected = source[source.split.isin(["D", "E"])]
tune = source[source.split.eq("C")]
assert len(chosen) == 1650 and chosen.track_id.is_unique and chosen.model_id.eq(primary).all()
assert not all_preds.duplicated(["track_id", "model_id"]).any() and len(all_preds) == 11550
assert set(all_preds.model_id) == set(cfg["models"])
columns = ["track_id", "prediction_date", "split", "model_id", "p_y1", "threshold", "y_pred", "y_true"]
assert set(columns).issubset(chosen)
assert set(chosen.split) == {"D", "E"}
for split, count in [("D", 571), ("E", 1079)]:
    stored = pd.read_csv(RESULTS / f"predictions_{split}.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(stored, chosen[chosen.split.eq(split)].reset_index(drop=True))
    assert len(stored) == count
assert set(chosen.track_id) == set(expected.track_id)

traces = []
boundary_checks = []
cutoff_archive = pd.read_csv(RESULTS / "C_threshold_trace.csv", float_precision="round_trip")
with threadpool_limits(limits=2):
    for model_id, settings in cfg["models"].items():
        sub = all_preds[all_preds.model_id.eq(model_id)]
        joined = sub.merge(expected, on=["track_id", "prediction_date", "split"], validate="1:1")
        assert len(joined) == len(sub) == len(expected)
        assert (joined.y_true == joined.y).all()
        if model_id != "RANK":
            model = joblib.load(RESULTS / "models" / f"{model_id}.joblib")
            replayed = model.predict_proba(joined[settings["features"]])[:, 1]
            np.testing.assert_allclose(joined.p_y1, replayed, atol=1e-12, rtol=0)
            np.testing.assert_allclose(joined.score, joined.p_y1, atol=0, rtol=0)
            values = model.predict_proba(tune[settings["features"]])[:, 1]
        else:
            assert joined.p_y1.isna().all()
            np.testing.assert_array_equal(joined.score, 201 - joined.day7_rank.fillna(201))
            values = 201 - tune.day7_rank.fillna(201).to_numpy()
        distinct = np.unique(values)
        precalc = []
        for cut in distinct:
            pred = values >= cut
            actual = tune.y.to_numpy(dtype=bool)
            tp, fp, fn = int(sum(pred & actual)), int(sum(pred & ~actual)), int(sum(~pred & actual))
            f1 = (2*tp) / max(1, 2*tp+fp+fn)
            precalc.append(dict(model_id=model_id, threshold=cut, tp=tp, fp=fp, fn=fn, f1=f1,
                                selected=False))
        max_f1 = max(row["f1"] for row in precalc)
        best_cut = max(row["threshold"] for row in precalc if abs(row["f1"]-max_f1) <= 1e-12)
        saved_cut = settings["threshold"]
        selected = next(row for row in precalc if row["threshold"] == best_cut)
        archived = cutoff_archive[cutoff_archive.model_id.eq(model_id) & cutoff_archive.selected]
        assert len(archived) == 1
        assert all(selected[key] == archived.iloc[0][key] for key in ("tp", "fp", "fn"))
        if best_cut != saved_cut:
            # The archived LR threshold is the positive score of this specific C track.
            # Require its identity, exact cutoff decisions elsewhere and matching C counts.
            assert model_id == "LR_06" and abs(best_cut - saved_cut) <= 8 * np.spacing(saved_cut)
            boundary = tune.loc[values == best_cut, ["track_id", "y"]]
            assert boundary.track_id.tolist() == ["1LmkdWSxjCV7wKTPsCvYWN"] and boundary.y.tolist() == [1]
            changed = tune.loc[(values >= best_cut) != (values >= saved_cut), "track_id"]
            assert set(changed) <= set(boundary.track_id)
            boundary_checks.append(dict(model=model_id, track_id=boundary.track_id.iloc[0],
                                        frozen=float(saved_cut), recomputed=float(best_cut),
                                        changed_C_ids=changed.tolist()))
        selected["selected"] = True
        traces.extend(precalc)
        assert sub.threshold.eq(saved_cut).all()
        assert (sub.y_pred == (sub.score >= saved_cut)).all()
        if model_id != "RANK":
            np.testing.assert_array_equal(replayed >= saved_cut, joined.y_pred)
        for split in ("D", "E"):
            part = sub[sub.split.eq(split)]
            matrix = pd.crosstab(part.y_true, part.y_pred).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
            tn, fp, fn, tp = matrix.to_numpy().ravel()
            check = metrics[metrics.split.eq(split) & metrics.model_id.eq(model_id)].iloc[0]
            assert (tn, fp, fn, tp) == (check.tn, check.fp, check.fn, check.tp)
            assert abs(check.f1 - 2*tp/(2*tp+fp+fn)) < 1e-12

pd.DataFrame(traces).to_csv(RESULTS / "C_threshold_trace.csv", index=False, float_format="%.17g")
(RESULTS / "C_boundary_replay.json").write_text(
    json.dumps(boundary_checks, indent=2) + "\n", encoding="utf-8", newline="\n"
)
excluded = pd.read_csv(RESULTS / "excluded_samples.csv")
assert excluded.track_id.is_unique and len(excluded) == 4220
assert not set(excluded.track_id) & set(chosen.track_id)
assert set(excluded.track_id) == set(pd.read_csv(INPUTS / "cohort_decisions.csv").track_id) - set(source[source.split.isin(list("BCDE"))].track_id)

case_source = chosen.merge(labels, validate="1:1").merge(catalog, validate="1:1")
late = case_source[case_source.outcome.eq("FN") & case_source.first_top50_day.ge(15)]
future = pd.read_csv(INPUTS / "future_daily.csv.gz")
best = future.groupby("track_id")["rank"].min().rename("future_best_rank")
case_source = case_source.join(best, on="track_id")
near = case_source[case_source.outcome.eq("FP") & case_source.future_best_rank.between(51, 60)]
cases = []
for split in ("D", "E"):
    for label, candidate in [("late_breakthrough_false_negative", late), ("near_cutoff_false_positive", near)]:
        group = candidate[candidate.split.eq(split)].sort_values(["prediction_date", "track_id"])
        if not group.empty:
            cases.append(group.iloc[0].to_dict() | {"case": label, "eligible_case_count": len(group)})
pd.DataFrame(cases).to_csv(RESULTS / "case_examples.csv", index=False, encoding="utf-8-sig")

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.labelcolor": "#20384d", "text.color": "#20384d"})
figures = RESULTS / "figures"
figures.mkdir(exist_ok=True)
palette = ["#02796c", "#cc611e", "#375f9b", "#75718e"]
key_models = [primary] + [key for prefix in ["DT", "HGB"] for key in cfg["models"] if key.startswith(prefix)] + ["RANK"]
key_models = list(dict.fromkeys(key_models))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
for ax, split in zip(axes, ["D", "E"]):
    for color, key in zip(palette, key_models):
        group = all_preds[all_preds.split.eq(split) & all_preds.model_id.eq(key)]
        precision, recall, _ = precision_recall_curve(group.y_true, group.score)
        ax.step(recall[::-1], precision[::-1], where="pre", color=color, lw=1.7, label=key)
        row = metrics[metrics.split.eq(split) & metrics.model_id.eq(key)].iloc[0]
        ax.scatter(row.recall, row.precision, color=color, s=30, zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", title=f"Period {split}")
    ax.grid(alpha=.18)
axes[0].set_ylabel("Precision")
axes[1].legend(loc="upper right", frameon=False, fontsize=8)
fig.suptitle("Precision–recall curves | dots mark frozen alert thresholds")
fig.savefig(figures / "precision_recall_DE.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(8.5, 4), layout="constrained")
for ax, split in zip(axes, ["D", "E"]):
    row = metrics[metrics.split.eq(split) & metrics.model_id.eq(primary)].iloc[0]
    matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
    ax.imshow(np.array([[.2, .08], [.08, .2]]), cmap="Blues", vmin=0, vmax=.65)
    for i, j in np.ndindex(2, 2):
        ax.text(j, i, f"{[['TN','FP'], ['FN','TP']][i][j]}\n{matrix[i, j]:,}", ha="center", va="center", fontsize=12)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No alert", "Alert"],
           yticklabels=["No breakthrough", "Breakthrough"], title=f"Period {split}: F1 = {row.f1:.3f}")
fig.suptitle(f"{primary}: frozen model and threshold")
fig.savefig(figures / "primary_confusion_DE.png", dpi=180)
plt.close(fig)

dt = next(key for key in cfg["models"] if key.startswith("DT"))
tree = joblib.load(RESULTS / "models" / f"{dt}.joblib")
fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
plot_tree(tree[-1], max_depth=2, feature_names=cfg["models"][dt]["transformed_features"],
          filled=True, rounded=True, impurity=True, fontsize=8, ax=ax)
ax.set_title(f"{dt} | root and first two levels; full rules in text export")
fig.savefig(figures / "course_tree_preview.png", dpi=160)
plt.close(fig)

if cases:
    chosen_cases = [row for row in cases if row["split"] == "E"]
    week = pd.read_csv(INPUTS / "first_week_daily.csv.gz")
    daily = pd.concat([week, future])
    if chosen_cases:
        fig, axes = plt.subplots(1, len(chosen_cases), figsize=(10, 3.9), squeeze=False, sharey=True, layout="constrained")
        for ax, case in zip(axes.ravel(), chosen_cases):
            group = daily[daily.track_id.eq(case["track_id"])]
            ax.plot(group.day, group["rank"], marker=".", color=palette[0])
            ax.axvline(7, color="#567", ls="--")
            ax.axhline(50, color=palette[1], ls=":")
            ax.set(xlim=(1, 28), ylim=(205, 1), xlabel="Day since first observed chart appearance")
            ax.set_title("Late breakthrough missed" if case["outcome"] == "FN" else "Alert, but no breakthrough")
        axes[0, 0].set_ylabel("Observed global rank")
        fig.suptitle("Period E examples | breaks in the line indicate off-chart days")
        fig.savefig(figures / "period_E_cases.png", dpi=180)
        plt.close(fig)

(RESULTS / "verification.json").write_text(json.dumps({"status": "PASS", "prediction_rows": {"D": 571, "E": 1079},
    "all_methods_rows": len(all_preds), "excluded_unique_ids": len(excluded), "verified": [
        "complete D/E coverage with unique keys and matching timestamps/labels", "saved model probability replay",
        "C thresholds independently enumerated from distinct scores", "frozen alert labels and confusion matrices",
        "stage-1 and temporal exclusion IDs reconciled"]}, indent=2), encoding="utf-8")
print("PASS: 1,650 main predictions, 11,550 all-method predictions, 4,220 exclusions.")
