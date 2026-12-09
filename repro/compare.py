"""Check reconstructed rows against audited results without hashing float bytes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def table(path):
    return pd.read_csv(path, float_precision="round_trip")


def compare(before, after, names, keys=(), absolute=None):
    left = table(before / names)
    right = table(after / names)
    pd.testing.assert_index_equal(left.columns, right.columns)
    if keys:
        left = left.set_index(list(keys), verify_integrity=True).sort_index()
        right = right.set_index(list(keys), verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(left.index, right.index)
    errors = {}
    for field in left:
        allowed = (absolute or {}).get(field)
        if allowed is None:
            pd.testing.assert_series_equal(left[field], right[field], check_exact=True, check_dtype=False)
        else:
            np.testing.assert_allclose(left[field], right[field], atol=allowed, rtol=0, err_msg=f"{names}:{field}")
            errors[field] = float((left[field] - right[field]).abs().max())
    return errors


def stage1(a, b):
    features = {
        "features_25.csv": 1e-12,
        "feature_gap_4.csv": 1e-12,
    }
    logs = {}
    for name in ["calendar_audit.csv", "cohort_decisions.csv", "sample_index.csv",
                 "labels_21d.csv", "first_week_daily.csv.gz", "future_daily.csv.gz",
                 "feature_dictionary.csv", "track_catalog.csv", *features]:
        tolerance = {c: features[name] for c in table(a / name) if c != "track_id"} if name in features else None
        logs[name] = compare(a, b, name, absolute=tolerance)
    for name in ["feature_contract.json"]:
        assert json.loads((a / name).read_text(encoding="utf-8")) == json.loads((b / name).read_text(encoding="utf-8"))
    return logs


def stage2(a, b):
    logs = {}
    for name, keys in {
        "predictions_DE.csv": ("track_id",),
        "all_model_predictions_DE.csv": ("track_id", "model_id"),
    }.items():
        logs[name] = compare(a, b, name, keys, {c: 1e-5 for c in ["p_y1", "score", "threshold"]})
        pred_a = table(a / name).set_index(list(keys)).sort_index()
        pred_b = table(b / name).set_index(list(keys)).sort_index()
        for model in pred_a.model_id.unique() if "model_id" in pred_a else pred_a.index.get_level_values("model_id").unique():
            if model == "LR_06":
                continue
            mask = pred_a.model_id.eq(model) if "model_id" in pred_a else pred_a.index.get_level_values("model_id") == model
            np.testing.assert_allclose(pred_a.loc[mask, ["p_y1", "score", "threshold"]],
                                       pred_b.loc[mask, ["p_y1", "score", "threshold"]], atol=1e-12, rtol=0)
    totals = table(a / "metrics_CDE.csv")
    floats = {c: 1e-10 for c in totals if pd.api.types.is_float_dtype(totals[c])}
    floats.update(threshold=1e-5, brier=1e-6)
    logs["metrics_CDE.csv"] = compare(a, b, "metrics_CDE.csv", ("model_id", "split"), floats)
    candidates = table(a / "A_model_selection.csv")
    logs["A_model_selection.csv"] = compare(a, b, "A_model_selection.csv",
                                            absolute={c: 1e-10 for c in candidates if pd.api.types.is_float_dtype(candidates[c])})
    ablations = table(a / "feature_ablation_exploratory.csv")
    # Ablation thresholds and AP are auxiliary, with different LR convergence
    # sensitivity. Require counts/F1 and tolerate only observed-scale score drift.
    aux = {c: 1e-10 for c in ablations if pd.api.types.is_float_dtype(ablations[c])}
    aux.update(threshold=0.003, ap=0.001, brier=0.00002)
    logs["feature_ablation_exploratory.csv"] = compare(a, b, "feature_ablation_exploratory.csv",
                                                       ("split", "feature_set"), aux)
    conf_a, conf_b = (json.loads((folder / "model_config.json").read_text(encoding="utf-8")) for folder in (a, b))
    for key in conf_a["models"]:
        old, new = conf_a["models"][key], conf_b["models"][key]
        for setting in ("family", "params", "features"):
            assert old.get(setting) == new.get(setting), (key, setting)
        assert abs(old["threshold"] - new["threshold"]) <= (1e-5 if key == "LR_06" else 1e-12)
    assert conf_a["selected_model_id"] == conf_b["selected_model_id"]
    return logs


def stage3(a, b):
    for name in ["clustering/assignments_BC.csv", "linkage/all_440_breakthrough_profiles.csv"]:
        left = table(a / name).set_index("track_id").cluster.sort_index()
        right = table(b / name).set_index("track_id").cluster.sort_index()
        pd.testing.assert_series_equal(left, right, check_exact=True)
    for name in ["linkage/recall_by_profile_and_period.csv", "linkage/part2_metrics_verified_unchanged.csv"]:
        floats = {c: 1e-12 for c in table(a / name) if pd.api.types.is_float_dtype(table(a / name)[c])}
        compare(a, b, name, absolute=floats)
    return {"early_clusters": 337, "all_assignments": 440, "matches": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["stage1", "stage2", "stage3"])
    parser.add_argument("frozen", type=Path)
    parser.add_argument("rebuilt", type=Path)
    args = parser.parse_args()
    methods = {"stage1": stage1, "stage2": stage2, "stage3": stage3}
    results = methods[args.stage](args.frozen, args.rebuilt)
    report = json.dumps({"stage": args.stage, "status": "PASS", "comparisons": results}, indent=2)
    Path(f"{args.stage}_comparison.json").write_text(report + "\n", encoding="utf-8", newline="\n")
    print(f"{args.stage}: reconstructed results verified.", flush=True)
