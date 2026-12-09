"""Acceptance rules for the frozen STAT4073 release and its independent refits."""
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


def record(path, details, observed, limits):
    """Persist failures before exiting, including non-finite evidence."""
    failed = []
    values = {}
    for name, limit in limits.items():
        value = float(observed[name])
        values[name] = value if math.isfinite(value) else None
        if not math.isfinite(value) or value > limit:
            failed.append(name)
    result = {**details, "status": "failed" if failed else "passed",
              "observed": values, "maximum_allowed": limits, "failed_checks": failed}
    Path(path).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    if failed:
        raise ValueError(f"Acceptance failed for {', '.join(failed)}; see {path}")
    return result


def lr_refit(path, official, predicted, published_alerts, new_cut, original_cut, version):
    official, predicted, published_alerts = map(np.asarray, (official, predicted, published_alerts))
    aligned = official.ndim == 1 and official.size > 0 and official.shape == predicted.shape == published_alerts.shape
    observed = {
        "max_score_error": np.max(abs(predicted - official)) if aligned else np.inf,
        "cutoff_error": abs(new_cut - original_cut),
        "changed_alerts": np.count_nonzero((predicted >= new_cut) != published_alerts) if aligned else np.inf,
        "unsupported_version_family": int(version.split(".")[:2] != ["1", "7"]),
    }
    # The archived 1.7.2 producer does not specify identical BLAS/hardware.
    # The recorded 1.7.1 refit differs by 1.15e-6 in scores and 3.8e-7 in cutoff.
    limits = {"max_score_error": 1e-5, "cutoff_error": 1e-5,
              "changed_alerts": 0, "unsupported_version_family": 0}
    details = {
        "model": "LR_06", "reference_sklearn": "1.7.2", "sklearn_version": version,
        "level": "CPU solver numerical agreement",
        "c_threshold": float(new_cut) if np.isfinite(new_cut) else None,
        "reference_c_threshold": float(original_cut) if np.isfinite(original_cut) else None,
        "DE_tracks": len(official),
    }
    return record(path, details, observed, limits)


def tabm_refit(path, weight_error, frames, exact, environment):
    level = "recorded-environment deterministic refit" if exact else "different-environment predictive agreement"
    details = {**environment, "model": "TabM", "level": level, "tracks_by_period": {}}
    limits = {"max_absolute_weight_error": 0.} if exact else {}
    if not np.isfinite(weight_error):
        limits["max_absolute_weight_error"] = 0.
    observed = {"max_absolute_weight_error": weight_error}
    details["weight_error_diagnostic"] = float(weight_error) if np.isfinite(weight_error) else None
    for period, y, old, new, cutoff in frames:
        old, new, y = np.asarray(old), np.asarray(new), np.asarray(y)
        details["tracks_by_period"][period] = len(old)
        # A non-finite score receives a failed JSON record, never a skipped track.
        finite = (new.shape == old.shape == y.shape and old.ndim == 1 and old.size > 0
                  and np.isfinite(new).all() and ((0 <= new) & (new <= 1)).all())
        key = f"{period}_invalid_scores"
        observed[key], limits[key] = int(not finite), 0
        if not finite:
            continue
        delta = abs(new - old)
        changed = (new >= cutoff) != (old >= cutoff)
        if exact:
            vals = {"max_score_error": delta.max(), "changed_alerts": changed.sum()}
            allow = {"max_score_error": 2e-6, "changed_alerts": 0}
        else:
            # GPU and CPU draw different shuffles and dropout masks even at the
            # same seed. Compare predictions on every chronological period.
            vals = {
                "mean_abs_score_error": delta.mean(),
                "abs_ap_difference": abs(average_precision_score(y, new) - average_precision_score(y, old)),
                "abs_brier_difference": abs(np.mean((new - y) ** 2) - np.mean((old - y) ** 2)),
                "alert_disagreement_rate": changed.mean(),
            }
            allow = {"mean_abs_score_error": .04, "abs_ap_difference": .04,
                     "abs_brier_difference": .01, "alert_disagreement_rate": .03}
        observed.update({f"{period}_{key}": value for key, value in vals.items()})
        limits.update({f"{period}_{key}": value for key, value in allow.items()})
    return record(path, details, observed, limits)
