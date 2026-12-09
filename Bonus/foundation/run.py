"""Run the fixed TabICLv2 comparison on the Stage 1 ID cohort."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve
from tabicl import TabICLClassifier

HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "models/tabicl-classifier-v2-20260212.ckpt"
EXPECTED = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"


def first_week_data():
    archive = HERE.parents[1] / "Top50_v2_Stage1_Handoff.zip"
    with ZipFile(archive) as z:
        root = "Top50_v2_Stage1/stage1/"
        def table(name):
            return pd.read_csv(io.BytesIO(z.read(root + name + ".csv")), float_precision="round_trip")
        keys = table("sample_index")
        data = keys.merge(table("features_25"), validate="one_to_one", on="track_id")
        data = data.merge(table("labels_21d")[["track_id", "y"]], validate="one_to_one", on="track_id")
        cols = json.loads(z.read(root + "feature_contract.json"))["ordered_25"]
    assert len(data) == len(keys) == 8446 and len(cols) == 25
    return data, cols


def f1_threshold(y, score):
    precision, recall, cuts = precision_recall_curve(y, score)
    p, r = precision[:-1], recall[:-1]
    f = np.divide(2*p*r, p+r, out=np.zeros_like(p), where=p+r > 0)
    return float(cuts[np.isclose(f, f.max(), rtol=0, atol=1e-14)][-1])


def replay_model():
    """Construct the fitted classifier solely from the delivered B context and weight file."""
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("The official checkpoint does not match the recorded SHA-256.")
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = TabICLClassifier(**cfg, device=device, model_path=CHECKPOINT, allow_auto_download=False)
    with np.load(HERE / "models/B_context.npz", allow_pickle=False) as ctx:
        clf.fit(ctx["X"], ctx["y"])
    return clf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Check predictions using delivered context and cutoff.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    begin = time.perf_counter()
    data, cols = first_week_data()
    b = data[data.split == "B"]
    assert len(b) == 5960 and b.label_end.max() < "2023-01-01"
    imp_file = HERE / "models/imputer.joblib"
    if args.replay:
        imp = joblib.load(imp_file)
    else:
        imp = SimpleImputer(strategy="median", add_indicator=True).fit(b[cols])
        joblib.dump(imp, imp_file)
        np.savez_compressed(HERE / "models/B_context.npz", X=imp.transform(b[cols]).astype("float32"),
                            y=b.y.to_numpy(), track_id=b.track_id.to_numpy(dtype="U"))
    clf = replay_model()
    preds = []
    threshold_file = HERE / "models/threshold.json"
    for period in "CDE":
        group = data[data.split == period]
        # No other period's query rows are included in this forward pass.
        x = imp.transform(group[cols]).astype("float32")
        scores = clf.predict_proba(x)[:, 1].astype(float)
        assert np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))
        if period == "C":
            if args.replay:
                cut = json.loads(threshold_file.read_text())["threshold"]
            else:
                cut = f1_threshold(group.y, scores)
                threshold_file.write_text(json.dumps({"threshold": cut, "rule": "C max F1; high tie, >="}, indent=2))
        part = group[["track_id", "prediction_date", "split", "y"]].copy()
        part = part.assign(model="TabICLv2", score=scores, threshold=cut, alert=(scores >= cut).astype(int))
        preds.append(part)
        print(period, "n", len(part), "AP", average_precision_score(part.y, scores), flush=True)
    pred = pd.concat(preds, ignore_index=True)
    ref = results / "predictions.csv"
    if args.replay:
        old = pd.read_csv(ref, float_precision="round_trip")
        assert old.track_id.tolist() == pred.track_id.tolist()
        delta = float(np.max(np.abs(old.score - pred.score)))
        changed = old.alert.ne(pred.alert)
        assert delta < 0.0001 and ((old.score-old.threshold).abs()[changed] <= delta).all()
        replay = {"rows": len(pred), "max_abs_score_delta": delta, "changed_alerts": int(changed.sum()),
                  "device": str(clf.device_), "torch": torch.__version__,
                  "changed_track_ids": pred.loc[changed, "track_id"].tolist()}
        (results / "replay.json").write_text(json.dumps(replay, indent=2))
        print("Replay:", replay)
    else:
        pred.to_csv(ref, index=False)
        # Check that placing a few rows alone in a query batch reproduces their scores.
        c = data[data.split == "C"].iloc[::63]
        small = clf.predict_proba(imp.transform(c[cols]).astype("float32"))[:, 1]
        original = pred.set_index("track_id").loc[c.track_id, "score"].to_numpy()
        delta = float(np.max(np.abs(original - small)))
        assert delta < 0.001 and np.array_equal(small >= cut, original >= cut)
        record = {"checkpoint_sha256": EXPECTED, "B_tracks": len(b), "B_positives": int(b.y.sum()),
                  "feature_names": cols, "n_encoded": len(imp.get_feature_names_out()), "small_query_n": len(c),
                  "small_query_max_abs_diff": delta, "small_query_same_alerts": True, "device": str(clf.device_),
                  "torch": torch.__version__, "tabicl": version("tabicl"), "sklearn": version("scikit-learn"),
                  "elapsed_seconds": round(time.perf_counter()-begin, 2)}
        (results / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
