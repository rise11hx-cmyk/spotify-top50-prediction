"""Develop, fit and evaluate TabM on the original Spotify chronological contract."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import tabm
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
CFG = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def get_archive(path=None):
    if path:
        return Path(path)
    candidates = list(ROOT.parents[1].glob("Spotify_Stage2*.zip"))
    if len(candidates) != 1:
        raise FileNotFoundError("Provide the original Stage 2 ZIP with --archive.")
    return candidates[0]


def load_data(archive, splits):
    with ZipFile(archive) as z:
        names = json.loads(z.read("inputs/feature_contract.json").decode("utf-8-sig"))["ordered_25"]
        def read(name, **kwargs):
            return pd.read_csv(io.BytesIO(z.read("inputs/" + name + ".csv")),
                               float_precision="round_trip", **kwargs)
        dates = read("sample_index", parse_dates=["prediction_date", "label_end"])
        keep = dates.loc[dates.split.isin(splits)]
        feats = read("features_25")
        assert list(feats.columns) == ["track_id", *names] and len(names) == 25
        labels = read("labels_21d", usecols=["track_id", "y"])
        data = keep.merge(feats, on="track_id", validate="one_to_one").merge(
            labels, on="track_id", validate="one_to_one")
        assert len(data) == len(keep)
    return data, names


def make_model(kind, dim):
    width = CFG["hidden_size"]
    if kind == "TabM":
        return tabm.TabM.make(n_num_features=dim, d_out=1, k=CFG["members"],
                              n_blocks=CFG["hidden_blocks"], d_block=width,
                              dropout=CFG["dropout"], arch_type="tabm")
    if kind != "MLP":
        raise ValueError(kind)
    blocks = []
    for _ in range(CFG["hidden_blocks"]):
        blocks.extend([nn.Linear(dim, width), nn.ReLU(), nn.Dropout(CFG["dropout"])])
        dim = width
    return nn.Sequential(*blocks, nn.Linear(dim, 1))


def fit_preprocessor(rows, names):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler()).fit(rows[names])


def tensor(prep, rows, names, device):
    return torch.tensor(prep.transform(rows[names]), dtype=torch.float32, device=device)


def choose_threshold(labels, scores):
    """Maximize 2*TP/(n_positive+n_alerts) using exact integer comparisons."""
    order = np.argsort(-scores, kind="stable")
    truth, score = np.asarray(labels)[order], np.asarray(scores)[order]
    last = np.flatnonzero(np.r_[score[:-1] != score[1:], True])
    cumulative = np.cumsum(truth)
    positives = int(cumulative[-1])
    if not positives:
        raise ValueError("The threshold sample has no positive cases.")
    best_num, best_den, threshold = -1, 1, None
    for i in last:
        num, den = int(cumulative[i]), positives + int(i) + 1
        if num * best_den > best_num * den:
            best_num, best_den, threshold = num, den, score[i]
    return float(threshold)


def metrics(labels, scores, threshold):
    y = np.asarray(labels, dtype=int)
    alert = scores >= threshold
    tp = int(y[alert].sum())
    fp, fn = int(alert.sum()) - tp, int(y.sum()) - tp
    return dict(n=len(y), positives=int(y.sum()), threshold=threshold, tp=tp, fp=fp, fn=fn,
                tn=len(y) - tp - fp - fn, precision=tp / max(tp + fp, 1),
                recall=tp / y.sum(), f1=2 * tp / (2 * tp + fp + fn),
                ap=average_precision_score(y, scores), brier=brier_score_loss(y, scores),
                log_loss=log_loss(y, scores, labels=[0, 1]))


def fit_checkpoints(kind, features, labels, epochs, seed, device):
    torch.manual_seed(seed)
    model = make_model(kind, features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                                  weight_decay=CFG["weight_decay"])
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    for epoch in range(1, max(epochs) + 1):
        model.train()
        for idx in torch.randperm(len(y), device=device).split(CFG["batch_size"]):
            logits = model(features[idx]).reshape(len(idx), -1)
            targets = y[idx, None].expand_as(logits)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG["gradient_clip"])
            optimizer.step()
        if epoch in epochs:
            yield epoch, model


@torch.inference_mode()
def predict(model, features):
    model.eval()
    chunks = []
    for part in features.split(512):
        members = model(part).reshape(len(part), -1)
        chunks.append(members.sigmoid().mean(1))
    return torch.cat(chunks).cpu().numpy().astype(float)


def develop(archive, device):
    data, names = load_data(archive, ["B"])
    rows = []
    for year in CFG["fold_years"]:
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        cut = start - pd.Timedelta(days=CFG["inner_days"])
        train = data.loc[data.label_end < cut]
        tail = data.loc[(data.prediction_date >= cut) & (data.label_end < start)]
        outer = data.loc[(data.prediction_date >= start) & (data.label_end < end)]
        assert train.label_end.max() < tail.prediction_date.min()
        assert tail.label_end.max() < outer.prediction_date.min()
        prep = fit_preprocessor(train, names)
        xtrain, xtail, xouter = [tensor(prep, d, names, device) for d in (train, tail, outer)]
        for kind in ("TabM", "MLP"):
            for epoch, model in fit_checkpoints(kind, xtrain, train.y.to_numpy(),
                                               CFG["epochs"], CFG["primary_seed"], device):
                threshold = choose_threshold(tail.y, predict(model, xtail))
                rows.append(dict(model=kind, year=year, epochs=epoch, fit_n=len(train),
                                 fit_pos=int(train.y.sum()), cutoff_n=len(tail),
                                 cutoff_pos=int(tail.y.sum()), last_fit_label=str(train.label_end.max().date()),
                                 first_cutoff_prediction=str(tail.prediction_date.min().date()),
                                 last_cutoff_label=str(tail.label_end.max().date()),
                                 first_outer_prediction=str(outer.prediction_date.min().date()),
                                 **metrics(outer.y, predict(model, xouter), threshold)))
            print(f"Finished {year} {kind}", flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "development_folds.csv", index=False)
    summary = folds.groupby(["model", "epochs"], as_index=False).agg(
        mean_f1=("f1", "mean"), sd_f1=("f1", "std"), mean_ap=("ap", "mean"))
    summary = summary.sort_values(["model", "mean_f1", "mean_ap", "epochs"],
                                  ascending=[True, False, False, True])
    summary.to_csv(RESULTS / "development_candidates.csv", index=False)
    selected = summary.drop_duplicates("model").set_index("model")["epochs"].to_dict()
    write_json(RESULTS / "development_lock.json", {
        "selected_epochs": selected, "primary_seed": CFG["primary_seed"],
        "selection": CFG["selection"], "selection_splits": ["B"], "features": names,
        "protocol_sha256": hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest(),
        "source_zip_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()})


def final_fit(archive, device):
    lock = json.loads((RESULTS / "development_lock.json").read_text())
    assert lock["protocol_sha256"] == hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest()
    assert lock["source_zip_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    data, names = load_data(archive, ["B", "C", "D", "E"])
    train = data.loc[data.split.eq("B")]
    evaluation = data.loc[~data.split.eq("B")].reset_index(drop=True)
    assert train.label_end.max() < evaluation.prediction_date.min()
    assert evaluation.loc[evaluation.split.eq("C"), "label_end"].max() < evaluation.loc[evaluation.split.eq("D"), "prediction_date"].min()
    prep = fit_preprocessor(train, names)
    joblib.dump(prep, MODELS / "preprocessor.joblib")
    xtrain, xeval = [tensor(prep, d, names, device) for d in (train, evaluation)]
    info, per_seed, predictions, scores = [], [], [], []
    for kind, epochs in lock["selected_epochs"].items():
        seeds = CFG["seeds"] if kind == "TabM" else [CFG["primary_seed"]]
        for seed in seeds:
            for _, model in fit_checkpoints(kind, xtrain, train.y.to_numpy(), [epochs], seed, device):
                s = predict(model, xeval)
            c = evaluation.split.eq("C").to_numpy()
            threshold = choose_threshold(evaluation.y[c], s[c])
            pred = evaluation[["track_id", "split", "prediction_date", "y"]].copy()
            pred = pred.assign(model=kind, seed=seed, score=s, threshold=threshold,
                               alert=(s >= threshold).astype(int))
            per_seed.append(pred)
            if seed == CFG["primary_seed"]:
                predictions.append(pred)
            for split, part in pred.groupby("split"):
                scores.append(dict(model=kind, seed=seed, split=split,
                                   **metrics(part.y, part.score.to_numpy(), threshold)))
            checkpoint = f"{kind}_{seed}.pt"
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                       MODELS / checkpoint)
            info.append(dict(model=kind, seed=seed, epochs=epochs, file=checkpoint,
                             parameters=sum(p.numel() for p in model.parameters()),
                             threshold=threshold))
            print(f"Saved {kind} seed {seed}", flush=True)
    write_json(MODELS / "model_card.json", dict(features=names,
               input_dimensions=xtrain.shape[1], fit_rows=len(train),
               fit_positives=int(train.y.sum()), fitted=info))
    pd.concat(predictions).to_csv(RESULTS / "predictions.csv", index=False)
    pd.concat(per_seed).to_csv(RESULTS / "seed_predictions.csv.gz", index=False)
    pd.DataFrame(scores).to_csv(RESULTS / "metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["develop", "fit", "all"])
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    archive = get_archive(args.archive)
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    if args.stage in ("develop", "all"):
        develop(archive, device)
    if args.stage in ("fit", "all"):
        final_fit(archive, device)


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
