"""Replay saved weights, reconcile raw panel labels and quantify paired uncertainty."""
import argparse
import hashlib
import io
import json
import os
from importlib.metadata import version
import platform
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
import torch

from train import (CFG, MODELS, RESULTS, ROOT, choose_threshold, fit_checkpoints, fit_preprocessor,
                   get_archive, load_data, metrics, predict, tensor, write_json)
from predict import load_fit

sys.path.insert(0, str(ROOT.parent / "audit"))
from acceptance import record, tabm_refit


@torch.inference_mode()
def inspect_members(data, names, prep, model, device):
    """Attribute the arithmetic-mean ensemble's Brier improvement to disagreement."""
    model.eval()
    x = tensor(prep, data, names, device)
    probability = torch.cat([model(part).squeeze(-1).sigmoid() for part in x.split(512)])
    probability = probability.cpu().numpy().astype(float)
    tab = data[["track_id", "split", "y"]].reset_index(drop=True).copy()
    member_cols = [f"p_{j+1:02d}" for j in range(probability.shape[1])]
    tab[member_cols] = probability
    tab.to_csv(RESULTS / "tabm_member_scores.csv.gz", index=False)
    records, members = [], []
    for split, block in tab.groupby("split"):
        p = block[member_cols].to_numpy()
        y = block.y.to_numpy()
        avg = p.mean(axis=1)
        head_briers = ((y[:, None] - p) ** 2).mean(axis=0)
        head_aps = np.array([average_precision_score(y, v) for v in p.T])
        gap = head_briers.mean() - np.mean((y - avg) ** 2)
        disagreement = np.mean((p - avg[:, None]) ** 2)
        assert abs(gap - disagreement) < 1e-14
        records.append(dict(split=split, n=len(y), heads=len(head_aps),
                            ensemble_brier=np.mean((y - avg) ** 2), mean_head_brier=head_briers.mean(),
                            brier_gain_from_averaging=gap, mean_within_track_variance=disagreement,
                            ensemble_ap=average_precision_score(y, avg), mean_head_ap=head_aps.mean(),
                            min_head_ap=head_aps.min(), max_head_ap=head_aps.max()))
        for i, col in enumerate(member_cols):
            members.append(dict(split=split, head=col, ap=head_aps[i], brier=head_briers[i]))
    pd.DataFrame(records).to_csv(RESULTS / "tabm_averaging.csv", index=False)
    pd.DataFrame(members).to_csv(RESULTS / "tabm_member_metrics.csv", index=False)


def cutoff_sensitivity(pred):
    """Omit one entire C prediction month, refit only the cutoff and replay D/E."""
    rows = []
    for seed, scores in pred.loc[pred.model.eq("TabM")].groupby("seed"):
        c = scores.loc[scores.split.eq("C")]
        months = pd.to_datetime(c.prediction_date).dt.to_period("M")
        for month in sorted(set(months)):
            use = c.loc[months != month]
            threshold = choose_threshold(use.y, use.score.to_numpy())
            for split in ("D", "E"):
                later = scores.loc[scores.split.eq(split)]
                stat = metrics(later.y, later.score.to_numpy(), threshold)
                rows.append(dict(seed=seed, excluded_C_month=str(month), retained_C_n=len(use),
                                 retained_C_pos=int(use.y.sum()), split=split,
                                 alerts=stat["tp"] + stat["fp"], **stat))
    full = pd.DataFrame(rows)
    full.to_csv(RESULTS / "threshold_sensitivity.csv", index=False)
    summary = full.groupby(["seed", "split"], as_index=False).agg(
        distinct_cutoffs=("threshold","nunique"), min_cutoff=("threshold","min"),
        max_cutoff=("threshold","max"), min_alerts=("alerts","min"), max_alerts=("alerts","max"),
        min_f1=("f1","min"), max_f1=("f1","max"))
    summary.to_csv(RESULTS / "threshold_sensitivity_summary.csv", index=False)


def check_lock_and_folds(archive):
    lock = json.loads((RESULTS / "development_lock.json").read_text())
    card = json.loads((MODELS / "model_card.json").read_text())
    folds = pd.read_csv(RESULTS / "development_folds.csv")
    assert len(folds) == len(CFG["epochs"]) * len(CFG["fold_years"]) * 2
    assert not folds.duplicated(["model", "epochs", "year"]).any()
    assert (folds.last_fit_label < folds.first_cutoff_prediction).all()
    assert (folds.last_cutoff_label < folds.first_outer_prediction).all()
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == lock["source_zip_sha256"]
    assert hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest() == lock["protocol_sha256"]
    means = folds.groupby(["model", "epochs"], as_index=False)[["f1", "ap"]].mean()
    best = means.sort_values(["f1", "ap", "epochs"], ascending=[False, False, True]).drop_duplicates("model")
    assert dict(zip(best.model, best.epochs)) == lock["selected_epochs"]
    assert all(m["epochs"] == lock["selected_epochs"][m["model"]] for m in card["fitted"])
    with ZipFile(archive) as z:
        sizes = pd.read_csv(io.BytesIO(z.read("results/A_fold_sizes.csv"))).set_index("fold")
    for year, block in folds.groupby("year"):
        pairs = {"fit_n": "inner_n", "fit_pos": "inner_pos", "cutoff_n": "threshold_n",
                 "cutoff_pos": "threshold_pos", "n": "outer_validation_n",
                 "positives": "outer_validation_pos"}
        assert all(block[ours].eq(sizes.loc[year, original]).all() for ours, original in pairs.items())


def replay_environment(device, reference_root):
    release = json.loads((reference_root / "frontier/results/verification.json").read_text())
    packages = {k:version(k) for k in release["packages"]}
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor()
    release_gpu = "NVIDIA GeForce RTX 4060 Laptop GPU"
    exact = (device == release["device"] and hardware == release_gpu
             and platform.platform() == release["platform"]
             and platform.python_version() == release["python"] and packages == release["packages"])
    env = dict(device=device,device_name=hardware,reference_device=release["device"],reference_device_name=release_gpu,
               packages=packages,reference_packages=release["packages"],python=platform.python_version(),
               system=platform.platform(),reference_root=str(reference_root))
    return exact, env


def refit_primary(archive, device, reference_root):
    """Compare a B-only same-seed refit with the actual release, not regenerated weights."""
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data, names = load_data(archive, ["B"])
    prep = fit_preprocessor(data, names)
    features = tensor(prep, data, names, device)
    reference = reference_root / "frontier"
    lock = json.loads((reference / "results/development_lock.json").read_text())
    seed = CFG["primary_seed"]
    epochs = lock["selected_epochs"]["TabM"]
    for _, model in fit_checkpoints("TabM", features, data.y.to_numpy(), [epochs], seed, device):
        state = model.state_dict()
    original = torch.load(reference / "models" / f"TabM_{seed}.pt", map_location=device, weights_only=True)
    assert state.keys() == original.keys()
    max_error = max((v - original[name]).abs().max().item() for name, v in state.items())
    exact, env = replay_environment(device, reference_root)
    later, ordered = load_data(archive, ["C","D","E"])
    assert ordered == names
    ref = pd.read_csv(reference / "results/predictions.csv", float_precision="round_trip")
    ref = ref.loc[(ref.model=="TabM") & (ref.seed==seed)].set_index("track_id")
    assert ref.index.is_unique and set(ref.index)==set(later.track_id)
    later = later.assign(refit_score=predict(model,tensor(prep,later,names,device)))
    frames=[]
    for period,group in later.groupby("split"):
        old = ref.loc[group.track_id]
        assert old.split.eq(period).all() and np.array_equal(old.y,group.y)
        frames.append((period,group.y.to_numpy(),old.score.to_numpy(),
                       group.refit_score.to_numpy(),old.threshold.unique().item()))
    env.update(seed=seed,epochs=epochs,n_tracks=len(data),
               deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),tensors=len(state))
    tabm_refit(RESULTS / "refit_verification.json", max_error, frames, exact, env)


def sample_metrics(frame, counts, month_codes):
    """Weighted score after resampling intact calendar months, including score ties."""
    y = frame.y.to_numpy()
    alert = frame.alert.to_numpy()
    score = frame.score.to_numpy()
    order = np.argsort(-score, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(y) - 1]
    aps, f1s = [], []
    for draw in counts:
        w = draw[month_codes]
        pos = w @ y
        if pos == 0:
            aps.append(np.nan)
            f1s.append(np.nan)
            continue
        tp = np.cumsum((w * y)[order])[end]
        n = np.cumsum(w[order])[end]
        p = np.divide(tp, n, out=np.zeros(len(n)), where=n > 0)
        aps.append((p @ np.diff(tp, prepend=0)) / pos)
        f1s.append(2 * (w @ (y * alert)) / (pos + w @ alert))
    return np.array(aps), np.array(f1s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive")
    parser.add_argument("--reference-root", type=Path, default=os.environ.get("BONUS_REFERENCE_ROOT"),
                        help="Frozen Bonus release directory for independent refit acceptance.")
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--refit", action="store_true",
                        help="Independently retrain the locked primary TabM and compare every weight.")
    args = parser.parse_args()
    archive = get_archive(args.archive)
    check_lock_and_folds(archive)
    if args.refit:
        if args.reference_root is None:
            parser.error("--refit requires --reference-root or BONUS_REFERENCE_ROOT pointing to the release.")
        refit_primary(archive, args.device, args.reference_root.resolve())
    data, names = load_data(archive, ["C", "D", "E"])
    pred = pd.read_csv(RESULTS / "seed_predictions.csv.gz", float_precision="round_trip")
    cutoff_sensitivity(pred)
    with ZipFile(archive) as z:
        raw = pd.read_csv(io.BytesIO(z.read("inputs/future_daily.csv.gz")), compression="gzip")
        archived_lr = pd.read_csv(io.BytesIO(z.read("results/predictions_DE.csv")),
                                  float_precision="round_trip").rename(
            columns={"y_true": "y", "y_pred": "alert"})
    raw = raw.loc[raw.track_id.isin(data.track_id)]
    assert raw.day.between(8, 28).all() and not raw.duplicated(["track_id", "day"]).any()
    ng = raw.groupby("track_id").size()
    assert len(ng) == len(data) and ng.eq(21).all()
    first_hit = raw.loc[raw["rank"].le(50)].groupby("track_id").day.min()
    assert (data.track_id.isin(first_hit.index).astype(int) == data.y).all()
    stages = pd.read_csv(RESULTS / "metrics.csv", float_precision="round_trip")
    replays = []
    same_environment, env = replay_environment(args.device, (args.reference_root or ROOT.parent).resolve())
    for (kind, seed), sub in pred.groupby(["model", "seed"]):
        sub = sub.set_index("track_id").loc[data.track_id]
        assert sub.index.is_unique and len(sub) == len(data) and (sub.y.to_numpy() == data.y.to_numpy()).all()
        saved_names, prep, model, threshold = load_fit(kind, seed, args.device)
        assert names == saved_names
        replayed = predict(model, tensor(prep, data, names, args.device))
        max_error = float(np.max(np.abs(sub.score.to_numpy() - replayed)))
        changed = (replayed >= threshold) != sub.alert.to_numpy()
        material = changed & (np.abs(sub.score.to_numpy() - threshold) > 2e-6)
        result = record(RESULTS / f"roundtrip_{kind}_{seed}.json",
                        {**env, "model":kind, "seed":int(seed), "same_as_release_environment":same_environment,
                         "changed_alerts_total":int(changed.sum())},
                        {"max_score_error":max_error,
                         "unacceptable_changes":int(changed.sum() if same_environment else material.sum())},
                        {"max_score_error":2e-6, "unacceptable_changes":0})
        assert (sub.alert.to_numpy() == (sub.score.to_numpy() >= threshold)).all()
        masks = sub.split.eq("C")
        assert choose_threshold(sub.loc[masks, "y"], sub.loc[masks, "score"].to_numpy()) == threshold
        for split, part in sub.groupby("split"):
            row = stages.loc[(stages.model == kind) & (stages.seed == seed) & (stages.split == split)].iloc[0]
            assert np.array_equal(confusion_matrix(part.y, part.alert, labels=[0, 1]).ravel(),
                                  row[["tn", "fp", "fn", "tp"]].to_numpy(int))
            assert abs(average_precision_score(part.y, part.score) - row.ap) < 1e-12
        replays.append(dict(status=result["status"],model=kind, seed=int(seed), max_absolute_error=max_error,
                            alerts_changed_from_hardware_rounding=int(np.sum((replayed >= threshold) != sub.alert))))
        if kind == "TabM" and seed == CFG["primary_seed"]:
            inspect_members(data, names, prep, model, args.device)

    primary = pred.loc[(pred.seed == CFG["primary_seed"]) & pred.split.isin(["D", "E"])]
    cols = ["track_id", "split", "prediction_date", "y", "score", "alert", "model"]
    all_models = pd.concat([primary[cols], archived_lr.assign(model="LR_06")[cols]])
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    timing, boot = [], []
    for split, period in all_models.groupby("split"):
        ordered = {k: d.sort_values("track_id").reset_index(drop=True) for k, d in period.groupby("model")}
        tab = ordered["TabM"]
        assert all(tab[["track_id","y","prediction_date"]].equals(d[["track_id","y","prediction_date"]]) for d in ordered.values())
        months = pd.to_datetime(tab.prediction_date).dt.to_period("M")
        calendar = pd.period_range(months.min(), months.max(), freq="M")
        codes = calendar.get_indexer(months)
        weights = rng.multinomial(len(calendar), np.repeat(1 / len(calendar), len(calendar)), 2000)
        # First draw has all months once to check against sklearn.
        draws = np.vstack([np.ones(len(calendar), dtype=int), weights])
        measured = {key: sample_metrics(d, draws, codes) for key, d in ordered.items()}
        for key, frame in ordered.items():
            assert np.isclose(measured[key][0][0], average_precision_score(frame.y, frame.score))
            days = frame.track_id.map(first_hit)
            for lo in (8, 15, 22):
                subset = frame.loc[days.between(lo, lo + 6)]
                timing.append(dict(split=split, model=key, first_hit_start=lo, first_hit_end=lo + 6,
                                   positives=len(subset), detected=int(subset.alert.sum()),
                                   recall=subset.alert.mean()))
        for reference in ("LR_06", "MLP"):
            for idx, metric in enumerate(("AP", "F1")):
                delta = measured["TabM"][idx] - measured[reference][idx]
                low, high = np.nanpercentile(delta[1:], [2.5, 97.5])
                boot.append(dict(split=split, contrast=f"TabM minus {reference}", metric=metric,
                                 estimate=delta[0], lower=low, upper=high, n_months=len(calendar),
                                 draws=2000, usable=int(np.isfinite(delta[1:]).sum())))
    pd.DataFrame(boot).to_csv(RESULTS / "paired_intervals.csv", index=False)
    pd.DataFrame(timing).to_csv(RESULTS / "timing_recall.csv", index=False)
    write_json(RESULTS / "verification.json", dict(
        device=args.device, platform=platform.platform(), python=platform.python_version(),
        packages={k: version(k) for k in ["torch","tabm","rtdl_num_embeddings","numpy","pandas","scikit-learn","joblib"]},
        raw_label_rows_checked=len(raw), eligible_rows_checked=len(data), model_roundtrips=replays,
        checks=["complete unique future panels", "raw rank <=50 label reconstructed",
                "development-selected epochs", "saved cutoff matches recomputed C optimum",
                "stored alerts, confusion counts and AP", "paired IDs and dates identical",
                "bootstrap point AP agrees with sklearn"]))


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
