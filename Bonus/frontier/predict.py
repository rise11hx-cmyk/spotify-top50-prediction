"""Apply a saved frontier classifier to a Stage 1 feature CSV (one row per track ID)."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import torch

from train import MODELS, CFG, make_model, predict, tensor


def load_fit(kind, seed, device):
    card = json.loads((MODELS / "model_card.json").read_text())
    fit = next(x for x in card["fitted"] if x["model"] == kind and x["seed"] == seed)
    model = make_model(kind, card["input_dimensions"]).to(device)
    state = torch.load(MODELS / fit["file"], map_location=device, weights_only=True)
    model.load_state_dict(state)
    prep = joblib.load(MODELS / "preprocessor.joblib")
    return card["features"], prep, model, fit["threshold"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=["TabM", "MLP"], default="TabM")
    parser.add_argument("--seed", type=int, default=CFG["primary_seed"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    release = Path(__file__).resolve().parents[1]
    if (release / "release/frozen_files.json").is_file() and args.output.resolve().is_relative_to(release):
        parser.error("Choose an output file outside the published Bonus directory.")
    frame = pd.read_csv(args.features, float_precision="round_trip")
    if frame.empty or frame.track_id.isna().any() or frame.track_id.duplicated().any():
        parser.error("Each input row must have a unique nonmissing track_id.")
    names, prep, model, threshold = load_fit(args.model, args.seed, args.device)
    score = predict(model, tensor(prep, frame, names, args.device))
    frame[["track_id"]].assign(model=args.model, seed=args.seed, score=score,
                               threshold=threshold, alert=(score >= threshold).astype(int)
                               ).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
