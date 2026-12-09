"""Draw report figures from the released CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE = "#146e79"
RED = "#ad4d31"
GRAY = "#596276"


def style(axis, label, horizontal=False):
    axis.set_xlabel(label)
    axis.spines[["right", "top"]].set_visible(False)
    axis.grid(axis="x" if horizontal else "y", alpha=0.18)
    axis.set_axisbelow(True)


def forest(axis, data, descriptions):
    for j, (split, color) in enumerate([("D", BLUE), ("E", RED)]):
        points = data[data.split.eq(split)].set_index("contrast").loc[list(descriptions)]
        y = np.arange(len(points)) + (j - 0.5) * 0.24
        axis.errorbar(points.delta, y, xerr=[points.delta - points.low, points.high - points.delta],
                      fmt="o" if j == 0 else "s", color=color, ms=4.7, linewidth=1.25, capsize=2.4,
                      label="2024" if j == 0 else "2025–2026")
    axis.set_yticks(np.arange(len(descriptions)), list(descriptions.values()))
    axis.invert_yaxis()
    axis.axvline(0, color=GRAY, linewidth=0.75, linestyle="--")
    style(axis, "Average precision difference", horizontal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    intervals = pd.read_csv(args.primary / "paired_intervals.csv").query("metric == 'AP' and block_months == 1")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                         "axes.titlesize": 11, "pdf.fonttype": 42})

    fig, axis = plt.subplots(figsize=(7.2, 3.05), layout="constrained")
    forest(axis, intervals.query("landmark == 7"), {
        "HGB minus LR | daily": "Boosting − logistic | daily inputs",
        "HGB minus LR | engineered": "Boosting − logistic | engineered",
        "HGB minus LR | both": "Boosting − logistic | combined",
        "interaction": "Change in gap | engineered − daily",
    })
    axis.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.53, 1.16))
    fig.savefig(args.out / "followup_features.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(nrows=2, figsize=(7.2, 5.45), sharex=True, layout="constrained")
    names = {
        "fresh minus stale | LR": "Fresh − stale | logistic",
        "fresh minus stale | HGB": "Fresh − stale | boosting",
        "HGB minus LR | fresh": "Boosting − logistic | fresh",
    }
    for day, axis in zip([14, 21], axes):
        forest(axis, intervals[intervals.landmark.eq(day)], names)
        axis.set_title(f"Day {day} risk set", loc="left")
    axes[0].set_xlabel("")
    axes[0].legend(frameon=False, loc="upper right", ncols=2)
    fig.savefig(args.out / "followup_timing.pdf")
    plt.close(fig)

    learning = pd.read_csv(args.primary / "learning_curve.csv")
    fig, axes = plt.subplots(ncols=2, figsize=(7.2, 2.75), sharey=True, layout="constrained")
    for period, axis in zip(["D", "E"], axes):
        for model, color in [("LR", BLUE), ("HGB", RED)]:
            p = learning.query("split == @period and model == @model")
            summary = p.groupby("train_events").ap.agg(["mean", "min", "max"])
            axis.scatter(p.train_events, p.ap, s=12, alpha=.29, color=color, linewidths=0)
            axis.plot(summary.index, summary["mean"], marker="o", linewidth=1.15, color=color,
                      label="Logistic" if model == "LR" else "Boosting")
        axis.set_xticks([75, 151, 302])
        axis.set_title("2024" if period == "D" else "2025–2026")
        style(axis, "Training breakthroughs (count)")
    axes[0].set_ylabel("Average precision")
    axes[0].legend(frameon=False)
    fig.savefig(args.out / "followup_learning.pdf")
    plt.close(fig)

    lead = pd.read_csv(HERE.parent / "Bonus/results/lead_time_curves.csv").query("split == 'E'")
    fig, axis = plt.subplots(figsize=(7.2, 3.35), layout="constrained")
    for model, comparison, title, color, linestyle in [
        ("updated", "C_frozen", "Weekly updated logistic", BLUE, "-"),
        ("rank", "matched_protected", "Weekly current rank", GRAY, "--"),
        ("LR_06", "matched_protected", "Day-7 logistic", RED, "-"),
        ("TabICLv2", "matched_protected", "Day-7 TabICLv2", "#67487f", "--"),
    ]:
        p = lead.query("policy == @model and comparison == @comparison").sort_values("min_lead")
        assert len(p) == 21 and p.alerts.eq(108).all()
        axis.step(p.min_lead, p.anticipated, label=title, color=color, linestyle=linestyle, where="post")
    axis.set_xticks([1, 3, 7, 10, 14, 18, 21])
    axis.set_ylabel("Breakthroughs warned in time (tracks)")
    style(axis, "Minimum notice required (chart days)")
    axis.legend(frameon=False, ncols=2)
    fig.savefig(args.out / "bonus_lead_time.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
