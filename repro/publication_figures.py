"""Render publication figures from frozen tables. This script fits no models."""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INK = "#182b39"
TEAL = "#126d72"
RUST = "#a84c34"
SLATE = "#53667b"
LINE = "#d4e1e5"
TINT = "#e8f3f3"
WARM = "#f8ece6"
CASE = "2FAZskT9yRjp2Oow9szJD8"


def save(fig, path, name, public=False):
    fig.savefig(path / f"{name}.pdf", facecolor="white")
    if public:
        fig.savefig(path / f"{name}.svg", facecolor="white")
    plt.close(fig)


def diagram(ax, y, entries):
    width, height = .292, .75
    for i, (title, note) in enumerate(entries):
        x = .015 + .335 * i
        background = TINT if y > 1 else WARM
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.005,rounding_size=.021",
                               facecolor=background, edgecolor="none")
        ax.add_patch(patch)
        ax.text(x + .016, y + .51, title, fontsize=10, weight="bold", color=INK)
        ax.text(x + .016, y + .28, note, fontsize=8.3, linespacing=1.35, color=SLATE, va="center")
        if i < 2:
            ax.add_patch(FancyArrowPatch((x + width + .004, y + .39), (x + .327, y + .39),
                                         arrowstyle="-|>", mutation_scale=8, color=SLATE))


def study_map(out):
    fig, ax = plt.subplots(figsize=(8.7, 2.55), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 2.18))
    ax.axis("off")
    ax.text(.015, 2.06, "FROZEN STUDY", color=TEAL, size=8.5, weight="bold")
    diagram(ax, 1.15, [
        ("Chart audit", "722,195 chart rows\nCalendar and eligibility rules"),
        ("Day-7 forecast", "8,297 eligible track IDs\nTime-ordered model evaluation"),
        ("Breakthrough profiles", "Align on first Top 50 entry\nTrace patterns in missed alerts"),
    ])
    ax.text(.015, .89, "EXPLANATION AND POLICY", color=RUST, size=8.5, weight="bold")
    diagram(ax, .005, [
        ("Tabular benchmarks", "TabM and TabICLv2\nSame day-7 input and task"),
        ("Controlled follow-up", "Vary representation, model\nfamily and information age"),
        ("Monitoring replay", "Review at days 14 and 21\nCount hits, cost and notice"),
    ])
    save(fig, out, "study_map", public=True)


def prediction_clock(out):
    fig, ax = plt.subplots(figsize=(8.7, 1.45), layout="constrained")
    ax.barh([.53], [7], left=.5, height=.22, color=TEAL)
    ax.barh([.53], [21], left=7.5, height=.22, color=LINE)
    ax.text(4, .53, "First-week inputs", color="white", ha="center", va="center", weight="bold")
    ax.text(18, .53, "21-day window for the first Top 50 entry", color=INK,
            ha="center", va="center", weight="bold")
    for day, label in [(1, "First visible\nchart day"), (7, "Original\nprediction"), (14, "Optional\nreview"),
                       (21, "Optional\nreview"), (28, "Fixed\noutcome deadline")]:
        ax.vlines(day, .37, .68, color=INK, lw=.7)
        ax.text(day, .27, f"D{day}", ha="center", weight="bold", color=INK)
        ax.text(day, .18, label, ha="center", va="top", color=SLATE, fontsize=8.5)
    ax.set(xlim=(-1, 30), ylim=(-.04, .75))
    ax.axis("off")
    save(fig, out, "prediction_clock", public=True)


def case_figures(out):
    data = pd.read_csv(ROOT / "Bonus/monitoring/results/case_the_days_remix.csv")
    features = pd.read_csv(ROOT / "source/stage1/stage1/features_25.csv").set_index("track_id").loc[CASE]
    week = data[data.day.le(7)]
    x = week.day.to_numpy()
    rank = week.observed_rank.to_numpy()
    speed = -np.polyfit(x, rank, 1)[0]
    early = -np.polyfit(x[:3], rank[:3], 1)[0]
    recent = -np.polyfit(x[-3:], rank[-3:], 1)[0]
    relative = np.exp(week.observed_log_q.to_numpy())
    np.testing.assert_allclose([speed, recent, recent - early, relative[-1]],
                               features[["rank_speed", "rank_recent_speed", "rank_acceleration", "q_day7"]]
                               .to_numpy(dtype=float), atol=1e-12, rtol=0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.7, 2.8), layout="constrained")
    left.plot(x, rank, color=TEAL, marker="o", label="Observed rank")
    left.plot(x, np.polyval(np.polyfit(x, rank, 1), x), ls="--", color=SLATE, label="Seven-day fit")
    left.plot(x[-3:], np.polyval(np.polyfit(x[-3:], rank[-3:], 1), x[-3:]),
              ls=":", lw=2, color=RUST, label="Days 5–7 fit")
    left.set(title="A · Momentum", ylabel="Daily chart rank", ylim=(187, 110))
    left.legend(loc="upper left", frameon=False, fontsize=8)
    right.plot(x, relative, color=TEAL, marker="o")
    right.axhline(1, color=SLATE, ls="--", lw=1)
    right.annotate(f"D7 ratio {relative[-1]:.3f}", (7, relative[-1]), xytext=(3.3, .79),
                   color=TEAL, arrowprops={"arrowstyle": "-", "color": TEAL})
    right.text(.8, 1.03, "Same-day rank-50 stream count", color=SLATE, fontsize=8)
    right.set(title="B · Proximity to the moving threshold", ylabel="Track streams / rank-50 streams",
              ylim=(.48, 1.09))
    for a in [left, right]:
        a.set(xticks=x, xlabel="Calendar day from first visible chart entry")
        a.grid(axis="y", color=LINE, linewidth=.6)
    save(fig, out, "feature_example")

    assert int(data[data.observed_rank.le(50)].day.min()) == 24
    fig, ax = plt.subplots(figsize=(8.7, 3.0), layout="constrained")
    ax.axvspan(.6, 7.5, color=TINT)
    ax.axhspan(40, 50, color=WARM)
    ax.plot(data.day, data.observed_rank, color=TEAL, marker="o", ms=3, lw=1.5)
    for day, label, offset in [(7, "D7 · no alert", (0, -33)), (14, "D14 · no alert", (0, -34)),
                               (21, "D21 · first alert", (-20, -38)), (24, "D24 · first Top 50", (6, 15))]:
        value = data.loc[data.day.eq(day), "observed_rank"].iloc[0]
        ax.axvline(day, color=SLATE, ls=":", lw=.8)
        if day in [21, 24]:
            ax.scatter(day, value, color=RUST, zorder=3, s=30)
        ax.annotate(label, (day, value), textcoords="offset points", xytext=offset,
                    ha="center", va="center", fontsize=8, color=INK,
                    arrowprops={"arrowstyle": "-", "color": SLATE, "lw": .7})
    ax.set(xlim=(.5, 28.6), ylim=(188, 33), xticks=[1, 7, 14, 21, 24, 28],
           xlabel="Calendar day from first visible chart entry", ylabel="Daily chart rank")
    ax.grid(axis="y", color=LINE, linewidth=.6)
    save(fig, out, "alert_case")


def frozen_comparisons(out):
    metrics = pd.read_csv(ROOT / "source/stage2/results/metrics_CDE.csv")
    families = ["LR", "HGB", "RF", "DT", "KNN", "GNB", "Rank"]
    lookup = {str(item).lower(): item for item in metrics.family.unique()}
    aliases = {"rank": "rank_rule"} if "rank_rule" in lookup else {}
    ordered = [lookup[aliases.get(key.lower(), key.lower())] for key in families]
    labels = ["Logistic regression", "Histogram boosting", "Random forest", "Decision tree",
              "Nearest neighbors", "Gaussian naive Bayes", "Day-7 rank"]
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.15), sharey=True, layout="constrained")
    for ax, measure, title in zip(axes, ["ap", "f1"], ["Average precision", "F1 at the frozen cutoff"]):
        for offset, split, color, marker, year in [(-.16, "D", TEAL, "o", "2024"),
                                                   (.16, "E", RUST, "s", "2025–2026")]:
            values = metrics[metrics.split.eq(split)].set_index("family").loc[ordered, measure]
            ax.scatter(values, np.arange(7) + offset, color=color, marker=marker, s=31, label=year)
        ax.set(xlim=(0, .82), xlabel=title, yticks=range(7), yticklabels=labels)
        ax.grid(axis="x", color=LINE, linewidth=.6)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", frameon=False)
    save(fig, out, "model_comparison", public=True)

    paths = pd.read_csv(ROOT / "source/stage3/figures/data/fig04_daily_paths.csv")
    fig, ax = plt.subplots(figsize=(8.7, 2.95), layout="constrained")
    for k, label, color, marker in [(3, "One-week sustained", TEAL, "o"),
                                     (2, "Threshold fluctuation", RUST, "s"),
                                     (1, "Special high-exit", SLATE, "^")]:
        g = paths[paths.cluster.eq(k) & paths.state.eq(3)].sort_values("offset_from_break")
        ax.plot(g.offset_from_break, 100*g.share, marker=marker, color=color,
                label=f"{label}  (n={g.denominator.iloc[0]})")
    ax.set(xlabel="Calendar day from first Top 50 entry", ylabel="In the Top 50 (%)",
           xticks=list(range(7)), ylim=(0, 105))
    ax.grid(axis="y", color=LINE, linewidth=.6)
    ax.legend(frameon=False, loc="lower left")
    save(fig, out, "cluster_profiles", public=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "report/figures")
    parser.add_argument("--aggregate-only", action="store_true", help="Skip graphics requiring a track-level example.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": INK,
                         "axes.titlecolor": INK, "text.color": INK, "xtick.color": SLATE,
                         "ytick.color": SLATE, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": SLATE, "axes.axisbelow": True, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "spotify-top50-publication"})
    study_map(args.out)
    prediction_clock(args.out)
    frozen_comparisons(args.out)
    if not args.aggregate_only:
        case_figures(args.out)


if __name__ == "__main__":
    main()
