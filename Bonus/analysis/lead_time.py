"""Compare alternative uses of a fixed alert workload and draw the lead-time curves."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def cutoff(pool, n):
    row = pool.sort_values(["score","track_id"],ascending=[False,True]).iloc[n-1]
    return float(row.score), str(row.track_id)


def main():
    scores = pd.read_csv(OUT/"day7_scores.csv.gz",float_precision="round_trip")
    policies = pd.read_csv(ROOT/"monitoring/results/track_policies.csv.gz")
    policies = policies[policies.extra_rate.eq(.03)]
    weekly = policies[policies.policy.eq("updated") & ~policies.matched]
    curves, decisions = [], []
    fixed_rules = []

    def record(g, policy, kind, air_day):
        active = air_day.notna()
        lead = g.first_top50_day-air_day
        assert lead.dropna().gt(0).all()
        split = g.split.iloc[0]
        decisions.append(pd.DataFrame({"track_id":g.track_id,"split":split,"model":policy,
            "comparison":kind,"alert_day":air_day,"lead_days":lead}))
        for days in range(1,22):
            curves.append(dict(split=split,policy=policy,comparison=kind,min_lead=days,
                anticipated=int(lead.ge(days).sum()),positives=int(g.y.sum()),alerts=int(active.sum()),
                false_alerts=int((active & g.y.eq(0)).sum())))

    for m in ["LR_06","TabM","TabICLv2","MLP"]:
        frame = weekly.merge(scores[scores.model.eq(m)][["track_id","score"]],on="track_id",validate="1:1")
        calibration = frame[frame.split.eq("C")]
        extra_c = int(calibration.extra_alert.sum())
        frozen = cutoff(calibration[~calibration.base_alert],extra_c)
        fixed_rules.append(dict(model=m,base="LR_06",additional_C_alerts=extra_c,
                                cutoff=frozen[0],tie_id=frozen[1]))
        for _, g in frame.groupby("split"):
            for kind in ["C_frozen","matched_protected","matched_unrestricted"]:
                pool = g if kind == "matched_unrestricted" else g[~g.base_alert]
                volume = int(g.alert_day.notna().sum()) if kind == "matched_unrestricted" else int(g.extra_alert.sum())
                t, tie = frozen if kind == "C_frozen" else cutoff(pool,volume)
                take = g.score.gt(t) | (g.score.eq(t) & g.track_id.le(tie))
                if kind != "matched_unrestricted":
                    take = take | g.base_alert
                if kind.startswith("matched"):
                    assert take.sum() == g.alert_day.notna().sum()
                record(g,m,kind,pd.Series(np.where(take,7,np.nan), index=g.index))
    for m, matched, kind in [("updated",False,"C_frozen"),("rank",True,"matched_protected"),
                              ("base",False,"C_frozen"),("rank",False,"C_frozen")]:
        for _,g in policies[policies.policy.eq(m) & policies.matched.eq(matched)].groupby("split"):
            record(g, m, kind, g.alert_day)
    curve = pd.DataFrame(curves)
    curve.to_csv(OUT/"lead_time_curves.csv",index=False)
    pd.concat(decisions).to_csv(OUT/"lead_time_decisions.csv.gz",index=False,
                               compression={"method":"gzip","mtime":0})
    pd.DataFrame(fixed_rules).to_csv(OUT/"static_expansion_cutoffs.csv",index=False)
    figure(curve)


def figure(curve):
    colors = {"updated":"#106e66","LR_06":"#b75529","TabICLv2":"#545f82"}
    labels = {"updated":"Weekly review","LR_06":"Day 7 · logistic regression","TabICLv2":"Day 7 · TabICLv2"}
    fig, axes = plt.subplots(1,2,figsize=(9.2,4.8),sharey=True)
    for ax,split in zip(axes,"DE"):
        for m in colors:
            kind = "C_frozen" if m == "updated" else "matched_protected"
            d = curve[curve.split.eq(split)&curve.policy.eq(m)&curve.comparison.eq(kind)]
            ax.step(d.min_lead,d.anticipated,where="post",color=colors[m],
                linestyle={"updated":"-","LR_06":"--","TabICLv2":":"}[m],linewidth=2.4,label=labels[m])
        ax.set_title(f"{'2024' if split == 'D' else '2025 to Oct 2026'}   |   {d.alerts.iloc[0]} alerts",loc="left",fontsize=12)
        ax.set(xlim=(.75,21.3),ylim=(-1,47),xticks=[1,3,7,10,14,17,21],xlabel="Minimum warning (chart days)")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
        ax.grid(axis="y",color="#dddcd8",linewidth=.6)
        ax.spines[["right","top"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#9c9c98")
        ax.tick_params(length=3,color="#9c9c98")
    axes[0].set_ylabel("First Top 50 entries anticipated (tracks)")
    fig.text(.095,.94,"How many breakthroughs can be flagged in time?",fontsize=16,fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.085,.914),ncol=3,frameon=False,fontsize=10)
    fig.subplots_adjust(top=.73,left=.095,right=.98,bottom=.22,wspace=.13)
    fig.text(.095,.067,"Each policy keeps the original day-7 alerts. The day-7 comparators use the weekly policy’s realized total workload.\n"
        "Retrospective matching within period. Source: Spotify Global daily Top 200, v173. Event window ends on day 28.",fontsize=8.3,color="#414141")
    folder=ROOT/"figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/"warning_time.png",dpi=180)
    fig.savefig(folder/"warning_time.svg")
    plt.close(fig)


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
