#!/usr/bin/env python3
"""Plot the archived measurements; no simulation or training is performed."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/figures"

def read(path):
    return json.loads((ROOT / path).read_text())

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150})
    rows = read("artifacts/results/baseline/results.json")["tasks"]
    values = np.array([r["rate"] * 100 for r in rows])
    error = np.array([[r["rate"] - r["ci95"][0] for r in rows],
                      [r["ci95"][1] - r["rate"] for r in rows]]) * 100
    fig, ax = plt.subplots(figsize=(10.8, 4.3), layout="constrained")
    bars = ax.bar([r["task"] for r in rows], values, color="#286c83",
                  yerr=error, capsize=4, error_kw={"color": "#45556b", "lw": 1.2})
    ax.set(ylim=(0, 110), yticks=range(0, 101, 20), ylabel="Success rate (%)",
           title="Baseline: 274 / 500 successes (54.8%)")
    for b, r in zip(bars, rows):
        ax.text(b.get_x()+b.get_width()/2, 3, f'{r["successes"]}/50',
                ha="center", color="white", fontsize=10, fontweight="bold")
    ax.text(0, -0.18, "50 episodes/task; public seeds 100000–100049; bars: exact binomial 95% intervals",
            transform=ax.transAxes, fontsize=9, color="#526176")
    fig.savefig(OUT / "baseline_tasks.png", bbox_inches="tight"); plt.close(fig)

    groups = []
    for name, folder in [("Target slew", "slew"), ("Visual observer", "observer"), ("GT pose", "gt_pose")]:
        paired = read(f"artifacts/results/{folder}/analysis/comparison.json")["combined"]["paired"]
        a = paired.get("control_successes", paired.get("baseline_successes"))
        groups.append((name, a, paired["candidate_successes"], paired["mcnemar_exact_two_sided_p"]))
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.1), sharey=True, layout="constrained")
    for ax, (name, a, b, p) in zip(axes, groups):
        ax.bar([0, 1], [a/75*100, b/75*100], color=["#99a7b5", "#286c83"], width=.6)
        ax.set(xticks=[0,1], xticklabels=["Control", "Candidate"], ylim=(0, 65),
               title=f"{name}\npaired p = {p:.3f}")
        for x, n in enumerate([a,b]):
            ax.text(x, n/75*100+1.7, f"{n}/75 ({n/75*100:.1f}%)", ha="center", fontsize=10)
    axes[0].set_ylabel("Success rate (%)")
    fig.supxlabel("T1 / T3 / T7, 25 episodes/task. Different controls across experiments; compare within each panel.", fontsize=9)
    fig.savefig(OUT / "paired_pilots.png", bbox_inches="tight"); plt.close(fig)

if __name__ == "__main__":
    main()
