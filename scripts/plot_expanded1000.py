#!/usr/bin/env python3
"""Plot the two different public evaluation comparisons without mixing denominators."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/results/expanded1000_balanced150k"
TASKS = [f"T{i}" for i in range(1, 11)]


def load(folder, count):
    result = []
    for task in TASKS:
        rows = json.loads((folder / task / "episodes.json").read_text())[:count]
        assert [r["seed"] for r in rows] == list(range(100000, 100000 + count))
        assert all(r["task"] == task and type(r["success"]) is bool for r in rows)
        result.append(sum(r["success"] for r in rows))
    return result


def main():
    before = load(ROOT / "artifacts/results/baseline", 50)
    parent = load(ROOT / "artifacts/results/drawer_clearance_balanced/eval", 25)
    full = load(RUN / "eval", 50)
    shared = load(RUN / "eval", 25)
    assert (sum(before), sum(parent), sum(full), sum(shared)) == (274, 213, 438, 219)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    panels = [
        (before, full, 50, "Original baseline vs expanded model", "All 50 seeds/task: 54.8% → 87.6%", "Baseline: 500 demos / 25k"),
        (parent, shared, 25, "Previous model vs expanded model", "Shared 25 seeds/task: 85.2% → 87.6%", "Previous: 500 demos / 100k"),
    ]
    for ax, (old, new, n, title, subtitle, label) in zip(axes, panels):
        positions = list(range(len(TASKS)))
        for values, offset, color, legend in ((old, -.19, "#99a8b7", label),
                (new, .19, "#157a6e", "Expanded: 1,000 demos / 150k")):
            bars = ax.barh([p + offset for p in positions], [100 * v / n for v in values],
                           height=.34, color=color, label=legend)
            for bar, value in zip(bars, values):
                ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                        f"{value}/{n}", va="center", fontsize=8)
        ax.set(title=title + "\n" + subtitle, xlim=(0, 114), xlabel="Success rate (%)")
        ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_yticks(positions, TASKS)
        ax.tick_params(axis="y", labelleft=True); ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("RB-Y1 SmolVLA: 1,000 demonstrations, 150k updates", fontsize=17, weight="bold")
    fig.text(.5, .02, "Public seeds start at 100000. Panels use different trial counts. "
             "Parent comparison: +2.4 pp, exact McNemar p=0.4408.\n"
             "Data count and training/LR budget changed together; task-specific gains are exploratory.",
             ha="center", fontsize=9, color="#445160")
    fig.tight_layout(rect=(0, .1, 1, .94))
    output = ROOT / "reports/expanded1000_balanced150k"
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"task_success_rates.{suffix}", dpi=170, metadata={"Creator": "plot_expanded1000.py"})
    plt.close(fig)
    print(output / "task_success_rates.png")


if __name__ == "__main__":
    main()
