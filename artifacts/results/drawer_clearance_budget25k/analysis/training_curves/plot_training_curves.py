"""Plot completed, immutable training metrics without touching live evaluation."""
from pathlib import Path
import hashlib
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vla-training-curves-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2]
SOURCES = {
    "25k": RUNS / "drawer_clearance_budget25k_20261206/train/metrics.jsonl",
    "100k": RUNS / "drawer_clearance_balanced_20261205/train/metrics.jsonl",
}
COLORS = {"25k": "#D77816", "100k": "#2374AB"}
LABELS = {"25k": "25,000스텝 · decay 25,000", "100k": "100,000스텝 · decay 100,000"}
FONT = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({
    "font.family": font_manager.FontProperties(fname=FONT).get_name(),
    "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
    "axes.unicode_minus": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#C0C8D0",
    "text.color": "#203344", "axes.labelcolor": "#203344",
    "xtick.color": "#526473", "ytick.color": "#526473",
    "svg.fonttype": "path",
})


def smooth(values, window=10):
    return np.asarray([np.mean(values[max(0, i-window+1):i+1]) for i in range(len(values))])


data = {}
summary = {"sources": {}, "smoothing": "Trailing arithmetic mean of 10 logged points, approximately 1000 updates"}
for name, path in SOURCES.items():
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    expected = 25000 if name == "25k" else 100000
    assert [r["step"] for r in rows] == [1, *range(100, expected+1, 100)]
    assert {r["attempt"] for r in rows} == {0}
    series = {key: np.asarray([r[key] for r in rows], dtype=float)
              for key in ("step", "loss", "gradient_norm", "learning_rate", "elapsed_seconds")}
    assert all(np.isfinite(v).all() for v in series.values())
    assert all((series[key] > 0).all() for key in ("loss", "gradient_norm", "learning_rate"))
    series["rows"] = rows
    data[name] = series
    summary["sources"][name] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    summary[name] = {
        "steps": expected, "logged_points": len(rows), "final_batch_loss": float(series["loss"][-1]),
        "last10_logged_loss_mean": float(series["loss"][-10:].mean()),
        "last10_logged_loss_median": float(np.median(series["loss"][-10:])),
        "final_learning_rate": float(series["learning_rate"][-1]),
        "elapsed_seconds_to_final_update": float(series["elapsed_seconds"][-1]),
    }

reference = {r["step"]: r for r in data["100k"]["rows"]}
assert all(r["actual_index_chain_sha256"] == reference[r["step"]]["actual_index_chain_sha256"]
           for r in data["25k"]["rows"])
summary["same_first400000_sample_order"] = True
summary["100k_at_step25000"] = {k: reference[25000][k] for k in ("step", "loss", "learning_rate")}

fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.2))
fig.patch.set_facecolor("#FAFCFE")
fig.subplots_adjust(left=.072, right=.975, bottom=.13, top=.82, hspace=.40, wspace=.22)
fig.suptitle("같은 데이터 · 같은 샘플 순서, 학습 예산 25k vs 100k", fontsize=21, fontweight="bold", x=.072, y=.965, ha="left")
fig.text(.072, .919, "500개 시연 / 226,547프레임  ·  batch 16  ·  태스크 균등 샘플링  ·  동일 초기 모델 / seed 1000", fontsize=11.5)
fig.text(.072, .886, "굵은 선: 최근 기록 10개 이동평균(약 1,000스텝)   |   옅은 선: 원시 기록   |   손실·기울기: 로그 축", fontsize=10.5, color="#526473")

for ax in axes.flat:
    ax.set_facecolor("white")
    ax.grid(True, which="major", color="#E4EAF0", linewidth=.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("학습 스텝")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: "0" if x == 0 else f"{x/1000:g}k"))
    ax.tick_params(length=0, pad=7)

for ax, limit, title in ((axes[0, 0], 100000, "학습 손실 · 전체 구간"),
                         (axes[0, 1], 25000, "학습 손실 · 공통 25,000스텝 구간")):
    for name, series in data.items():
        selected = series["step"] <= limit
        x, y = series["step"][selected], series["loss"][selected]
        ax.plot(x, y, color=COLORS[name], alpha=.19, linewidth=.7)
        ax.plot(x, smooth(y), color=COLORS[name], linewidth=2.0, label=LABELS[name])
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_ylim(.001, 2.0)
    ax.set_xlim(0, limit)
    ax.set_ylabel("배치 학습 손실 (로그 축)")
    ax.set_title(title, loc="left", fontweight="bold", pad=12)

axes[0, 0].axvline(25000, color="#7A8894", linestyle="--", linewidth=1)
axes[0, 0].text(26500, .70, "25k 학습 종료", color="#647786", fontsize=10)
axes[0, 0].legend(loc="upper right", frameon=False, fontsize=9.5)

lr_ax, grad_ax = axes[1]
for name, series in data.items():
    lr_ax.plot(series["step"], series["learning_rate"]*1e5, color=COLORS[name], linewidth=2.2)
    grad_ax.plot(series["step"], series["gradient_norm"], color=COLORS[name], alpha=.18, linewidth=.7)
    grad_ax.plot(series["step"], smooth(series["gradient_norm"]), color=COLORS[name], linewidth=2.0)
lr_ax.set_xlim(0, 100000)
lr_ax.set_ylim(0, 10.7)
lr_ax.set_ylabel("학습률 (단위: 1e-5)")
lr_ax.set_title("학습률 · 기본 25k 감소 vs 100k 감소", loc="left", fontweight="bold", pad=12)
lr_ax.axvline(25000, color="#7A8894", linestyle="--", linewidth=1)
lr_ax.annotate("25k: 2.50e-6", xy=(25000, .25), xytext=(34000, 1.45), color=COLORS["25k"],
               arrowprops=dict(arrowstyle="-", color=COLORS["25k"], linewidth=.8), fontsize=10)
lr_ax.annotate("100k 모델의 25k 시점: 8.57e-5", xy=(25000, reference[25000]["learning_rate"]*1e5),
               xytext=(38000, 9.0), color=COLORS["100k"],
               arrowprops=dict(arrowstyle="-", color=COLORS["100k"], linewidth=.8), fontsize=10)
grad_ax.set_xlim(0, 100000)
grad_ax.set_yscale("log")
grad_ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:g}"))
grad_ax.yaxis.set_minor_formatter(ticker.NullFormatter())
grad_ax.set_ylabel("기울기 노름 (로그 축)")
grad_ax.set_title("기울기 크기 · 로그에 기록된 gradient norm", loc="left", fontweight="bold", pad=12)
grad_ax.axvline(25000, color="#7A8894", linestyle="--", linewidth=1)

footer = (f"마지막 10개 손실 기록 평균: 25k {summary['25k']['last10_logged_loss_mean']:.5f}  |  "
          f"100k {summary['100k']['last10_logged_loss_mean']:.5f}    "
          f"·    학습 시간: 25k {summary['25k']['elapsed_seconds_to_final_update']/3600:.2f}시간 / "
          f"100k {summary['100k']['elapsed_seconds_to_final_update']/3600:.2f}시간")
fig.text(.072, .064, footer, fontsize=11, fontweight="bold")
fig.text(.072, .030, "배치 학습 손실이며 검증 손실·작업 성공률이 아닙니다. 스텝 수와 학습률 감소 일정이 함께 달라졌습니다.", fontsize=10.5, color="#526473")

HERE.mkdir(parents=True, exist_ok=True)
for extension in ("png", "svg"):
    fig.savefig(HERE / f"training_25k_vs_100k.{extension}", dpi=160, facecolor=fig.get_facecolor())
plt.close(fig)
(HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")
print(json.dumps(summary, ensure_ascii=False, indent=2))
