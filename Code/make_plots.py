# -*- coding: utf-8 -*-
"""
make_plots.py —— 结果可视化（遵循 dataviz 规范）

配色（参考 palette.md，light mode）：
- 算法实体色（固定，绝不随排序改变）：
    MTDEA  -> 蓝  #2a78d6
    NSGA-II-> 橙  #eb6834
    MOEA/D -> 青  #1baf7a
- 文字/轴线用 ink 色，绝不给文字上数据色。

输出到 Results/plots/
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from config import DATASET_DIR

BASE = Path(__file__).resolve().parent.parent
RESULT = BASE / "Results"
PLOT_DIR = RESULT / "plots"
PLOT_DIR.mkdir(exist_ok=True)

# ---------- 调色板 ----------
SURFACE = "#fcfcfb"
PRIMARY = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
ALGO_COLOR = {"MTDEA": "#2a78d6", "NSGA2": "#eb6834", "MOEAD": "#1baf7a"}
ALGO_ORDER = ["MTDEA", "NSGA2", "MOEAD"]
ALGO_LABEL = {"MTDEA": "MTDEA", "NSGA2": "NSGA-II", "MOEAD": "MOEA/D"}
CLF_LABEL = {"knn": "KNN", "dt": "决策树", "rf": "随机森林"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "text.color": PRIMARY,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": PRIMARY,
    "xtick.color": SECONDARY,
    "ytick.color": SECONDARY,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "grid.color": GRID,
    "grid.linewidth": 1.0,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.linewidth": 1.0,
})


def _style_axis(ax):
    """统一轴线：仅左/下脊、水平 hairline 网格、去右/上脊。"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=1.0)
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)


def _grouped_bars(ax, groups, group_labels, data, fmt, ylabel):
    """data: {algo: [values per group]}，按 ALGO_ORDER 绘制分组柱 + 数值标签。"""
    x = np.arange(len(groups))
    n = len(ALGO_ORDER)
    width = 0.24
    for i, algo in enumerate(ALGO_ORDER):
        vals = data[algo]
        offset = (i - (n - 1) / 2) * width
        rects = ax.bar(x + offset, vals, width,
                       color=ALGO_COLOR[algo], edgecolor="none", label=ALGO_LABEL[algo])
        for r, v in zip(rects, vals):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height(),
                    fmt(v), ha="center", va="bottom", fontsize=8.5, color=SECONDARY)
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    ax.set_ylabel(ylabel)
    ax.margins(y=0.12)


def _legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.18),
              ncol=3, frameon=False, handlelength=1.2, handleheight=1.2,
              columnspacing=1.6, fontsize=10)


def _fig_legend(fig):
    """整图底部单一图例（三个算法固定顺序）。"""
    handles = [plt.Rectangle((0, 0), 1, 1, color=ALGO_COLOR[a]) for a in ALGO_ORDER]
    fig.legend(handles, [ALGO_LABEL[a] for a in ALGO_ORDER], loc="lower center",
               bbox_to_anchor=(0.5, -0.03), ncol=3, frameon=False,
               handlelength=1.2, handleheight=1.2, columnspacing=1.6, fontsize=10)


# ---------- 读数据 ----------
summary = pd.read_csv(RESULT / "summary_5datasets.csv")
detail = pd.read_csv(RESULT / "detail_5datasets.csv")

# 特征筛选比例 f1 = 选中特征数 / 总特征数（跨数据集可比，归一化到 [0,1]）
raw = pd.read_csv(RESULT / "metrics_raw.csv")
cnt_raw = raw.groupby("dataset").size()
complete_ds = [d for d in cnt_raw.index if cnt_raw[d] >= 90]
rawc = raw[raw.dataset.isin(complete_ds)].copy()
D_of = {ds: pd.read_csv(DATASET_DIR / f"{ds}.csv", nrows=0).shape[1] - 1
        for ds in complete_ds}
rawc["ratio"] = rawc["nsf"] / rawc["dataset"].map(D_of)
ratio_mean = rawc.groupby(["classifier", "algorithm"])["ratio"].mean().reset_index()

clf_groups = ["knn", "dt", "rf"]
clf_labels = [CLF_LABEL[c] for c in clf_groups]


def _data_by_clf(df, col):
    """按分类器分组，返回 {algo: [value per classifier]}。"""
    data = {a: [] for a in ALGO_ORDER}
    for c in clf_groups:
        for a in ALGO_ORDER:
            v = df[(df["classifier"] == c) & (df["algorithm"] == a)][col].values[0]
            data[a].append(v)
    return data


# =====================================================================
# 图 1：三指标对比（HV / MCE / 特征筛选比例，按分类器分组）
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), dpi=200)

panels = [
    (_data_by_clf(summary, "HV_mean"), "HV（越大越好）",
     lambda v: f"{v:.2f}", "(a) 超体积 HV"),
    (_data_by_clf(summary, "MCE_mean"), "MCE（越小越好）",
     lambda v: f"{v:.3f}", "(b) 分类误差 MCE"),
    (_data_by_clf(ratio_mean, "ratio"), "特征筛选比例 f1（越小越好）",
     lambda v: f"{v:.2f}", "(c) 特征筛选比例"),
]

for ax, (data, ylabel, fmt, title) in zip(axes, panels):
    _grouped_bars(ax, clf_groups, clf_labels, data, fmt, ylabel)
    _style_axis(ax)
    ax.set_title(title, fontsize=12, color=PRIMARY, pad=10)

# 整图一个图例（置于底部）
_fig_legend(fig)
fig.suptitle("MTDEA 与 NSGA-II、MOEA/D 在三种分类器下的性能对比（5 数据集均值）",
             fontsize=13, y=1.02, color=PRIMARY)
fig.tight_layout()
fig.savefig(PLOT_DIR / "fig1_metrics_comparison.png", bbox_inches="tight",
            facecolor=SURFACE)
plt.close(fig)

# =====================================================================
# 图 2：分数据集 HV 对比（平均到分类器）
# =====================================================================
hv_by_ds = detail.groupby(["dataset", "algorithm"])["HV"].mean().reset_index()
datasets = detail["dataset"].unique().tolist()
fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=200)
data = {a: [] for a in ALGO_ORDER}
for ds in datasets:
    for a in ALGO_ORDER:
        v = hv_by_ds[(hv_by_ds["dataset"] == ds) & (hv_by_ds["algorithm"] == a)]["HV"].values
        data[a].append(v[0] if len(v) else 0.0)
_grouped_bars(ax, datasets, datasets, data, lambda v: f"{v:.2f}", "HV（越大越好）")
_style_axis(ax)
_fig_legend(fig)
ax.set_title("分数据集 HV 对比（三种分类器平均）", fontsize=13, pad=10)
fig.tight_layout()
fig.savefig(PLOT_DIR / "fig2_hv_by_dataset.png", bbox_inches="tight", facecolor=SURFACE)
plt.close(fig)

# =====================================================================
# 图 3：运行时间对比
# =====================================================================
fig, ax = plt.subplots(figsize=(8.0, 3.8), dpi=200)
data = {a: [] for a in ALGO_ORDER}
for c in clf_groups:
    for a in ALGO_ORDER:
        v = summary[(summary["classifier"] == c) & (summary["algorithm"] == a)]["T_mean"].values[0]
        data[a].append(v)
_grouped_bars(ax, clf_groups, clf_labels, data, lambda v: f"{v:.0f}s", "运行时间（秒）")
_style_axis(ax)
_fig_legend(fig)
ax.set_title("单次运行平均耗时（5 数据集均值，2000 次评估）", fontsize=13, pad=10)
fig.tight_layout()
fig.savefig(PLOT_DIR / "fig3_runtime.png", bbox_inches="tight", facecolor=SURFACE)
plt.close(fig)

print("生成完成：")
for f in sorted(PLOT_DIR.glob("*.png")):
    print("  -", f.relative_to(BASE))
