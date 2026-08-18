# -*- coding: utf-8 -*-
"""
dataset_stats.py —— 数据集概况统计 + 可视化

- 全部 9 个数据集 -> Results/dataset_stats.csv + plots/fig0_dataset_overview.png
- 实验实际跑完的 5 个 -> Results/dataset_stats_5datasets.csv + plots/fig0_dataset_overview_5datasets.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

from config import DATASET_DIR

BASE = Path(__file__).resolve().parent.parent
RESULT = BASE / "Results"
PLOT_DIR = RESULT / "plots"
PLOT_DIR.mkdir(exist_ok=True)

SURFACE = "#fcfcfb"
PRIMARY = "#0b0b0b"
SECONDARY = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"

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
})


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=1.0)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)


def _collect_stats(dataset_names):
    rows = []
    for name in dataset_names:
        df = pd.read_csv(DATASET_DIR / f"{name}.csv")
        X = df.iloc[:, :-1].to_numpy()
        y = df.iloc[:, -1].to_numpy()
        dist = Counter(y.tolist())
        rows.append({
            "dataset": name,
            "样本数": X.shape[0],
            "特征维度": X.shape[1],
            "类别数": len(dist),
            "类别分布": dict(sorted(dist.items())),
        })
    return pd.DataFrame(rows).sort_values("特征维度", ascending=False).reset_index(drop=True)


def _plot_overview(stats, filename, suptitle):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
    datasets = stats["dataset"].tolist()
    n = len(datasets)
    y = np.arange(n)[::-1]

    ax = axes[0]
    vals = stats["特征维度"].tolist()
    ax.barh(y, vals, height=0.62, color=BLUE, edgecolor="none")
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" {v:,}", va="center", ha="left", fontsize=9, color=SECONDARY)
    ax.set_yticks(y)
    ax.set_yticklabels(datasets, fontsize=9)
    ax.set_xlabel("特征维度", fontsize=10)
    ax.set_title("(a) 特征维度（高维基因表达数据）", fontsize=12, pad=10)
    ax.set_xlim(0, max(vals) * 1.15)
    _style(ax)

    ax = axes[1]
    vals2 = stats["样本数"].tolist()
    ax.barh(y, vals2, height=0.62, color=BLUE, edgecolor="none")
    for yi, v, c in zip(y, vals2, stats["类别数"].tolist()):
        ax.text(v, yi, f" {v}（{c} 类）", va="center", ha="left", fontsize=9, color=SECONDARY)
    ax.set_yticks(y)
    ax.set_yticklabels(datasets, fontsize=9)
    ax.set_xlabel("样本数", fontsize=10)
    ax.set_title("(b) 样本数（括号为类别数）", fontsize=12, pad=10)
    ax.set_xlim(0, max(vals2) * 1.2)
    _style(ax)

    fig.suptitle(suptitle, fontsize=13, y=1.02, color=PRIMARY)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / filename, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------- 1) 全部 9 个数据集 ----------
all_names = sorted(p.stem for p in DATASET_DIR.glob("*.csv"))
all_stats = _collect_stats(all_names)
all_stats.to_csv(RESULT / "dataset_stats.csv", index=False)
_plot_overview(all_stats, "fig0_dataset_overview.png",
               "9 个高维基因表达数据集的规模概览（小样本、高维度）")

# ---------- 2) 实验实际跑完的 5 个数据集 ----------
raw = pd.read_csv(RESULT / "metrics_raw.csv")
cnt = raw.groupby("dataset").size()
exp_names = [d for d in cnt.index if cnt[d] >= 90]   # 3 算法 × 3 分类器 × 10 次 = 90
exp_stats = _collect_stats(exp_names)
exp_stats.to_csv(RESULT / "dataset_stats_5datasets.csv", index=False)
_plot_overview(exp_stats, "fig0_dataset_overview_5datasets.png",
               "实验所用 5 个数据集的规模概览（小样本、高维度）")

print("全部 9 个数据集：")
print(all_stats[["dataset", "样本数", "特征维度", "类别数"]].to_string(index=False))
print()
print("实验所用 5 个数据集：")
print(exp_stats[["dataset", "样本数", "特征维度", "类别数"]].to_string(index=False))
