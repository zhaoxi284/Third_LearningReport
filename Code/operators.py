# -*- coding: utf-8 -*-
"""
operators.py —— 遗传算子与权重向量生成。

包含：
- 传统初始化（0/1 均匀随机，p=0.5）
- MTDEA 初始化（每个位以分布轴概率 A 置 1）
- 单点交叉（NSGA-II / MOEA/D 用，PlatEMO 二进制默认）
- 有效交叉（MTDEA 用，Algorithm 4）
- 逐位变异（概率 1/D）
- 均匀权重向量（simplex lattice，用于分解，M=2）
"""

import numpy as np


# ---------------------------------------------------------------------------
# 初始化
# ---------------------------------------------------------------------------
def random_init(n, D, rng, p=0.5):
    """传统初始化：每个位以概率 p 置 1（对比算法 NSGA-II / MOEA/D 使用）。"""
    return (rng.random((n, D)) < p).astype(np.uint8)


def mtdea_init(n, D, axis, rng):
    """MTDEA 初始化（Algorithm 3）：每个位以概率 axis 置 1。

    axis 越大，选中特征越多，对应 f1 方向分布越靠后。
    """
    return (rng.random((n, D)) < axis).astype(np.uint8)


# ---------------------------------------------------------------------------
# 交叉
# ---------------------------------------------------------------------------
def single_point_crossover(p1, p2, rng):
    """单点交叉：随机选一个断点，交换尾部基因。返回两个子代。"""
    D = len(p1)
    if D < 2:
        return p1.copy(), p2.copy()
    point = rng.integers(1, D)
    o1 = np.concatenate([p1[:point], p2[point:]])
    o2 = np.concatenate([p2[:point], p1[point:]])
    return o1, o2


def valid_crossover(p1, p2, rng):
    """有效交叉（Algorithm 4 Lines 7-9，参考论文[71] DAEA）。

    仅对两父本取值不同的基因位，以 0.5 概率交换（即“均匀随机选取索引”）。
    返回 p1 经过交换后的子代（MTDEA 中只产出 p1 方向的一个子代）。
    """
    diff = p1 != p2
    if not np.any(diff):
        return p1.copy()
    swap = diff & (rng.random(len(p1)) < 0.5)
    off = p1.copy()
    off[swap] = p2[swap]
    return off


# ---------------------------------------------------------------------------
# 变异
# ---------------------------------------------------------------------------
def bitwise_mutation(x, rate, rng):
    """逐位变异：每个位以概率 rate 翻转（PlatEMO 二进制 / 论文 Algorithm 4 Line 13）。"""
    x = x.copy()
    mask = rng.random(len(x)) < rate
    x[mask] = 1 - x[mask]
    return x


# ---------------------------------------------------------------------------
# 权重向量
# ---------------------------------------------------------------------------
def weight_vectors(n, m=2):
    """生成 n 个归一化均匀分布权重向量（simplex lattice，M=2）。

    与 MOEA/D [80] 一致：w_i = (i/(n-1), 1 - i/(n-1))，含边界向量 (1,0)/(0,1)。
    """
    if m == 2:
        h = n - 1
        w = np.zeros((n, 2))
        w[:, 0] = np.arange(n) / h
        w[:, 1] = 1.0 - w[:, 0]
        return w
    # 通用 M>2 情形（本实验 M=2，不调用；保留以备扩展）
    from itertools import combinations_with_replacement
    h = n - 1
    w = []
    for combo in combinations_with_replacement(range(h + 1), m - 1):
        pass
    raise NotImplementedError("本实验仅需 M=2 权重向量")
