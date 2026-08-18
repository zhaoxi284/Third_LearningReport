# -*- coding: utf-8 -*-
"""
mtdea.py —— 复现论文 MTDEA
《A Multi-Task Decomposition-Based Evolutionary Algorithm for Tackling
  High-Dimensional Bi-Objective Feature Selection》(Mathematics 2024, 12, 1178)

严格按照论文 Algorithm 1~6 实现：
- Algorithm 2/3  初始化：三个子种群，分布轴 [0.25, 0.5, 0.75]
- Algorithm 4    繁殖：随机配对 + 有效交叉 + 逐位变异(1/D)
- Algorithm 5    环境选择：分任务用不同理想点 + 归一化 I-TCH 分解
- Algorithm 6    任务合并：基于 f1 方向覆盖率动态合并到任务 2
"""

import numpy as np

from operators import mtdea_init, valid_crossover, bitwise_mutation, weight_vectors
from config import (MTDEA_TASKS, MTDEA_AXES, MTDEA_SIZES,
                    MTDEA_CROSSOVER_THRESHOLD, I_TCH_EPS)


# ---------------------------------------------------------------------------
# I-TCH 聚合函数（论文 Equation 5）
# ---------------------------------------------------------------------------
def _i_tch(objs, w, z):
    """归一化修正逆 Tchebycheff：g(x|w,z) = max_i |f_i - z_i| / w_i。

    零权重以 I_TCH_EPS 替代（沿用 MOEA/AWA[83] 惯例，避免除零）。
    objs: (n, 2)，w: (2,)，z: (2,)。返回 (n,)。
    """
    w = np.where(w < I_TCH_EPS, I_TCH_EPS, w)
    return np.max(np.abs(objs - z) / w, axis=1)


# ---------------------------------------------------------------------------
# 去重（Algorithm 1 Line 7：移除重复决策向量）
# ---------------------------------------------------------------------------
def _dedup(X, objs):
    """按二进制位串去重，返回 (去重后的 X, objs)。"""
    seen = {}
    keep_idx = []
    for i in range(X.shape[0]):
        key = np.packbits(X[i].astype(np.uint8)).tobytes()
        if key not in seen:
            seen[key] = True
            keep_idx.append(i)
    idx = np.array(keep_idx, dtype=int)
    return X[idx], objs[idx]


# ---------------------------------------------------------------------------
# 环境选择（Algorithm 5）
# ---------------------------------------------------------------------------
def _select(union_X, union_obj, task, K, D):
    """从 union（某任务子种群+后代并集）中选出 K 个解。

    union_obj: (n, 2)，task: 1/2/3，K: 需保留规模，D: 特征维度。
    """
    n = union_obj.shape[0]
    if n == 0:
        return np.empty((0, D), dtype=np.uint8), np.empty((0, 2))
    W = weight_vectors(K, m=2)              # K 个归一化均匀权重向量
    Zmin = union_obj.min(axis=0)            # 最优理想点
    Zmax = union_obj.max(axis=0)            # 最劣理想点

    # 依据任务调整理想点 / 归一化（Algorithm 5 Lines 5-11）
    if task == 1:
        z = np.array([0.0, Zmin[1]])        # f1 置 0 → 偏向少特征
        objs_use = union_obj
    elif task == 2:
        denom = Zmax - Zmin
        denom[denom < I_TCH_EPS] = 1.0      # 防除零
        objs_use = (union_obj - Zmin) / denom   # 归一化
        z = np.zeros(2)                     # 归一化后最小值为 0
    else:  # task == 3
        z = np.array([Zmin[0], 0.0])        # f2 置 0 → 偏向低误差
        objs_use = union_obj

    # 贪心选择：逐个权重向量选最小 I-TCH 的解（Algorithm 5 Lines 12-17）
    remaining = list(range(n))
    selected = []
    for i in range(K):
        if not remaining:
            break
        fit = _i_tch(objs_use[remaining], W[i], z)
        best_local = remaining[int(np.argmin(fit))]
        selected.append(best_local)
        remaining.remove(best_local)

    # 若去重后不足 K，用已选解补齐（保持种群规模 N）
    while len(selected) < K and selected:
        selected.append(selected[0])
    if not selected:
        # 极端情况：无解可返回（理论上不会发生）
        selected = [0]

    sel = np.array(selected, dtype=int)
    return union_X[sel], union_obj[sel]


# ---------------------------------------------------------------------------
# 任务合并（Algorithm 6）
# ---------------------------------------------------------------------------
def _merge(T, Pop_obj, D):
    """基于 f1 方向覆盖率合并任务，返回更新后的 T。"""
    T = T.copy()
    counts = np.rint(Pop_obj[:, 0] * D).astype(int)   # 选中特征数 = f1*D

    def unique_f1(task):
        idx = np.where(T == task)[0]
        return np.unique(counts[idx]) if idx.size else np.array([], dtype=int)

    if np.any(T == 1):  # 任务 1 仍存在
        U2 = unique_f1(2)
        U1 = unique_f1(1)
        if U2.size > 0:
            k = len(np.intersect1d(U1, U2))
            if (k / len(U2)) > 0.5 or k == len(U1):
                T[T == 1] = 2

    if np.any(T == 3):  # 任务 3 仍存在
        U2 = unique_f1(2)
        U3 = unique_f1(3)
        if U2.size > 0:
            k = len(np.intersect1d(U3, U2))
            if (k / len(U2)) > 0.5 or k == len(U3):
                T[T == 3] = 2

    return T


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def optimize(problem, N, max_evals, rng):
    """运行 MTDEA。返回 (最终种群 Pop, 目标值 Pop_obj)。"""
    D = problem.D
    sizes = [int(round(N * s)) for s in MTDEA_SIZES]  # [N/4, N/2, N/4]
    # 修正舍入误差，保证总和为 N
    sizes[-1] = N - sum(sizes[:-1])

    # ---- 初始化（Algorithm 2/3）----
    Pop_parts, T_parts = [], []
    for task, axis, size in zip(MTDEA_TASKS, MTDEA_AXES, sizes):
        Pop_parts.append(mtdea_init(size, D, axis, rng))
        T_parts.append(np.full(size, task, dtype=int))
    Pop = np.vstack(Pop_parts)
    T = np.concatenate(T_parts)
    f1, f2 = problem.evaluate_batch(Pop)
    Pop_obj = np.column_stack([f1, f2])

    mut_rate = 1.0 / D

    # ---- 主循环（Algorithm 1）----
    while problem.eval_count < max_evals:
        # --- 繁殖（Algorithm 4）---
        Off = np.empty_like(Pop)
        T_off = np.empty(N, dtype=int)
        for i in range(N):
            p1 = rng.integers(0, N)
            p2 = rng.integers(0, N)
            if p2 == p1:
                p2 = (p2 + 1) % N
            t1, t2 = T[p1], T[p2]
            T_off[i] = t1                       # 子代任务 = 父本 p1 任务
            if t1 == t2 or rng.random() < MTDEA_CROSSOVER_THRESHOLD:
                off = valid_crossover(Pop[p1], Pop[p2], rng)
            else:
                off = Pop[p1].copy()
            Off[i] = bitwise_mutation(off, mut_rate, rng)
        of1, of2 = problem.evaluate_batch(Off)
        Off_obj = np.column_stack([of1, of2])

        # --- 环境选择（Algorithm 1 Lines 4-10，Algorithm 5）---
        for task in np.unique(T):
            idx_pop = np.where(T == task)[0]
            idx_off = np.where(T_off == task)[0]
            union_X = np.vstack([Pop[idx_pop], Off[idx_off]])
            union_obj = np.vstack([Pop_obj[idx_pop], Off_obj[idx_off]])
            union_X, union_obj = _dedup(union_X, union_obj)
            K = len(idx_pop)
            new_X, new_obj = _select(union_X, union_obj, task, K, D)
            Pop[idx_pop] = new_X
            Pop_obj[idx_pop] = new_obj

        # --- 任务合并（Algorithm 1 Lines 11-13，Algorithm 6）---
        if len(np.unique(T)) > 1:
            T = _merge(T, Pop_obj, D)

    return Pop, Pop_obj
