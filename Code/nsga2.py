# -*- coding: utf-8 -*-
"""
nsga2.py —— 经典 NSGA-II（对比算法）

二进制编码特征选择版本，遵循 PlatEMO 默认算子：
- 传统初始化（0/1 均匀随机，p=0.5）
- 单点交叉（率 1）+ 逐位变异（率 1/D）
- 快速非支配排序 + 拥挤距离，精英保留（2N → N）
"""

import numpy as np

from operators import random_init, single_point_crossover, bitwise_mutation
from metrics import fast_non_dominated_sort, crowding_distance


def _rank_and_crowding(objs):
    """计算种群内每个个体的前沿等级与拥挤距离。"""
    n = objs.shape[0]
    rank = np.zeros(n, dtype=int)
    cd = np.zeros(n)
    fronts = fast_non_dominated_sort(objs)
    for fi, front in enumerate(fronts):
        rank[front] = fi
        cd[front] = crowding_distance(objs, front)
    return rank, cd


def _tournament(a, b, rank, cd):
    """二元锦标赛：先比前沿等级，再比拥挤距离（大者优）。"""
    if rank[a] < rank[b]:
        return a
    if rank[b] < rank[a]:
        return b
    return a if cd[a] >= cd[b] else b


def optimize(problem, N, max_evals, rng):
    """运行 NSGA-II。返回 (最终种群 Pop, 目标值 Pop_obj)。"""
    D = problem.D
    Pop = random_init(N, D, rng)
    f1, f2 = problem.evaluate_batch(Pop)
    Pop_obj = np.column_stack([f1, f2])
    mut_rate = 1.0 / D

    while problem.eval_count < max_evals:
        # ---- 繁殖：锦标赛选择 + 单点交叉 + 变异，产生 N 个子代 ----
        rank, cd = _rank_and_crowding(Pop_obj)
        Off = np.empty_like(Pop)
        for i in range(N):
            a = _tournament(rng.integers(0, N), rng.integers(0, N), rank, cd)
            b = _tournament(rng.integers(0, N), rng.integers(0, N), rank, cd)
            o1, o2 = single_point_crossover(Pop[a], Pop[b], rng)
            Off[i] = bitwise_mutation(o1, mut_rate, rng)
        of1, of2 = problem.evaluate_batch(Off)
        Off_obj = np.column_stack([of1, of2])

        # ---- 环境选择：2N → N（非支配排序 + 拥挤距离）----
        comb = np.vstack([Pop, Off])
        comb_obj = np.vstack([Pop_obj, Off_obj])
        fronts = fast_non_dominated_sort(comb_obj)

        next_idx = []
        for front in fronts:
            front = np.asarray(front, dtype=int)
            if len(next_idx) + len(front) <= N:
                next_idx.extend(front.tolist())
            else:
                # 最后一个前沿需按拥挤距离截断
                cd = crowding_distance(comb_obj, front)
                order = front[np.argsort(-cd)]
                next_idx.extend(order[: N - len(next_idx)].tolist())
                break
        next_idx = np.array(next_idx, dtype=int)
        Pop = comb[next_idx]
        Pop_obj = comb_obj[next_idx]

    return Pop, Pop_obj
