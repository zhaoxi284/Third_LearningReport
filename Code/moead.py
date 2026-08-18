# -*- coding: utf-8 -*-
"""
moead.py —— 经典 MOEA/D（Zhang & Li 2007，对比算法，Tchebycheff 分解）

二进制编码特征选择版本：
- 传统初始化（0/1 均匀随机，p=0.5）
- 均匀权重向量（simplex lattice，N=100，M=2）
- 邻域大小 T、交配限制概率 delta、限制替换 nr
- Tchebycheff 聚合：g(x|w,z) = max_i w_i * |f_i - z_i|（乘法形式，原文 Equation）
- 单点交叉 + 逐位变异(1/D)
"""

import numpy as np

from operators import random_init, single_point_crossover, bitwise_mutation, weight_vectors
from config import MOEAD_T, MOEAD_DELTA, MOEAD_NR


def _tch(objs, w, z):
    """Tchebycheff 聚合（乘法形式）。objs: (n,2) 或 (2,)，w: (2,)，z: (2,)。"""
    return np.max(w * np.abs(objs - z), axis=-1)


def optimize(problem, N, max_evals, rng):
    """运行 MOEA/D。返回 (最终种群 Pop, 目标值 Pop_obj)。"""
    D = problem.D
    W = weight_vectors(N, m=2)               # N 个权重向量

    # 邻域：每个权重向量的 T 个最近邻（欧氏距离，含自身）
    dist = np.sum((W[:, None, :] - W[None, :, :]) ** 2, axis=2)
    B = np.argsort(dist, axis=1)[:, :MOEAD_T]

    Pop = random_init(N, D, rng)
    f1, f2 = problem.evaluate_batch(Pop)
    Pop_obj = np.column_stack([f1, f2])
    z = Pop_obj.min(axis=0)                  # 理想点
    mut_rate = 1.0 / D

    while problem.eval_count < max_evals:
        order = rng.permutation(N)
        for i in order:
            if problem.eval_count >= max_evals:
                break
            # 从邻域（概率 delta）或全体中选两个父本
            if rng.random() < MOEAD_DELTA:
                k, l = B[i, rng.integers(0, MOEAD_T)], B[i, rng.integers(0, MOEAD_T)]
            else:
                k, l = rng.integers(0, N), rng.integers(0, N)

            o1, o2 = single_point_crossover(Pop[k], Pop[l], rng)
            off = bitwise_mutation(o1, mut_rate, rng)
            of1, of2 = problem.evaluate(off)
            off_obj = np.array([of1, of2])

            # 更新理想点
            z = np.minimum(z, off_obj)

            # 更新邻居（限制替换 nr 个）
            c = 0
            for j in B[i]:
                if _tch(off_obj, W[j], z) <= _tch(Pop_obj[j], W[j], z):
                    Pop[j] = off
                    Pop_obj[j] = off_obj
                    c += 1
                    if c >= MOEAD_NR:
                        break

    return Pop, Pop_obj
