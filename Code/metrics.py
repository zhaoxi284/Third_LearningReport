# -*- coding: utf-8 -*-
"""
metrics.py —— 性能指标计算。

- 非支配排序 / 支配判定
- 拥挤距离（NSGA-II）
- 超体积 HV（双目标，参考点 (1,1)）
- MCE（最小分类误差）与 NSF（特征选择数）
"""

import numpy as np


def dominates(a, b):
    """a 是否支配 b（均为最小化）。a 支配 b：a<=b 全成立且至少一个严格 <。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.all(a <= b) and np.any(a < b)


def non_dominated_mask(objs):
    """返回非支配解的下标（最小化）。objs: (n, m)。"""
    objs = np.asarray(objs, dtype=float)
    n = objs.shape[0]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        for j in range(n):
            if i != j and mask[j] and dominates(objs[j], objs[i]):
                mask[i] = False
                break
    return mask


def fast_non_dominated_sort(objs):
    """快速非支配排序（NSGA-II）。返回按前沿分组的行下标列表。"""
    objs = np.asarray(objs, dtype=float)
    n = objs.shape[0]
    S = [[] for _ in range(n)]      # 被 i 支配的集合
    n_p = np.zeros(n, dtype=int)    # 支配 i 的个数
    fronts = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(objs[i], objs[j]):
                S[i].append(j)
            elif dominates(objs[j], objs[i]):
                n_p[i] += 1
        if n_p[i] == 0:
            fronts[0].append(i)

    k = 0
    while len(fronts[k]) > 0:
        next_front = []
        for i in fronts[k]:
            for j in S[i]:
                n_p[j] -= 1
                if n_p[j] == 0:
                    next_front.append(j)
        k += 1
        fronts.append(next_front)
    # 去掉末尾空列表
    while fronts and len(fronts[-1]) == 0:
        fronts.pop()
    return fronts


def crowding_distance(objs, front):
    """计算某一前沿内个体的拥挤距离。front: 行下标列表。"""
    objs = np.asarray(objs, dtype=float)
    m = objs.shape[1]
    f = np.asarray(front, dtype=int)
    dist = np.zeros(len(f))
    if len(f) <= 2:
        dist[:] = np.inf
        return dist
    for dim in range(m):
        order = np.argsort(objs[f, dim])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        fmin = objs[f[order[0]], dim]
        fmax = objs[f[order[-1]], dim]
        if fmax - fmin > 0:
            for k in range(1, len(f) - 1):
                dist[order[k]] += (objs[f[order[k + 1]], dim] - objs[f[order[k - 1]], dim]) / (fmax - fmin)
    return dist


def hv2d(objs, ref=(1.0, 1.0)):
    """双目标超体积（最小化），参考点 ref=(1,1)。

    算法：取非支配解，按 f1 升序，逐点累加 (next_f1 - f1_i) * (ref_f2 - f2_i)。
    """
    objs = np.asarray(objs, dtype=float)
    r1, r2 = ref
    # 仅保留在参考点内的解（f1<r1 且 f2<r2）
    keep = (objs[:, 0] < r1) & (objs[:, 1] < r2)
    pts = objs[keep]
    if pts.shape[0] == 0:
        return 0.0
    # 非支配过滤
    nd = pts[non_dominated_mask(pts)]
    if nd.shape[0] == 0:
        return 0.0
    # 按 f1 升序（f2 次排序消除重复）
    nd = nd[np.lexsort((nd[:, 1], nd[:, 0]))]
    hv = 0.0
    f1 = nd[:, 0]
    f2 = nd[:, 1]
    # 依次累加：区间 [f1_i, f1_{i+1}) 由第 i 个点（f2 最小者）支配
    for i in range(len(f1)):
        f1_next = f1[i + 1] if i + 1 < len(f1) else r1
        hv += (f1_next - f1[i]) * (r2 - f2[i])
    return float(max(hv, 0.0))


def mce_nsf(objs, D):
    """从最终种群提取 MCE 与 NSF（论文 4.3 节）。

    最优解 = f2（分类误差）最小的解；若有并列，取 f1（特征比例）最小者。
    返回 (mce, nsf)，其中 nsf = f1 * D 为选中特征个数。
    """
    objs = np.asarray(objs, dtype=float)
    f2 = objs[:, 1]
    best = np.where(f2 == f2.min())[0]
    # 并列时取 f1 最小
    best = best[np.argmin(objs[best, 0])]
    mce = float(objs[best, 1])
    nsf = int(round(objs[best, 0] * D))
    return mce, nsf
