# -*- coding: utf-8 -*-
"""
problem.py —— 双目标特征选择问题（wrapper 式）。

目标（论文 Equation 2/3）：
    f1(x) = sum(x) / D              —— 选中特征比例，[0,1]
    f2(x) = 分类错误率               —— 用指定分类器在训练集上的 5 折交叉验证误差

f2 通过缓存（以二进制位串为键）避免对重复解重复评估；评估计数仍按每个
新子代计 1 次，与论文终止条件（目标函数评估次数）一致。
"""

import numpy as np
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from config import (KNN_K, DT_MAX_DEPTH, RF_N_ESTIMATORS, RF_N_JOBS,
                    CV_FOLDS)


def make_classifier(name, seed):
    """构造分类器模板。random_state 固定使 f2 在给定折划分下确定。"""
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=KNN_K)
    if name == "dt":
        return DecisionTreeClassifier(max_depth=DT_MAX_DEPTH, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, random_state=seed, n_jobs=RF_N_JOBS
        )
    raise ValueError(f"未知分类器: {name}")


class Problem:
    """双目标特征选择问题。

    X_train: 训练特征 (n, D)，y_train: 训练标签 (n,)。
    classifier: 分类器名；seed: 用于折划分与分类器随机态的种子（= 运行种子）。
    """

    def __init__(self, X_train, y_train, classifier, seed):
        self.X = X_train
        self.y = y_train
        self.D = X_train.shape[1]
        self.classifier_name = classifier
        self.seed = seed
        self._clf_template = make_classifier(classifier, seed)
        # 折数自适应：若训练集中某类样本数 < CV_FOLDS，则降为该类样本数，
        # 避免 StratifiedKFold 因小类别报错（如 GLIOMA 某类仅 7 样本）。
        min_class = int(np.bincount(self.y).min())
        n_splits = min(CV_FOLDS, min_class)
        if n_splits < 2:
            n_splits = 2
        self._cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        self._cache = {}
        self.eval_count = 0

    # ------------------------------------------------------------------
    def _f2(self, x):
        """x: 一维 0/1 数组。返回分类错误率。"""
        n_sel = int(x.sum())
        if n_sel == 0:
            return 1.0  # 未选特征视为最大误差
        X_sub = self.X[:, x.astype(bool)]
        errs = []
        for tr, va in self._cv.split(X_sub, self.y):
            clf = clone(self._clf_template)
            clf.fit(X_sub[tr], self.y[tr])
            pred = clf.predict(X_sub[va])
            errs.append(np.mean(pred != self.y[va]))
        return float(np.mean(errs))

    # ------------------------------------------------------------------
    def evaluate(self, x):
        """评估单个解 x（0/1 数组），返回 (f1, f2)，并计入一次评估。"""
        key = np.packbits(x.astype(np.uint8)).tobytes()
        self.eval_count += 1
        if key in self._cache:
            return self._cache[key]
        f1 = float(x.sum()) / self.D
        f2 = self._f2(x)
        result = (f1, f2)
        self._cache[key] = result
        return result

    def evaluate_batch(self, X):
        """批量评估 X (n, D)，返回 (f1, f2) 数组。用于初始化。"""
        n = X.shape[0]
        f1 = np.empty(n)
        f2 = np.empty(n)
        for i in range(n):
            f1[i], f2[i] = self.evaluate(X[i])
        return f1, f2
