# -*- coding: utf-8 -*-
"""
data.py —— 数据集加载与训练/测试划分。

数据集格式：CSV，前 D 列为特征(fea_0...fea_{D-1})，最后一列为标签(label)。
标签可能为 -1/1 或 1/2/3/...，统一编码为 0..C-1 以便 sklearn 处理。
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import DATASET_DIR


def load_dataset(name):
    """加载单个数据集，返回 (X, y, D)。

    X: (n_samples, D) float64
    y: (n_samples,) int64，编码为 0..C-1
    D: 特征维度
    """
    path = DATASET_DIR / f"{name}.csv"
    df = pd.read_csv(path)
    X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y_raw = df.iloc[:, -1].to_numpy()
    y = LabelEncoder().fit_transform(y_raw).astype(np.int64)
    D = X.shape[1]
    return X, y, D


def split_train_test(X, y, test_size, seed):
    """分层划分训练/测试（论文：70/30 stratified split）。"""
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return Xtr, Xte, ytr, yte
