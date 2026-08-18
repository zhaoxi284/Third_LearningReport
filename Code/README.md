# MTDEA 复现与对比实验

本目录复现论文 **《A Multi-Task Decomposition-Based Evolutionary Algorithm for Tackling
High-Dimensional Bi-Objective Feature Selection》**（Xu et al., *Mathematics* 2024, 12, 1178）
中的 **MTDEA** 算法，并与经典算法 **NSGA-II**、**MOEA/D**（Zhang & Li 2007）在
双目标特征选择问题上做对比实验。

## 目录结构

```
Code/
  config.py          # 全部可调参数（与论文差异处均以注释标注）
  data.py            # 数据集加载 + 70/30 分层划分
  problem.py         # 双目标特征选择问题（wrapper 式，含 5 折 CV 与缓存）
  operators.py       # 初始化 / 交叉 / 变异 / 权重向量
  metrics.py         # 非支配排序 / 拥挤距离 / HV / MCE / NSF
  mtdea.py           # 复现算法 MTDEA（Algorithm 1~6）
  nsga2.py           # 对比算法 NSGA-II
  moead.py           # 对比算法 MOEA/D（Tchebycheff）
  run_experiment.py  # 实验主入口
../Dataset/          # 9 个数据集（与 VAMT-MOEA 一致）
../Results/          # 结果输出目录
```

## 运行方式

```bash
cd Code
python run_experiment.py --pilot        # 试点（1 数据集 × 2 次 × 300 评估，快速验证）
python run_experiment.py --full         # 全量（默认参数）
python run_experiment.py --n-jobs 8     # 多进程并行加速
```

## 与论文的参数差异（用户确认后修改）

| 参数 | 论文原值 | 本实验 | 原因 |
|---|---|---|---|
| 平台 | PlatEMO (MATLAB) | Python (numpy/sklearn) | 环境无 MATLAB |
| 独立运行次数 | 20 | **10** | 用户要求缩减（实验设计.txt） |
| f2 验证方案 | KNN 10 折 | **5 折** | 用户确认，缩短时间 |
| 分类器 | 仅 KNN(K=5) | **KNN / 决策树 / 随机森林**（三者各自作为包装器） | 用户要求“分类器对比” |
| 评估次数 | 10000（~100 代） | **2000（~20 代）** | 用户确认，缩短时间 |
| 随机森林树数 | 100 | **20** | 用户确认，约 5 倍提速 |
| 数据集 | 20 个 | 7 个（Dataset 目录去掉 ALLAML、Prostata） | 用户决定缩减 |

## 关键实现说明（需要留意的细节）

1. **I-TCH 聚合**（论文 Equation 5）分母为零的权重向量用 `ε=1e-6` 替代，
   沿用其引用的 MOEA/AWA[83] 惯例。
2. **有效交叉**（Algorithm 4 Line 8）“均匀随机选取索引”实现为：仅对两父本
   取值不同的基因位，各自以 0.5 概率交换（参考 DAEA[71]）。
3. **任务 2 的归一化**（Algorithm 5 Line 8）实现为最小-最大归一化
   `(f - Zmin)/(Zmax - Zmin)`，归一化后理想点变为 (0,0)。
4. **分类器随机态**：折划分与分类器 random_state 均由“运行种子”决定，
   保证每次运行内 f2 是确定性函数（可复现）。
5. **空特征子集**：若某解选中 0 个特征，f2 记为 1.0（最大误差）。
7. **折数自适应**：若训练集某类样本数 < 5，则折数降为该类样本数，避免小类别
   导致 StratifiedKFold 报错（本数据集中 GLIOMA 最小类恰为 5，正常用 5 折）。
6. **评估计数**：初始化评估计入总数，与 PlatEMO 一致；缓存仅用于加速，
   不改变计数（终止条件严格为 10000 次评估）。

## 性能指标

- **HV**：双目标超体积，参考点 (1,1)，在最终非支配解集上计算（越大越好）
- **MCE**：最终种群中 f2 最小（并列取 f1 最小）解的分类误差（越小越好）
- **NSF**：该最优解选中的特征个数 = f1 × D（越小越好）
- **time_s**：单次运行耗时（秒）
- **test_error**（补充）：最优特征子集在 30% 测试集上的分类误差

## 参数微调入口

所有参数集中在 `config.py`。常用调整：
- `N_RUNS`（运行次数）、`CV_FOLDS`（折数）、`MAX_EVALS`（评估次数）
- `RF_N_ESTIMATORS`（随机森林树数，减小可提速）
- `MOEAD_T / MOEAD_NR`（MOEA/D 邻域与替换上限）
