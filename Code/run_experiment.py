# -*- coding: utf-8 -*-
"""
run_experiment.py —— 实验主入口

用法（在 Code/ 目录下执行）：

    python run_experiment.py --pilot                     # 试点：小规模验证
    python run_experiment.py --full                      # 全量：默认参数
    python run_experiment.py --datasets Colon GLIOMA --runs 3 --evals 500

输出：
    Results/metrics_<tag>.csv     每个 (算法, 分类器, 数据集, 运行) 的指标
    Results/summary_<tag>.csv     按 (算法, 分类器, 数据集) 汇总的均值±标准差
"""

import argparse
import time
import warnings

import numpy as np
import pandas as pd

import config
import data as data_mod
from problem import Problem, make_classifier
from metrics import hv2d, mce_nsf, non_dominated_mask

import mtdea
import nsga2
import moead

warnings.filterwarnings("ignore")

ALGO_MAP = {
    "MTDEA": mtdea.optimize,
    "NSGA2": nsga2.optimize,
    "MOEAD": moead.optimize,
}


def _best_solution_mask(Pop, Pop_obj, D):
    """返回最优解（f2 最小，并列取 f1 最小）对应的 0/1 掩码。"""
    f2 = Pop_obj[:, 1]
    best = np.where(f2 == f2.min())[0]
    best = best[np.argmin(Pop_obj[best, 0])]
    return Pop[best].astype(bool)


def _test_error(Pop, Pop_obj, D, Xtr, ytr, Xte, yte, clf_name, seed):
    """在测试集上评估最优特征子集的分类误差（补充指标，非论文主指标）。"""
    mask = _best_solution_mask(Pop, Pop_obj, D)
    clf = make_classifier(clf_name, seed)
    clf.fit(Xtr[:, mask], ytr)
    pred = clf.predict(Xte[:, mask])
    return float(np.mean(pred != yte))


def run_single(algo_name, clf_name, dataset_name, run_seed, max_evals, pop_size):
    """运行一次实验（某算法 × 某分类器 × 某数据集 × 某种子），返回指标字典。"""
    X, y, D = data_mod.load_dataset(dataset_name)
    Xtr, Xte, ytr, yte = data_mod.split_train_test(X, y, config.TEST_SIZE, run_seed)

    problem = Problem(Xtr, ytr, clf_name, run_seed)
    rng = np.random.default_rng(run_seed)

    t0 = time.time()
    optimize = ALGO_MAP[algo_name]
    Pop, Pop_obj = optimize(problem, pop_size, max_evals, rng)
    elapsed = time.time() - t0

    hv = hv2d(Pop_obj, config.HV_REF)
    mce, nsf = mce_nsf(Pop_obj, D)
    test_err = _test_error(Pop, Pop_obj, D, Xtr, ytr, Xte, yte, clf_name, run_seed)

    return {
        "algorithm": algo_name,
        "classifier": clf_name,
        "dataset": dataset_name,
        "run": run_seed,
        "hv": hv,
        "mce": mce,
        "nsf": nsf,
        "time_s": elapsed,
        "test_error": test_err,
    }


def run_batch(datasets, runs, algorithms, classifiers, max_evals, pop_size, n_jobs,
              checkpoint_path=None):
    """跑一批实验，返回 DataFrame。n_jobs>1 时用进程池并行。

    每完成 10 个任务将已得结果增量写入 checkpoint_path，避免长时间运行中途
    崩溃丢失全部结果。
    """
    tasks = [
        (algo, clf, ds, seed)
        for ds in datasets
        for clf in classifiers
        for algo in algorithms
        for seed in runs
    ]
    results = []

    def _save():
        if checkpoint_path is not None and results:
            pd.DataFrame(results).to_csv(checkpoint_path, index=False)

    if n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = {ex.submit(run_single, a, c, d, s, max_evals, pop_size): (a, c, d, s)
                       for (a, c, d, s) in tasks}
            done = 0
            for f in as_completed(futures):
                results.append(f.result())
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    print(f"  进度: {done}/{len(tasks)} 完成", flush=True)
                    _save()
    else:
        for idx, (a, c, d, s) in enumerate(tasks, 1):
            results.append(run_single(a, c, d, s, max_evals, pop_size))
            print(f"  进度: {idx}/{len(tasks)} 完成", flush=True)
            if idx % 10 == 0 or idx == len(tasks):
                _save()
    _save()
    return pd.DataFrame(results)


def summarize(df):
    """按 (algorithm, classifier, dataset) 汇总均值±标准差。"""
    g = df.groupby(["algorithm", "classifier", "dataset"], sort=False)
    mean = g[["hv", "mce", "nsf", "time_s", "test_error"]].mean()
    std = g[["hv", "mce", "nsf", "time_s", "test_error"]].std()
    out = mean.rename(columns=lambda c: f"{c}_mean").join(
        std.rename(columns=lambda c: f"{c}_std")
    )
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="小规模试点")
    ap.add_argument("--full", action="store_true", help="全量运行")
    ap.add_argument("--datasets", nargs="*", default=None, help="数据集列表")
    ap.add_argument("--algorithms", nargs="*", default=None)
    ap.add_argument("--classifiers", nargs="*", default=None)
    ap.add_argument("--runs", type=int, default=None, help="运行次数（种子 1..runs）")
    ap.add_argument("--evals", type=int, default=None, help="目标函数评估次数")
    ap.add_argument("--pop", type=int, default=None, help="种群规模")
    ap.add_argument("--n-jobs", type=int, default=1, help="进程并行数")
    args = ap.parse_args()

    if args.pilot:
        datasets = args.datasets or ["Colon"]
        runs = list(range(1, (args.runs or 2) + 1))
        algorithms = args.algorithms or ["MTDEA", "NSGA2", "MOEAD"]
        classifiers = args.classifiers or ["knn", "dt", "rf"]
        max_evals = args.evals or 300
        pop_size = args.pop or config.POP_SIZE
        tag = "pilot"
    elif args.full:
        datasets = args.datasets or config.DATASETS
        runs = list(range(1, (args.runs or config.N_RUNS) + 1))
        algorithms = args.algorithms or config.ALGORITHMS
        classifiers = args.classifiers or config.CLASSIFIERS
        max_evals = args.evals or config.MAX_EVALS
        pop_size = args.pop or config.POP_SIZE
        tag = "full"
    else:
        datasets = args.datasets or config.DATASETS
        runs = list(range(1, (args.runs or config.N_RUNS) + 1))
        algorithms = args.algorithms or config.ALGORITHMS
        classifiers = args.classifiers or config.CLASSIFIERS
        max_evals = args.evals or config.MAX_EVALS
        pop_size = args.pop or config.POP_SIZE
        tag = "custom"

    print(f"=== 实验配置 ===\n"
          f"数据集: {datasets}\n算法: {algorithms}\n分类器: {classifiers}\n"
          f"运行次数: {len(runs)} (种子 {runs[0]}..{runs[-1]})\n"
          f"种群: {pop_size}  评估次数: {max_evals}  并行: {args.n_jobs}\n")

    metrics_path = config.RESULT_DIR / f"metrics_{tag}.csv"
    summary_path = config.RESULT_DIR / f"summary_{tag}.csv"

    t0 = time.time()
    df = run_batch(datasets, runs, algorithms, classifiers, max_evals, pop_size,
                   args.n_jobs, checkpoint_path=metrics_path)
    total = time.time() - t0

    df.to_csv(metrics_path, index=False)
    summarize(df).to_csv(summary_path, index=False)

    print(f"\n=== 完成，总耗时 {total:.1f} s ===")
    print(f"明细: {metrics_path}")
    print(f"汇总: {summary_path}\n")

    # 打印汇总表
    summ = summarize(df)
    with pd.option_context("display.max_rows", None, "display.width", 200,
                           "display.float_format", lambda v: f"{v:.4f}"):
        print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
