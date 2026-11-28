# -*- coding: utf-8 -*-
"""
因子显著性检验（三种口径）
==========================
回答一个问题：入选因子的 IC 均值，在统计上到底显不显著？

三种口径（都是对“IC 序列均值是否为 0”做检验）：
1. 朴素日频     ：直接用全部交易日 IC，t = mean / (std / √n)
2. 非重叠每5日抽1：每隔 5 个交易日取 1 个 IC，避免 5 日预测收益重叠导致的样本重复
3. Newey-West lag=4：用 HAC 标准误修正残差自相关，lag 取预测期 5 日对应的 4

数据来源
--------
- cache/*.csv          ：前复权日线（与 main.py 完全一致的本地缓存）
- output/因子选取评分表.csv：最终因子名、方向、权重（只读取，不修改）

⚠️ 只读脚本：不写入除 output/因子显著性检验.csv 之外的任何文件，
   不改动因子方向、权重、筛选阈值与回测参数。

运行：python analysis/significance.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from factor.factor_pool import FACTOR_META  # noqa: E402
from factor.ic_analysis import calc_cross_sectional_ic  # noqa: E402
from factor.selection import build_panel  # noqa: E402

CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
SCORE_PATH = os.path.join(OUTPUT_DIR, "因子选取评分表.csv")
OUT_PATH = os.path.join(OUTPUT_DIR, "因子显著性检验.csv")

# 与 main.py 保持一致的样本口径
START_DEADLINE = pd.Timestamp("2018-02-01")
END_DEADLINE = pd.Timestamp("2024-12-01")
MIN_ROWS = 1500
SAMPLE_SIZE = 40
RANK_YEAR = 2018
SPLIT_DATE = "2022-01-01"
IC_HORIZON = 5
IC_MIN_STOCKS = 20
NW_LAGS = 4              # Newey-West 滞后阶数
P_THRESHOLD = 0.1        # 放宽后的显著性门槛


def load_cached_data(cache_dir: str) -> dict:
    """读取 cache/ 下的全部个股日线，按 main.py 的口径过滤"""
    data = {}
    for fname in sorted(os.listdir(cache_dir)):
        if not fname.endswith(".csv"):
            continue
        code = fname[:-4]
        df = pd.read_csv(os.path.join(cache_dir, fname),
                         parse_dates=["date"], index_col="date")
        need = {"open", "high", "low", "close", "volume", "turnover"}
        if not need.issubset(df.columns) or len(df) < MIN_ROWS:
            continue
        if df.index.min() > START_DEADLINE or df.index.max() < END_DEADLINE:
            continue
        data[code] = df.sort_index()
    return data


def select_sample(data: dict, n: int = SAMPLE_SIZE) -> list:
    """按 rank_year 日均成交额选出样本股（与 main.py 的选样规则一致）"""
    rows = []
    for code, df in data.items():
        y = df[df.index.year == RANK_YEAR]
        if len(y) < 60:
            continue
        rows.append({"code": code, "metric": float((y["close"] * y["volume"]).mean())})
    ranking = pd.DataFrame(rows).sort_values("metric", ascending=False)
    return ranking.head(n)["code"].tolist()


def load_selected_factors(path: str) -> list:
    """读取评分表中入选的因子（因子名、方向、权重）"""
    score = pd.read_csv(path)
    picked = score[score["是否入选"] == "是"][["因子名", "方向", "权重"]]
    return picked.to_dict("records")


def naive_ttest(ic: pd.Series) -> dict:
    """朴素日频：全部 IC 做单样本 t 检验"""
    x = ic.dropna().values
    n = len(x)
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))
    t = mean / (std / np.sqrt(n))
    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    return {"IC均值": mean, "IC标准差": std, "有效样本数": n, "t值": t, "p值": p}


def nonoverlap_ttest(ic: pd.Series, step: int = IC_HORIZON) -> dict:
    """非重叠：每隔 step 个交易日抽 1 个 IC，消除 5 日收益重叠"""
    x = ic.dropna().iloc[::step].values
    n = len(x)
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))
    t = mean / (std / np.sqrt(n))
    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    return {"IC均值": mean, "IC标准差": std, "有效样本数": n, "t值": t, "p值": p}


def newey_west_ttest(ic: pd.Series, lags: int = NW_LAGS) -> dict:
    """Newey-West：HAC 标准误（statsmodels），修正 IC 序列自相关"""
    import statsmodels.api as sm

    x = ic.dropna().values
    n = len(x)
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))

    model = sm.OLS(x, np.ones(n)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
    )
    t = float(model.tvalues[0])
    p = float(model.pvalues[0])
    return {"IC均值": mean, "IC标准差": std, "有效样本数": n, "t值": t, "p值": p}


def run():
    print("=" * 84)
    print("  因子显著性检验：朴素日频 / 非重叠每5日抽1 / Newey-West lag=4")
    print("=" * 84)

    data = load_cached_data(CACHE_DIR)
    sample = select_sample(data)
    df_dict = {c: data[c] for c in sample}
    print(f"  缓存股票 {len(data)} 只 → 样本 {len(df_dict)} 只（按 {RANK_YEAR} 年日均成交额）")

    selected = load_selected_factors(SCORE_PATH)
    print("  入选因子：" + "、".join(
        f"{r['因子名']}(方向 {int(r['方向']):+d}, 权重 {float(r['权重']):.4f})"
        for r in selected))

    # 样本内面板（与因子选取阶段同口径）
    split_ts = pd.to_datetime(SPLIT_DATE)
    train_dict = {c: df[df.index < split_ts] for c, df in df_dict.items()}
    panel = build_panel(train_dict, horizon=IC_HORIZON)

    methods = [
        ("朴素日频", naive_ttest),
        (f"非重叠每{IC_HORIZON}日抽1", nonoverlap_ttest),
        (f"Newey-West lag={NW_LAGS}", newey_west_ttest),
    ]

    rows = []
    for item in selected:
        name = item["因子名"]
        col = FACTOR_META[name]["col"]
        ic = calc_cross_sectional_ic(panel, col, min_stocks=IC_MIN_STOCKS)
        for label, func in methods:
            r = func(ic)
            rows.append({
                "因子": name,
                "口径": label,
                "IC均值": r["IC均值"],
                "IC标准差": r["IC标准差"],
                "有效样本数": r["有效样本数"],
                "t值": r["t值"],
                "p值": r["p值"],
                "是否p<0.1": "是" if r["p值"] < P_THRESHOLD else "否",
            })

    result = pd.DataFrame(rows)
    result.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    show = result.copy()
    show["IC均值"] = show["IC均值"].map(lambda x: f"{x:+.4f}")
    show["IC标准差"] = show["IC标准差"].map(lambda x: f"{x:.4f}")
    show["t值"] = show["t值"].map(lambda x: f"{x:+.2f}")
    show["p值"] = show["p值"].map(lambda x: f"{x:.3f}")
    print("\n" + "-" * 84)
    print(show.to_string(index=False))
    print("-" * 84)
    print(f"  显著性门槛：p < {P_THRESHOLD}")
    print(f"  三种口径下 p 全部大于 {P_THRESHOLD}："
          f"{'是' if (result['p值'] >= P_THRESHOLD).all() else '否'}")
    print(f"\n  已保存：{OUT_PATH}")
    print("=" * 84)


if __name__ == "__main__":
    run()
