# -*- coding: utf-8 -*-
"""
因子有效性检验模块：横截面 Rank IC 与 IC IR
==========================================
与单票时序 IC 的区别：
- 单票时序 IC：用"过去 60 天窗口"在同一只股票上算相关性，衡量的是时间维度的一致性
- **横截面 IC（本模块采用）**：每个交易日 t，把 N 只股票的因子值放在一起排序，
  与该日各股票"未来 5 日收益"排序做 Spearman 相关，衡量的是**同一时点不同股票之间**
  因子能否区分未来涨跌

IC 的经济含义：
- IC > 0：因子值越高的股票，未来 5 日涨得越多
- IC < 0：因子值越高的股票，未来反而跌得越多（因子应反向使用）
- IC IR = IC 序列均值 / IC 序列标准差，衡量预测能力的**稳定性**

⚠️ 统计口径说明：
单日有效股票数少于 MIN_STOCKS 时，该日 IC 记为 NaN（样本太少不可信）。
由于未来 5 日收益在相邻交易日有 4/5 重叠，IC 序列存在自相关，
IR 的绝对值会偏大，不能直接当作显著性检验结果。
"""

import numpy as np
import pandas as pd


def calc_cross_sectional_ic(
    panel: pd.DataFrame,
    factor_col: str,
    min_stocks: int = 20,
) -> pd.Series:
    """
    计算横截面 Rank IC 时间序列

    对每个交易日：
    1. 取出当日所有股票的因子值与未来 5 日收益
    2. 剔除任一为 NaN 的股票
    3. 有效股票数不足 min_stocks 则跳过
    4. 两组值分别排秩，计算秩的 Pearson 相关（即 Spearman 秩相关）

    参数
    ----
    panel : DataFrame
        含 date / code / 因子列 / fwd_ret
    factor_col : str
        因子列名
    min_stocks : int
        单日最少有效股票数

    返回
    ----
    pd.Series
        索引为日期，值为当日 IC
    """
    ic_values = {}

    for dt, g in panel.groupby("date"):
        sub = g[[factor_col, "fwd_ret"]].dropna()
        if len(sub) < min_stocks:
            continue

        x_rank = sub[factor_col].rank()
        y_rank = sub["fwd_ret"].rank()

        # 秩无波动时相关系数无定义
        if x_rank.std() == 0 or y_rank.std() == 0:
            continue

        ic_values[dt] = x_rank.corr(y_rank)

    return pd.Series(ic_values).sort_index()


def calc_ic_stats(ic_series: pd.Series) -> dict:
    """
    IC 序列统计：均值、标准差、IR、IC>0 占比、有效天数

    IC IR = IC 均值 / IC 标准差
    """
    ic = ic_series.dropna()

    if len(ic) == 0:
        return {"IC均值": np.nan, "IC标准差": np.nan, "IC IR": np.nan,
                "IC>0占比": np.nan, "有效天数": 0}

    ic_mean = ic.mean()
    ic_std = ic.std()
    ic_ir = ic_mean / ic_std if ic_std and not np.isnan(ic_std) else np.nan

    return {
        "IC均值": ic_mean,
        "IC标准差": ic_std,
        "IC IR": ic_ir,
        "IC>0占比": (ic > 0).mean(),
        "有效天数": len(ic),
    }


def evaluate_factors_cross_sectional(
    panel: pd.DataFrame,
    factor_map: dict,
    min_stocks: int = 20,
) -> dict:
    """
    对指定因子分别计算横截面 IC 序列与统计量

    参数
    ----
    panel : DataFrame
        含 date / code / 因子列 / fwd_ret
    factor_map : dict
        {显示名: 因子列名}，如 {"量比": "vol_ratio_z", "综合因子": "composite_score"}

    返回
    ----
    dict
        {显示名: {"ic_series": Series, "stats": dict}}
    """
    results = {}
    for name, col in factor_map.items():
        if col not in panel.columns:
            raise ValueError(f"面板缺少因子列 {col}")

        ic_series = calc_cross_sectional_ic(panel, col, min_stocks=min_stocks)
        results[name] = {
            "ic_series": ic_series,
            "stats": calc_ic_stats(ic_series),
        }
    return results


def build_ic_table(
    factor_map: dict,
    train_results: dict,
    test_results: dict,
) -> pd.DataFrame:
    """
    汇总样本内、样本外的 IC 统计量

    表头：因子名 | 样本内IC均值 | 样本内IR | 样本外IC均值 | 样本外IR
    （另附标准差与 IC>0 占比，便于分析稳定性）
    """
    rows = []
    for name in factor_map.keys():
        tr = train_results[name]["stats"]
        te = test_results[name]["stats"]
        rows.append({
            "因子名": name,
            "样本内IC均值": tr["IC均值"],
            "样本内IC标准差": tr["IC标准差"],
            "样本内IR": tr["IC IR"],
            "样本内IC>0占比": tr["IC>0占比"],
            "样本内有效天数": tr["有效天数"],
            "样本外IC均值": te["IC均值"],
            "样本外IC标准差": te["IC标准差"],
            "样本外IR": te["IC IR"],
            "样本外IC>0占比": te["IC>0占比"],
            "样本外有效天数": te["有效天数"],
        })
    return pd.DataFrame(rows)


def format_ic_table(df: pd.DataFrame) -> pd.DataFrame:
    """终端打印用的精简表（保留 3 位小数）"""
    return pd.DataFrame({
        "因子名": df["因子名"],
        "样本内IC均值": df["样本内IC均值"].map(lambda x: f"{x:+.3f}"),
        "样本内IR": df["样本内IR"].map(lambda x: f"{x:+.3f}"),
        "样本外IC均值": df["样本外IC均值"].map(lambda x: f"{x:+.3f}"),
        "样本外IR": df["样本外IR"].map(lambda x: f"{x:+.3f}"),
    })
