# -*- coding: utf-8 -*-
"""
绩效指标计算模块
================
按课程"组合绩效评估指标体系"统一计算 6 个核心指标：

1. 年化收益率   = (期末净值/期初净值)^(252/N) - 1
2. 年化波动率   = 日收益率标准差 × √252
3. 夏普比率     = (年化收益率 - 无风险利率) / 年化波动率
4. 最大回撤     = max(1 - 日净值/历史最高净值)
5. 信息比率     = 年化超额收益 / 年化跟踪误差
   - 超额日收益 = 策略日收益 - 沪深300日收益
   - 年化超额收益 = 超额日收益均值 × 252
   - 年化跟踪误差 = 超额日收益标准差 × √252
6. 卡玛比率     = 年化收益率 / 最大回撤
7. 索提诺比率   = (年化收益率 - 无风险利率) / 下行年化波动

另保留累计收益率与"策略累计收益 - 基准累计收益"的超额收益，供表格展示。
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252   # A 股年交易日
RISK_FREE_RATE = 0.02         # 无风险利率（年化 2%）


def calc_cumulative_return(net_value: pd.Series) -> float:
    """累计收益率 = 期末净值 / 期初净值 - 1"""
    if len(net_value) == 0:
        return 0.0
    return net_value.iloc[-1] / net_value.iloc[0] - 1.0


def calc_annualized_return(net_value: pd.Series) -> float:
    """年化收益率 = (期末/期初)^(252/N) - 1"""
    if len(net_value) < 2:
        return 0.0
    total_return = net_value.iloc[-1] / net_value.iloc[0]
    if total_return <= 0:
        return -1.0
    return float(total_return ** (TRADING_DAYS_PER_YEAR / len(net_value)) - 1.0)


def calc_annualized_volatility(net_value: pd.Series) -> float:
    """年化波动率 = 日收益率标准差 × √252"""
    if len(net_value) < 2:
        return 0.0
    daily_returns = net_value.pct_change().dropna()
    if len(daily_returns) < 2 or daily_returns.std() == 0:
        return 0.0
    return float(daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def calc_max_drawdown(net_value: pd.Series) -> float:
    """最大回撤 = max(1 - 日净值/历史最高净值)，返回正数"""
    if len(net_value) == 0:
        return 0.0
    peak = net_value.cummax()
    drawdown = 1.0 - net_value / peak
    return float(drawdown.max())


def calc_sharpe_ratio(
    net_value: pd.Series,
    annualized_return: float = None,
    annualized_volatility: float = None,
) -> float:
    """夏普比率 = (年化收益率 - 无风险利率) / 年化波动率"""
    if annualized_return is None:
        annualized_return = calc_annualized_return(net_value)
    if annualized_volatility is None:
        annualized_volatility = calc_annualized_volatility(net_value)

    if annualized_volatility == 0:
        return 0.0
    return float((annualized_return - RISK_FREE_RATE) / annualized_volatility)


def calc_sortino_ratio(
    net_value: pd.Series,
    annualized_return: float = None,
) -> float:
    """
    索提诺比率 = (年化收益率 - 无风险利率) / 下行年化波动

    下行波动：只取日收益率 < 0 的样本，求标准差后 × √252；
    与夏普的区别仅在于分母只惩罚下行波动。下行波动为 0 时返回 0.0。
    """
    if annualized_return is None:
        annualized_return = calc_annualized_return(net_value)

    if len(net_value) < 2:
        return 0.0

    daily_returns = net_value.pct_change().dropna()
    downside_returns = daily_returns[daily_returns < 0]
    if len(downside_returns) < 2:
        return 0.0

    downside_volatility = downside_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    if downside_volatility == 0 or np.isnan(downside_volatility):
        return 0.0
    return float((annualized_return - RISK_FREE_RATE) / downside_volatility)


def calc_information_ratio(
    strategy_net: pd.Series,
    benchmark_net: pd.Series,
) -> float:
    """
    信息比率 = 年化超额收益 / 年化跟踪误差

    超额日收益 = 策略日收益 - 基准日收益
    年化超额收益 = 超额日收益均值 × 252
    年化跟踪误差 = 超额日收益标准差 × √252
    """
    if benchmark_net is None or len(strategy_net) < 2 or len(benchmark_net) < 2:
        return np.nan

    # 对齐日期（避免不同交易日历造成错位）
    pair = pd.concat([strategy_net, benchmark_net], axis=1, join="inner").dropna()
    if len(pair) < 2:
        return np.nan

    daily_returns = pair.pct_change().dropna()
    if len(daily_returns) < 2:
        return np.nan

    excess_daily = daily_returns.iloc[:, 0] - daily_returns.iloc[:, 1]
    tracking_error = excess_daily.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    if tracking_error == 0:
        return 0.0

    annualized_excess = excess_daily.mean() * TRADING_DAYS_PER_YEAR
    return float(annualized_excess / tracking_error)


def calc_calmar_ratio(
    net_value: pd.Series,
    annualized_return: float = None,
    max_drawdown: float = None,
) -> float:
    """卡玛比率 = 年化收益率 / 最大回撤"""
    if annualized_return is None:
        annualized_return = calc_annualized_return(net_value)
    if max_drawdown is None:
        max_drawdown = calc_max_drawdown(net_value)

    if max_drawdown == 0:
        return 0.0
    return float(annualized_return / max_drawdown)


def calc_metrics(net_value: pd.Series, benchmark_net: pd.Series = None) -> dict:
    """
    一次性计算全部核心指标

    参数
    ----
    net_value : pd.Series
        策略净值序列
    benchmark_net : pd.Series, optional
        基准净值序列；传入后才能计算信息比率，否则信息比率为 NaN
    """
    annual_ret = calc_annualized_return(net_value)
    annual_vol = calc_annualized_volatility(net_value)
    mdd = calc_max_drawdown(net_value)

    return {
        "累计收益率": calc_cumulative_return(net_value),
        "年化收益率": annual_ret,
        "年化波动率": annual_vol,
        "最大回撤": mdd,
        "夏普比率": calc_sharpe_ratio(net_value, annual_ret, annual_vol),
        "索提诺比率": calc_sortino_ratio(net_value, annual_ret),
        "信息比率": calc_information_ratio(net_value, benchmark_net),
        "卡玛比率": calc_calmar_ratio(net_value, annual_ret, mdd),
    }


def calc_excess_return(strategy_net: pd.Series, benchmark_net: pd.Series) -> float:
    """超额收益 = 策略累计收益率 - 基准累计收益率"""
    return calc_cumulative_return(strategy_net) - calc_cumulative_return(benchmark_net)


def format_percent(x: float) -> str:
    """小数转百分比字符串"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:.2f}%"


def format_ratio(x: float) -> str:
    """比率转两位小数字符串"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.2f}"
