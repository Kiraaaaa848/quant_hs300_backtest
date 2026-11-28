# -*- coding: utf-8 -*-
"""
组合层：多只股票等权组合回测
============================
规则（与需求一致）：
1. 总初始资金平均分配给 N 只股票（每只 1/N）
2. 每只股票各自独立运行单票回测引擎：信号次日开盘成交、满仓进出、
   100 股整数手、佣金万三双边 + 卖出千一印花税 + 最低 5 元
3. 日终把 N 个子账户的总资产相加，除以总初始资金，得到等权组合净值
   —— 等价于"每日再平衡的等权组合"，但不需要额外调仓逻辑，
      因为每个子账户只在自己那只票上满仓进出

⚠️ 幸存者偏差：样本取自"当前"沪深300成分股，历史上被调出/退市的股票不在其中，
   组合收益会被系统性高估，仅作课程演示。
"""

import pandas as pd

from engine.backtest import BacktestEngine
from analysis.metrics import calc_metrics


def run_equal_weight_portfolio(
    df_dict: dict,
    strategy_factory,
    initial_cash: float = 100000.0,
    verbose: bool = True,
) -> dict:
    """
    对每只股票独立回测，资金等分

    参数
    ----
    df_dict : dict
        {code: DataFrame(行情)}
    strategy_factory : callable
        无参函数，返回一个策略实例（每只股票都要新建，避免状态共享）
    initial_cash : float
        组合总初始资金

    返回
    ----
    dict
        {code: {"daily": DataFrame, "engine": BacktestEngine, "cash": float}}
    """
    n = len(df_dict)
    per_cash = initial_cash / n

    results = {}
    for i, (code, df) in enumerate(df_dict.items(), start=1):
        strategy = strategy_factory()
        engine = BacktestEngine(df=df, strategy=strategy, initial_cash=per_cash)
        daily = engine.run()
        results[code] = {"daily": daily, "engine": engine, "cash": per_cash}

        if verbose and (i % 10 == 0 or i == n):
            print(f"  逐股回测进度 {i}/{n}")

    return results


def build_portfolio_net_value(results: dict, initial_cash: float) -> pd.Series:
    """
    合成等权组合净值

    做法：取所有子账户共同交易日，把各自的 total_value 逐日相加，
    再除以组合总初始资金。这样组合起点净值恰为 1.0。
    """
    # 共同交易日（所有股票都有数据的日期）
    common_index = None
    for r in results.values():
        idx = r["daily"].index
        common_index = idx if common_index is None else common_index.intersection(idx)

    total_value = pd.Series(0.0, index=common_index)
    for r in results.values():
        total_value = total_value.add(r["daily"].loc[common_index, "total_value"])

    portfolio_net = total_value / initial_cash
    return portfolio_net.sort_index()


def build_per_stock_metrics(
    results: dict,
    split_date: str,
    benchmark_net: pd.Series = None,
) -> pd.DataFrame:
    """
    生成"成分股明细"表：每只股票在样本内、样本外分别的指标

    列：代码 / 样本内(累计收益、年化收益、年化波动率、最大回撤、夏普、信息比率、卡玛) /
        样本外(同上) / 样本内交易次数 / 样本外交易次数

    参数
    ----
    benchmark_net : pd.Series, optional
        沪深300基准净值；传入后每只股票才能计算相对基准的信息比率
    """
    split_ts = pd.to_datetime(split_date)
    rows = []

    for code, r in results.items():
        nv = r["daily"]["net_value"]
        trades = r["engine"].get_trades()

        train_nv = nv[nv.index < split_ts]
        test_nv = nv[nv.index >= split_ts]

        train_bench = None
        test_bench = None
        if benchmark_net is not None:
            train_bench = benchmark_net.reindex(train_nv.index)
            test_bench = benchmark_net.reindex(test_nv.index)

        train_m = calc_metrics(train_nv, train_bench)
        test_m = calc_metrics(test_nv, test_bench)

        if len(trades) > 0:
            trades["date"] = pd.to_datetime(trades["date"])
            n_train_trades = int((trades["date"] < split_ts).sum())
            n_test_trades = int((trades["date"] >= split_ts).sum())
        else:
            n_train_trades = n_test_trades = 0

        rows.append({
            "代码": code,
            "样本内累计收益": train_m["累计收益率"],
            "样本内年化收益": train_m["年化收益率"],
            "样本内年化波动率": train_m["年化波动率"],
            "样本内最大回撤": train_m["最大回撤"],
            "样本内夏普": train_m["夏普比率"],
            "样本内信息比率": train_m["信息比率"],
            "样本内卡玛": train_m["卡玛比率"],
            "样本外累计收益": test_m["累计收益率"],
            "样本外年化收益": test_m["年化收益率"],
            "样本外年化波动率": test_m["年化波动率"],
            "样本外最大回撤": test_m["最大回撤"],
            "样本外夏普": test_m["夏普比率"],
            "样本外信息比率": test_m["信息比率"],
            "样本外卡玛": test_m["卡玛比率"],
            "样本内交易次数": n_train_trades,
            "样本外交易次数": n_test_trades,
        })

    return pd.DataFrame(rows)
