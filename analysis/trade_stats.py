# -*- coding: utf-8 -*-
"""
交易效率统计模块
================
把逐笔成交配对成完整交易，并计算课程指标体系里的 5 个交易效率指标：

1. 胜率       = 盈亏金额 > 0 的笔数 / 平仓总笔数
2. 盈亏比     = 盈利笔平均盈亏金额 / |亏损笔平均盈亏金额|
3. 每笔平均收益(bp) = 单笔盈亏率的均值 × 10000
4. 持仓时间   = 持仓交易日的均值与中位数（交易日序号差）
5. 成交率     = 1.0（回测无委托拒单机制，按「提交即成交」假设）

配对规则：同一只股票按时间顺序，一次 BUY 与其后最近一次 SELL 合为一笔；
策略满仓进满仓出，不存在部分加仓。回测结束仍未卖出的仓位不计入统计，
单独输出为未平仓交易。

单笔盈亏（含双边费用）：
    买入成本 = 买入 amount + 买入 commission
    卖出净额 = 卖出 amount - 卖出 commission
    pnl      = 卖出净额 - 买入成本
    盈亏率    = pnl / 买入成本
"""

import numpy as np
import pandas as pd

from engine.order import BUY, SELL

# 交易明细表字段（中文表头）
TRADE_COLUMNS = [
    "代码", "开仓日", "平仓日", "开仓价", "平仓价", "数量",
    "买入金额", "买入佣金", "卖出金额", "卖出佣金",
    "盈亏金额", "盈亏率", "持仓交易日",
]

# 未平仓交易表字段
OPEN_COLUMNS = ["代码", "开仓日", "开仓价", "数量", "买入金额", "买入佣金", "状态"]

# 指标表新增的列
TRADE_METRIC_COLUMNS = [
    "索提诺比率", "胜率", "盈亏比", "每笔平均收益(bp)",
    "平均持仓交易日", "中位持仓交易日", "成交率",
]


def build_trade_records(results: dict) -> tuple:
    """
    把各子账户的逐笔成交配对成完整交易

    参数
    ----
    results : dict
        run_equal_weight_portfolio 的返回值，含每只股票的 engine 与 daily

    返回
    ----
    (closed, open_trades)
        closed      : 已完成交易的明细 DataFrame（TRADE_COLUMNS）
        open_trades : 回测结束仍未卖出的买入记录（OPEN_COLUMNS）
    """
    closed_rows = []
    open_rows = []

    for code, r in results.items():
        trades = r["engine"].get_trades()
        if len(trades) == 0:
            continue

        trades = trades.copy()
        trades["date"] = pd.to_datetime(trades["date"])
        trades = trades.sort_values("date", kind="stable")

        # 交易日序号表：持仓交易日必须用序号差，不能用日历天差
        calendar_pos = {dt: i for i, dt in enumerate(r["daily"].index)}

        entry = None
        for _, t in trades.iterrows():
            if t["direction"] == BUY:
                entry = t
            elif t["direction"] == SELL and entry is not None:
                buy_cost = float(entry["amount"]) + float(entry["commission"])
                sell_net = float(t["amount"]) - float(t["commission"])
                pnl = sell_net - buy_cost

                entry_pos = calendar_pos.get(entry["date"])
                exit_pos = calendar_pos.get(t["date"])
                if entry_pos is not None and exit_pos is not None:
                    holding_days = int(exit_pos - entry_pos)
                else:
                    holding_days = np.nan

                closed_rows.append({
                    "代码": str(code).zfill(6),
                    "开仓日": entry["date"].strftime("%Y-%m-%d"),
                    "平仓日": t["date"].strftime("%Y-%m-%d"),
                    "开仓价": round(float(entry["price"]), 4),
                    "平仓价": round(float(t["price"]), 4),
                    "数量": int(entry["size"]),
                    "买入金额": round(float(entry["amount"]), 2),
                    "买入佣金": round(float(entry["commission"]), 2),
                    "卖出金额": round(float(t["amount"]), 2),
                    "卖出佣金": round(float(t["commission"]), 2),
                    "盈亏金额": round(pnl, 2),
                    "盈亏率": pnl / buy_cost if buy_cost else np.nan,
                    "持仓交易日": holding_days,
                })
                entry = None

        # 最后一笔买入在回测结束前没有对应卖出
        if entry is not None:
            open_rows.append({
                "代码": str(code).zfill(6),
                "开仓日": entry["date"].strftime("%Y-%m-%d"),
                "开仓价": round(float(entry["price"]), 4),
                "数量": int(entry["size"]),
                "买入金额": round(float(entry["amount"]), 2),
                "买入佣金": round(float(entry["commission"]), 2),
                "状态": "回测结束未平仓",
            })

    closed = pd.DataFrame(closed_rows, columns=TRADE_COLUMNS)
    open_trades = pd.DataFrame(open_rows, columns=OPEN_COLUMNS)
    return closed, open_trades


def calc_trade_efficiency(trades: pd.DataFrame) -> dict:
    """计算一组已平仓交易的 5 个交易效率指标"""
    n = len(trades)
    if n == 0:
        return {
            "交易笔数": 0,
            "胜率": None,
            "亏损笔占比": None,
            "盈亏比": None,
            "每笔平均收益(bp)": None,
            "平均持仓交易日": None,
            "中位持仓交易日": None,
            "成交率": 1.0,
        }

    pnl = trades["盈亏金额"]
    win_mask = pnl > 0
    loss_mask = pnl < 0

    win_avg = float(pnl[win_mask].mean()) if win_mask.any() else None
    loss_avg = float(pnl[loss_mask].mean()) if loss_mask.any() else None
    if win_avg is not None and loss_avg is not None and loss_avg != 0:
        profit_loss_ratio = win_avg / abs(loss_avg)
    else:
        profit_loss_ratio = None

    return {
        "交易笔数": int(n),
        "胜率": float(win_mask.mean()),
        "亏损笔占比": float(loss_mask.mean()),
        "盈亏比": profit_loss_ratio,
        "每笔平均收益(bp)": float(trades["盈亏率"].mean() * 10000),
        "平均持仓交易日": float(trades["持仓交易日"].mean()),
        "中位持仓交易日": float(trades["持仓交易日"].median()),
        "成交率": 1.0,
    }


def calc_segment_trade_stats(trades: pd.DataFrame, split_date: str) -> dict:
    """
    按平仓日切分样本内 / 样本外，分别计算交易效率指标

    平仓日落在哪一段，这笔交易就计入哪一段；全样本包含全部已平仓交易。
    """
    split_ts = pd.to_datetime(split_date)
    if len(trades) == 0:
        empty = calc_trade_efficiency(trades)
        return {"全样本": empty, "样本内": empty, "样本外": empty}

    exit_dates = pd.to_datetime(trades["平仓日"])
    return {
        "全样本": calc_trade_efficiency(trades),
        "样本内": calc_trade_efficiency(trades[exit_dates < split_ts]),
        "样本外": calc_trade_efficiency(trades[exit_dates >= split_ts]),
    }


def attach_trade_metrics(
    df: pd.DataFrame,
    trade_stats: dict,
    sortino_map: dict = None,
) -> pd.DataFrame:
    """
    在指标表末尾追加 7 列（只加列，不改动已有列）

    - 策略行按「阶段」填值；沪深300基准行留空
    - 索提诺比率来自净值口径，由 sortino_map 传入
    - 备注列保持在最后一列
    """
    out = df.copy()
    for col in TRADE_METRIC_COLUMNS:
        # 显式用 object 列，兼容 pandas 3 的 str dtype（成交率要写数值 1.0）
        out[col] = pd.Series([""] * len(out), index=out.index, dtype=object)

    for idx, row in out.iterrows():
        if str(row.get("策略", "")).strip() != "等权组合":
            continue
        seg = str(row.get("阶段", "")).strip()
        stats = trade_stats.get(seg)
        if not stats or stats.get("交易笔数", 0) == 0:
            continue

        if sortino_map is not None and seg in sortino_map:
            value = sortino_map[seg]
            out.at[idx, "索提诺比率"] = (
                "—" if value is None or np.isnan(value) else f"{value:.2f}")
        out.at[idx, "胜率"] = f"{stats['胜率']:.2%}"
        out.at[idx, "盈亏比"] = (
            "—" if stats["盈亏比"] is None else f"{stats['盈亏比']:.2f}")
        out.at[idx, "每笔平均收益(bp)"] = f"{stats['每笔平均收益(bp)']:.2f}"
        out.at[idx, "平均持仓交易日"] = f"{stats['平均持仓交易日']:.1f}"
        out.at[idx, "中位持仓交易日"] = f"{stats['中位持仓交易日']:.1f}"
        out.at[idx, "成交率"] = 1.0

    if "备注" in out.columns:
        cols = [c for c in out.columns if c != "备注"] + ["备注"]
        out = out[cols]
    return out
