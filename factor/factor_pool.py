# -*- coding: utf-8 -*-
"""
候选因子池（因子选取阶段的输入）
==================================
共 8 个候选因子，统一计算口径：

1. 原始值只用当日及历史窗口计算，不使用未来数据
2. 每个因子先 Winsorize（expanding 窗口 ±3σ 截断），再做 Z-score
   （expanding 均值和标准差，第 t 天只用到第 0~t 天数据）
3. 方向不在这里预设，由因子选取阶段用**样本内 IC 符号**决定
   （负 IC 的因子反向使用），避免用全样本信息定方向

候选因子：
- RSI14        超买超卖
- 价格区间位置  收盘价在近 20 日高低区间的位置
- ATR占比      波动占价格比例
- 量比         成交活跃度
- 20日动量     中期趋势
- 换手率       筹码交换速度
- 乖离率       价格偏离 MA20 的程度
- 20日波动率   已实现波动率
"""

import numpy as np
import pandas as pd

from factor.factor_lib import calc_rsi, calc_atr, winsorize, zscore

# 因子元数据：显示名 -> 标准化列名 / 原始列名 / 经济含义 / 计算口径
FACTOR_META = {
    "RSI14": {
        "col": "rsi14_z",
        "raw": "rsi14",
        "meaning": "超买超卖：RSI 越高代表近期上涨动能强、短期偏超买，越低代表超卖",
        "calc": "14 日 Wilder RSI = 100 - 100/(1 + 平均涨幅/平均跌幅)",
    },
    "价格区间位置": {
        "col": "range_pos_z",
        "raw": "range_pos",
        "meaning": "收盘价在近 20 日高低区间中的相对位置，衡量趋势强弱与突破程度",
        "calc": "(close - min(low,20)) / (max(high,20) - min(low,20))",
    },
    "ATR占比": {
        "col": "atr_ratio_z",
        "raw": "atr_ratio",
        "meaning": "真实波幅占价格的比例，衡量单位价格的波动风险",
        "calc": "ATR14 / close，ATR 为 14 日真实波幅的 Wilder 平滑",
    },
    "量比": {
        "col": "vol_ratio_z",
        "raw": "vol_ratio",
        "meaning": "成交活跃度：当日成交量相对近 20 日均量的放大倍数",
        "calc": "volume / MA20(volume)",
    },
    "20日动量": {
        "col": "mom20_z",
        "raw": "mom20",
        "meaning": "中期动量：近 20 日累计涨跌幅，反映趋势延续性",
        "calc": "close / close.shift(20) - 1",
    },
    "换手率": {
        "col": "turnover_z",
        "raw": "turnover",
        "meaning": "交易活跃度与筹码交换速度，高换手通常伴随关注度和波动上升",
        "calc": "新浪日线 turnover（成交量/流通股本，小数口径）",
    },
    "乖离率": {
        "col": "bias20_z",
        "raw": "bias20",
        "meaning": "价格偏离 20 日均线的程度，衡量短期过热或超跌",
        "calc": "(close - MA20) / MA20",
    },
    "20日波动率": {
        "col": "vol20_z",
        "raw": "vol20",
        "meaning": "已实现波动率，衡量近期收益的不确定性与风险水平",
        "calc": "日收益率 20 日滚动标准差（日频，未年化）",
    },
}

FACTOR_NAMES = list(FACTOR_META.keys())
Z_COLUMNS = [meta["col"] for meta in FACTOR_META.values()]


def compute_candidate_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算 8 个候选因子的原始值、标准化值和综合分数

    参数
    ----
    df : DataFrame
        需含 open/high/low/close/volume/turnover

    返回
    ----
    DataFrame
        在原数据上新增：<原始列>、<标准化列>
    """
    if "turnover" not in df.columns:
        raise ValueError(
            "缺少 turnover 列，无法计算换手率因子；请删除 cache/ 后重新下载数据"
        )

    out = df.copy()
    close = out["close"]

    # 1. 原始因子
    out["rsi14"] = calc_rsi(close, 14)

    low20 = out["low"].rolling(20, min_periods=20).min()
    high20 = out["high"].rolling(20, min_periods=20).max()
    out["range_pos"] = (close - low20) / (high20 - low20).replace(0, np.nan)

    out["atr_ratio"] = calc_atr(out, 14) / close.replace(0, np.nan)

    avg_volume = out["volume"].rolling(20, min_periods=20).mean()
    out["vol_ratio"] = out["volume"] / avg_volume.replace(0, np.nan)

    out["mom20"] = close / close.shift(20) - 1

    out["turnover"] = pd.to_numeric(out["turnover"], errors="coerce")

    ma20 = close.rolling(20, min_periods=20).mean()
    out["bias20"] = (close - ma20) / ma20.replace(0, np.nan)

    out["vol20"] = close.pct_change().rolling(20, min_periods=20).std()

    # 2. 去极值 + 扩张窗口标准化（只用历史数据）
    for meta in FACTOR_META.values():
        out[meta["col"]] = zscore(winsorize(out[meta["raw"]]))

    return out


def compute_composite_score(pool: pd.DataFrame, selected: list) -> pd.Series:
    """
    按“最终因子 + 方向 + 权重”合成综合分数

    参数
    ----
    pool : DataFrame
        compute_candidate_factors 的输出
    selected : list[dict]
        每个元素含 列名 / 方向（+1 或 -1）/ 权重

    返回
    ----
    pd.Series
        综合分数，越高越偏多
    """
    score = pd.Series(0.0, index=pool.index)
    for item in selected:
        score = score.add(
            item["权重"] * item["方向"] * pool[item["列名"]],
            fill_value=0.0,
        )
    return score
