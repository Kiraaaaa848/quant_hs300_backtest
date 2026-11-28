# -*- coding: utf-8 -*-
"""
多因子计算与预处理模块
======================
1. 计算 4 个原始因子：RSI14、ATR、20 日量比、价格相对 MA20 位置
2. 去极值（Winsorize）+ Z-score 时序标准化
3. 按权重合成综合因子分数

方向约定（综合分数越高 = 越利多）：
- RSI14       : 正向（动量强）
- ATR         : 反向（波动大 → 压低分数）
- 20 日量比   : 正向（放量）
- 价格相对MA20: 正向（站上均线）

防未来函数：所有标准化统计量都用 expanding 扩张窗口，第 t 天只用第 0~t 天数据。
"""

import numpy as np
import pandas as pd

# 因子权重：RSI 30% / ATR 25% / 量比 25% / 价格位置 20%
DEFAULT_WEIGHTS = {
    "RSI14": 0.30,
    "ATR": 0.25,
    "VOL_RATIO": 0.25,
    "PRICE_POS": 0.20,
}

# 因子方向：+1 表示值越大越利多，-1 表示值越大越利空
FACTOR_SIGNS = {
    "RSI14": 1,
    "ATR": -1,
    "VOL_RATIO": 1,
    "PRICE_POS": 1,
}


def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI（相对强弱指标），Wilder 平滑"""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    # 只涨不跌 → RSI=100；完全不动 → RSI=50
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return rsi


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR（平均真实波幅）"""
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def calc_vol_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """20 日量比 = 当日成交量 / 过去 20 日均量"""
    avg_volume = volume.rolling(window=window, min_periods=window).mean()
    return volume / avg_volume.replace(0, np.nan)


def calc_price_position(close: pd.Series, window: int = 20) -> pd.Series:
    """价格相对 MA20 位置 = (收盘价 - MA20) / MA20"""
    ma = close.rolling(window=window, min_periods=window).mean()
    return (close - ma) / ma.replace(0, np.nan)


def winsorize(series: pd.Series, n_sigma: float = 3.0, min_periods: int = 20) -> pd.Series:
    """
    去极值：把超过 均值±3σ 的值截断到边界

    量比、ATR 存在厚尾，极端值会主导标准化结果，先截断更稳健。
    均值/标准差使用 expanding 窗口，避免未来信息。
    """
    mu = series.expanding(min_periods=min_periods).mean()
    sd = series.expanding(min_periods=min_periods).std()
    return series.clip(lower=mu - n_sigma * sd, upper=mu + n_sigma * sd)


def zscore(series: pd.Series, min_periods: int = 20) -> pd.Series:
    """Z-score 时序标准化（expanding 窗口，逐日只用历史数据）"""
    mu = series.expanding(min_periods=min_periods).mean()
    sd = series.expanding(min_periods=min_periods).std()
    return (series - mu) / sd.replace(0, np.nan)


def compute_factors(df: pd.DataFrame, weights: dict = None) -> pd.DataFrame:
    """
    计算全部因子并合成综合分数

    参数
    ----
    df : DataFrame，需含 open/high/low/close/volume
    weights : dict，默认 DEFAULT_WEIGHTS

    返回
    ----
    DataFrame 在原数据上新增：
    rsi_raw / atr_raw / vol_ratio_raw / price_pos_raw（原始值）
    rsi_z / atr_z / vol_ratio_z / price_pos_z（标准化值）
    composite_score（综合分数）
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    out = df.copy()

    # 1. 原始因子
    out["rsi_raw"] = calc_rsi(out["close"], 14)
    out["atr_raw"] = calc_atr(out, 14)
    out["vol_ratio_raw"] = calc_vol_ratio(out["volume"], 20)
    out["price_pos_raw"] = calc_price_position(out["close"], 20)

    # 2. 去极值 + 标准化
    out["rsi_z"] = zscore(winsorize(out["rsi_raw"]))
    out["atr_z"] = zscore(winsorize(out["atr_raw"]))
    out["vol_ratio_z"] = zscore(winsorize(out["vol_ratio_raw"]))
    out["price_pos_z"] = zscore(winsorize(out["price_pos_raw"]))

    # 3. 加权合成（ATR 方向为 -1）
    out["composite_score"] = (
        weights["RSI14"] * FACTOR_SIGNS["RSI14"] * out["rsi_z"]
        + weights["ATR"] * FACTOR_SIGNS["ATR"] * out["atr_z"]
        + weights["VOL_RATIO"] * FACTOR_SIGNS["VOL_RATIO"] * out["vol_ratio_z"]
        + weights["PRICE_POS"] * FACTOR_SIGNS["PRICE_POS"] * out["price_pos_z"]
    )
    return out
