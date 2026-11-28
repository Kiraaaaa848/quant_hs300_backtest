# -*- coding: utf-8 -*-
"""
策略信号模块 —— 双均线策略
============================
- 短期均线上穿长期均线（金叉）→ 买入信号（+1）
- 短期均线下穿长期均线（死叉）→ 卖出信号（-1）
- 其余时间为 0
策略只产出信号，不直接操作资金，执行由回测引擎负责。
"""

import numpy as np
import pandas as pd


class DualMAStrategy:
    """双均线策略"""

    def __init__(self, short_window: int = 5, long_window: int = 20):
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        生成交易信号

        返回的 DataFrame 在原始行情上新增：
        ma_short / ma_long / signal_raw（多头状态）/ signal（+1 买、-1 卖、0 持有）
        """
        out = df.copy()

        out["ma_short"] = out["close"].rolling(window=self.short_window).mean()
        out["ma_long"] = out["close"].rolling(window=self.long_window).mean()

        # 多头状态：短均线在长均线之上为 1
        out["signal_raw"] = np.where(out["ma_short"] > out["ma_long"], 1, 0)

        # diff 检测状态切换：0→1 为金叉(+1)，1→0 为死叉(-1)
        out["signal"] = out["signal_raw"].diff().fillna(0)

        out["position"] = out["signal_raw"]
        return out
