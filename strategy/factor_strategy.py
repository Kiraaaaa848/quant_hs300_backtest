# -*- coding: utf-8 -*-
"""
策略信号模块 —— 双均线 + 多因子过滤
====================================
买入：双均线金叉 且 综合因子分数 >= 阈值
卖出：双均线死叉（不变）

因子集、方向、权重由“因子选取”阶段给出（样本内 IC 定方向，|ICIR| 归一化定权重），
本模块只负责按给定配置合成综合分数，接口与原 DualMAStrategy 一致。
"""

import pandas as pd

from strategy.dual_ma import DualMAStrategy
from factor.factor_pool import compute_candidate_factors, compute_composite_score


class DualMAFactorStrategy:
    """双均线 + 多因子过滤策略"""

    def __init__(
        self,
        short_window: int = 5,
        long_window: int = 20,
        threshold: float = 0.3,
        selected: list = None,
    ):
        self.short_window = short_window
        self.long_window = long_window
        self.threshold = threshold
        self.selected = selected if selected is not None else []
        self.base_strategy = DualMAStrategy(short_window, long_window)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        生成过滤后的交易信号

        在原版结果上新增因子列与 buy_filtered 标记列。
        若没有入选因子（selected 为空），则退化为纯双均线，不做过滤。
        """
        # 1. 原版双均线信号
        out = self.base_strategy.generate_signals(df)

        if not self.selected:
            out["buy_filtered"] = False
            return out

        # 2. 因子计算与综合分数
        pool = compute_candidate_factors(df)
        factor_cols = [item["列名"] for item in self.selected]
        out = out.join(pool[factor_cols])
        out["composite_score"] = compute_composite_score(pool, self.selected)

        # 3. 只过滤买入信号；卖出信号完全保留
        buy_mask = out["signal"] == 1
        score_ok = out["composite_score"] >= self.threshold
        filtered_buy = buy_mask & ~score_ok   # 金叉但分数不达标 → 放弃本次买入

        out.loc[filtered_buy, "signal"] = 0
        out["buy_filtered"] = filtered_buy
        return out
