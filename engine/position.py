# -*- coding: utf-8 -*-
"""
持仓模块
========
记录持股数量与平均成本，提供市值与浮动盈亏计算。
"""

from dataclasses import dataclass


@dataclass
class Position:
    """持仓对象"""
    size: int = 0            # 持股数量
    avg_cost: float = 0.0    # 平均成本价

    def update(self, direction: str, size: int, price: float):
        """按成交方向更新持仓与成本"""
        if direction == "BUY":
            total_cost = self.avg_cost * self.size + price * size
            self.size += size
            self.avg_cost = total_cost / self.size if self.size > 0 else 0.0
        else:
            self.size -= size
            if self.size <= 0:
                self.size = 0
                self.avg_cost = 0.0

    @property
    def is_empty(self) -> bool:
        return self.size <= 0

    def market_value(self, current_price: float) -> float:
        """持仓市值"""
        return self.size * current_price

    def unrealized_pnl(self, current_price: float) -> float:
        """浮动盈亏"""
        if self.is_empty:
            return 0.0
        return (current_price - self.avg_cost) * self.size
