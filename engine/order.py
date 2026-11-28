# -*- coding: utf-8 -*-
"""
订单模块
========
极简订单对象与状态机：CREATED（已创建）→ FILLED（已成交）。
回测仅支持市价单（按信号次日开盘价成交）。
"""

from dataclasses import dataclass
from datetime import datetime

BUY = "BUY"
SELL = "SELL"

CREATED = "CREATED"
FILLED = "FILLED"
CANCELED = "CANCELED"


@dataclass
class Order:
    """订单对象"""
    dt: datetime                 # 下单日（信号产生日）
    direction: str               # BUY / SELL
    size: int                    # 股数
    price: float = 0.0           # 成交价（撮合时填入）
    status: str = CREATED        # 订单状态
    fill_dt: datetime = None     # 实际成交日
    commission: float = 0.0      # 手续费合计

    def fill(self, fill_dt, price: float, commission: float = 0.0):
        """撮合成功，更新订单状态"""
        self.status = FILLED
        self.fill_dt = fill_dt
        self.price = price
        self.commission = commission

    def cancel(self):
        """撤销订单"""
        self.status = CANCELED

    @property
    def is_filled(self) -> bool:
        return self.status == FILLED
