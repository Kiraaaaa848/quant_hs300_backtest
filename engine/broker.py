# -*- coding: utf-8 -*-
"""
撮合引擎（Broker）
==================
职责：
1. 管理现金与持仓
2. 接收订单，按信号次日开盘价撮合成交
3. 计算 A 股真实手续费：买卖双边佣金（万三、最低 5 元）+ 卖出印花税（千一）
4. 逐日记录总资产价值，供净值曲线计算

⚠️ 本模块单只股票为一个独立账户。组合层会给每只股票分配 1/N 资金，
   各自独立满仓进出，日终再把各账户总资产相加得到组合净值。
"""

import pandas as pd

from engine.order import BUY, SELL
from engine.position import Position


class Broker:
    """回测撮合引擎"""

    def __init__(
        self,
        initial_cash: float = 100000.0,
        commission_rate: float = 0.0003,   # 佣金万三（双边）
        stamp_duty_rate: float = 0.001,    # 印花税千一（仅卖出）
        min_commission: float = 5.0,       # 单笔最低佣金 5 元
    ):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.commission_rate = commission_rate
        self.stamp_duty_rate = stamp_duty_rate
        self.min_commission = min_commission

        self.position = Position()
        self.trades = []          # 成交明细
        self.daily_record = []    # 每日资产记录

    def calc_commission(self, amount: float, direction: str) -> float:
        """计算一笔成交的手续费（佣金 + 印花税）"""
        commission = max(amount * self.commission_rate, self.min_commission)
        stamp_duty = amount * self.stamp_duty_rate if direction == SELL else 0.0
        return commission + stamp_duty

    def submit_order(self, order, next_open: float, next_dt):
        """提交订单并按次日开盘价撮合"""
        amount = next_open * order.size
        commission = self.calc_commission(amount, order.direction)
        order.fill(fill_dt=next_dt, price=next_open, commission=commission)

        if order.direction == BUY:
            self.cash -= (amount + commission)
            self.position.update(BUY, order.size, next_open)
        else:
            self.cash += (amount - commission)
            self.position.update(SELL, order.size, next_open)

        self.trades.append({
            "date": next_dt,
            "direction": order.direction,
            "size": order.size,
            "price": next_open,
            "amount": amount,
            "commission": commission,
            "cash_after": self.cash,
            "position_after": self.position.size,
        })
        return order

    def record_daily(self, dt, close_price: float):
        """记录当日现金、持仓市值与总资产"""
        position_value = self.position.market_value(close_price)
        self.daily_record.append({
            "date": dt,
            "cash": self.cash,
            "position_size": self.position.size,
            "position_value": position_value,
            "total_value": self.cash + position_value,
        })

    def get_daily_df(self) -> pd.DataFrame:
        """每日记录转 DataFrame，并计算归一化净值"""
        if not self.daily_record:
            return pd.DataFrame()
        df = pd.DataFrame(self.daily_record)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df["net_value"] = df["total_value"] / self.initial_cash
        return df
