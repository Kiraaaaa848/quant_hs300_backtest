# -*- coding: utf-8 -*-
"""
回测主引擎
==========
逐 bar 推进时间：
1. 第 i 天收盘后用当日及之前的数据生成信号
2. 信号对应的订单在第 i+1 天**开盘价**成交（防未来函数）
3. 第 i 天收盘后记录净值

单只标的上，满仓进、满仓出。组合层为每只股票各创建一个引擎实例，
分配 1/N 资金，互不干扰。
"""

import pandas as pd

from engine.broker import Broker
from engine.order import Order, BUY, SELL


class BacktestEngine:
    """单个标的的回测引擎"""

    def __init__(
        self,
        df: pd.DataFrame,
        strategy,
        initial_cash: float = 100000.0,
        commission_rate: float = 0.0003,
        stamp_duty_rate: float = 0.001,
        min_commission: float = 5.0,
    ):
        self.df = df.copy()
        self.strategy = strategy
        self.broker = Broker(
            initial_cash=initial_cash,
            commission_rate=commission_rate,
            stamp_duty_rate=stamp_duty_rate,
            min_commission=min_commission,
        )
        # 买卖点（成交日, 成交价），供绘图使用
        self.buy_points = []
        self.sell_points = []

    def run(self) -> pd.DataFrame:
        """执行回测，返回每日净值记录"""
        # 1. 生成信号（策略可以是原版双均线，也可以是带因子过滤的版本）
        self.df = self.strategy.generate_signals(self.df)

        n = len(self.df)
        for i in range(n):
            row = self.df.iloc[i]
            dt = self.df.index[i]
            signal = row["signal"]

            # 2. 信号当日收盘产生，次日开盘成交
            if signal != 0 and i < n - 1:
                next_row = self.df.iloc[i + 1]
                next_open = next_row["open"]
                next_dt = self.df.index[i + 1]

                if signal == 1 and self.broker.position.is_empty:
                    # 满仓买入：按可用资金计算股数，向下取整到 100 股整数手
                    max_shares = int(self.broker.cash / next_open)
                    size = (max_shares // 100) * 100
                    if size > 0:
                        order = Order(dt=dt, direction=BUY, size=size)
                        self.broker.submit_order(order, next_open, next_dt)
                        self.buy_points.append((next_dt, next_open))

                elif signal == -1 and not self.broker.position.is_empty:
                    # 清仓卖出
                    size = self.broker.position.size
                    order = Order(dt=dt, direction=SELL, size=size)
                    self.broker.submit_order(order, next_open, next_dt)
                    self.sell_points.append((next_dt, next_open))

            # 3. 记录当日净值
            self.broker.record_daily(dt, row["close"])

        return self.broker.get_daily_df()

    def get_trades(self) -> pd.DataFrame:
        """成交明细"""
        if not self.broker.trades:
            return pd.DataFrame()
        return pd.DataFrame(self.broker.trades)
