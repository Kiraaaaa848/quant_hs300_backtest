# -*- coding: utf-8 -*-
"""
数据接入模块（基础层）
======================
职责：
1. 通过 akshare 获取单只 A 股的前复权日线行情
2. 获取沪深 300 指数日线行情，作为买入持有基准
3. 统一清洗成标准 DataFrame（date / open / high / low / close / volume）
4. 按日期切分样本内、样本外
"""

import akshare as ak
import pandas as pd


def _get_exchange_prefix(symbol: str) -> str:
    """
    根据股票代码判断交易所前缀
    - 6 开头 -> 上交所 sh
    - 4/8 开头 -> 北交所 bj
    - 其余（0/3 开头）-> 深交所 sz
    """
    if symbol.startswith("6"):
        return "sh"
    if symbol.startswith(("4", "8")):
        return "bj"
    return "sz"


def fetch_stock_daily(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    获取单只 A 股的前复权日线行情

    参数
    ----
    symbol : str
        6 位股票代码，如 "000001"
    start_date, end_date : str
        日期区间，格式 "YYYYMMDD"

    返回
    ----
    pd.DataFrame
        列：open / high / low / close / volume / amount /
            outstanding_share / turnover（索引为日期）
        已按日期升序排序
    """
    full_symbol = _get_exchange_prefix(symbol) + symbol

    # 新浪数据源，前复权（qfq）
    df = ak.stock_zh_a_daily(
        symbol=full_symbol,
        start_date=start_date,
        end_date=end_date,
        adjust="qfq",
    )

    # 保留回测与因子计算需要的基础字段：
    # amount（成交额）、outstanding_share（流通股本）、turnover（换手率）
    keep = [
        "date", "open", "high", "low", "close", "volume",
        "amount", "outstanding_share", "turnover",
    ]
    df = df[[c for c in keep if c in df.columns]].copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df.set_index("date")
    return df


def fetch_hs300_daily(start_date: str, end_date: str) -> pd.DataFrame:
    """
    获取沪深 300 指数日线行情（作为买入持有基准）

    新浪指数接口返回全部历史数据，这里按日期范围过滤。
    """
    df = ak.stock_zh_index_daily(symbol="sh000300")

    df["date"] = pd.to_datetime(df["date"])
    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date)
    df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)].copy()

    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df = df.sort_values("date").reset_index(drop=True)
    df = df.set_index("date")
    return df


def split_train_test(df: pd.DataFrame, split_date: str):
    """
    按日期把数据切成样本内（训练集）与样本外（测试集）

    split_date 之前为样本内，含该日起为样本外。
    """
    split_ts = pd.to_datetime(split_date)
    train_df = df[df.index < split_ts].copy()
    test_df = df[df.index >= split_ts].copy()
    return train_df, test_df
