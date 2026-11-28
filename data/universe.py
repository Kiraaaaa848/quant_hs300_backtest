# -*- coding: utf-8 -*-
"""
成分股获取与样本选样模块
========================
职责：
1. 拉取沪深 300 当前成分股名单（akshare）
2. 批量下载成分股的前复权日线（带本地缓存，避免重复请求）
3. 按流动性（2018 年平均成交额）或市值排序，选出 SAMPLE_SIZE 只样本股

⚠️ 重要声明（幸存者偏差）：
本模块使用的是**当前时点（最新）的沪深300成分股名单**，用它近似"2018-2024 年
历史成分股"。历史上被调出指数、退市或被并购的股票不在名单内，因此样本天然
偏向"活下来且仍是大盘股"的公司，会高估策略表现。这是幸存者偏差（Survivorship
Bias），本项目的结论只能作为课程演示，不能用于真实投资决策。

若要做无偏检验，必须使用"历史时点成分股"（point-in-time universe），
即每年或每半年取当时的成分股名单并动态调整。
"""

import os

import akshare as ak
import pandas as pd

from data.data_feed import fetch_stock_daily


def fetch_hs300_constituents() -> pd.DataFrame:
    """
    获取沪深300当前成分股名单

    优先使用中证指数官网接口 index_stock_cons_csindex，
    失败时回落到 index_stock_cons（东方财富等来源）。

    返回
    ----
    pd.DataFrame
        列：code（6 位代码）、name（名称）、exchange（交易所）
        已去重、按代码升序
    """
    try:
        df = ak.index_stock_cons_csindex(symbol="000300")
        # 中证接口列名：日期 / 成分券代码 / 成分券名称 / 交易所
        df = df.rename(columns={
            "成分券代码": "code",
            "成分券名称": "name",
            "交易所": "exchange",
        })
    except Exception as e:
        print(f"  [警告] index_stock_cons_csindex 失败（{type(e).__name__}），改用 index_stock_cons")
        df = ak.index_stock_cons(symbol="000300")
        # 备用接口列名：品种代码 / 品种名称 / 纳入日期
        df = df.rename(columns={
            "品种代码": "code",
            "品种名称": "name",
        })
        if "exchange" not in df.columns:
            df["exchange"] = ""

    # 代码统一补足 6 位（部分接口返回 1 / 600000 等格式）
    df["code"] = df["code"].astype(str).str.strip().str.zfill(6)
    df = df[["code", "name", "exchange"]].drop_duplicates(subset="code")
    df = df.sort_values("code").reset_index(drop=True)
    return df


def load_or_fetch_daily(
    code: str,
    start_date: str,
    end_date: str,
    cache_dir: str,
) -> pd.DataFrame | None:
    """
    读取单只股票的日线数据：优先读本地缓存，没有则下载并写入缓存

    参数
    ----
    code : str
        6 位股票代码
    start_date, end_date : str
        日期区间（YYYYMMDD）
    cache_dir : str
        缓存目录

    返回
    ----
    pd.DataFrame 或 None
        失败时返回 None（由调用方跳过该股票）
    """
    cache_path = os.path.join(cache_dir, f"{code}.csv")
    # 因子选取阶段需要换手率，旧缓存（只有 OHLCV）必须刷新
    required_columns = {"open", "high", "low", "close", "volume", "turnover"}

    if os.path.exists(cache_path):
        try:
            df = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
            if required_columns.issubset(df.columns):
                return df
            # 旧缓存缺少换手率等字段，删除后重新下载
            os.remove(cache_path)
        except Exception:
            # 缓存损坏则删除并重新下载
            if os.path.exists(cache_path):
                os.remove(cache_path)

    try:
        df = fetch_stock_daily(code, start_date, end_date)
        if df is None or len(df) == 0 or "turnover" not in df.columns:
            return None
        os.makedirs(cache_dir, exist_ok=True)
        df.to_csv(cache_path, encoding="utf-8-sig")
        return df
    except Exception:
        return None


def batch_fetch(
    codes: list,
    start_date: str,
    end_date: str,
    cache_dir: str,
    min_rows: int = 1500,
    verbose: bool = True,
):
    """
    批量下载多只股票的日线数据

    参数
    ----
    codes : list[str]
        股票代码列表
    min_rows : int
        最少有效交易日数，低于该值的股票视为数据不足，直接剔除
        （2018-2024 约 1699 个交易日，取 1500 可容忍少量停牌）

    返回
    ----
    (data_dict, failed)
        data_dict : {code: DataFrame}，仅包含数据充足的股票
        failed : list[(code, 原因)]
    """
    data_dict = {}
    failed = []
    total = len(codes)

    for i, code in enumerate(codes, start=1):
        df = load_or_fetch_daily(code, start_date, end_date, cache_dir)
        if df is None:
            failed.append((code, "下载失败"))
        elif len(df) < min_rows:
            failed.append((code, f"历史不足({len(df)}行)"))
        else:
            data_dict[code] = df

        if verbose and (i % 20 == 0 or i == total):
            print(f"  下载进度 {i}/{total}，成功 {len(data_dict)}，失败 {len(failed)}")

    return data_dict, failed


def select_sample_stocks(
    data_dict: dict,
    n: int = 40,
    method: str = "amount",
    rank_year: int = 2018,
) -> tuple[list, pd.DataFrame]:
    """
    从成分股中选出流动性/市值最大的 n 只作为回测样本

    选样方式：
    - method="amount"（默认）：按 rank_year 当年的**日均成交额**排序。
      只使用样本内年份的数据，避免"用样本外信息挑股票"。
    - method="market_cap"：按 rank_year 年末的**流通市值**排序
      （流通市值 ≈ 收盘价 × 流通股本，流通股本来自新浪接口）。

    参数
    ----
    data_dict : dict
        batch_fetch 返回的 {code: DataFrame}
    n : int
        SAMPLE_SIZE
    method : str
        "amount" 或 "market_cap"
    rank_year : int
        用哪一年的数据排序

    返回
    ----
    (selected_codes, ranking_df)
    """
    rows = []

    for code, df in data_dict.items():
        year_df = df[df.index.year == rank_year]
        if len(year_df) < 60:
            # 该年交易日过少（当年上市或长期停牌），不参与排序
            continue

        if method == "amount":
            # 日均成交额：新浪日线不含 amount，这里用 收盘价×成交量 近似
            avg_amount = float((year_df["close"] * year_df["volume"]).mean())
            metric = avg_amount
        else:
            # 流通市值近似：该年最后一个交易日的 收盘价×成交量均值 不具备股本信息，
            # 因此直接用收盘价作为规模代理并不可靠，这里改用"成交额"作为稳健替代
            # （如需真实市值，需要额外获取流通股本数据）
            last_close = float(year_df["close"].iloc[-1])
            metric = last_close * float(year_df["volume"].mean())

        rows.append({"code": code, "指标值": metric})

    ranking_df = pd.DataFrame(rows).sort_values("指标值", ascending=False)
    ranking_df = ranking_df.reset_index(drop=True)

    selected = ranking_df.head(n)["code"].tolist()
    return selected, ranking_df
