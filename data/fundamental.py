# -*- coding: utf-8 -*-
"""
基本面数据抓取与对齐（估值 + 财务指标）
==========================================
数据源（akshare 1.20.25）：
- 估值：ak.stock_zh_valuation_baidu(symbol, indicator, period="全部")
        可得 市盈率(TTM) / 市净率 / 市销率 / 总市值
- 财务：ak.stock_financial_analysis_indicator(symbol, start_year)
        可得 净资产收益率 / 主营业务收入增长率 / 净利润增长率 / 资产负债率

时点对齐（防未来函数）：
- 估值序列本身按日期给出，直接按交易日 ffill
- 财务按报告期给出，统一用 **报告期 + 120 天** 作为生效日，
  再按交易日 ffill。120 天覆盖了年报(4/30)、一季报(4/30)、半年报(8/31)、
  三季报(10/31) 的法定披露截止日，保证不早于实际公告。

缓存：cache_fundamental/val_<code>.csv、fin_<code>.csv，已存在则直接读，不重复请求。
"""

import os
import time

import numpy as np
import pandas as pd
import akshare as ak

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "cache_fundamental")
LAG_DAYS = 120

VAL_MAP = {
    "pe_ttm": "市盈率(TTM)",
    "pb": "市净率",
    "pcf": "市现率",
    "total_mv": "总市值",
}

FIN_MAP = {
    "roe": "净资产收益率(%)",
    "rev_growth": "主营业务收入增长率(%)",
    "profit_growth": "净利润增长率(%)",
    "debt_ratio": "资产负债率(%)",
}


def _path(name: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{name}.csv")


def _retry(fn, retries: int = 4, pause: float = 1.2):
    last = None
    for i in range(retries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(pause * (i + 1))  # 百度接口连续请求会被限流，退避重试
    raise last


def fetch_valuation(code: str, force: bool = False) -> pd.DataFrame:
    """抓取单只股票的估值序列，返回 index=date 的四列 DataFrame"""
    path = _path(f"val_{code}")
    if os.path.exists(path) and not force:
        df = pd.read_csv(path, parse_dates=["date"], index_col="date")
        return df

    cols = {}
    for key, ind in VAL_MAP.items():
        # period="全部" 在百度接口会返回空结果，用"近十年"，覆盖 2016-2026，够本研究用
        try:
            df = _retry(lambda i=ind: ak.stock_zh_valuation_baidu(
                symbol=code, indicator=i, period="近十年"))
        except Exception:  # noqa: BLE001
            time.sleep(0.9)
            continue
        time.sleep(0.9)  # 指标之间留间隔，避免触发限流
        if df is None or len(df) == 0:
            continue
        s = df.copy()
        s["date"] = pd.to_datetime(s["date"])
        cols[key] = s.drop_duplicates("date").set_index("date")["value"].astype(float)

    if not cols:
        return pd.DataFrame()

    out = pd.DataFrame(cols).sort_index()
    out.index.name = "date"
    out.to_csv(path, encoding="utf-8-sig")
    return out


def fetch_financial(code: str, start_year: str = "2017", force: bool = False) -> pd.DataFrame:
    """抓取单只股票的财务指标，返回 index=生效日 的 DataFrame"""
    path = _path(f"fin_{code}")
    if os.path.exists(path) and not force:
        df = pd.read_csv(path, parse_dates=["date"], index_col="date")
        return df

    raw = _retry(lambda: ak.stock_financial_analysis_indicator(
        symbol=code, start_year=start_year))
    if raw is None or len(raw) == 0:
        return pd.DataFrame()

    date_col = "日期" if "日期" in raw.columns else raw.columns[0]
    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
    raw = raw.dropna(subset=[date_col])

    cols = {}
    for key, name in FIN_MAP.items():
        if name not in raw.columns:
            # 模糊匹配，兼容列名轻微变化
            cand = [c for c in raw.columns if name.replace("(%)", "") in str(c)]
            if not cand:
                continue
            name = cand[0]
        cols[key] = pd.to_numeric(
            raw.set_index(date_col)[name].astype(str).str.replace("%", "", regex=False),
            errors="coerce",
        )

    if not cols:
        return pd.DataFrame()

    out = pd.DataFrame(cols).sort_index()
    outgoing = (out.index + pd.Timedelta(days=LAG_DAYS)).rename("date")
    out.index = outgoing
    out.index.name = "date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.to_csv(path, encoding="utf-8-sig")
    return out


def build_fund_dict(codes, force: bool = False, verbose: bool = True) -> dict:
    """
    批量抓取并按交易日对齐

    返回
    ----
    dict
        {code: DataFrame(index=交易日, columns=pe_ttm/pb/ps_ttm/total_mv/roe/rev_growth/profit_growth/debt_ratio)}
        对齐到该股票自己的交易日索引
    """
    result = {}
    for i, code in enumerate(codes, 1):
        val = fetch_valuation(code, force=force)
        fin = fetch_financial(code, force=force)

        if len(val) == 0 and len(fin) == 0:
            if verbose:
                print(f"[{i}/{len(codes)}] {code}: 无数据，跳过")
            continue

        idx = val.index.union(fin.index).sort_values()
        merged = pd.DataFrame(index=idx)
        for c in val.columns:
            merged[c] = val[c]
        for c in fin.columns:
            merged[c] = fin[c]
        merged = merged.sort_index().ffill()

        result[code] = merged
        if verbose and i % 10 == 0:
            print(f"[{i}/{len(codes)}] 已处理 {code}")

    return result
