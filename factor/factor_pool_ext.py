# -*- coding: utf-8 -*-
"""
扩展候选因子池（第二轮因子检验用）
====================================
与 factor/factor_pool.py 的关系：
- **只新增，不修改**原有 8 个候选因子，保证第一轮回测结果可以原样复现
- 本模块独立成池，检验通过后再决定是否接入 main.py

口径约定（与原有因子保持一致）：
1. 原始值只用当日及历史窗口，不使用未来数据
2. 统一 Winsorize（expanding ±3σ）+ Z-score（expanding 均值/标准差）
3. 方向不预设，由样本内 IC 符号决定

基本面因子的“可用时点”处理：
- 估值（PE/PB/PS/总市值）：取当日可得值，按交易日 ffill
- 财务（ROE/营收增速/净利润增速/资产负债率）：按**报告期 + 120 天**生效，
  再按交易日 ffill。这是保守假设（年报 4/30、一季报 4/30、半年报 8/31、三季报 10/31，
  加 120 天后一律不早于实际公告日），目的是避免未来函数。

共 24 个扩展因子：
- 技术量价 16 个
- 估值 4 个
- 财务质量 4 个
"""

import numpy as np
import pandas as pd

from factor.factor_lib import calc_rsi, calc_atr, winsorize, zscore

# 显示名 -> 原始列名 / 分组 / 经济含义 / 计算口径 / 数据来源
FACTOR_META_EXT = {
    # ---------- 技术量价 ----------
    "5日反转": {
        "raw": "rev5", "group": "量价反转",
        "meaning": "短期反转：近 5 日涨得多、短期可能回落，反向记为负的 5 日收益",
        "calc": "-(close / close.shift(5) - 1)",
        "source": "日线缓存",
    },
    "5日动量": {
        "raw": "mom5", "group": "量价反转",
        "meaning": "短期动量：近 5 日累计涨跌幅，用来与反转因子对照",
        "calc": "close / close.shift(5) - 1",
        "source": "日线缓存",
    },
    "60日动量": {
        "raw": "mom60", "group": "趋势动量",
        "meaning": "中期趋势：近 60 日累计涨跌幅，衡量季度级趋势延续",
        "calc": "close / close.shift(60) - 1",
        "source": "日线缓存",
    },
    "量价相关20": {
        "raw": "pv_corr20", "group": "量价配合",
        "meaning": "量价同步性：放量是否伴随大波动。高值代表成交放大时价格波动也放大，常见于分歧或情绪化交易",
        "calc": "20 日滚动 corr(volume, |日收益率|)",
        "source": "日线缓存",
    },
    "收益偏度20": {
        "raw": "skew20", "group": "收益分布",
        "meaning": "收益分布偏度：正偏代表少数大涨日贡献主要收益，负偏代表少数大跌日主导",
        "calc": "日收益率 20 日滚动偏度",
        "source": "日线缓存",
    },
    "MAX20": {
        "raw": "max20", "group": "收益分布",
        "meaning": "彩票效应：近 20 日最大单日涨幅，高值股票常被散户追捧、未来收益偏低",
        "calc": "max(日收益率, 20)",
        "source": "日线缓存",
    },
    "振幅20": {
        "raw": "amp20", "group": "波动风险",
        "meaning": "日内振幅：近 20 日 (最高-最低)/收盘 的均值，衡量日内价格摆动强度",
        "calc": "mean((high - low) / close, 20)",
        "source": "日线缓存",
    },
    "隔夜跳空20": {
        "raw": "gap20", "group": "波动风险",
        "meaning": "隔夜跳空：开盘相对前收的平均跳空幅度，反映盘后信息冲击与情绪",
        "calc": "mean(open / close.shift(1) - 1, 20)",
        "source": "日线缓存",
    },
    "下行波动占比": {
        "raw": "down_ratio", "group": "波动风险",
        "meaning": "下行风险占比：负收益平方和占全部收益平方和的比例，越高说明下跌贡献了主要波动",
        "calc": "sum(min(ret,0)^2, 20) / sum(ret^2, 20)",
        "source": "日线缓存",
    },
    "Amihud非流动": {
        "raw": "amihud", "group": "流动性",
        "meaning": "非流动性：单位成交额引起的价格变动，越高代表冲击成本越大",
        "calc": "mean(|ret| / (close * volume), 20) * 1e10",
        "source": "日线缓存",
    },
    "成交量变化比": {
        "raw": "vol_chg", "group": "流动性",
        "meaning": "量能加速：5 日均量相对 20 日均量的倍数，大于 1 代表近期成交在放大",
        "calc": "MA5(volume) / MA20(volume)",
        "source": "日线缓存",
    },
    "VWAP偏离": {
        "raw": "vwap_dev", "group": "流动性",
        "meaning": "价格相对成交均价的位置：收盘高于近 20 日 VWAP 说明买盘承接强",
        "calc": "(close - VWAP20) / VWAP20，VWAP20 = sum(amount,20) / sum(volume,20)",
        "source": "日线缓存",
    },
    "成交额变化比": {
        "raw": "amt_chg", "group": "流动性",
        "meaning": "资金关注度变化：5 日均成交额相对 20 日均成交额的倍数",
        "calc": "MA5(amount) / MA20(amount)",
        "source": "日线缓存",
    },
    "换手率变化比": {
        "raw": "turn_chg", "group": "流动性",
        "meaning": "换手加速：5 日平均换手率相对 20 日的倍数，反映筹码交换是否在提速",
        "calc": "MA5(turnover) / MA20(turnover)",
        "source": "日线缓存",
    },
    "波动率变化比": {
        "raw": "vol_ratio_chg", "group": "波动风险",
        "meaning": "波动率期限结构：20 日波动率相对 60 日波动率的倍数，大于 1 代表短期风险在抬升",
        "calc": "std(ret, 20) / std(ret, 60)",
        "source": "日线缓存",
    },
    "距60日高点": {
        "raw": "high_dist", "group": "趋势动量",
        "meaning": "距近期高点距离：收盘价相对近 60 日最高价的偏离，接近 0 代表处于高位",
        "calc": "close / max(high, 60) - 1",
        "source": "日线缓存",
    },
    # ---------- 估值 ----------
    "市盈率TTM": {
        "raw": "pe_ttm", "group": "估值",
        "meaning": "估值水平：市盈率越低通常越便宜，A 股长期存在低估值溢价",
        "calc": "akshare 百度估值 市盈率(TTM)，按交易日 ffill",
        "source": "akshare.stock_zh_valuation_baidu",
    },
    "市净率": {
        "raw": "pb", "group": "估值",
        "meaning": "估值水平：低市净率被认为更安全，价值溢价在宽基指数中普遍存在",
        "calc": "akshare 百度估值 市净率，按交易日 ffill",
        "source": "akshare.stock_zh_valuation_baidu",
    },
    "市现率PCF": {
        "raw": "pcf", "group": "估值",
        "meaning": "估值水平：市现率 = 市值 / 经营现金流，对盈利质量比市盈率更敏感",
        "calc": "akshare 百度估值 市现率，按交易日 ffill",
        "source": "akshare.stock_zh_valuation_baidu",
    },
    "市值对数": {
        "raw": "log_mv", "group": "规模",
        "meaning": "规模：总市值取对数，小市值长期有超额收益（规模效应）",
        "calc": "ln(总市值)，总市值取 akshare 百度估值",
        "source": "akshare.stock_zh_valuation_baidu",
    },
    # ---------- 财务质量 ----------
    "ROE": {
        "raw": "roe", "group": "盈利质量",
        "meaning": "盈利能力：净资产收益率越高代表资本使用效率越好",
        "calc": "财务指标表 净资产收益率(%)，报告期 + 120 天生效",
        "source": "akshare.stock_financial_analysis_indicator",
    },
    "营收增速": {
        "raw": "rev_growth", "group": "成长",
        "meaning": "成长性：主营业务收入同比增长率",
        "calc": "财务指标表 主营业务收入增长率(%)，报告期 + 120 天生效",
        "source": "akshare.stock_financial_analysis_indicator",
    },
    "净利润增速": {
        "raw": "profit_growth", "group": "成长",
        "meaning": "成长性：净利润同比增长率，比营收增速更直接反映盈利改善",
        "calc": "财务指标表 净利润增长率(%)，报告期 + 120 天生效",
        "source": "akshare.stock_financial_analysis_indicator",
    },
    "资产负债率": {
        "raw": "debt_ratio", "group": "财务风险",
        "meaning": "杠杆水平：资产负债率越高，财务风险越大",
        "calc": "财务指标表 资产负债率(%)，报告期 + 120 天生效",
        "source": "akshare.stock_financial_analysis_indicator",
    },
}

FACTOR_NAMES_EXT = list(FACTOR_META_EXT.keys())
Z_COLUMNS_EXT = [f"{m['raw']}_z" for m in FACTOR_META_EXT.values()]


def compute_ext_factors(df: pd.DataFrame, fund: pd.DataFrame = None) -> pd.DataFrame:
    """
    计算 24 个扩展因子的原始值、标准化值

    参数
    ----
    df : DataFrame
        日线数据，需含 open/high/low/close/volume/amount/turnover
    fund : DataFrame, optional
        已按交易日对齐的基本面数据，列含
        pe_ttm / pb / ps_ttm / total_mv / roe / rev_growth / profit_growth / debt_ratio

    返回
    ----
    DataFrame
        新增 <raw> 与 <raw>_z 两类列；基本面缺失时对应列为 NaN
    """
    out = df.copy()
    close, volume = out["close"], out["volume"]
    ret = close.pct_change(fill_method=None)

    # ---- 技术量价 ----
    out["rev5"] = -(close / close.shift(5) - 1)
    out["mom5"] = close / close.shift(5) - 1
    out["mom60"] = close / close.shift(60) - 1
    out["pv_corr20"] = volume.rolling(20, min_periods=20).corr(ret.abs())
    out["skew20"] = ret.rolling(20, min_periods=20).skew()
    out["max20"] = ret.rolling(20, min_periods=20).max()
    out["amp20"] = ((out["high"] - out["low"]) / close).rolling(20, min_periods=20).mean()
    out["gap20"] = (out["open"] / close.shift(1) - 1).rolling(20, min_periods=20).mean()

    neg2 = ret.where(ret < 0, 0.0).pow(2).rolling(20, min_periods=20).sum()
    all2 = ret.pow(2).rolling(20, min_periods=20).sum()
    out["down_ratio"] = neg2 / all2.replace(0, np.nan)

    out["amihud"] = (ret.abs() / (close * volume).replace(0, np.nan)).rolling(20, min_periods=20).mean() * 1e10

    out["vol_chg"] = (
        volume.rolling(5, min_periods=5).mean() / volume.rolling(20, min_periods=20).mean()
    )

    amount = out["amount"] if "amount" in out.columns else close * volume
    vwap20 = amount.rolling(20, min_periods=20).sum() / volume.rolling(20, min_periods=20).sum()
    out["vwap_dev"] = (close - vwap20) / vwap20.replace(0, np.nan)

    out["amt_chg"] = (
        amount.rolling(5, min_periods=5).mean() / amount.rolling(20, min_periods=20).mean()
    )
    out["turn_chg"] = (
        out["turnover"].rolling(5, min_periods=5).mean()
        / out["turnover"].rolling(20, min_periods=20).mean()
    )
    out["vol_ratio_chg"] = (
        ret.rolling(20, min_periods=20).std() / ret.rolling(60, min_periods=60).std()
    )
    out["high_dist"] = close / out["high"].rolling(60, min_periods=60).max() - 1

    # ---- 基本面（外部对齐后直接使用）----
    if fund is not None and len(fund) > 0:
        for raw in ["pe_ttm", "pb", "pcf", "roe", "rev_growth", "profit_growth", "debt_ratio"]:
            out[raw] = fund[raw].reindex(out.index).ffill() if raw in fund.columns else np.nan
        out["log_mv"] = np.log(fund["total_mv"].reindex(out.index).ffill().replace(0, np.nan)) \
            if "total_mv" in fund.columns else np.nan
    else:
        for raw in ["pe_ttm", "pb", "pcf", "log_mv", "roe", "rev_growth", "profit_growth", "debt_ratio"]:
            out[raw] = np.nan

    # ---- 去极值 + 扩张窗口标准化 ----
    for meta in FACTOR_META_EXT.values():
        out[f"{meta['raw']}_z"] = zscore(winsorize(out[meta["raw"]]))

    return out
