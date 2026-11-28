# -*- coding: utf-8 -*-
"""
沪深300成分股等权组合回测（主入口）
====================================
流程：
1. 拉取沪深300当前成分股名单
2. 批量下载前复权日线（带缓存），按 2018 年平均成交额选出 SAMPLE_SIZE 只
3. **因子选取**：用样本内数据计算 8 个候选因子的 IC/ICIR/自相关/相关性，
   按硬规则筛选（全部不达标时按 |ICIR| 兜底保留），输出因子、方向、权重
4. 每只股票独立跑"双均线 + 入选因子过滤"策略
5. 等权合成组合净值，对比沪深300，输出样本内/样本外指标与净值图
6. 对入选因子计算**横截面 Rank IC / IC IR**，输出评价表与 IC 时序图

⚠️ 幸存者偏差声明：
本项目使用【当前】沪深300成分股名单近似 2018-2024 年的历史成分，
历史上被调出指数或退市的股票不在样本中，幸存下来的公司整体表现更好，
因此回测结果会被系统性高估。本结果仅用于课程演示，不构成投资建议。

运行：python main.py
"""

import os
import sys

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from data.data_feed import fetch_hs300_daily, split_train_test
from data.universe import (
    fetch_hs300_constituents,
    batch_fetch,
    select_sample_stocks,
)
from strategy.factor_strategy import DualMAFactorStrategy
from factor.factor_pool import compute_candidate_factors, FACTOR_META
from factor.factor_pool_ext import compute_ext_factors, FACTOR_META_EXT
from factor.selection import run_factor_selection
from factor.ic_analysis import (
    evaluate_factors_cross_sectional,
    build_ic_table,
    format_ic_table,
)
from engine.portfolio import (
    run_equal_weight_portfolio,
    build_portfolio_net_value,
    build_per_stock_metrics,
)
from analysis.metrics import (
    calc_metrics,
    calc_sortino_ratio,
    calc_excess_return,
    format_percent,
    format_ratio,
)
from analysis.trade_stats import (
    build_trade_records,
    calc_segment_trade_stats,
    attach_trade_metrics,
)
from analysis.plotter import (
    plot_portfolio_net_value,
    plot_single_stock_trades,
    plot_ic_series,
)

# ===================== 全局配置 =====================
SAMPLE_SIZE = 40                  # 样本股票数量（可配置）
START_DATE = "20180101"           # 数据起始
END_DATE = "20241231"             # 数据结束
SPLIT_DATE = "2022-01-01"         # 样本内/样本外切分

# 每只股票分配的资金：需覆盖样本内最贵个股（贵州茅台约 2227 元）的 1 手（100 股），
# 否则高价股永远凑不满 100 股整数手，会出现"全程零交易"
PER_STOCK_CASH = 250000.0
INITIAL_CASH = PER_STOCK_CASH * SAMPLE_SIZE   # 组合总初始资金（每只 1/N）

# 双均线参数（全样本统一，避免针对单票调参）
MA_SHORT = 5
MA_LONG = 20

# ===================== 因子选取配置 =====================
IC_HORIZON = 5                    # IC 预测未来 5 日收益
IC_MIN_STOCKS = 20                # 单日截面最少股票数，不足则跳过该日
SELECTION_IC_MIN = 0.02           # 硬规则：|IC 均值| 下限
SELECTION_ICIR_MIN = 0.3          # 硬规则：|ICIR| 下限
SELECTION_CORR_MAX = 0.7          # 硬规则：两因子相关性上限
SELECTION_FALLBACK_TOP_K = 2      # 全部淘汰时，按 |ICIR| 兜底保留的因子数

# 多因子过滤阈值：综合分数 >= 阈值才允许买入
FACTOR_THRESHOLD = 0.3

# 选样：按 2018 年（样本内）平均成交额排序
RANK_METHOD = "amount"
RANK_YEAR = 2018

# 单票买卖点示例：贵州茅台（若不在样本内则自动退回累计收益最高者）
SINGLE_STOCK_CODE = "600519"

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")

# ===================== 扩展因子开关 =====================
# False：完全保持原行为（8 个候选因子 + 原 selection 逻辑，输出到 output/）
# True ：从 output/因子入选建议.csv 读取入选因子与权重，结果写入 output/扩展因子/
USE_EXPANDED_FACTORS = False
if USE_EXPANDED_FACTORS:
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "扩展因子")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

SURVIVOR_NOTE = "使用当前沪深300成分股近似历史成分，存在幸存者偏差，仅作课程演示"


class ExpandedFactorStrategy(DualMAFactorStrategy):
    """
    扩展因子版策略：在 8 因子池 + 24 扩展因子池中按入选清单合成综合分数

    与 DualMAFactorStrategy 的唯一区别是因子来源：本类把两个因子池的标准化列
    合到同一张表上，再按 方向 × 权重 加权。买卖规则（金叉买入 + 分数过滤、
    死叉无条件卖出）与原来完全一致。
    """

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = self.base_strategy.generate_signals(df)

        if not self.selected:
            out["buy_filtered"] = False
            return out

        pool = compute_candidate_factors(df)
        ext = compute_ext_factors(df)          # 入选因子均为技术量价，无需基本面
        z_cols = [c for c in ext.columns if c.endswith("_z") and c not in pool.columns]
        merged = pool.join(ext[z_cols])

        score = pd.Series(0.0, index=merged.index)
        for item in self.selected:
            score = score.add(
                item["权重"] * item["方向"] * merged[item["列名"]],
                fill_value=0.0,
            )
        score = score.reindex(out.index)

        buy_mask = out["signal"] == 1
        score_ok = score >= self.threshold
        filtered_buy = buy_mask & ~score_ok

        out.loc[filtered_buy, "signal"] = 0
        out["buy_filtered"] = filtered_buy
        out["composite_score"] = score
        return out


def load_expanded_selection(path: str) -> list:
    """读取 output/因子入选建议.csv 中 是否入选=是 的因子，转成策略所需的结构"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[df["是否入选"].astype(str).str.strip() == "是"]

    col_map = {name: meta["col"] for name, meta in FACTOR_META.items()}
    col_map.update({name: f"{meta['raw']}_z" for name, meta in FACTOR_META_EXT.items()})

    records = []
    for _, row in df.iterrows():
        name = str(row["因子"]).strip()
        if name not in col_map:
            raise KeyError(f"因子 {name} 不在因子池中，无法计算")
        records.append({
            "因子名": name,
            "列名": col_map[name],
            "方向": int(row["方向"]),
            "权重": float(row["建议权重"]),
        })
    return records


def filter_aligned(data_dict: dict) -> dict:
    """
    只保留在回测区间首尾都有数据的股票，保证组合净值时间轴一致

    要求：首个交易日不晚于 2018-02-01，最后一个交易日不早于 2024-12-01
    """
    start_deadline = pd.Timestamp("2018-02-01")
    end_deadline = pd.Timestamp("2024-12-01")

    return {
        code: df for code, df in data_dict.items()
        if df.index.min() <= start_deadline and df.index.max() >= end_deadline
    }


def build_holding_events(results: dict, index) -> tuple:
    """
    统计组合每日持仓只数，提取组合层面的关键时点

    返回
    ----
    (buy_dates, sell_dates, holdings)
    buy_dates  : 持仓只数 0 → 正 的日期（建仓）
    sell_dates : 持仓只数 正 → 0 的日期（清仓）
    holdings   : 每日持仓只数序列
    """
    holdings = pd.Series(0, index=index, dtype=int)
    for r in results.values():
        pos = r["daily"]["position_size"].reindex(index).fillna(0)
        holdings += (pos > 0).astype(int)

    prev = holdings.shift(1).fillna(0)
    buy_dates = list(holdings.index[(prev == 0) & (holdings > 0)])
    sell_dates = list(holdings.index[(prev > 0) & (holdings == 0)])
    return buy_dates, sell_dates, holdings


def print_selection_result(selection: dict):
    """打印因子选取评分表、相关性矩阵和最终因子表"""
    score = selection["score"]
    corr = selection["corr"]
    selected = selection["selected"]

    print("\n" + "=" * 100)
    print("  候选因子评分（仅用样本内数据；样本外 IC 只用于检查方向翻转）")
    print("=" * 100)

    show = pd.DataFrame({
        "因子名": score["因子名"],
        "样本内IC均值": score["样本内IC均值"].map(lambda x: f"{x:+.4f}"),
        "样本内|IC|均值": score["样本内|IC|均值"].map(lambda x: f"{x:.4f}"),
        "ICIR": score["样本内ICIR"].map(lambda x: f"{x:+.4f}"),
        "IC>0占比": score["样本内IC>0占比"].map(lambda x: f"{x:.1%}"),
        "因子自相关": score["因子自相关"].map(lambda x: f"{x:.3f}"),
        "样本外IC均值": score["样本外IC均值"].map(lambda x: f"{x:+.4f}"),
        "是否入选": score["是否入选"],
    })
    print(show.to_string(index=False))

    print("\n  入选/淘汰理由：")
    for _, row in score.iterrows():
        flag = "✓" if row["是否入选"] == "是" else "✗"
        print(f"    {flag} {row['因子名']}: {row['入选/淘汰理由']}")

    print("\n  因子相关性矩阵（样本内横截面 Spearman 按日平均）：")
    print(corr.round(3).to_string())

    print("\n" + "=" * 100)
    print("  最终因子、方向、权重")
    print("=" * 100)
    if len(selected) == 0:
        print("  无因子入选，策略退化为纯双均线（不做因子过滤）")
    else:
        final_show = selected.copy()
        final_show["方向"] = final_show["方向"].map(lambda x: f"{x:+d}")
        final_show["权重"] = final_show["权重"].map(lambda x: f"{x:.4f}")
        status = score.loc[score["是否入选"] == "是", "入选状态"].tolist()
        final_show["入选状态"] = status
        print(final_show.to_string(index=False))
    print("=" * 100)


def format_metrics_row(seg_name, label, m, excess=None):
    """把指标字典格式化为一行表格数据（6 个核心指标全部输出）"""
    return {
        "阶段": seg_name,
        "策略": label,
        "累计收益率": format_percent(m["累计收益率"]),
        "年化收益率": format_percent(m["年化收益率"]),
        "年化波动率": format_percent(m["年化波动率"]),
        "最大回撤": format_percent(m["最大回撤"]),
        "夏普比率": format_ratio(m["夏普比率"]),
        "信息比率": format_ratio(m["信息比率"]),
        "卡玛比率": format_ratio(m["卡玛比率"]),
        "超额收益": format_percent(excess) if excess is not None else "—",
        "备注": SURVIVOR_NOTE,
    }


def print_segment_table(port_net, bench_net, seg_name, factor_text):
    """打印一段区间的组合 vs 基准指标表，返回汇总行"""
    port_m = calc_metrics(port_net, bench_net)
    bench_m = calc_metrics(bench_net)
    excess = calc_excess_return(port_net, bench_net)

    print("\n" + "=" * 92)
    print(f"  {seg_name}：等权组合 vs 沪深300（MA{MA_SHORT}/{MA_LONG}，{factor_text}）")
    print("=" * 92)

    table = pd.DataFrame([
        format_metrics_row(seg_name, "等权组合", port_m, excess),
        format_metrics_row(seg_name, "沪深300基准", bench_m),
    ]).drop(columns=["阶段", "备注"])
    print(table.to_string(index=False))
    print("=" * 92)

    return [
        format_metrics_row(seg_name, "等权组合", port_m, excess),
        format_metrics_row(seg_name, "沪深300基准", bench_m),
    ]


def print_three_strategy_table(pure_net, factor_net, bench_net, split_date):
    """
    三策略对比：纯双均线 / 双均线+多因子 / 沪深300买入持有

    每个阶段都输出 6 个核心指标，返回可写入 CSV 的明细行
    """
    segments = {"全样本": (pure_net, factor_net, bench_net)}
    for seg_name, date_filter in [
        ("样本内", lambda idx: idx < pd.Timestamp(split_date)),
        ("样本外", lambda idx: idx >= pd.Timestamp(split_date)),
    ]:
        segments[seg_name] = (
            pure_net[date_filter(pure_net.index)],
            factor_net[date_filter(factor_net.index)],
            bench_net[date_filter(bench_net.index)],
        )

    rows = []
    for seg_name, (p_net, f_net, b_net) in segments.items():
        p_m = calc_metrics(p_net, b_net)
        f_m = calc_metrics(f_net, b_net)
        b_m = calc_metrics(b_net)
        rows.append(format_metrics_row(seg_name, "纯双均线", p_m,
                                       calc_excess_return(p_net, b_net)))
        rows.append(format_metrics_row(seg_name, "双均线+多因子", f_m,
                                       calc_excess_return(f_net, b_net)))
        rows.append(format_metrics_row(seg_name, "沪深300买入持有", b_m))

    table = pd.DataFrame(rows)
    print("\n" + "=" * 92)
    print("  三策略对比（纯双均线 / 双均线+多因子 / 沪深300买入持有）")
    print("=" * 92)
    print(table.drop(columns=["备注"]).to_string(index=False))
    print("=" * 92)
    return table


def main():
    print("=" * 72)
    print("  沪深300成分股等权组合回测（双均线 + 因子选取 + 多因子过滤）")
    print(f"  样本数 SAMPLE_SIZE={SAMPLE_SIZE} | 区间 {START_DATE} ~ {END_DATE} "
          f"| 切分 {SPLIT_DATE}")
    print("=" * 72)
    print(f"  ⚠️ {SURVIVOR_NOTE}")

    # ========== 1. 成分股名单 ==========
    print("\n[1/7] 拉取沪深300成分股名单...")
    cons = fetch_hs300_constituents()
    all_codes = cons["code"].tolist()
    name_map = dict(zip(cons["code"], cons["name"]))
    print(f"  成分股数量：{len(all_codes)}")

    # ========== 2. 批量下载 + 选样 ==========
    print(f"\n[2/7] 批量下载日线（缓存目录 cache/）并选样...")
    data_all, failed = batch_fetch(
        all_codes, START_DATE, END_DATE, CACHE_DIR, min_rows=1500
    )
    print(f"  下载成功 {len(data_all)} 只，失败/不足 {len(failed)} 只")

    data_all = filter_aligned(data_all)
    print(f"  首尾日期对齐后剩余 {len(data_all)} 只")

    selected_codes, ranking = select_sample_stocks(
        data_all, n=SAMPLE_SIZE, method=RANK_METHOD, rank_year=RANK_YEAR
    )
    df_dict = {code: data_all[code] for code in selected_codes}
    print(f"  最终样本 {len(df_dict)} 只（按 {RANK_YEAR} 年平均成交额排序）")
    print("  样本股票：" + "、".join(f"{c}({name_map.get(c, '')})" for c in selected_codes[:10])
          + (" ..." if len(selected_codes) > 10 else ""))

    # ========== 3. 因子选取 ==========
    selection = None
    if USE_EXPANDED_FACTORS:
        print("\n[3/7] 因子选取（扩展因子池，读取 output/因子入选建议.csv）...")
        selected_factors = load_expanded_selection(
            os.path.join(PROJECT_ROOT, "output", "因子入选建议.csv"))
        print(f"  入选 {len(selected_factors)} 个因子：")
        for item in selected_factors:
            print(f"    {item['因子名']}（方向 {item['方向']:+d}，权重 {item['权重']:.4f}）")
    else:
        print(f"\n[3/7] 因子选取（候选 {8} 个，样本内 IC / ICIR / 相关性 / 自相关）...")
        selection = run_factor_selection(
            df_dict,
            SPLIT_DATE,
            horizon=IC_HORIZON,
            min_stocks=IC_MIN_STOCKS,
            fallback_top_k=SELECTION_FALLBACK_TOP_K,
            ic_min=SELECTION_IC_MIN,
            icir_min=SELECTION_ICIR_MIN,
            corr_max=SELECTION_CORR_MAX,
        )
        print_selection_result(selection)

        score_path = os.path.join(OUTPUT_DIR, "因子选取评分表.csv")
        corr_path = os.path.join(OUTPUT_DIR, "因子相关性矩阵.csv")
        score_out = selection["score"].copy()
        score_out["方向"] = score_out["方向"].map(
            lambda x: f"{int(x):+d}" if not pd.isna(x) else "—")
        score_out["权重"] = score_out["权重"].map(
            lambda x: f"{x:.4f}" if not pd.isna(x) else "—")
        score_out["备注"] = SURVIVOR_NOTE
        score_out.to_csv(score_path, index=False, encoding="utf-8-sig")
        selection["corr"].round(4).rename_axis("因子名").to_csv(
            corr_path, encoding="utf-8-sig")
        print(f"\n  因子选取评分表已保存：{score_path}")
        print(f"  因子相关性矩阵已保存：{corr_path}")

        selected_factors = selection["selected"].to_dict("records")
    if selected_factors:
        factor_text = "因子：" + "、".join(
            f"{item['因子名']}({item['方向']:+d},{item['权重']:.2f})"
            for item in selected_factors)
    else:
        factor_text = "无因子入选，纯双均线"

    # ========== 4. 逐股回测 ==========
    print("\n[4/7] 逐股回测（每只 1/N 资金，独立满仓进出）...")
    strategy_cls = ExpandedFactorStrategy if USE_EXPANDED_FACTORS else DualMAFactorStrategy
    strategy_factory = lambda: strategy_cls(
        short_window=MA_SHORT,
        long_window=MA_LONG,
        threshold=FACTOR_THRESHOLD,
        selected=selected_factors,
    )
    results = run_equal_weight_portfolio(
        df_dict, strategy_factory, initial_cash=INITIAL_CASH
    )
    portfolio_net = build_portfolio_net_value(results, INITIAL_CASH)

    # 基准净值提前准备好，供逐股信息比率、组合指标与三策略对比复用
    bench_df = fetch_hs300_daily(START_DATE, END_DATE)
    common = portfolio_net.index.intersection(bench_df.index)
    bench_net = bench_df.loc[common, "close"] / bench_df["close"].loc[common].iloc[0]
    bench_net = bench_net.reindex(portfolio_net.index)

    detail = build_per_stock_metrics(results, SPLIT_DATE, bench_net)
    detail["备注"] = SURVIVOR_NOTE
    detail_path = os.path.join(OUTPUT_DIR, "成分股明细.csv")
    # 导出时把代码转成 6 位字符串（000063 不失前导零）；内部 detail 保持原样
    detail_out = detail.copy()
    detail_out["代码"] = detail_out["代码"].astype(str).str.zfill(6)
    detail_out.to_csv(detail_path, index=False, encoding="utf-8-sig")

    print(f"  成分股明细已保存：{detail_path}")
    print(f"  样本内累计收益中位数：{format_percent(detail['样本内累计收益'].median())} | "
          f"样本外累计收益中位数：{format_percent(detail['样本外累计收益'].median())}")
    print(f"  样本内正收益股票数：{int((detail['样本内累计收益'] > 0).sum())}/{len(detail)}"
          f" | 样本外正收益股票数：{int((detail['样本外累计收益'] > 0).sum())}/{len(detail)}")

    # ========== 交易效率：逐笔成交配对成完整交易 ==========
    trade_detail, open_trades = build_trade_records(results)
    trade_path = os.path.join(OUTPUT_DIR, "交易明细.csv")
    open_path = os.path.join(OUTPUT_DIR, "未平仓交易.csv")
    trade_detail.to_csv(trade_path, index=False, encoding="utf-8-sig")
    open_trades.to_csv(open_path, index=False, encoding="utf-8-sig")
    trade_stats = calc_segment_trade_stats(trade_detail, SPLIT_DATE)
    print(f"  交易明细 {len(trade_detail)} 笔、未平仓 {len(open_trades)} 笔已保存")

    # ========== 5. 组合净值与指标 ==========
    print("\n[5/7] 合成等权组合净值并对比沪深300...")

    # 按切分日期拆两段
    port_train, port_test = split_train_test(portfolio_net.to_frame("net"), SPLIT_DATE)
    bench_train, bench_test = split_train_test(bench_net.to_frame("net"), SPLIT_DATE)

    summary_rows = []
    summary_rows += print_segment_table(
        port_train["net"], bench_train["net"], "样本内", factor_text)
    summary_rows += print_segment_table(
        port_test["net"], bench_test["net"], "样本外", factor_text)

    summary_path = os.path.join(OUTPUT_DIR, "组合指标.csv")
    # 新增 7 列：索提诺比率（净值口径）+ 交易效率指标；基准行留空
    sortino_map = {
        "全样本": calc_sortino_ratio(portfolio_net),
        "样本内": calc_sortino_ratio(port_train["net"]),
        "样本外": calc_sortino_ratio(port_test["net"]),
    }
    summary_df = attach_trade_metrics(
        pd.DataFrame(summary_rows), trade_stats, sortino_map)
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n  组合指标已保存：{summary_path}")

    # 回测指标汇总：全样本 + 样本内 + 样本外（组合策略口径）
    full_m = calc_metrics(portfolio_net, bench_net)
    full_excess = calc_excess_return(portfolio_net, bench_net)
    overview_rows = [format_metrics_row("全样本", "等权组合", full_m, full_excess)]
    overview_rows += [r for r in summary_rows if r["策略"] == "等权组合"]

    overview_path = os.path.join(OUTPUT_DIR, "回测指标汇总.csv")
    overview_df = attach_trade_metrics(
        pd.DataFrame(overview_rows), trade_stats, sortino_map)
    overview_df.to_csv(
        overview_path, index=False, encoding="utf-8-sig")
    print(f"  回测指标汇总已保存：{overview_path}")

    # ========== 新增指标自检 ==========
    full_stats = trade_stats["全样本"]
    pf_text = "None" if full_stats["盈亏比"] is None else "%.4f" % full_stats["盈亏比"]
    n_fill_detail = int(detail["样本内交易次数"].sum() + detail["样本外交易次数"].sum())
    n_fill_trade = 2 * len(trade_detail) + len(open_trades)
    print("\n" + "=" * 78)
    print("  新增绩效指标自检（全样本）")
    print("=" * 78)
    print(f"  索提诺比率        {sortino_map['全样本']:.4f}")
    print(f"  胜率              {full_stats['胜率']:.2%}")
    print(f"  盈亏比            {pf_text}")
    print(f"  每笔平均收益      {full_stats['每笔平均收益(bp)']:.2f} bp")
    print(f"  平均持仓交易日    {full_stats['平均持仓交易日']:.1f}")
    print(f"  中位持仓交易日    {full_stats['中位持仓交易日']:.1f}")
    print(f"  成交率            {full_stats['成交率']:.1f}（回测假设全部成交）")
    print(f"  交易配对：交易明细 {len(trade_detail)} 笔 + 未平仓 {len(open_trades)} 笔，"
          f"对应成交 {n_fill_trade} 笔；成分股明细成交次数 {n_fill_detail} 笔 → "
          f"{'吻合' if n_fill_trade == n_fill_detail else '不吻合，需检查'}")
    print(f"  胜率 {full_stats['胜率']:.2%} + 亏损笔占比 {full_stats['亏损笔占比']:.2%} = "
          f"{full_stats['胜率'] + full_stats['亏损笔占比']:.2%}")
    print("=" * 78)

    # 三策略对比：纯双均线 / 双均线+多因子 / 沪深300买入持有
    pure_factory = lambda: DualMAFactorStrategy(
        short_window=MA_SHORT,
        long_window=MA_LONG,
        threshold=FACTOR_THRESHOLD,
        selected=[],
    )
    pure_results = run_equal_weight_portfolio(
        df_dict, pure_factory, initial_cash=INITIAL_CASH
    )
    pure_net = build_portfolio_net_value(pure_results, INITIAL_CASH)

    three_table = print_three_strategy_table(
        pure_net, portfolio_net, bench_net, SPLIT_DATE)
    three_path = os.path.join(OUTPUT_DIR, "三策略对比表.csv")
    three_table.to_csv(three_path, index=False, encoding="utf-8-sig")
    print(f"  三策略对比表已保存：{three_path}")

    # ========== 组合层面买卖点 ==========
    buy_dates, sell_dates, holdings = build_holding_events(results, portfolio_net.index)
    print(f"\n  组合持仓只数：日均 {holdings.mean():.1f} 只，最多 {holdings.max()} 只，"
          f"最少 {holdings.min()} 只")
    print(f"  组合层面建仓（0→正）{len(buy_dates)} 次 | "
          f"清仓（正→0）{len(sell_dates)} 次")

    split_ts = pd.Timestamp(SPLIT_DATE)
    buy_train = [d for d in buy_dates if d < split_ts]
    sell_train = [d for d in sell_dates if d < split_ts]
    buy_test = [d for d in buy_dates if d >= split_ts]
    sell_test = [d for d in sell_dates if d >= split_ts]

    plot_portfolio_net_value(
        bench_train["net"], port_train["net"],
        title=f"样本内：等权组合 vs 沪深300（{SURVIVOR_NOTE}）",
        save_path=[
            os.path.join(OUTPUT_DIR, "组合净值_买卖点_样本内.png"),
            os.path.join(OUTPUT_DIR, "组合净值_样本内.png"),
        ],
        buy_dates=buy_train,
        sell_dates=sell_train,
    )
    plot_portfolio_net_value(
        bench_test["net"], port_test["net"],
        title=f"样本外：等权组合 vs 沪深300（{SURVIVOR_NOTE}）",
        save_path=[
            os.path.join(OUTPUT_DIR, "组合净值_买卖点_样本外.png"),
            os.path.join(OUTPUT_DIR, "组合净值_样本外.png"),
        ],
        buy_dates=buy_test,
        sell_dates=sell_test,
    )

    # ========== 单票买卖点示例 ==========
    single_code = SINGLE_STOCK_CODE
    if single_code not in results:
        single_code = detail.sort_values("样本内累计收益", ascending=False)["代码"].iloc[0]
        print(f"\n  {SINGLE_STOCK_CODE} 不在样本内，单票示例改用累计收益最高的 {single_code}")

    single = results[single_code]
    single_buy = [d for d, _ in single["engine"].buy_points]
    single_sell = [d for d, _ in single["engine"].sell_points]
    print(f"\n  单票买卖点示例：{single_code}（{name_map.get(single_code, '')}）"
          f"买点 {len(single_buy)} 次，卖点 {len(single_sell)} 次")
    plot_single_stock_trades(
        single["daily"]["net_value"],
        single_buy,
        single_sell,
        single_code,
        title=f"{single_code} {name_map.get(single_code, '')} 单票买卖点示例"
              f"（双均线 + 多因子过滤，归一化起始=1.0）",
        save_path=os.path.join(OUTPUT_DIR, "单票买卖点示例.png"),
    )

    # ========== 6. 横截面 IC / IR ==========
    print(f"\n[6/7] 计算入选因子的横截面 Rank IC（预测未来 {IC_HORIZON} 日收益，"
          f"单日最少 {IC_MIN_STOCKS} 只）...")

    if selected_factors and selection is not None:
        factor_map = {item["因子名"]: item["列名"] for item in selected_factors}
        factor_map["综合因子"] = "composite_score"

        train_panel = selection["train_panel"]
        test_panel = selection["test_panel"]

        train_results = evaluate_factors_cross_sectional(
            train_panel, factor_map, min_stocks=IC_MIN_STOCKS)
        test_results = evaluate_factors_cross_sectional(
            test_panel, factor_map, min_stocks=IC_MIN_STOCKS)

        ic_table = build_ic_table(factor_map, train_results, test_results)
        print("\n" + "=" * 78)
        print("  横截面 IC / IC IR 评价（样本内 vs 样本外）")
        print("=" * 78)
        print(format_ic_table(ic_table).to_string(index=False))

        print("\n  明细（标准差 / IC>0 占比 / 有效天数）：")
        detail_ic = pd.DataFrame({
            "因子名": ic_table["因子名"],
            "样本内IC标准差": ic_table["样本内IC标准差"].map(lambda x: f"{x:.3f}"),
            "样本内IC>0占比": ic_table["样本内IC>0占比"].map(lambda x: f"{x:.1%}"),
            "样本内有效天数": ic_table["样本内有效天数"],
            "样本外IC标准差": ic_table["样本外IC标准差"].map(lambda x: f"{x:.3f}"),
            "样本外IC>0占比": ic_table["样本外IC>0占比"].map(lambda x: f"{x:.1%}"),
            "样本外有效天数": ic_table["样本外有效天数"],
        })
        print(detail_ic.to_string(index=False))
        print("=" * 78)

        ic_table["备注"] = SURVIVOR_NOTE
        ic_path = os.path.join(OUTPUT_DIR, "横截面IC评价.csv")
        ic_table.to_csv(ic_path, index=False, encoding="utf-8-sig")
        print(f"\n  横截面 IC 评价已保存：{ic_path}")

        plot_ic_series(
            train_results,
            title=f"样本内：横截面 Rank IC 时序（预测未来 {IC_HORIZON} 日收益）",
            save_path=os.path.join(OUTPUT_DIR, "横截面IC时序_样本内.png"),
        )
        plot_ic_series(
            test_results,
            title=f"样本外：横截面 Rank IC 时序（预测未来 {IC_HORIZON} 日收益）",
            save_path=os.path.join(OUTPUT_DIR, "横截面IC时序_样本外.png"),
        )
    else:
        print("  无因子入选，跳过横截面 IC 评价与 IC 时序图")

    # ========== 扩展因子版：新旧两版指标对比 ==========
    if USE_EXPANDED_FACTORS:
        cols = ["年化收益率", "年化波动率", "最大回撤", "夏普比率", "信息比率", "超额收益"]
        old_path = os.path.join(PROJECT_ROOT, "output", "回测指标汇总.csv")
        new_path = os.path.join(OUTPUT_DIR, "回测指标汇总.csv")
        old_df = pd.read_csv(old_path, encoding="utf-8-sig").set_index("阶段")
        new_df = pd.read_csv(new_path, encoding="utf-8-sig").set_index("阶段")
        rows = []
        for seg in ["样本内", "样本外"]:
            rows.append(pd.concat(
                [pd.Series({"版本": "原 8 因子兜底版", "阶段": seg}),
                 old_df.loc[seg, cols]], axis=0))
            rows.append(pd.concat(
                [pd.Series({"版本": "扩展因子版", "阶段": seg}),
                 new_df.loc[seg, cols]], axis=0))
        print("\n" + "=" * 92)
        print("  因子池扩充前后：新旧两版等权组合指标对比")
        print("=" * 92)
        print(pd.DataFrame(rows).to_string(index=False))
        print("=" * 92)

    # ========== 7. 完成 ==========
    print("\n" + "=" * 72)
    print("  回测完成！输出文件：")
    for f in [
        "因子选取评分表.csv", "因子相关性矩阵.csv",
        "成分股明细.csv", "组合指标.csv",
        "回测指标汇总.csv", "三策略对比表.csv",
        "交易明细.csv", "未平仓交易.csv",
        "组合净值_样本内.png", "组合净值_样本外.png",
        "组合净值_买卖点_样本内.png", "组合净值_买卖点_样本外.png",
        "单票买卖点示例.png",
        "横截面IC评价.csv",
        "横截面IC时序_样本内.png", "横截面IC时序_样本外.png",
    ]:
        print(f"    output/{f}")
    print(f"\n  ⚠️ {SURVIVOR_NOTE}")
    print("=" * 72)


if __name__ == "__main__":
    main()
