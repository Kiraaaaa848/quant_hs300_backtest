# -*- coding: utf-8 -*-
"""
绘图模块
========
1. plot_portfolio_net_value：组合净值 vs 沪深300，可选标注组合层面的建仓/清仓点
2. plot_single_stock_trades：单票净值与买卖点
3. plot_ic_series：入选因子的横截面 IC 时序图

买卖点约定：
- 红色向上三角 ▲：建仓（组合持仓只数 0 → 正）/ 买点
- 绿色向下三角 ▼：清仓（组合持仓只数 正 → 0）/ 卖点

⚠️ 谨记：所有图标题都会标注"当前成分股近似历史成分，存在幸存者偏差"，
以免读者误把结果当作真实可复现的业绩。
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

# 中文显示
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BUY_COLOR = "#d62728"
SELL_COLOR = "#2ca02c"


def _save_figure(fig, save_path):
    """支持单个路径或路径列表，保存后关闭图"""
    if not save_path:
        return
    paths = save_path if isinstance(save_path, (list, tuple)) else [save_path]
    for p in paths:
        plt.savefig(p, dpi=150, bbox_inches="tight")
        print(f"图表已保存至: {p}")


def _mark_trade_points(ax, net_value, dates, marker, color, label):
    """在净值曲线的指定日期上打三角标记（日期不在曲线中则跳过）"""
    valid = [d for d in dates if d in net_value.index]
    if valid:
        ys = net_value.loc[valid].values
        ax.scatter(valid, ys, marker=marker, color=color, s=90,
                   zorder=5, edgecolors="white", linewidths=0.6, label=label)
    else:
        # 没有事件时也画一个空图例，保证图例完整
        ax.scatter([], [], marker=marker, color=color, s=90,
                   edgecolors="white", linewidths=0.6, label=label)


def plot_portfolio_net_value(
    benchmark_net: pd.Series,
    portfolio_net: pd.Series,
    title: str = "组合净值 vs 沪深300",
    save_path=None,
    buy_dates=None,
    sell_dates=None,
):
    """
    绘制组合净值与基准净值对比图（均归一化到 1.0 起始）

    参数
    ----
    benchmark_net : pd.Series
        沪深300 净值
    portfolio_net : pd.Series
        等权组合净值
    buy_dates : list
        组合层面建仓日（持仓只数 0 → 正）
    sell_dates : list
        组合层面清仓日（持仓只数 正 → 0）
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(benchmark_net.index, benchmark_net.values,
            label="沪深300买入持有", color="#ff7f0e", linewidth=1.5, linestyle="--")
    ax.plot(portfolio_net.index, portfolio_net.values,
            label="等权组合（双均线+多因子）", color="#2ca02c", linewidth=2.0)

    _mark_trade_points(ax, portfolio_net, buy_dates or [], "^",
                       BUY_COLOR, "建仓（持仓只数 0→正）")
    _mark_trade_points(ax, portfolio_net, sell_dates or [], "v",
                       SELL_COLOR, "清仓（持仓只数 正→0）")

    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("日期", fontsize=12)
    ax.set_ylabel("净值（归一化，起始=1.0）", fontsize=12)
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    fig.autofmt_xdate()
    plt.tight_layout()

    _save_figure(fig, save_path)
    plt.close(fig)


def plot_single_stock_trades(
    daily_net_value: pd.Series,
    buy_dates: list,
    sell_dates: list,
    code: str,
    title: str = None,
    save_path=None,
):
    """
    绘制单票净值曲线并标注买点/卖点（净值归一化到 1.0）

    参数
    ----
    daily_net_value : pd.Series
        单票每日净值（以该票初始资金为 1.0）
    buy_dates : list
        成交买入日
    sell_dates : list
        成交卖出日
    """
    net = daily_net_value / daily_net_value.iloc[0]

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(net.index, net.values, label=f"{code} 净值",
            color="#1f77b4", linewidth=1.8)

    _mark_trade_points(ax, net, buy_dates or [], "^", BUY_COLOR, "买点")
    _mark_trade_points(ax, net, sell_dates or [], "v", SELL_COLOR, "卖点")

    ax.set_title(
        title or f"{code} 单票买卖点示例（双均线 + 多因子过滤）",
        fontsize=15, fontweight="bold")
    ax.set_xlabel("日期", fontsize=12)
    ax.set_ylabel("净值（归一化，起始=1.0）", fontsize=12)
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    fig.autofmt_xdate()
    plt.tight_layout()

    _save_figure(fig, save_path)
    plt.close(fig)


def plot_ic_series(
    ic_results: dict,
    title: str = "横截面 Rank IC 时序（预测未来 5 日收益）",
    save_path: str = None,
):
    """
    绘制 4 个因子的横截面 IC 时序（每因子一个子图）

    参数
    ----
    ic_results : dict
        {因子名: {"ic_series": Series, "stats": dict}}
    """
    names = list(ic_results.keys())
    fig, axes = plt.subplots(len(names), 1, figsize=(14, 3 * len(names)), sharex=True)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

    for ax, name, color in zip(axes, names, colors):
        ic = ic_results[name]["ic_series"].dropna()
        stats = ic_results[name]["stats"]

        ax.plot(ic.index, ic.values, color=color, linewidth=1.0, label="IC")
        ax.axhline(0, color="black", linewidth=0.8)
        if not pd.isna(stats["IC均值"]):
            ax.axhline(stats["IC均值"], color="orange", linewidth=1.2,
                       linestyle="--", label=f"IC均值 {stats['IC均值']:+.3f}")

        ax.set_ylabel("IC", fontsize=10)
        ax.set_title(
            f"{name}　IC均值={stats['IC均值']:+.3f}　IC_IR={stats['IC IR']:+.3f}",
            fontsize=11, loc="left",
        )
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.autofmt_xdate()
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"图表已保存至: {save_path}")
    plt.close()
