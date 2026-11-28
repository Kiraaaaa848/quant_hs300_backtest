# -*- coding: utf-8 -*-
"""因子选取模块（IC/IR 检验之前的一步）。"""
import numpy as np
import pandas as pd

from factor.factor_pool import (
    FACTOR_META,
    FACTOR_NAMES,
    Z_COLUMNS,
    compute_candidate_factors,
)
from factor.ic_analysis import calc_cross_sectional_ic, calc_ic_stats

# 硬规则阈值
IC_MIN = 0.02          # |IC 均值| 低于该值淘汰
ICIR_MIN = 0.3         # |ICIR| 低于该值淘汰
CORR_MAX = 0.7         # 两因子 |相关性| 超过该值时只留 ICIR 更高的


def _split_data(df_dict: dict, split_date: str) -> tuple:
    """按切分日把每只股票的行情切成样本内 / 样本外"""
    split_ts = pd.to_datetime(split_date)
    train = {c: df[df.index < split_ts].copy() for c, df in df_dict.items()}
    test = {c: df[df.index >= split_ts].copy() for c, df in df_dict.items()}
    return train, test


def build_panel(df_dict: dict, horizon: int = 5) -> pd.DataFrame:
    """
    把多只股票的候选因子拼成长表面板

    返回列：date / code / 8 个因子 z 值 / fwd_ret
    fwd_ret 只在传入的这一段数据内计算，避免未来收益跨切分点泄漏。
    """
    frames = []
    for code, df in df_dict.items():
        f = compute_candidate_factors(df)
        f["fwd_ret"] = f["close"].shift(-horizon) / f["close"] - 1.0

        keep = Z_COLUMNS + ["fwd_ret"]
        f = f[keep].copy()
        f.insert(0, "code", code)
        f.index.name = "date"
        frames.append(f.reset_index())

    return pd.concat(frames, ignore_index=True)


def calc_factor_autocorr(panel: pd.DataFrame) -> dict:
    """
    因子自相关：每只股票因子 z 值序列的 lag-1 自相关，取横截面中位数

    自相关越高，说明因子变化越慢、换手越低；越低则因子越“跳”，
    交易成本和信号稳定性都更差。
    """
    result = {}
    for name in FACTOR_NAMES:
        col = FACTOR_META[name]["col"]
        values = []
        for _, g in panel.groupby("code"):
            s = g[col].dropna()
            if len(s) > 50:
                values.append(s.autocorr(1))
        result[name] = float(np.nanmedian(values)) if values else np.nan
    return result


def calc_factor_corr_matrix(panel: pd.DataFrame, min_stocks: int = 20) -> pd.DataFrame:
    """
    因子间相关系数矩阵：先算每个交易日的横截面 Spearman 相关，再按日平均

    这样得到的是“同一时点不同股票之间”的因子相关性，
    而不是把时间维度混在一起的混合相关。
    """
    n = len(FACTOR_NAMES)
    acc = {(i, j): [] for i in range(n) for j in range(i + 1, n)}

    for _, g in panel.groupby("date"):
        if len(g) < min_stocks:
            continue
        for (i, j), values in acc.items():
            sub = g[[Z_COLUMNS[i], Z_COLUMNS[j]]].dropna()
            if len(sub) < min_stocks:
                continue
            v = sub[Z_COLUMNS[i]].rank().corr(sub[Z_COLUMNS[j]].rank())
            if not pd.isna(v):
                values.append(v)

    mat = np.eye(n)
    for (i, j), values in acc.items():
        c = float(np.mean(values)) if values else np.nan
        mat[i, j] = mat[j, i] = c

    return pd.DataFrame(mat, index=FACTOR_NAMES, columns=FACTOR_NAMES)


def _factor_stats(panel: pd.DataFrame, min_stocks: int) -> dict:
    """逐个因子计算样本内/样本外 IC 序列与统计量"""
    out = {}
    for name in FACTOR_NAMES:
        col = FACTOR_META[name]["col"]
        ic = calc_cross_sectional_ic(panel, col, min_stocks=min_stocks)
        out[name] = {"ic": ic, "stats": calc_ic_stats(ic)}
    return out


def _build_score_table(train_stats: dict, test_stats: dict, autocorr: dict) -> pd.DataFrame:
    rows = []
    for name in FACTOR_NAMES:
        tr = train_stats[name]
        te = test_stats[name]
        st, st_out = tr["stats"], te["stats"]
        ic_mean = st["IC均值"]
        oos_mean = st_out["IC均值"]

        if pd.isna(ic_mean) or pd.isna(oos_mean):
            consistent = True
        else:
            consistent = bool(np.sign(ic_mean) == np.sign(oos_mean))

        rows.append({
            "因子名": name,
            "经济含义": FACTOR_META[name]["meaning"],
            "计算口径": FACTOR_META[name]["calc"],
            "样本内IC均值": ic_mean,
            "样本内|IC|均值": tr["ic"].abs().mean(),
            "样本内IC标准差": st["IC标准差"],
            "样本内ICIR": st["IC IR"],
            "样本内|ICIR|": abs(st["IC IR"]) if not pd.isna(st["IC IR"]) else np.nan,
            "样本内IC>0占比": st["IC>0占比"],
            "因子自相关": autocorr[name],
            "样本外IC均值": oos_mean,
            "样本外ICIR": st_out["IC IR"],
            "样本内外方向一致": "是" if consistent else "否",
        })
    return pd.DataFrame(rows)


def _apply_rules(
    score: pd.DataFrame,
    corr: pd.DataFrame,
    fallback_top_k: int,
    ic_min: float = IC_MIN,
    icir_min: float = ICIR_MIN,
    corr_max: float = CORR_MAX,
) -> pd.DataFrame:
    """
    按硬规则筛选因子；若全部淘汰，则按 |ICIR| 兜底保留至多 fallback_top_k 个

    返回带 是否入选 / 状态 / 方向 / 权重 / 理由 的评分表
    """
    n = len(score)
    selected_flag = ["否"] * n
    status = ["淘汰"] * n
    detail = [""] * n
    passed = []

    # ---------- 硬规则 ----------
    for i, row in score.iterrows():
        reasons = []
        if pd.isna(row["样本内IC均值"]) or abs(row["样本内IC均值"]) < ic_min:
            reasons.append(f"|IC|={abs(row['样本内IC均值']):.4f} < {ic_min}")
        if pd.isna(row["样本内ICIR"]) or abs(row["样本内ICIR"]) < icir_min:
            reasons.append(f"|ICIR|={abs(row['样本内ICIR']):.4f} < {icir_min}")
        if row["样本内外方向一致"] == "否":
            reasons.append(
                f"样本内 IC={row['样本内IC均值']:+.4f}，样本外 IC={row['样本外IC均值']:+.4f}，方向翻转"
            )

        if reasons:
            detail[i] = "；".join(reasons)
        else:
            passed.append(i)
            detail[i] = "通过全部硬规则"

    # ---------- 相关性去重（只处理通过硬规则的因子） ----------
    kept = []
    for i in sorted(passed, key=lambda x: -abs(score.loc[x, "样本内|ICIR|"])):
        name = score.loc[i, "因子名"]
        conflict = None
        for j in kept:
            if abs(corr.loc[name, score.loc[j, "因子名"]]) > corr_max:
                conflict = j
                break
        if conflict is None:
            kept.append(i)
        else:
            detail[i] = (
                f"与{score.loc[conflict, '因子名']}相关性="
                f"{corr.loc[name, score.loc[conflict, '因子名']]:.3f} > {corr_max}，"
                f"保留 ICIR 更高的{score.loc[conflict, '因子名']}"
            )

    # ---------- 兜底 ----------
    fallback = False
    if len(kept) == 0 and fallback_top_k > 0:
        fallback = True
        candidates = [
            i for i in range(n)
            if score.loc[i, "样本内外方向一致"] == "是"
            and not pd.isna(score.loc[i, "样本内|ICIR|"])
        ]
        candidates.sort(key=lambda x: -abs(score.loc[x, "样本内|ICIR|"]))
        for i in candidates:
            if len(kept) >= fallback_top_k:
                break
            name = score.loc[i, "因子名"]
            conflict = None
            for j in kept:
                if abs(corr.loc[name, score.loc[j, "因子名"]]) > corr_max:
                    conflict = j
                    break
            if conflict is not None:
                detail[i] = (
                    f"兜底候选，但与{score.loc[conflict, '因子名']}相关性="
                    f"{corr.loc[name, score.loc[conflict, '因子名']]:.3f} > {corr_max}"
                )
                continue
            kept.append(i)
            detail[i] = (
                f"无因子通过硬规则，按|ICIR|排序兜底保留；"
                f"|IC|={abs(score.loc[i, '样本内IC均值']):.4f}(<{ic_min})，"
                f"|ICIR|={abs(score.loc[i, '样本内ICIR']):.4f}(<{icir_min})"
            )

    # ---------- 方向与权重 ----------
    score["方向"] = np.nan
    score["权重"] = np.nan
    weights = [abs(score.loc[i, "样本内|ICIR|"]) for i in kept]
    total = float(np.nansum(weights))

    for i in kept:
        selected_flag[i] = "是"
        status[i] = "兜底入选（未通过硬规则）" if fallback else "入选（通过硬规则）"
        score.loc[i, "方向"] = 1 if score.loc[i, "样本内IC均值"] >= 0 else -1
        score.loc[i, "权重"] = (
            abs(score.loc[i, "样本内|ICIR|"]) / total if total > 0 else 1.0 / len(kept)
        )

    score["是否入选"] = selected_flag
    score["入选状态"] = status
    score["入选/淘汰理由"] = detail

    return score


def run_factor_selection(
    df_dict: dict,
    split_date: str,
    horizon: int = 5,
    min_stocks: int = 20,
    fallback_top_k: int = 2,
    ic_min: float = IC_MIN,
    icir_min: float = ICIR_MIN,
    corr_max: float = CORR_MAX,
) -> dict:
    """
    执行完整因子选取流程

    步骤：
    1. 只用样本内数据构造面板，计算 IC 均值、|IC| 均值、ICIR、IC>0 占比、因子自相关
    2. 用样本外 IC 只做“方向是否翻转”的硬规则检查（不参与定方向、不定权重）
    3. 计算样本内因子间相关性矩阵（横截面 Spearman 按日平均）
    4. 应用硬规则；若无因子通过，按 |ICIR| 兜底保留 fallback_top_k 个
    5. 方向 = 样本内 IC 符号；权重 = |ICIR| 归一化

    返回
    ----
    dict
        score / corr / selected / train_panel / test_panel
    """
    train_dict, test_dict = _split_data(df_dict, split_date)
    train_panel = build_panel(train_dict, horizon=horizon)
    test_panel = build_panel(test_dict, horizon=horizon)

    train_stats = _factor_stats(train_panel, min_stocks)
    test_stats = _factor_stats(test_panel, min_stocks)
    autocorr = calc_factor_autocorr(train_panel)
    corr = calc_factor_corr_matrix(train_panel, min_stocks=min_stocks)

    score = _build_score_table(train_stats, test_stats, autocorr)
    score = _apply_rules(
        score, corr, fallback_top_k,
        ic_min=ic_min, icir_min=icir_min, corr_max=corr_max,
    )

    # 最终因子表（只保留入选行）
    selected_rows = score[score["是否入选"] == "是"].copy()
    selected = []
    for _, row in selected_rows.iterrows():
        selected.append({
            "因子名": row["因子名"],
            "列名": FACTOR_META[row["因子名"]]["col"],
            "方向": int(row["方向"]),
            "权重": float(row["权重"]),
        })

    # 把综合分数附加到面板，供后续 IC 检验使用
    for panel in (train_panel, test_panel):
        if selected:
            score_series = pd.Series(0.0, index=panel.index)
            for item in selected:
                score_series = score_series.add(
                    item["权重"] * item["方向"] * panel[item["列名"]].values
                )
            panel["composite_score"] = score_series.values
        else:
            panel["composite_score"] = np.nan

    return {
        "score": score,
        "corr": corr,
        "selected": pd.DataFrame(selected),
        "train_panel": train_panel,
        "test_panel": test_panel,
    }
