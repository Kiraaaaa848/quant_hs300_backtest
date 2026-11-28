# -*- coding: utf-8 -*-
"""
全量候选因子检验（32 个 = 原有 8 个 + 扩展 24 个）
=====================================================
输出：
- output/候选因子全量检验.csv     每个因子的 IC / ICIR / 自相关 / 样本内外方向 / 显著性
- output/因子相关性矩阵_全量.csv   横截面 Spearman 按日平均的相关性矩阵

口径与 factor/selection.py 保持一致：
- 样本：main.py 的同一批 40 只（2018 年 close*volume 均值排名前 40）
- 因子：Winsorize(expanding ±3σ) + Z-score(expanding)
- IC：每日横截面 Spearman（因子 vs 未来 5 日收益），有效股票数 < 20 的日子记为 NaN
- 显著性：朴素 t、Newey-West(HAC, lag=4) 两种；同时给双侧和单侧 p
  （单侧的依据：方向由样本内 IC 符号先验确定，检验的是“IC 是否朝该方向显著大于 0”）
- 样本内 = 2018-02-01 ~ 2021-12-31，样本外 = 2022-01-01 起，只用于方向一致性检查

运行：
    python analysis/factor_scan_all.py
"""

import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from factor.factor_pool import FACTOR_META, compute_candidate_factors  # noqa: E402
from factor.factor_pool_ext import FACTOR_META_EXT, compute_ext_factors  # noqa: E402
from data.fundamental import build_fund_dict  # noqa: E402

CACHE = os.path.join(ROOT, "cache")
OUT_DIR = os.path.join(ROOT, "output")
MIN_ROWS, START_DL, END_DL = 1500, pd.Timestamp("2018-02-01"), pd.Timestamp("2024-12-01")
TOP_N, RANK_YEAR, SPLIT, H = 40, 2018, pd.Timestamp("2022-01-01"), 5
L_NW, MIN_STOCKS = 4, 20


def load_daily():
    data = {}
    for fn in os.listdir(CACHE):
        if not fn.endswith(".csv"):
            continue
        code = fn[:-4]
        try:
            df = pd.read_csv(os.path.join(CACHE, fn), parse_dates=["date"], index_col="date")
        except Exception:
            continue
        need = {"open", "high", "low", "close", "volume", "turnover"}
        if not need.issubset(df.columns) or len(df) < MIN_ROWS:
            continue
        if df.index.min() > START_DL or df.index.max() < END_DL:
            continue
        data[code] = df.sort_index()
    return data


def select_sample(data):
    rows = []
    for c, df in data.items():
        y = df[df.index.year == RANK_YEAR]
        if len(y) < 60:
            continue
        rows.append((c, float((y["close"] * y["volume"]).mean())))
    r = pd.DataFrame(rows, columns=["code", "amt"]).sort_values("amt", ascending=False)
    return r.head(TOP_N)["code"].tolist()


def row_ic(X, Y, min_n=MIN_STOCKS):
    """逐行 Spearman IC（先按行排名，再算行内 Pearson）"""
    Xr, Yr = X.rank(axis=1), Y.rank(axis=1)
    V = np.isfinite(Xr.to_numpy()) & np.isfinite(Yr.to_numpy())
    x = np.where(V, Xr.to_numpy(), 0.0)
    y = np.where(V, Yr.to_numpy(), 0.0)
    n = V.sum(1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx, my = x.sum(1) / n, y.sum(1) / n
        dx = np.where(V, x - mx[:, None], 0.0)
        dy = np.where(V, y - my[:, None], 0.0)
        cov = (dx * dy).sum(1) / n
        vx, vy = (dx ** 2).sum(1) / n, (dy ** 2).sum(1) / n
        ic = cov / np.sqrt(vx * vy)
    ic[(n < min_n) | (vx <= 0) | (vy <= 0)] = np.nan
    return pd.Series(ic, index=X.index)


def nw_t(ic, L=L_NW):
    """Newey-West HAC(lag=4) 修正后的 t 值"""
    e = ic.dropna().to_numpy()
    n = len(e)
    if n < 10:
        return np.nan
    m = e.mean()
    d = e - m
    s = float(d @ d) / n
    for l in range(1, L + 1):
        s += 2.0 * (1.0 - l / (L + 1.0)) * float(d[l:] @ d[:-l]) / n
    return m / math.sqrt(max(s, 1e-18) / n)


def p_two_sided(t):
    return math.erfc(abs(t) / math.sqrt(2.0)) if not pd.isna(t) else np.nan


def main():
    data = load_daily()
    codes = select_sample(data)
    print(f"日线缓存 {len(data)} 只 → 样本 {len(codes)} 只")

    print("读取/抓取基本面数据（已缓存则直接读）……")
    fund = build_fund_dict(codes, verbose=True)
    print(f"基本面可用：{len(fund)}/{len(codes)} 只")

    names, groups, frames, fwd = [], [], {}, {}
    for code in codes:
        df = data[code]
        pool = compute_candidate_factors(df)
        ext = compute_ext_factors(df, fund=fund.get(code))

        for name, meta in FACTOR_META.items():
            frames.setdefault(name, {})[code] = pool[meta["col"]]
            if name not in names:
                names.append(name)
                groups.append("原有")
        for name, meta in FACTOR_META_EXT.items():
            frames.setdefault(name, {})[code] = ext[f"{meta['raw']}_z"]
            if name not in names:
                names.append(name)
                groups.append(meta["group"])

        fwd[code] = df["close"].shift(-H) / df["close"] - 1.0

    wide = {k: pd.DataFrame(v).sort_index() for k, v in frames.items()}
    fwd_wide = pd.DataFrame(fwd).sort_index()
    inner = pd.Series(fwd_wide.index < SPLIT, index=fwd_wide.index)

    rows = []
    for name, grp in zip(names, groups):
        X = wide[name]
        ic_all = row_ic(X, fwd_wide)
        ic_in, ic_out = ic_all[inner], ic_all[~inner]
        m, sd = float(ic_in.mean()), float(ic_in.std(ddof=1))
        n = int(ic_in.notna().sum())
        t_nv = m / (sd / math.sqrt(n)) if n > 1 and sd > 0 else np.nan
        t_nw = nw_t(ic_in)
        p2_nv, p2_nw = p_two_sided(t_nv), p_two_sided(t_nw)
        p1_nv = p2_nv / 2 if m > 0 else 1 - p2_nv / 2
        p1_nw = p2_nw / 2 if m > 0 else 1 - p2_nw / 2

        ac = np.nanmedian([X[c].dropna().autocorr(1) for c in X.columns if X[c].notna().sum() > 50])

        oos = float(ic_out.mean()) if ic_out.notna().any() else np.nan
        same = bool(np.sign(m) == np.sign(oos)) if not (pd.isna(m) or pd.isna(oos)) else True

        rows.append({
            "因子": name, "分组": grp,
            "样本内IC均值": m, "样本内IC标准差": sd,
            "样本内ICIR": m / sd if sd > 0 else np.nan,
            "IC>0占比": float((ic_in > 0).mean()) if n else np.nan,
            "有效天数": n,
            "因子自相关": ac,
            "样本外IC均值": oos,
            "样本内外方向一致": "是" if same else "否",
            "t朴素": t_nv, "p双侧朴素": p2_nv, "p单侧朴素": p1_nv,
            "t_NW": t_nw, "p双侧NW": p2_nw, "p单侧NW": p1_nw,
        })

    res = pd.DataFrame(rows)
    res["过单侧NW_0.1"] = res["p单侧NW"] < 0.1
    res = res.sort_values("p单侧NW").reset_index(drop=True)

    # ---------- 相关性矩阵（横截面 Spearman 按日平均）----------
    all_dates = [d for d in wide[names[0]].index if inner.get(d, False)]
    acc = np.zeros((len(names), len(names)))
    cnt = 0
    for dt in all_dates:
        sub = pd.DataFrame({nm: wide[nm].loc[dt] for nm in names}).dropna(thresh=MIN_STOCKS)
        if len(sub) < MIN_STOCKS:
            continue
        ranked = sub.rank()
        corr = ranked.corr().to_numpy()
        acc += np.nan_to_num(corr)
        cnt += 1
    corr_mat = pd.DataFrame(acc / max(cnt, 1), index=names, columns=names)

    # ---------- 输出 ----------
    os.makedirs(OUT_DIR, exist_ok=True)
    show = res.copy()
    for c in show.columns:
        if show[c].dtype.kind == "f":
            show[c] = show[c].round(4)
    show.to_csv(os.path.join(OUT_DIR, "候选因子全量检验.csv"), index=False, encoding="utf-8-sig")
    corr_mat.round(4).to_csv(os.path.join(OUT_DIR, "因子相关性矩阵_全量.csv"),
                             encoding="utf-8-sig")

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print(f"\n样本内有效天数均值 {int(res['有效天数'].median())}，相关性矩阵用 {cnt} 个交易日")
    print(res[["因子", "分组", "样本内IC均值", "样本内ICIR", "样本外IC均值",
               "样本内外方向一致", "t_NW", "p双侧NW", "p单侧NW", "过单侧NW_0.1"]]
          .round(4).to_string(index=False))

    passed = res[(res["p单侧NW"] < 0.1) & (res["样本内外方向一致"] == "是")]
    print(f"\n单侧 NW p<0.1 且样本内外同向的因子 {len(passed)} 个：")
    print(", ".join(f"{r['因子']}({r['样本内ICIR']:.3f})" for _, r in passed.iterrows()))


if __name__ == "__main__":
    main()
