# -*- coding: utf-8 -*-
"""
第二步：按三条规则确定最终因子集
==================================
规则（逐条执行，不简化）：
1. 保留 单侧 NW p < 0.1 的因子
2. 剔除 样本内外方向不一致的因子
3. 在剩下的因子里按 |样本内ICIR| 从高到低，剔除与已保留因子 |横截面相关| > 0.7 的
   （保留 ICIR 更高的那个）

输出：output/因子入选建议.csv
列：因子、分组、样本内ICIR、单侧NW_p、与已选各因子的相关性、是否入选、方向、建议权重

运行：python analysis/factor_select_ext.py
"""

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUT_DIR = os.path.join(ROOT, "output")
P_MAX, CORR_MAX = 0.1, 0.7


def main():
    res = pd.read_csv(os.path.join(OUT_DIR, "候选因子全量检验.csv"), encoding="utf-8-sig")
    corr = pd.read_csv(os.path.join(OUT_DIR, "因子相关性矩阵_全量.csv"),
                       index_col=0, encoding="utf-8-sig")

    res = res.rename(columns={"样本内IC均值": "IC", "样本内ICIR": "ICIR",
                              "样本外IC均值": "OOS", "p单侧NW": "p单侧NW",
                              "样本内外方向一致": "方向一致"})

    # ---- 规则 1：单侧 NW p < 0.1 ----
    step1 = res[res["p单侧NW"] < P_MAX].copy()
    # ---- 规则 2：剔除方向不一致 ----
    step2 = step1[step1["方向一致"] == "是"].copy()
    step2 = step2.sort_values("ICIR", key=lambda s: s.abs(), ascending=False)

    # ---- 规则 3：相关性去重（|corr| > 0.7 只留 ICIR 更高者）----
    kept, dropped = [], {}
    for _, row in step2.iterrows():
        name = row["因子"]
        conflict = None
        for k in kept:
            c = float(corr.loc[name, k])
            if abs(c) > CORR_MAX:
                conflict = (k, c)
                break
        if conflict is None:
            kept.append(name)
        else:
            dropped[name] = conflict

    final = step2[step2["因子"].isin(kept)].copy()
    w = final["ICIR"].abs() / final["ICIR"].abs().sum()

    rows = []
    for name, row in res.set_index("因子").iterrows():
        is_in = name in kept
        if is_in:
            corr_txt = "—"
            weight = float(final.loc[final["因子"] == name, "ICIR"].abs().iloc[0]
                           / final["ICIR"].abs().sum())
        elif name in dropped:
            c_name, c_val = dropped[name]
            corr_txt = f"与{c_name} {c_val:+.3f}（>0.7，被剔除）"
            weight = None
        else:
            corr_txt = ""
            weight = None
        rows.append({
            "因子": name,
            "分组": row["分组"],
            "样本内ICIR": round(float(row["ICIR"]), 4),
            "单侧NW_p": round(float(row["p单侧NW"]), 4),
            "与已选各因子的相关性": corr_txt,
            "是否入选": "是" if is_in else "否",
            "方向": int(1 if row["IC"] > 0 else -1),
            "建议权重": round(weight, 4) if weight is not None else None,
        })

    out = pd.DataFrame(rows)
    out = pd.concat([out[out["是否入选"] == "是"], out[out["是否入选"] == "否"]])
    out.to_csv(os.path.join(OUT_DIR, "因子入选建议.csv"), index=False, encoding="utf-8-sig")

    print(f"规则1（单侧NW p<0.1）：{len(step1)} 个 -> "
          + "、".join(step1["因子"].tolist()))
    dropped_dir = step1[step1["方向一致"] == "否"]["因子"].tolist()
    print(f"规则2（剔除方向不一致）：剩 {len(step2)} 个，剔除 "
          + ("、".join(dropped_dir) if dropped_dir else "无"))
    print(f"规则3（|corr|>0.7 去重）：剩 {len(kept)} 个"
          + ("" if not dropped else "，剔除 " + "、".join(dropped)))

    print("\n最终入选：")
    print(final[["因子", "分组", "ICIR", "p单侧NW", "IC", "OOS"]]
          .assign(权重=w.round(4)).round(4).to_string(index=False))
    print(f"\n最终入选数量 N = {len(kept)}")

    if len(kept) < 2:
        print("未达 2 个")
    print(f"\n已保存：{os.path.join(OUT_DIR, '因子入选建议.csv')}")


if __name__ == "__main__":
    main()
