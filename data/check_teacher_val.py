#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
新老师在验证集上的检查（7.7）：一次打出决定「这位老师能不能用」的几项读数。
  - 数字质量：中位数，以及 < 0.5 的件占多少（这些件在集成时会被剔除）
  - 量表有没有塌：E、S 各自的最高概率数字用到了几个不同的值
  - 和已有老师是否一致：E-E、S-S 分开算方向一致率（各自在等级内做 z-score，两边分差都不为 0 的对才计入）
第一位老师没有可比的对象，不给 --old 即可。
"""
import argparse, json, statistics as st
from collections import defaultdict

MIN_MASS = 0.5


def load(path):
    sc = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            sc.setdefault(r["key"], r)          # 重复写入的行只认第一次
    return sc


def zscores(sc):
    by = defaultdict(list)
    for r in sc.values():
        if r["digit_mass"] >= MIN_MASS:
            by[r["grade"]].append(r["score"])
    stat = {g: (st.fmean(v), st.pstdev(v) or 1.0) for g, v in by.items()}
    return {k: (r["score"] - stat[r["grade"]][0]) / stat[r["grade"]][1]
            for k, r in sc.items() if r["digit_mass"] >= MIN_MASS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True, help="新老师在验证集上的 jsonl")
    ap.add_argument("--old", nargs="*", default=[], help="已经打完的老师在验证集上的 jsonl")
    ap.add_argument("--pairs", default="data/intragrade/val_pairs.json")
    a = ap.parse_args()

    new = load(a.new)
    mass = sorted(r["digit_mass"] for r in new.values())
    low = sum(m < MIN_MASS for m in mass)
    print(f"[{a.new}] {len(new)} 件")
    print(f"  数字质量  中位 {st.median(mass):.4f}   < {MIN_MASS} 的件 {low}（{low / len(mass):.1%}）")
    for g in "ES":
        used = {r["argmax_digit"] for r in new.values() if r["grade"] == g}
        sd = st.pstdev([r["score"] for r in new.values() if r["grade"] == g])
        print(f"  {g} 档  最高概率数字用到 {len(used)} 个不同的值 {sorted(used)}   期望分标准差 {sd:.2f}")

    pairs = json.load(open(a.pairs, encoding="utf-8"))
    zn = zscores(new)
    for op in a.old:
        zo = zscores(load(op))
        print(f"  与 {op} 的方向一致率：")
        for g in "ES":
            agree = n = 0
            for p in pairs:
                if p["grade"] != g:
                    continue
                ka, kb = f"{p['query']}\t{p['a']}", f"{p['query']}\t{p['b']}"
                if not all(k in z for k in (ka, kb) for z in (zn, zo)):
                    continue
                dn, do = zn[ka] - zn[kb], zo[ka] - zo[kb]
                if dn == 0 or do == 0:
                    continue
                n += 1
                agree += (dn > 0) == (do > 0)
            print(f"    {g}-{g}  {agree / n:.3f}（n={n}）" if n else f"    {g}-{g}  没有可比的对")


if __name__ == "__main__":
    main()