#!/usr/bin/env python
"""多教师集成：同等级内 z-score → 平均分差 → 方向一致性过滤，给同等级候选对打标签（偏好 / 平局 / 丢弃）。
只给 --pairs 和 --teachers 时只做诊断；再给 --delta 和 --out 才写出标签文件。"""
import argparse, json, os, statistics as st
from collections import Counter, defaultdict
from itertools import combinations


def load_teacher(path, min_mass=0.0):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    sc, dup, maxdiff, low = {}, 0, 0.0, set()
    for r in rows:
        if r.get("digit_mass", 1.0) < min_mass:
            low.add(r["key"])
            continue
        k = r["key"]
        if k in sc:
            dup += 1
            maxdiff = max(maxdiff, abs(sc[k][0] - r["score"]))
        else:
            sc[k] = (r["score"], r["grade"])
    for k in low & set(sc):
        del sc[k]                      # 同一 key 只要有一行数字质量不够，就整件视为缺分
    name = rows[0].get("model", os.path.basename(path)) if rows else os.path.basename(path)
    return name, sc, len(rows), dup, maxdiff, len(low)


def zscore_within_grade(sc):
    by = defaultdict(list)
    for s, g in sc.values():
        by[g].append(s)
    stats = {g: (st.fmean(v), st.pstdev(v) or 1.0) for g, v in by.items()}
    return {k: (s - stats[g][0]) / stats[g][1] for k, (s, g) in sc.items()}, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="data/intragrade/{split}_pairs.json")
    ap.add_argument("--teachers", nargs="+", required=True, help="同一划分上各教师的 jsonl")
    ap.add_argument("--delta", type=float, default=None, help="偏好阈值：|集成分差|（z 单位）≥ delta 且方向全员一致")
    ap.add_argument("--tie", type=float, default=None, help="平局阈值：|集成分差| < tie 记平局；不给则不标平局")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-mass", type=float, default=0.5,
                    help="数字质量低于它的件视为该教师缺分，涉及的对不进集成（默认 0.5）")
    a = ap.parse_args()

    pairs = json.load(open(a.pairs, encoding="utf-8"))
    T = []
    for p in a.teachers:
        name, sc, n, dup, md, nlow = load_teacher(p, a.min_mass)
        z, stats = zscore_within_grade(sc)
        T.append((name, z))
        print(f"[教师] {name}  ←  {p}")
        print(f"   行 {n} | 数字质量<{a.min_mass} 剔除 {nlow} 件 | 去重后 {len(sc)} | 重复 {dup} | 重复之间分数最大差 {md:.4f} | 等级内 均值/标准差 "
              + "  ".join(f"{g}:{m:.2f}/{s:.2f}" for g, (m, s) in sorted(stats.items())))
    names = [n for n, _ in T]
    if len(set(names)) < len(names):
        names = [f"{n}#{i}" for i, n in enumerate(names)]

    rec, miss = [], 0
    for p in pairs:
        ka, kb = f"{p['query']}\t{p['a']}", f"{p['query']}\t{p['b']}"
        if not all(ka in z and kb in z for _, z in T):
            miss += 1
            continue
        ds = [z[ka] - z[kb] for _, z in T]
        rec.append((p, ds, st.fmean(ds)))
    print(f"\n候选对 {len(pairs)} | 所有教师都有分 {len(rec)} | 有教师缺分 {miss}")
    if not rec:
        return

    if len(T) >= 2:
        print("\n两两方向一致率（只统计两位教师各自 |分差| ≥ m 的对；0.5 = 互不相关）")
        for m in (0.0, 0.25, 0.5, 1.0):
            cells = []
            for i, j in combinations(range(len(T)), 2):
                sel = [(r[1][i], r[1][j]) for r in rec
                       if abs(r[1][i]) >= m and abs(r[1][j]) >= m and r[1][i] != 0 and r[1][j] != 0]
                agr = sum((x > 0) == (y > 0) for x, y in sel) / len(sel) if sel else float("nan")
                cells.append(f"{names[i]} vs {names[j]}: {agr:.3f} (n={len(sel)})")
            print(f"  m={m:<4} " + " | ".join(cells))

    absd = sorted(abs(r[2]) for r in rec)
    q = lambda f: absd[min(len(absd) - 1, int(f * len(absd)))]
    print(f"\n|集成分差|（z 单位）分位数  25% {q(.25):.2f}  50% {q(.5):.2f}  75% {q(.75):.2f}  90% {q(.9):.2f}")
    agree = [all(d != 0 and (d > 0) == (r[1][0] > 0) for d in r[1]) for r in rec]
    print(f"方向全员一致的对 {sum(agree)} / {len(rec)}（{sum(agree)/len(rec):.1%}）")
    print("各 δ 下可用的偏好对（方向全员一致 且 |集成分差| ≥ δ）")
    for dl in (0.25, 0.5, 0.75, 1.0, 1.5):
        keep = [r for r, ok in zip(rec, agree) if ok and abs(r[2]) >= dl]
        print(f"  δ={dl:<5} {len(keep):6d}  ({len(keep)/len(rec):.1%})  按等级 {dict(Counter(r[0]['grade'] for r in keep))}")

    if a.delta is not None and a.out:
        out = []
        for (p, ds, d), ok in zip(rec, agree):
            if ok and abs(d) >= a.delta:
                lab = "pref"
                ch, rj = (p["a"], p["b"]) if d > 0 else (p["b"], p["a"])
            elif a.tie is not None and abs(d) < a.tie:
                lab, ch, rj = "tie", None, None
            else:
                continue
            out.append({"pair_id": p["pair_id"], "query": p["query"], "grade": p["grade"], "label": lab,
                        "chosen": ch, "rejected": rj, "a": p["a"], "b": p["b"], "d": round(d, 4),
                        "d_per_teacher": {n: round(x, 4) for n, x in zip(names, ds)}})
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n写出 {a.out}：{dict(Counter(o['label'] for o in out))}")


if __name__ == "__main__":
    main()