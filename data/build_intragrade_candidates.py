#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
同等级候选对（E-E / S-S）：教师线的打分清单
===========================================
从原始行（query / product_id / product_title / product_image / label）里，
同一 query、同一等级的商品两两配对，每个 (query, 等级) 最多取 --cap 对。
剔除：同一商品、标题相同、图片相同。

产出
  <out>_pairs.json  [{pair_id, query, grade, a, b}]   a/b 是 product_id
  <out>_items.json  原始行（去重后），教师逐件打分就打它们

用法
  python data/build_intragrade_candidates.py --src ./data/reduced_20k/val.json --out ./data/intragrade/val
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict
from itertools import combinations


def grade_of(label):
    s = str(label or "").strip()
    return s[0].upper() if s else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True, help="输出前缀，如 ./data/intragrade/val")
    ap.add_argument("--grades", default="ES", help="取哪些等级，默认 E 和 S")
    ap.add_argument("--cap", type=int, default=4, help="每个 (query, 等级) 最多几对")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows = json.load(open(a.src, encoding="utf-8"))
    groups = defaultdict(dict)                      # (query, grade) -> {pid: row}
    for r in rows:
        g = grade_of(r.get("label"))
        if g in a.grades and r.get("product_id"):
            groups[(r["query"], g)].setdefault(r["product_id"], r)

    pairs, items, drop = [], {}, Counter()
    for (q, g), prods in sorted(groups.items()):
        cands = []
        for pa, pb in combinations(sorted(prods), 2):
            ra, rb = prods[pa], prods[pb]
            if (ra.get("product_title") or "") == (rb.get("product_title") or ""):
                drop["标题相同"] += 1
                continue
            if (ra.get("product_image") or "") == (rb.get("product_image") or ""):
                drop["图片相同"] += 1
                continue
            cands.append((pa, pb))
        rng.shuffle(cands)
        for pa, pb in cands[: a.cap]:
            pairs.append({"pair_id": len(pairs), "query": q, "grade": g, "a": pa, "b": pb})
            items[(q, pa)] = prods[pa]
            items[(q, pb)] = prods[pb]

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(pairs, open(a.out + "_pairs.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(list(items.values()), open(a.out + "_items.json", "w", encoding="utf-8"), ensure_ascii=False)

    print(f"源 {a.src}：{len(rows)} 行")
    for g in a.grades:
        pg = [p for p in pairs if p["grade"] == g]
        print(f"  {g}-{g}：{len(pg)} 对，涉及 query {len({p['query'] for p in pg})}")
    print(f"  剔除：{dict(drop)}")
    print(f"  要打分的商品（query×商品）：{len(items)} 件")
    print(f"写出 {a.out}_pairs.json / {a.out}_items.json")


if __name__ == "__main__":
    main()