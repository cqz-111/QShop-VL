#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
排序 DPO（第七课）的训练数据、配置与评测文件：只用三位老师的同档偏好标签（J）
===============================================================================
输入：aggregate_teachers.py 产出的同档标签（δ=0.75，三家方向一致），只取 label == "pref"。
做法：每条标签随机放 A/B 槽 → 渲染成和排序评测逐字相同的 A/B prompt → 对调增广
      （原序 + A/B 互换各一条，chosen 在 A、B 两边正好各占一半）→ 打乱。
训练：2 epoch；每 epoch 的步数 = ⌈条数 / 32⌉（per_device 1 × grad_accum 32，与模板配置一致），
      每 ¼ 存一个 checkpoint。
同时写出评测文件：
  data/rank3t/intra_test_3t.json   同档测试（400 对，不增广，评测时 eval_ranking.py 自己对调）
  data/rank3t/intra_val_3t.json    同档验证（60 对）
  data/rank3t/cross_test_ES.json   跨等级测试集 1,348 对里的 E-S 子集（565 对）
已有训练数据时默认不覆盖（加 --force 才覆盖）：同一批标签重造，对和 A/B 分配不变，但打乱顺序可能不同。
"""
import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, ".")
from data.build_pairs_ranking import build_dpo_sample   # noqa: E402
from src.eval.eval_ranking import build_swapped_set     # noqa: E402

GRADE_LABEL = {"E": "Exact", "S": "Substitute"}
EX_PER_STEP = 32
EPOCHS = 2
MIN_PAIRS = 10000


def die(msg):
    sys.exit(f"[停] {msg}")


def intra_to_dpo(labels_path, items_path, rng, source):
    labels = [l for l in json.load(open(labels_path, encoding="utf-8")) if l["label"] == "pref"]
    items = {f"{r['query']}\t{r['product_id']}": r for r in json.load(open(items_path, encoding="utf-8"))}
    out = []
    for l in labels:
        ch, rj = items[f"{l['query']}\t{l['chosen']}"], items[f"{l['query']}\t{l['rejected']}"]
        if rng.random() < 0.5:
            s = build_dpo_sample(l["query"], ch, rj, "A")
        else:
            s = build_dpo_sample(l["query"], rj, ch, "B")
        s["meta"].update({"source": source, "grade": l["grade"], "pair_id": l["pair_id"], "d": l["d"],
                          "label_a": GRADE_LABEL[l["grade"]], "label_b": GRADE_LABEL[l["grade"]]})
        out.append(s)
    return out


def make_config(base_text, data_path, out_dir, epochs, save_steps):
    t = base_text
    for key, val in (("train_data_path", data_path), ("output_dir", out_dir),
                     ("num_train_epochs", str(epochs)), ("save_steps", str(save_steps))):
        t, n = re.subn(rf"(?m)^(\s+{key}:\s*)\S+", lambda m: m.group(1) + val, t)
        if n != 1:
            die(f"模板配置里 {key} 出现 {n} 次，无法替换")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/intragrade/train_labels_3t.json")
    ap.add_argument("--items", default="data/intragrade/train_items.json")
    ap.add_argument("--out-dir", default="data/rank3t")
    ap.add_argument("--base-config", default="configs/trl/dpo_rank_base.yaml")
    ap.add_argument("--config-out", default="configs/trl/dpo_rank_J_3t.yaml")
    ap.add_argument("--ckpt-dir", default="./outputs/checkpoints/dpo_rank_q35_J_3t")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="已有训练数据 / 配置时也覆盖")
    a = ap.parse_args()

    train_path = f"{a.out_dir}/J_swapaug.json"
    if not a.force and (os.path.exists(train_path) or os.path.exists(a.config_out)):
        die(f"{train_path} 或 {a.config_out} 已存在。已经造过就直接去训练；确实要重造加 --force")

    rng = random.Random(a.seed)
    intra = intra_to_dpo(a.labels, a.items, rng, "intra")
    print(f"同档偏好对 {len(intra)}  按等级 {dict(Counter(s['meta']['grade'] for s in intra))}")
    if len(intra) < MIN_PAIRS:
        die(f"同档偏好对 {len(intra)} < {MIN_PAIRS}，先回 7.8 看标签")

    train_q = {s["meta"]["query"] for s in intra}
    for p in ("data/intragrade/test_labels_3t.json", "data/dpo_test_ranking.json"):
        if os.path.exists(p):
            tq = {(x.get("meta") or x).get("query") for x in json.load(open(p, encoding="utf-8"))}
            ov = len(train_q & tq)
            print(f"泄漏检查：训练 query ∩ {p} 的 query = {ov}")
            if ov:
                die("训练和测试的 query 有重叠")

    aug = build_swapped_set(intra, verbose=True)
    rng.shuffle(aug)
    nA = sum(x["chosen"] == "A" for x in aug)
    if nA * 2 != len(aug):
        die(f"对调后 chosen=A 的条数 {nA} 不是一半")
    steps = math.ceil(len(aug) / EX_PER_STEP) * EPOCHS
    save = math.ceil(steps / 4)
    cfg = make_config(open(a.base_config, encoding="utf-8").read(), "./" + train_path, a.ckpt_dir, EPOCHS, save)
    os.makedirs(a.out_dir, exist_ok=True)                      # 配置校验过了才落盘，避免只写出一半
    json.dump(aug, open(train_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(a.config_out, "w", encoding="utf-8").write(cfg)
    print(f"[J] {len(intra)} 对 → {len(aug)} 条 | chosen=A {nA} | {EPOCHS} epoch ≈ {steps} 步，"
          f"每 {save} 步存一次 | {train_path} | {a.config_out}")

    tp = "data/dpo_test_ranking.json"
    if os.path.exists(tp):
        es = [x for x in json.load(open(tp, encoding="utf-8"))
              if {x["meta"]["label_a"], x["meta"]["label_b"]} == {"Exact", "Substitute"}]
        json.dump(es, open(f"{a.out_dir}/cross_test_ES.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[评测] 跨等级测试集 E-S 子集：{len(es)} 对 → {a.out_dir}/cross_test_ES.json")
    for sp in ("test", "val"):
        lp, ip = f"data/intragrade/{sp}_labels_3t.json", f"data/intragrade/{sp}_items.json"
        if os.path.exists(lp):
            ev = intra_to_dpo(lp, ip, random.Random(a.seed + 1), f"intra_{sp}")
            json.dump(ev, open(f"{a.out_dir}/intra_{sp}_3t.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[评测] 同档 {sp}：{len(ev)} 对  按等级 {dict(Counter(s['meta']['grade'] for s in ev))}"
                  f" → {a.out_dir}/intra_{sp}_3t.json")


if __name__ == "__main__":
    main()