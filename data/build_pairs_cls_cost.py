#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Stage 2 · 分类 DPO 的偏好对                                     （0 GPU）
=====================================================================
造对规则逐字照搬同事的 data/dpo/build_dpo_data_v2_4.py（以代码为准，不以总结的表为准）：
  A 部分（错例修正）：SFT 在自己训练集上答错的样本，按 (gold, 预测) 分组，
      每组最多抽 WRONG_LIMITS 条；chosen = gold，rejected = 模型答的标签
  B 部分（锚点）：SFT 答对的样本，按 ANCHOR_PLAN 指定 rejected，每条样本只用一次

和同事版只有三处不同，都是为了接上本项目的口径：
  ① 起点是本项目第五课的 SFT（sft_merged_q35），不是同事的 SFT
  ② 「模型答的标签」取打分式尺的 argmax（四个标签首 token 的后验），
     同事用的是生成式解码；两把尺在测试集上只差 5/5100 条
  ③ prompt 用本项目 SFT 训练样本 user 轮的原文，和 SFT、评测逐字同源

原料：
  ① data/reduced_20k/sft_train.json              第五课的 SFT 训练集（20000 条）
  ② <SFT 在 ① 上的> score_posteriors.json         eval_classification_score.py 产出

产出（--out-dir）：
  dpo_train_cls_cost.json   偏好对，train_dpo_trl_cls.py 直接读
  build_report.json         统计，贴回来用

用法：
  python data/build_pairs_cls_cost.py \\
      --posteriors ./outputs/eval_results/sft_merged_q35__score_train/score_posteriors.json
"""
import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict

LABELS = ["Exact", "Substitute", "Complement", "Irrelevant"]   # 与 eval_classification.VALID_LABELS 同序
SHORT = {"Exact": "E", "Substitute": "S", "Complement": "C", "Irrelevant": "I"}

# ===== 以下两张表逐字抄自同事 build_dpo_data_v2_4.py，顺序也不能改（影响随机抽样）=====
# 键 = (gold, SFT 的预测)；chosen = gold，rejected = 预测
WRONG_LIMITS = {
    ("Irrelevant", "Substitute"): 450,
    ("Irrelevant", "Exact"): 350,
    ("Irrelevant", "Complement"): 250,
    ("Exact", "Irrelevant"): 80,
    ("Substitute", "Irrelevant"): 80,
    ("Exact", "Substitute"): 200,
    ("Substitute", "Exact"): 200,
    ("Exact", "Complement"): 100,
    ("Complement", "Exact"): 100,
    ("Substitute", "Complement"): 100,
    ("Complement", "Substitute"): 100,
}
# (chosen = gold, rejected, 目标条数)；样本取自 SFT 答对的
ANCHOR_PLAN = [
    ("Exact", "Substitute", 80), ("Exact", "Irrelevant", 80), ("Exact", "Complement", 60),
    ("Substitute", "Exact", 80), ("Substitute", "Irrelevant", 100), ("Substitute", "Complement", 70),
    ("Complement", "Exact", 60), ("Complement", "Substitute", 60), ("Complement", "Irrelevant", 80),
    ("Irrelevant", "Exact", 100), ("Irrelevant", "Substitute", 150), ("Irrelevant", "Complement", 100),
]
# 同事总结 3.4 节「净信号设计」那张表；等于上面两张表的上限全部填满时的净信号
DESIGN_NET_SUMMARY = {"Exact": -290, "Substitute": -410, "Complement": -280, "Irrelevant": 980}
EFF_BATCH, WARMUP_STEPS = 16, 50          # 同事配置：batch 2 × 累积 8；warmup 50 步


def die(msg):
    raise SystemExit(f"\n[停] {msg}")


def user_and_gold(rec):
    """与 eval_classification_score.extract_user_and_gold 同逻辑：取第一条 user、第一条 assistant。"""
    user, gold = None, None
    for m in rec.get("messages", []):
        c = m.get("content")
        if not isinstance(c, str):
            c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
        if m.get("role") == "user" and user is None:
            user = c
        elif m.get("role") == "assistant" and gold is None:
            gold = c.strip()
    return user, gold


def net_signal(pairs_cr):
    """pairs_cr: [(chosen, rejected)] → {label: chosen 次数 − rejected 次数}"""
    ch = Counter(c for c, _ in pairs_cr)
    rj = Counter(r for _, r in pairs_cr)
    return {l: ch[l] - rj[l] for l in LABELS}


def design_net():
    cr = [(g, p) for (g, p), n in WRONG_LIMITS.items() for _ in range(n)]
    cr += [(c, r) for c, r, n in ANCHOR_PLAN for _ in range(n)]
    return net_signal(cr), net_signal([(c, r) for c, r, n in ANCHOR_PLAN for _ in range(n)])


def main():
    ap = argparse.ArgumentParser(description="分类 DPO：照搬同事 v2.4 的造对规则")
    ap.add_argument("--sft-data", default="./data/reduced_20k/sft_train.json")
    ap.add_argument("--posteriors", required=True,
                    help="SFT 合并模型在 --sft-data 上的 score_posteriors.json（不能带 --limit）")
    ap.add_argument("--out-dir", default="./data/cls_cost")
    ap.add_argument("--seed", type=int, default=42, help="同事用 42")
    a = ap.parse_args()

    # ---------- 设计值自检：两张表抄得对不对 ----------
    dn, dn_b = design_net()
    if dn != DESIGN_NET_SUMMARY:
        die(f"两张表算出的设计净信号 {dn} 和同事总结的表 {DESIGN_NET_SUMMARY} 对不上，表抄错了")
    print(f"[自检] 两张表上限全部填满时，净信号 = {dn}，与同事总结 3.4 节一致")
    print(f"       其中 B 部分（锚点）自身的净信号 = {dn_b}（同事总结写「严格对称、净信号 0」，代码并不是）")

    sft = json.load(open(a.sft_data, encoding="utf-8"))
    post = json.load(open(a.posteriors, encoding="utf-8"))
    print(f"\nSFT 样本 {len(sft)} 条 · 后验 {len(post)} 条")

    # ---------- 闸门一：逐条对齐 ----------
    if len(post) != len(sft):
        die(f"条数对不上（{len(post)} vs {len(sft)}）。打分时带了 --limit，或打的不是这份文件。")
    for i, (rec, row) in enumerate(zip(sft, post)):
        if row.get("idx", i) != i:
            die(f"第 {i} 条后验的 idx={row.get('idx')}，顺序错位")
        user, gold = user_and_gold(rec)
        if gold != row["gold"]:
            die(f"第 {i} 条 gold 对不上：SFT={gold!r} 后验={row['gold']!r}")
        if gold not in LABELS:
            die(f"第 {i} 条 gold={gold!r} 不在四个标准标签里")
        if not user or "<image>" not in user:
            die(f"第 {i} 条 user 轮没有 <image> 占位符，和 SFT 格式不符：{str(user)[:80]!r}")
        if abs(sum(row["p"]) - 1.0) > 1e-3:
            die(f"第 {i} 条后验和为 {sum(row['p']):.4f}，不是四标签归一后验")
    print("[闸门一] 逐条对齐通过：条数、顺序、gold 全部一致")

    # ---------- 分组（同事：wrong_groups[(true, pred)]、correct_groups[true]）----------
    wrong, correct, conf = defaultdict(list), defaultdict(list), Counter()
    for i, row in enumerate(post):
        gold = row["gold"]
        pred = LABELS[max(range(4), key=lambda k: row["p"][k])]
        conf[(gold, pred)] += 1
        (correct[gold] if pred == gold else wrong[(gold, pred)]).append(i)

    rng = random.Random(a.seed)

    def make(i, chosen, rejected, part):
        rec, row = sft[i], post[i]
        user, gold = user_and_gold(rec)
        pred = LABELS[max(range(4), key=lambda k: row["p"][k])]
        return {
            "prompt": user,                          # SFT user 轮原文，逐字同源
            "chosen": chosen,
            "rejected": rejected,
            "images": list(rec.get("images", [])),
            "meta": {"src_idx": i, "part": part, "gold": gold, "sft_pred": pred,
                     "p": [round(x, 5) for x in row["p"]]},
        }

    # ---------- A 部分：错例修正 ----------
    part_a, fill_a = [], []
    for (g, p), limit in WRONG_LIMITS.items():
        pool = wrong.get((g, p), [])
        picked = rng.sample(pool, min(limit, len(pool)))
        part_a += [make(i, g, p, "A") for i in picked]
        fill_a.append((g, p, len(pool), limit, len(picked)))

    # ---------- B 部分：锚点（每条样本只用一次；同事按 product_id 去重，这里按样本去重）----------
    part_b, fill_b, used = [], [], set()
    for c, r, target in ANCHOR_PLAN:
        pool = [i for i in correct.get(c, []) if i not in used]
        rng.shuffle(pool)
        picked = pool[:target]
        used.update(picked)
        part_b += [make(i, c, r, "B") for i in picked]
        fill_b.append((c, r, len(pool), target, len(picked)))

    pairs = part_a + part_b
    rng.shuffle(pairs)
    if not pairs:
        die("一对都没造出来")

    real = net_signal([(x["chosen"], x["rejected"]) for x in pairs])
    real_b = net_signal([(x["chosen"], x["rejected"]) for x in part_b])
    steps = math.ceil(len(pairs) / EFF_BATCH)

    os.makedirs(a.out_dir, exist_ok=True)
    p_pairs = os.path.join(a.out_dir, "dpo_train_cls_cost.json")
    json.dump(pairs, open(p_pairs, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---------- 报告 ----------
    n = len(sft)
    n_ok = sum(conf[(l, l)] for l in LABELS)
    print("\n" + "=" * 72)
    print(f"训练集（打分式尺）acc = {n_ok / n:.4f}   答对 {n_ok} · 答错 {n - n_ok}")
    print("混淆矩阵（行 = gold，列 = SFT argmax）：")
    head = "gold\\pred"
    print(f"  {head:<12}" + "".join(f"{SHORT[l]:>8}" for l in LABELS))
    for g in LABELS:
        print(f"  {g:<12}" + "".join(f"{conf[(g, p)]:>8}" for p in LABELS))

    short_a = [(g, p, have, lim, got) for g, p, have, lim, got in fill_a if got < lim]
    print("\n[A] 错例修正（chosen = gold，rejected = SFT 的预测）：")
    for g, p, have, lim, got in fill_a:
        mark = "" if got == lim else "  ⚠ 没填满"
        print(f"  {SHORT[g]}→{SHORT[p]}  可用 {have:>5}  上限 {lim:>4}  取 {got:>4}{mark}")
    print("[B] 锚点（SFT 答对的样本）：")
    for c, r, have, tgt, got in fill_b:
        mark = "" if got == tgt else "  ⚠ 没填满"
        print(f"  {SHORT[c]}≻{SHORT[r]}  可用 {have:>5}  目标 {tgt:>4}  取 {got:>4}{mark}")

    print(f"\n合计 {len(pairs)} 对（A {len(part_a)} · B {len(part_b)}；同事满额是 A 2010 · B 1020）")
    print("净信号（chosen 次数 − rejected 次数）：")
    print(f"  {'标签':<12}{'同事设计':>10}{'本次':>10}{'本次 B 部分':>14}")
    worst = 0.0
    for l in LABELS:
        d = DESIGN_NET_SUMMARY[l]
        worst = max(worst, abs(real[l] - d) / abs(d))
        print(f"  {l:<12}{d:>+10d}{real[l]:>+10d}{real_b[l]:>+14d}")
    if short_a or worst > 0.2:
        print(f"  ⚠ 有组没填满，或净信号偏离同事设计超过 20%（最大 {worst:.0%}）。")
        print("    按同事代码的逻辑照常往下走：没填满就按实际数量，不重复采样、不扩上限；课件里如实记这一行")
    else:
        print(f"  ✓ 全部填满，净信号和同事设计一致（最大偏离 {worst:.0%}）")
    print(f"\n训练步数 = ceil({len(pairs)} / {EFF_BATCH}) = {steps}；warmup {WARMUP_STEPS} 步占 {WARMUP_STEPS / steps:.0%}")

    report = {
        "sft_data": os.path.abspath(a.sft_data), "posteriors": os.path.abspath(a.posteriors),
        "seed": a.seed, "n_samples": n, "train_acc_scoring": n_ok / n,
        "confusion": {f"{g}->{p}": conf[(g, p)] for g in LABELS for p in LABELS},
        "fill_A": [{"gold": g, "pred": p, "available": h, "cap": l, "picked": k} for g, p, h, l, k in fill_a],
        "fill_B": [{"chosen": c, "rejected": r, "available": h, "target": t, "picked": k} for c, r, h, t, k in fill_b],
        "n_pairs": len(pairs), "n_A": len(part_a), "n_B": len(part_b),
        "net_design": DESIGN_NET_SUMMARY, "net_real": real, "net_real_B": real_b,
        "steps": steps,
    }
    json.dump(report, open(os.path.join(a.out_dir, "build_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n已写 {p_pairs}\n已写 {os.path.join(a.out_dir, 'build_report.json')}")
    print(f"首对预览：chosen={pairs[0]['chosen']!r} rejected={pairs[0]['rejected']!r} "
          f"part={pairs[0]['meta']['part']}\n  prompt 末 80 字符：{pairs[0]['prompt'][-80:]!r}")


if __name__ == "__main__":
    main()