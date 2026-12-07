#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
8 项业务指标 + 配对检验                                             （0 GPU）
=====================================================================
输入是 eval_classification_score.py 的 score_posteriors.json（逐条四标签后验），取 argmax 当预测。
指标公式逐字照搬同事的 eval_9_metrics.py。同事的第 2 项恒等于 1 − Complement Precision，
不带新信息，这里不报；其余 8 项名字、公式、顺序都不变。

两件同事脚本没有的事：
  1. 两种口径。本项目测试集 E/S/C/I = 2000/2000/100/1000，不是自然分布，
     而 Precision 和污染率都跟类别先验有关。--natural 给一份自然分布的数据（默认全量 data/test.json），
     就按它的类别比例给混淆矩阵的行重新加权，再算一遍。Recall 类指标两种口径相同。
  2. 配对检验。每一格都和 --baseline 在同一批题上比：
     准确率用 McNemar；I Recall 只在 gold = I 的题上做 McNemar。

注意：主结果污染率 + E/S 联合 Precision = 1，8 项里独立的量只有 7 个。

用法：
  python src/eval/business_metrics.py --baseline SFT \\
      --run SFT=$R/sft_merged_q35__score/score_posteriors.json \\
      --run CS=$R/dpo_cls_q35_cost_trl__score/score_posteriors.json \\
      --out $R/cost_business_metrics.json
"""
import argparse
import json
import math
import os

LABELS = ["Exact", "Substitute", "Complement", "Irrelevant"]
E, S, C, I = LABELS
METRICS = [   # 8 项指标的名字和顺序：同事 eval_9_metrics.py 去掉第 2 项
    "主结果污染率", "Irrelevant Recall",
    "E/S 联合 Precision", "Exact Precision", "Substitute Precision",
    "Complement Precision", "Macro-F1", "Balanced Accuracy",
]


def die(msg):
    raise SystemExit(f"\n[停] {msg}")


def load_post(path):
    rows = json.load(open(path, encoding="utf-8"))
    gold = [r["gold"] for r in rows]
    logp = [[math.log(max(x, 1e-12)) for x in r["p"]] for r in rows]
    bad = sorted({g for g in gold if g not in LABELS})
    if bad:
        die(f"{path} 里有非标准 gold 标签 {bad}")
    return gold, logp


def predict(logp):
    """四个标签里取对数后验最大的那个。"""
    return [LABELS[max(range(4), key=lambda k: lp[k])] for lp in logp]


def confusion(gold, pred, row_weight=None):
    cm = {t: {p: 0.0 for p in LABELS} for t in LABELS}
    for g, p in zip(gold, pred):
        cm[g][p] += 1
    if row_weight:
        for t in LABELS:
            n = sum(cm[t].values())
            for p in LABELS:
                cm[t][p] = cm[t][p] / n * row_weight[t] if n else 0.0
    return cm


def business(cm):
    """公式逐字照搬同事 eval_9_metrics.compute_9_metrics（去掉第 2 项）。"""
    col = lambda p: sum(cm[t][p] for t in LABELS)
    div = lambda a, b: a / b if b > 0 else 0.0
    m = {
        "主结果污染率": div(cm[C][E] + cm[C][S] + cm[I][E] + cm[I][S], col(E) + col(S)),
        "Irrelevant Recall": div(cm[I][I], sum(cm[I].values())),
        "E/S 联合 Precision": div(cm[E][E] + cm[E][S] + cm[S][E] + cm[S][S], col(E) + col(S)),
        "Exact Precision": div(cm[E][E], col(E)),
        "Substitute Precision": div(cm[S][S], col(S)),
        "Complement Precision": div(cm[C][C], col(C)),
    }
    f1s, recs = [], []
    for L in LABELS:
        tp = cm[L][L]
        p = div(tp, col(L))
        r = div(tp, sum(cm[L].values()))
        f1s.append(div(2 * p * r, p + r))
        recs.append(r)
    m["Macro-F1"] = sum(f1s) / 4
    m["Balanced Accuracy"] = sum(recs) / 4
    tot = sum(sum(cm[t].values()) for t in LABELS)
    m["Accuracy"] = div(sum(cm[t][t] for t in LABELS), tot)
    for L in LABELS:
        m[f"Recall {L[0]}"] = div(cm[L][L], sum(cm[L].values()))
        m[f"Precision {L[0]}"] = div(cm[L][L], col(L))
    return m


def mcnemar(ok_a, ok_b):
    """返回 (只有 a 对, 只有 b 对, 双侧精确 p)。"""
    b = sum(1 for x, y in zip(ok_a, ok_b) if x and not y)
    c = sum(1 for x, y in zip(ok_a, ok_b) if y and not x)
    n, k = b + c, min(b, c)
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n
    return b, c, min(1.0, 2 * tail)


def natural_weights(path, n_test_by_label):
    """自然分布的类别比例 × 测试集总条数 → 每一行的权重。"""
    rows = json.load(open(path, encoding="utf-8"))
    rows = rows["data"] if isinstance(rows, dict) and "data" in rows else rows
    first = {"E": E, "S": S, "C": C, "I": I}
    cnt = {l: 0 for l in LABELS}
    for r in rows:
        k = str(r.get("label", "")).strip()[:1].upper()
        if k in first:
            cnt[first[k]] += 1
    tot = sum(cnt.values())
    if tot == 0:
        die(f"{path} 里读不到 E/S/C/I 标签")
    n = sum(n_test_by_label.values())
    return {l: cnt[l] / tot * n for l in LABELS}, {l: cnt[l] / tot for l in LABELS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="NAME=测试集后验（score_posteriors.json）；可重复；--baseline 之外的每一格都和它配对比")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--natural", default="./data/test.json", help="自然分布的数据；不存在就只报原始口径")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = {}
    for spec in a.run:
        if "=" not in spec:
            die(f"--run 要写成 NAME=路径：{spec}")
        name, path = spec.split("=", 1)
        runs[name] = load_post(path)
    if a.baseline not in runs:
        die(f"--baseline {a.baseline} 不在 --run 里")
    gold = runs[a.baseline][0]
    for name, (g, _) in runs.items():
        if g != gold:
            die(f"{name} 的测试集 gold 序列和 {a.baseline} 不一致：不是同一份测试文件")
    preds = {name: predict(lp) for name, (_, lp) in runs.items()}

    n_by = {l: sum(1 for g in gold if g == l) for l in LABELS}
    print(f"\n测试集 {len(gold)} 条：" + " / ".join(f"{l[0]} {n_by[l]}" for l in LABELS))
    nat_w, nat_p = (None, None)
    if a.natural and os.path.exists(a.natural):
        nat_w, nat_p = natural_weights(a.natural, n_by)
        print(f"自然分布（{a.natural}）：" + " / ".join(f"{l[0]} {nat_p[l]:.2%}" for l in LABELS))
    else:
        print(f"[提示] {a.natural} 不存在，只报原始口径")

    names = list(preds)
    res = {}
    for name in names:
        res[name] = {"raw": business(confusion(gold, preds[name]))}
        if nat_w:
            res[name]["natural"] = business(confusion(gold, preds[name], nat_w))

    def table(kind, title):
        print(f"\n{'=' * 24} {title} {'=' * 24}")
        print(f"{'指标':<22}" + "".join(f"{n:>12}" for n in names))
        for k in METRICS:
            print(f"{k:<22}" + "".join(f"{res[n][kind][k]:>12.4f}" for n in names))
        for k in ["Accuracy"] + [f"Recall {l[0]}" for l in LABELS] + [f"Precision {l[0]}" for l in LABELS]:
            print(f"{k:<22}" + "".join(f"{res[n][kind][k]:>12.4f}" for n in names))

    table("raw", "原始口径（本项目测试集）")
    if nat_w:
        table("natural", "自然分布口径（行重新加权）")
    print("\n注：主结果污染率 + E/S 联合 Precision = 1，8 项里独立的只有 7 个")

    # ---------- 配对检验 ----------
    print(f"\n{'=' * 24} 配对检验（同一批题）{'=' * 24}")
    idx_i = [k for k, g in enumerate(gold) if g == I]
    ok = {n: [p == g for p, g in zip(preds[n], gold)] for n in names}
    pairs = [(n, a.baseline) for n in names if n != a.baseline]
    tests = []
    for x, y in pairs:
        b, c, p = mcnemar(ok[x], ok[y])
        bi, ci, pi = mcnemar([ok[x][k] for k in idx_i], [ok[y][k] for k in idx_i])
        tests.append({"a": x, "b": y, "acc": [b, c, p], "I_recall": [bi, ci, pi]})
        print(f"  {x} vs {y}：准确率 只{x}对 {b} / 只{y}对 {c}，p = {p:.4g}   "
              f"I Recall（{len(idx_i)} 条 I）只{x}对 {bi} / 只{y}对 {ci}，p = {pi:.4g}")

    json.dump({"n": len(gold), "n_by_label": n_by, "natural_prior": nat_p,
               "metrics": res, "tests": tests}, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n已写 {a.out}")


if __name__ == "__main__":
    main()