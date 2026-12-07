"""
严格成对尺的逐对状态分账（0 GPU）
================================
严格口径下每一对判了两次（原序 + A/B 对调）。按两次的回答，每一对落进三种状态之一：

  C  两次都选对了 chosen                 → 内容判对，严格口径记对
  W  两次都选了 rejected（字母不同）     → 内容判错，但没有受位置影响
  P  两次答了同一个字母                  → 被位置锁死：必然一次对一次错，严格口径记错

比较两个 checkpoint 时，看每一对从哪个状态走到哪个状态，就能把严格尺上的增量拆开：
  P→C   原来被位置锁死、现在两序都对      —— 内容信号压过了位置偏置
  W→C   原来一致地判错、现在判对          —— 真正意义上的"判别变准"
  C→P / C→W                              —— 反向流失

另附"推理期两序合成"：把一对的两次 margin 相加取符号，等价于两个位置各问一次再平均，
看不改权重、只多一次前向能拿到多少。和为 0 的平局单独计数。

用法：
  python src/eval/strict_pair_states.py \
      --a outputs/eval_results/prefpairs_strict_sft_merged.json \
      --b outputs/eval_results/prefpairs_strict_dpo_rank_q35_e1_trl.json
"""
import argparse
import json
import math
from collections import Counter

STATES = ("C", "W", "P")

def load_rows(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if not d.get("swap"):
        raise SystemExit(f"{path} 不是严格成对口径（swap 字段不为 true）")
    rows = list(d["results"].values())[0]["rows"]
    if len(rows) % 2:
        raise SystemExit(f"{path} 行数 {len(rows)} 是奇数")
    return rows

def states(rows):
    n = len(rows) // 2
    out = []
    for i in range(n):
        a, b = rows[i], rows[i + n]
        if a["pred"] == b["pred"]:
            out.append("P")
        elif a["correct"] and b["correct"]:
            out.append("C")
        else:
            out.append("W")
    return out

def locked_letters(rows, st):
    n = len(rows) // 2
    c = Counter(rows[i]["pred"] for i in range(n) if st[i] == "P")
    return c.get("A", 0), c.get("B", 0)

def two_order(rows):
    """两序 margin 相加取符号。margin = logp(chosen) − logp(rejected)。"""
    n = len(rows) // 2
    sums = [rows[i]["margin"] + rows[i + n]["margin"] for i in range(n)]
    right = [s > 0 for s in sums]
    ties = sum(1 for s in sums if s == 0)
    return right, ties

def main():
    ap = argparse.ArgumentParser(description="严格成对尺逐对状态分账")
    ap.add_argument("--a", required=True, help="前一个 checkpoint 的严格尺结果（通常是 SFT）")
    ap.add_argument("--b", required=True, help="后一个 checkpoint 的严格尺结果")
    args = ap.parse_args()

    ra, rb = load_rows(args.a), load_rows(args.b)
    if len(ra) != len(rb):
        raise SystemExit("两份结果的对数不同，不是同一份测试集")
    n = len(ra) // 2
    for i in range(len(ra)):
        if ra[i]["chosen"] != rb[i]["chosen"] or ra[i]["diff"] != rb[i]["diff"]:
            raise SystemExit(f"第 {i} 行的 chosen/diff 对不上，两份结果不能逐对比较")

    sa, sb = states(ra), states(rb)
    ca, cb = Counter(sa), Counter(sb)
    print(f"共 {n} 对")
    print(f"{'状态':<6}{'A':>8}{'B':>8}")
    for s in STATES:
        print(f"{s:<6}{ca[s]:>8}{cb[s]:>8}")
    print(f"严格成对准确率  A={ca['C'] / n:.4f}  B={cb['C'] / n:.4f}")

    la, lb = locked_letters(ra, sa), locked_letters(rb, sb)
    print(f"位置锁死的方向  A: 锁A {la[0]} / 锁B {la[1]}    B: 锁A {lb[0]} / 锁B {lb[1]}")

    t = Counter(zip(sa, sb))
    print("\n转移矩阵（行 = A 的状态，列 = B 的状态）")
    print("      " + "".join(f"{s:>7}" for s in STATES))
    for x in STATES:
        print(f"{x:<6}" + "".join(f"{t[(x, y)]:>7}" for y in STATES))
    net = cb["C"] - ca["C"]
    print(f"\n严格尺净增 {net:+d} 对 = P→C {t[('P', 'C')]} + W→C {t[('W', 'C')]}"
          f" − C→P {t[('C', 'P')]} − C→W {t[('C', 'W')]}")

    oka = [s == "C" for s in sa]
    okb = [s == "C" for s in sb]
    x = sum(1 for u, v in zip(oka, okb) if u and not v)
    y = sum(1 for u, v in zip(oka, okb) if v and not u)
    z = (y - x) / math.sqrt(x + y) if x + y else 0.0
    print(f"严格尺 McNemar：A 独对 {x}，B 独对 {y}，z={z:+.2f}")

    wa, tie_a = two_order(ra)
    wb, tie_b = two_order(rb)
    print(f"\n推理期两序合成（margin 相加取符号）")
    print(f"  A：对 {sum(wa)}，平 {tie_a}，错 {n - sum(wa) - tie_a}   准确率(平算半) {(sum(wa) + tie_a / 2) / n:.4f}")
    print(f"  B：对 {sum(wb)}，平 {tie_b}，错 {n - sum(wb) - tie_b}   准确率(平算半) {(sum(wb) + tie_b / 2) / n:.4f}")
    x2 = sum(1 for u, v in zip(wa, wb) if u and not v)
    y2 = sum(1 for u, v in zip(wa, wb) if v and not u)
    z2 = (y2 - x2) / math.sqrt(x2 + y2) if x2 + y2 else 0.0
    print(f"  合成口径 McNemar（平局按错算）：A 独对 {x2}，B 独对 {y2}，z={z2:+.2f}")

if __name__ == "__main__":
    main()