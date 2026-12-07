"""
build_pairs_ranking.py
=======================
DPO 偏好对构造模块（排序口径）：基于同一 query 下不同 ESCI 等级的商品构造偏好对，
双图、chosen/rejected = "A"/"B"。产出格式与 `src/eval/eval_ranking.py` 的
`evaluate_preference_pairs` 直接对接，不用转换。

输出文件名带 `_ranking` 后缀，训练集与留出集各一份。

构造纪律：
  1. 强信号对（ESCI 差 >= 2，如 Exact > Irrelevant）优先，配额不够才用弱信号对
     （差 = 1，如 Exact > Substitute）补位。
  2. 每对 50% 概率交换 A/B 位置，断掉"永远选 A"的位置捷径。
  3. `DPO_PROMPT_TEMPLATE` 是训练与评测的**单一真值来源**——`eval_ranking.py`
     直接 import 这个变量，不另写一份。**改这个模板等于同时改训练和评测口径，
     改之前先确认你真的要这么做。**

三处实现要点：
  a. **不再做全笛卡尔积。** 朴素写法 `for i in hi: for j in lo:` 会把同一 query 下所有
     候选两两组合，候选一多就是平方级增长。
     现在先枚举下标对（便宜）、打散、按 `--cap-per-query` 封顶，最后才构造样本
     字典（贵）。这一步同时压住 `diagnose_dpo_data.py` 报的"单 query 最多贡献"
     和基尼系数。
  b. **商品级去重。** 同一件商品不在同一对里重复出现——这是 `diagnose_dpo_data.py` 报"pair 内两侧标题/图片
     相同"那个 WARN 的根因。
  c. **内置体检。** 偏好方向、A/B 位置分布、标题长度捷径、两侧退化、分差分布，
     构造时 `--dry-run` 就能看，不必等训练跑完才回头查。

清洗开关：
  --cap-per-query / --strong-only / --weak-ratio / --keep-same / --verify-images

没有加的两个开关：`--balance-length`（实测标题长度捷径 P=50.2%，本来就平衡）、
`--dedup-contradictions`（实测矛盾对 0；商品级去重 + 两侧退化过滤之后基本不可能出现）。

用法：
  # 默认：一条命令生成训练集 + 留出评测集，并自动校验两边 query 零重叠
  python data/build_pairs_ranking.py
  #   ./data/train.json → ./data/dpo_train_ranking.json  (上限 10000 对)
  #   ./data/test.json  → ./data/dpo_test_ranking.json   (上限 800 对)

  # 干跑：只看两份数据的规模和体检数字，不写文件
  python data/build_pairs_ranking.py --dry-run

  # 数据在子目录下时，两个源文件都要指
  python data/build_pairs_ranking.py \
      --data      ./data/reduced_20k/train.json \
      --test-data ./data/reduced_20k/test.json

  # 只建训练集
  python data/build_pairs_ranking.py --no-test

  # 想训"相邻等级"这种难例（实测模型最弱的一档）
  python data/build_pairs_ranking.py --weak-ratio 0.3

  ⚠ 默认源路径是 ./data/train.json 和 ./data/test.json。源文件不存在时会打印
  "跳过"而不是报错——所以**跑完一定看输出里两份都写成功了**，别默认它成了。
"""
import json
import os
import random
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional

# ==================== 标签分数映射 ====================
LABEL_SCORE = {
    "Exact": 3,
    "Substitute": 2,
    "Complement": 1,
    "Irrelevant": 0,
}

# ==================== 偏好对类型定义 ====================
# 强信号对：两个商品相关性差异大，偏好方向明确
STRONG_PAIRS = [
    ("Exact", "Irrelevant"),    # 精确匹配 vs 完全无关
    ("Exact", "Complement"),    # 精确匹配 vs 配套品
    ("Substitute", "Irrelevant"),  # 可替代 vs 完全无关
]

# 弱信号对：两个商品相关性差异较小，可能有一定噪声
WEAK_PAIRS = [
    ("Exact", "Substitute"),    # 精确匹配 vs 可替代
    ("Substitute", "Complement"),  # 可替代 vs 配套品
    ("Complement", "Irrelevant"),  # 配套品 vs 完全无关
]

# ==================== DPO Prompt 模板 ====================
# ★ 训练与评测的单一真值来源：src/eval/eval_ranking.py 直接 import 这个变量。
#   改这里等于同时改训练和评测口径。
DPO_PROMPT_TEMPLATE = """<image_a>
<image_b>
Query: {query}
Product A:
Title: {title_a}
Product B:
Title: {title_b}

Question: Which product better matches the query? Answer A or B."""

def group_by_query(data: List[dict], query_field: str = "query") -> Dict[str, List[dict]]:
    """按 query 分组"""
    groups = defaultdict(list)
    for item in data:
        q = item.get(query_field, "")
        groups[q].append(item)
    return dict(groups)

def build_dpo_sample(
    query: str,
    item_a: dict,
    item_b: dict,
    chosen_label: str,  # "A" 或 "B"
) -> dict:
    """
    构造单条 DPO 训练样本
    Args:
        query: 搜索词
        item_a: 商品 A 的数据
        item_b: 商品 B 的数据
        chosen_label: 更优商品是 "A" 还是 "B"
    Returns:
        DPO 格式样本
    """
    prompt = DPO_PROMPT_TEMPLATE.format(
        query=query,
        title_a=item_a["product_title"],
        title_b=item_b["product_title"],
    )

    if chosen_label == "A":
        chosen = "A"
        rejected = "B"
    else:
        chosen = "B"
        rejected = "A"

    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "images": [item_a["product_image"], item_b["product_image"]],
        # 额外保存元信息，方便后续分析
        "meta": {
            "query": query,
            "label_a": item_a["label"],
            "label_b": item_b["label"],
            "chosen_label": chosen,
        },
    }

# ==================== 预处理：字段规范化 + 商品级去重 ====================
def _img_of(item: dict) -> str:
    """兼容 product_image 与 images:[path] 两种字段写法。"""
    if item.get("product_image"):
        return item["product_image"]
    images = item.get("images") or []
    return images[0] if images else ""

def normalize_and_dedup(
    data: List[dict],
    query_field: str = "query",
    label_field: str = "label",
) -> Tuple[List[dict], dict]:
    """
    规范化字段 + 商品级去重。

    去重是修 `diagnose_dpo_data.py` 那个"pair 内两侧标题/图片相同"WARN 的根因：
    源数据里同一商品可能出现多次、标签还不一致，配成对之后"哪个更相关"没有真实
    依据。这里用 seen_pid 做这件事，
    排序线从来没有。

    去重键优先 product_id；没有 product_id 时退化为 (query, product_title)。
    """
    seen = set()
    clean, stats = [], Counter()
    for item in data:
        label = item.get(label_field, "")
        if label not in LABEL_SCORE:
            stats["skipped_bad_label"] += 1
            continue
        title = item.get("product_title") or item.get("title") or ""
        if not title:
            stats["skipped_no_title"] += 1
            continue

        pid = str(item.get("product_id", "")).strip()
        key = ("pid", pid) if pid else ("qt", item.get(query_field, ""), title)
        if key in seen:
            stats["deduped_products"] += 1
            continue
        seen.add(key)

        it = dict(item)
        it["product_title"] = title
        it["product_image"] = _img_of(item)
        it[label_field] = label
        clean.append(it)

    stats["dedup_key"] = "product_id" if any(
        str(i.get("product_id", "")).strip() for i in data[:100]
    ) else "(query, product_title)"
    return clean, dict(stats)

# ==================== 主构造流程 ====================
def build_dpo_pairs(
    data: List[dict],
    min_pairs: int = 10000,
    cap_per_query: int = 4,
    strong_only: bool = False,
    weak_ratio: float = 0.0,
    drop_same: bool = True,
    verify_images: bool = False,
    query_field: str = "query",
    label_field: str = "label",
    seed: int = 42,
) -> Tuple[List[dict], dict]:
    """
    构造排序口径 DPO 偏好对。

    Args:
        data: 原始记录列表（已经过 normalize_and_dedup）
        min_pairs: 目标样本数上限
        cap_per_query: 单个 query 最多贡献几对。这是压住"笛卡尔积"和 query 不均衡
            的主控开关——原版没有这个概念，一个 query 底下候选一多就能贡献几十对，
            `diagnose_dpo_data.py` 会报基尼系数偏高。
        strong_only: 只用强信号对（分差 >= 2），完全不要弱信号对
        weak_ratio: 每个 query 的配额里，至少留多少比例给弱信号对（分差 = 1）。
            默认 0.0 = 沿用课件记录的"强信号优先、不够才补弱"行为。
            **实测提示**：分差 = 1（主要是 Exact vs Substitute）是模型最难判、
            也是电商搜索里最常遇到的情况；如果构造出来的数据里分差=1 占比为 0，
            模型压根没有机会学会区分相邻等级。想训这个能力，把这个值调到 0.2~0.4。
        drop_same: 丢掉两侧标题相同或图片相同的对（默认开）。这类对"哪个更相关"
            没有真实依据，偏好等于噪声。
        verify_images: 丢掉图片文件不存在的对（需要在有图片的机器上跑）
        seed: 随机种子
    Returns:
        (偏好对列表, 统计信息)
    """
    rng = random.Random(seed)
    query_groups = group_by_query(data, query_field)

    valid_queries = [q for q, items in query_groups.items()
                     if len({it.get(label_field, "") for it in items}) >= 2]
    print(f"有效 query 数: {len(valid_queries)} / {len(query_groups)} "
          f"（至少含两种 ESCI 等级）")

    def build_label_index(items):
        idx = defaultdict(list)
        for i, item in enumerate(items):
            lbl = item.get(label_field, "")
            if lbl in LABEL_SCORE:
                idx[lbl].append(i)
        return idx

    combos = STRONG_PAIRS + ([] if strong_only else WEAK_PAIRS)
    strong_set = set(STRONG_PAIRS)

    pool = []
    skipped = Counter()

    for q in valid_queries:
        items = query_groups[q]
        label_idx = build_label_index(items)

        # 只枚举下标对（便宜），不在这里构造样本字典（贵）——这就是"先采样再配对"
        strong_cand, weak_cand = [], []
        for high_label, low_label in combos:
            if high_label in label_idx and low_label in label_idx:
                bucket = strong_cand if (high_label, low_label) in strong_set else weak_cand
                for i in label_idx[high_label]:
                    for j in label_idx[low_label]:
                        bucket.append((i, j))
        rng.shuffle(strong_cand)
        rng.shuffle(weak_cand)

        # 按配额取：先给弱信号留一份（weak_ratio），剩下的强信号优先、不够再用弱补
        picked = []
        if weak_ratio > 0 and weak_cand and not strong_only:
            n_weak = min(len(weak_cand), int(round(cap_per_query * weak_ratio)))
            picked.extend(weak_cand[:n_weak])
            weak_cand = weak_cand[n_weak:]
        picked.extend(strong_cand[:cap_per_query - len(picked)])
        if len(picked) < cap_per_query and not strong_only:
            picked.extend(weak_cand[:cap_per_query - len(picked)])

        for i, j in picked:
            hi_item, lo_item = items[i], items[j]   # hi 更相关，应当是 chosen

            if drop_same:
                if hi_item["product_title"] == lo_item["product_title"]:
                    skipped["same_title"] += 1
                    continue
                if hi_item["product_image"] == lo_item["product_image"]:
                    skipped["same_image"] += 1
                    continue
            if verify_images:
                if not (os.path.isfile(hi_item["product_image"])
                        and os.path.isfile(lo_item["product_image"])):
                    skipped["missing_image"] += 1
                    continue

            # 随机 A/B 位置，但保证"更相关的那个"是 chosen
            if rng.random() < 0.5:
                pool.append(build_dpo_sample(q, hi_item, lo_item, "A"))
            else:
                pool.append(build_dpo_sample(q, lo_item, hi_item, "B"))

    rng.shuffle(pool)
    if len(pool) > min_pairs:
        pool = pool[:min_pairs]

    return pool, collect_stats(pool, dict(skipped))

# ==================== 统计 / 体检 ====================
def _diff_of(pair: dict) -> int:
    return abs(LABEL_SCORE[pair["meta"]["label_a"]] - LABEL_SCORE[pair["meta"]["label_b"]])

def _title_of(pair: dict, side: str) -> str:
    """从已渲染的 prompt 里取回 A/B 侧标题（体检用，不参与构造）。"""
    parts = pair["prompt"].split("Title: ")
    idx = 0 if side == "A" else 1
    return parts[idx + 1].split("\n")[0] if len(parts) > idx + 1 else ""

def collect_stats(pairs: List[dict], skipped: dict) -> dict:
    n = len(pairs)
    if n == 0:
        return {"total_pairs": 0, "skipped": skipped}

    diff_dist = Counter(_diff_of(p) for p in pairs)
    q_counter = Counter(p["meta"]["query"] for p in pairs)

    direction_errors = 0
    for p in pairs:
        meta = p["meta"]
        chosen_label = meta["label_a"] if p["chosen"] == "A" else meta["label_b"]
        rejected_label = meta["label_b"] if p["chosen"] == "A" else meta["label_a"]
        if LABEL_SCORE[chosen_label] <= LABEL_SCORE[rejected_label]:
            direction_errors += 1

    longer = sum(1 for p in pairs
                 if len(_title_of(p, p["chosen"])) > len(_title_of(p, p["rejected"])))
    tie = sum(1 for p in pairs
              if len(_title_of(p, p["chosen"])) == len(_title_of(p, p["rejected"])))
    decided = n - tie

    return {
        "total_pairs": n,
        "strong_pairs": sum(v for k, v in diff_dist.items() if k >= 2),
        "weak_pairs": diff_dist.get(1, 0),
        "unique_queries": len(q_counter),
        "max_pairs_per_query": q_counter.most_common(1)[0][1],
        "mean_pairs_per_query": n / len(q_counter),
        "diff_distribution": dict(sorted(diff_dist.items())),
        "pair_type_distribution": dict(Counter(
            f'{p["meta"]["label_a"]}>{p["meta"]["label_b"]}' for p in pairs
        ).most_common()),
        "direction_error_rate": direction_errors / n,
        "chosen_position_distribution": dict(Counter(p["chosen"] for p in pairs)),
        "chosen_title_longer_rate": (longer / decided) if decided else 0.5,
        "title_len_tie_rate": tie / n,
        "skipped": skipped,
    }

def print_dpo_stats(stats: dict):
    """打印构造结果 + 体检。体检项与 diagnose_dpo_data.py 的口径一致。"""
    print(f"\n{'='*56}")
    print("DPO 偏好对构造完成（排序口径）")
    print(f"{'='*56}")
    if stats["total_pairs"] == 0:
        print("  !! 产出 0 对，检查数据里同一 query 下是否有等级不同的记录。")
        print(f"{'='*56}\n")
        return

    print(f"  总偏好对数: {stats['total_pairs']}")
    print(f"  强信号对(分差>=2): {stats['strong_pairs']}   弱信号对(分差=1): {stats['weak_pairs']}")
    print(f"  分差分布: {stats['diff_distribution']}")
    print(f"  覆盖 query: {stats['unique_queries']}   "
          f"平均每 query {stats['mean_pairs_per_query']:.1f} 对   "
          f"单 query 最多 {stats['max_pairs_per_query']} 对")
    if stats["skipped"]:
        print(f"  构造时丢弃: {stats['skipped']}")
    print("  偏好类型 Top5:")
    for pair_type, count in list(stats["pair_type_distribution"].items())[:5]:
        print(f"    {pair_type}: {count}")

    print("  ---- 体检 ----")
    ok = True
    if stats["direction_error_rate"] == 0:
        print("  [OK]   偏好方向：0% 错误（chosen 的 ESCI 分数严格高于 rejected）")
    else:
        ok = False
        print(f"  [BAD]  偏好方向错误率 {stats['direction_error_rate']:.2%}"
              f" —— 构造逻辑有 bug，不是数据问题")

    dist = stats["chosen_position_distribution"]
    a, b = dist.get("A", 0), dist.get("B", 0)
    rate_a = a / (a + b) if (a + b) else 0.5
    tag = "OK" if abs(rate_a - 0.5) <= 0.05 else ("WARN" if abs(rate_a - 0.5) <= 0.15 else "BAD")
    ok = ok and tag != "BAD"
    print(f"  [{tag}] A/B 位置：chosen=A 占 {rate_a:.1%}（理想 50%，偏了说明位置交换没断干净）")

    longer = stats["chosen_title_longer_rate"]
    tie_rate = stats["title_len_tie_rate"]
    if tie_rate > 0.9:
        print(f"  [n/a]  标题长度捷径：{tie_rate:.1%} 的对两侧标题等长，这项检查无法判定"
              f"（不是通过，是没得判）")
    else:
        tag = "OK" if abs(longer - 0.5) <= 0.15 else ("WARN" if abs(longer - 0.5) <= 0.25 else "BAD")
        ok = ok and tag != "BAD"
        print(f"  [{tag}] 标题长度捷径：P(chosen 标题更长) = {longer:.1%}"
              f"（平局 {tie_rate:.1%}）")

    if stats["weak_pairs"] == 0:
        print("  [WARN] 分差=1 的对为 0 —— 分差=1（主要是 Exact vs Substitute）是模型最难判、")
        print("         也是电商搜索里最常遇到的情况。数据里一条都没有，模型就学不会区分")
        print("         相邻等级。想训这个能力，加 --weak-ratio 0.3。")

    mx, mean = stats["max_pairs_per_query"], stats["mean_pairs_per_query"]
    if mx > mean * 4:
        print(f"  [WARN] query 不均衡：单 query 最多 {mx} 对，是均值 {mean:.1f} 的 "
              f"{mx/mean:.1f} 倍 —— 调小 --cap-per-query")

    print(f"{'='*56}")
    if not ok:
        print("!! 存在 [BAD] 项，请勿直接用于训练。")
    print()

def check_query_overlap(pairs: List[dict], exclude_path: Optional[str]) -> None:
    """校验与另一份偏好对文件（通常是训练集）的 query 零重叠——建留出集时必查。"""
    if not exclude_path:
        return
    if not os.path.isfile(exclude_path):
        print(f"!! --exclude-queries-from 指向的文件不存在: {exclude_path}（跳过重叠校验）")
        return
    with open(exclude_path, "r", encoding="utf-8") as f:
        other = json.load(f)
    other_q = {p["meta"]["query"] for p in other if "query" in (p.get("meta") or {})}
    this_q = {p["meta"]["query"] for p in pairs}
    overlap = this_q & other_q
    if overlap:
        print(f"!! 警告：与 {exclude_path} 有 {len(overlap)} 个 query 重叠"
              f"（占本集 {len(overlap)/len(this_q):.1%}）——留出集不该和训练集共享 query。")
        print(f"   示例: {list(overlap)[:5]}")
        print("   这通常说明上游 train/test 划分本身有泄漏，比本脚本更值得先查。")
    else:
        print(f"query 不重叠校验通过：与 {exclude_path} 之间 0 个重叠 query。")

# ==================== 单次构造流程（train / test 共用）====================
def build_one(
    src_path: str,
    out_path: str,
    tag: str,
    args,
    min_pairs: int,
    exclude_from: Optional[str] = None,
) -> Tuple[List[dict], dict]:
    """
    读一份原始记录 → 去重 → 构造偏好对 → 体检 → （可选）重叠校验 → 写盘。
    train 和 test 走完全相同的这条路，只是源文件、输出路径、规模不同——
    两边共用一个函数，就不会出现"训练集清洗了、测试集没清洗"这种不对称。
    """
    print(f"\n{'#'*56}")
    print(f"# 构造 {tag}：{src_path} → {out_path}")
    print(f"{'#'*56}")

    if not os.path.isfile(src_path):
        print(f"!! 源文件不存在，跳过 {tag}: {src_path}")
        return [], {}

    with open(src_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    print(f"输入样本: {len(raw)} 条")

    if args.no_dedup:
        data = raw
        for it in data:
            it["product_image"] = _img_of(it)
    else:
        data, prep = normalize_and_dedup(raw)
        print(f"预处理: 去重后 {len(data)} 条"
              f"（商品级去重丢弃 {prep.get('deduped_products', 0)} 条，"
              f"去重键={prep.get('dedup_key')}）")
        for k in ("skipped_bad_label", "skipped_no_title"):
            if prep.get(k):
                print(f"         {k}: {prep[k]}")

    pairs, stats = build_dpo_pairs(
        data,
        min_pairs=min_pairs,
        cap_per_query=args.cap_per_query,
        strong_only=args.strong_only,
        weak_ratio=args.weak_ratio,
        drop_same=not args.keep_same,
        verify_images=args.verify_images,
        seed=args.seed,
    )
    print_dpo_stats(stats)
    check_query_overlap(pairs, exclude_from)

    if not pairs:
        print(f"!! {tag} 产出 0 对，未写文件。")
        return pairs, stats

    if args.dry_run:
        print(f"[dry-run] {tag} 未写文件。")
        return pairs, stats

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=2)
    print(f"已保存: {out_path} ({len(pairs)} 对)")
    return pairs, stats

# ==================== CLI ====================
def main():
    import argparse

    ap = argparse.ArgumentParser(
        description="构造排序口径 DPO 偏好对（双图，chosen/rejected = A/B）；"
                    "默认一次生成训练集 + 留出评测集")
    # ---- 训练集 ----
    ap.add_argument("--data", "--train", dest="data", default="./data/train.json",
                    help="训练集源文件（原始记录 json）")
    ap.add_argument("--out", default="./data/dpo_train_ranking.json", help="训练集输出路径")
    ap.add_argument("--min-pairs", dest="min_pairs", type=int, default=10000,
                    help="训练集样本数上限")
    # ---- 留出评测集 ----
    ap.add_argument("--test-data", dest="test_data", default="./data/test.json",
                    help="留出评测集源文件；传 none 可跳过不建")
    ap.add_argument("--test-out", dest="test_out", default="./data/dpo_test_ranking.json",
                    help="留出评测集输出路径")
    ap.add_argument("--test-min-pairs", dest="test_min_pairs", type=int, default=2000,
                    help="留出评测集样本数上限（几百条足够撑起一次稳定评测）")
    ap.add_argument("--no-test", dest="no_test", action="store_true",
                    help="只建训练集，不建留出评测集")
    # ---- 两边共用的构造/清洗开关 ----
    ap.add_argument("--cap-per-query", dest="cap_per_query", type=int, default=4,
                    help="单 query 最多贡献几对；压住笛卡尔积与 query 不均衡的主控开关")
    ap.add_argument("--strong-only", dest="strong_only", action="store_true",
                    help="只用强信号对（分差>=2），完全不要分差=1 的难例")
    ap.add_argument("--weak-ratio", dest="weak_ratio", type=float, default=0.0,
                    help="每个 query 的配额里至少留多少比例给分差=1 的难例（0.2~0.4 值得试）")
    ap.add_argument("--keep-same", dest="keep_same", action="store_true",
                    help="保留两侧标题/图片相同的对（默认丢弃——这类对偏好等于噪声）")
    ap.add_argument("--verify-images", dest="verify_images", action="store_true",
                    help="丢掉图片文件不存在的对（需在有图片的机器上跑）")
    ap.add_argument("--no-dedup", dest="no_dedup", action="store_true",
                    help="跳过商品级去重（不建议；去重是修'两侧相同'那个 WARN 的根因）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", dest="dry_run", action="store_true",
                    help="只看产出规模和体检数字，不写文件")
    args = ap.parse_args()

    # ---- 训练集 ----
    train_pairs, _ = build_one(args.data, args.out, "训练集", args, args.min_pairs)

    # ---- 留出评测集：自动拿刚建好的训练集做 query 重叠校验 ----
    skip_test = args.no_test or str(args.test_data).lower() in ("none", "no", "")
    if skip_test:
        print("\n（已跳过留出评测集：--no-test 或 --test-data none）")
    else:
        # 干跑时训练集没落盘，用内存里的 pairs 直接比；否则读刚写好的文件
        exclude = None
        if train_pairs:
            exclude = args.out if (not args.dry_run and os.path.isfile(args.out)) else None
        test_pairs, _ = build_one(
            args.test_data, args.test_out, "留出评测集", args,
            args.test_min_pairs, exclude_from=exclude,
        )
        if train_pairs and test_pairs and exclude is None:
            # 干跑路径：文件不存在，直接在内存里做同样的校验
            train_q = {p["meta"]["query"] for p in train_pairs}
            test_q = {p["meta"]["query"] for p in test_pairs}
            overlap = train_q & test_q
            if overlap:
                print(f"\n!! 警告：留出集与训练集有 {len(overlap)} 个 query 重叠"
                      f"（占留出集 {len(overlap)/len(test_q):.1%}）")
                print(f"   示例: {list(overlap)[:5]}")
                print("   这通常说明上游 train/test 划分本身有泄漏，比本脚本更值得先查。")
            else:
                print("\nquery 不重叠校验通过：留出集与训练集之间 0 个重叠 query。")

    print("\n完成。")

if __name__ == "__main__":
    main()