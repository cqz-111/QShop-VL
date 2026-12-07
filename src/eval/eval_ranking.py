"""
排序评测（严格成对口径）
======================
读预先构造好的偏好对（build_pairs_ranking.py 产出的跨等级留出集，或 make_rank_j.py 产出的同档测试集），
每一对判两次：原序一次、A/B 对调后再一次。**两次都选中 chosen，这一对才算对。**

为什么只用这一个口径
  - 只判原序时，一个"永远答 A"的模型也能拿到约一半的分（chosen 落在 A、B 槽各约一半），
    位置偏置会被算进准确率，而且不同 checkpoint 蒙到的分不一样多，比较会被扭曲。
  - 两序都对才算对："永远答 A"在这把尺上得 0 分，随机猜的期望是 0.25。
  - 对调副本由 swap_sample 用训练时同一份模板（AB_TEMPLATE）重新渲染，开跑前对全部样本
    做往返比对，逐字节一致才继续（--dry-run 可以单独跑这一步）。

打分方式：score_ab_single —— 单次前向，只读决策位置上 "A"/"B" 两个 token 的 log-softmax，
不掺任何续写 token 的概率。

输出（--json-out）：rows 前一半是原序、后一半是对调，每行含
  pred / chosen / correct / margin（= logp(chosen) − logp(rejected)）/ diff（两件商品的等级差）。
summary 里的 pairwise_acc 就是严格成对准确率，by_diff 按等级差分组。

用法：
  # 基座
  python -u src/eval/eval_ranking.py \
      --data ./data/dpo_test_ranking.json \
      --base /root/autodl-tmp/models/Qwen3.5-4B \
      --json-out outputs/eval_results/prefpairs_strict_base_q35.json

  # LoRA checkpoint
  python -u src/eval/eval_ranking.py \
      --data ./data/dpo_test_ranking.json \
      --base /root/autodl-tmp/models/Qwen3.5-4B \
      --adapter ./outputs/checkpoints/sft_q35/final_model \
      --json-out outputs/eval_results/prefpairs_strict_sft_q35.json

  # 只校验数据与对调往返，不加载模型
  python src/eval/eval_ranking.py --data ./data/dpo_test_ranking.json --dry-run

--swap 仅为兼容旧命令保留，已无作用。
load_and_group / _img_path / _title 是数据工具函数，本文件的评测流程不使用。
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.eval.eval_classification import (
    LABEL_SCORE,
    build_vl_messages,
    load_eval_model,
    load_image,
    save_json,
)

# 双图偏好对的像素上限，与排序 DPO 训练一致。
PAIRWISE_MAX_PIXELS = 262144  # 512*512，跟 A/B DPO 训练一致  

# ==================== A/B prompt 模板 ====================
# 单一真值来源：优先从排序 builder 导入，保证和训练数据逐字一致；导不到时回退。
# 严格口径下每一对都要用这份模板重新渲染对调副本，所以"它和偏好对文件是否同源"
# 是必须验证的前提——swap_sample 里的往返比对就是干这个的。
_FALLBACK_AB_TEMPLATE = (
    "<image_a>\n<image_b>\n"
    "Query: {query}\n"
    "Product A:\nTitle: {title_a}\n"
    "Product B:\nTitle: {title_b}\n"
    "Question: Which product better matches the query? Answer A or B."
)

def _get_ab_template() -> str:
    for modname in ("data.build_pairs_ranking", "data.build_dpo_pairs-1"):
        try:
            mod = __import__(modname, fromlist=["DPO_PROMPT_TEMPLATE"])
            tpl = getattr(mod, "DPO_PROMPT_TEMPLATE", None)
            if isinstance(tpl, str) and "{query}" in tpl:
                return tpl
        except Exception:
            pass
    return _FALLBACK_AB_TEMPLATE

AB_TEMPLATE = _get_ab_template()

# ==================== 单图记录字段读取（数据工具函数，评测流程不使用）====================
def _img_path(rec: dict) -> str | None:
    if rec.get("product_image"):
        return rec["product_image"]
    images = rec.get("images") or []
    return images[0] if images else None

def _title(rec: dict) -> str:
    return rec.get("product_title") or rec.get("title") or ""

def _cap_keep_diversity(recs: list, cap: int) -> list:
    """按等级轮流取，控制组内规模的同时尽量保住等级多样性。"""
    by_label = defaultdict(list)
    for r in recs:
        by_label[r["label"]].append(r)
    out, i = [], 0
    labels = list(by_label.keys())
    while len(out) < cap and any(by_label.values()):
        label = labels[i % len(labels)]
        if by_label[label]:
            out.append(by_label[label].pop())
        i += 1
    return out

def load_and_group(data_path: str, min_candidates: int = 2, max_candidates: int = 8,
                   max_queries: int | None = None) -> dict:
    """
    读单图原始记录，按 query 分组并筛出有区分度的组。
    数据工具函数：本文件的评测流程不使用，留给临时拼 A/B 对做诊断时调用。
    """
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    groups = defaultdict(list)
    for rec in data:
        query, label = rec.get("query"), rec.get("label")
        if query is None or label not in LABEL_SCORE:
            continue
        groups[query].append(rec)

    usable = {}
    for query, recs in groups.items():
        if len({r["label"] for r in recs}) < 2:
            continue
        if len(recs) < min_candidates:
            continue
        if len(recs) > max_candidates:
            recs = _cap_keep_diversity(recs, max_candidates)
        random.Random(hash(query) & 0xffffffff).shuffle(recs)
        usable[query] = recs

    if max_queries is not None and len(usable) > max_queries:
        usable = dict(sorted(usable.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:max_queries])
    return usable

# ==================== A/B 打分（干净版：不被续写 token 污染）====================
def ab_token_ids(processor) -> tuple[int, int]:
    """取 "A" / "B" 作为答案首 token 的 id（只算一次，复用）。"""
    tokenizer = getattr(processor, "tokenizer", processor)
    return (tokenizer.encode("A", add_special_tokens=False)[0],
            tokenizer.encode("B", add_special_tokens=False)[0])

def score_ab_single(model, processor, prompt, pil_images, max_pixels, device, ab_ids):
    """
    单前向打分：只跑一次 prompt（不含答案），读最后位置对 "A"/"B" 两个
    token 的 log-softmax，一次拿到 (logp_A, logp_B)。不掺任何续写 token 的
    概率——这是跟原 eval_dpo_pairwise.py 的 score_answer 唯一但关键的区别。
    """
    import torch

    messages = build_vl_messages(prompt, None, len(pil_images))
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(text=[prompt_text],
                       images=pil_images if pil_images else None,
                       return_tensors="pt", padding=False, max_pixels=max_pixels)
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    logprobs = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1)
    id_a, id_b = ab_ids
    return logprobs[id_a].item(), logprobs[id_b].item()

def make_ab_scorer(model, processor, device, max_pixels: int):
    """返回 ab_score(prompt, pil_images) -> (logp_A, logp_B)，绑定好这个 checkpoint。"""
    ab_ids = ab_token_ids(processor)

    def ab_score(prompt, pil_images):
        return score_ab_single(model, processor, prompt, pil_images, max_pixels, device, ab_ids)
    return ab_score

# ==================== 偏好对评测（dpo_test.json 风格）====================
def is_preference_pairs(data: list) -> bool:
    """校验 --data 是不是偏好对格式；不是的话要在 main() 里报清楚错误，不是静默乱跑。"""
    return bool(data) and "prompt" in data[0] and "chosen" in data[0]

def load_preference_pairs(data_path: str) -> list:
    """读 DPO 偏好对：{"prompt","chosen","rejected","images","meta":{"label_a","label_b"}}。"""
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)

def pair_meta(sample: dict) -> tuple:
    """取偏好对的 (chosen 标签, rejected 标签, 等级分差)。"""
    meta = sample.get("meta", {}) or {}
    label_a, label_b = meta.get("label_a"), meta.get("label_b")
    if sample.get("chosen") == "A":
        chosen_label, rejected_label = label_a, label_b
    else:
        chosen_label, rejected_label = label_b, label_a
    diff = None
    if chosen_label in LABEL_SCORE and rejected_label in LABEL_SCORE:
        diff = LABEL_SCORE[chosen_label] - LABEL_SCORE[rejected_label]
    return chosen_label, rejected_label, diff

# ==================== A/B 对调（只在 --swap 时用到）====================
_PLACEHOLDERS = ("{query}", "{title_a}", "{title_b}")

def build_prompt_parser(template: str = AB_TEMPLATE):
    """
    按模板自身生成反解正则：字面量部分转义，占位符换成非贪婪捕获组。这样模板
    哪天改了正则自动跟着改，不会出现"模板和正则两份各自漂移"这种事。
    """
    missing = [p for p in _PLACEHOLDERS if p not in template]
    if missing:
        raise SystemExit(
            f"AB_TEMPLATE 缺占位符 {missing}，无法做 A/B 对调。\n"
            "多半是 data/build_pairs_ranking.DPO_PROMPT_TEMPLATE 没 import 到，"
            "退回了本文件里的 fallback 模板。")
    parts = re.split(r"(\{query\}|\{title_a\}|\{title_b\})", template)
    pat = ""
    for p in parts:
        pat += f"(?P<{p[1:-1]}>.*?)" if p in _PLACEHOLDERS else re.escape(p)
    return re.compile("^" + pat + "$", re.S)

def swap_sample(sample: dict, parser, template: str = AB_TEMPLATE) -> dict:
    """
    把一条偏好对的 A/B 整个对调，返回一条新样本（不改原对象）。

    三件事必须一起做，少一件就是静默错位：
      1. prompt 里 title_a / title_b 对调
      2. images 列表对调
      3. chosen / rejected 翻转

    反解之后先按**原顺序**重渲染一遍、和原 prompt 逐字节比对，不等直接抛错。
    模板漂移、标题里混进分隔符这类情况在这里被挡住，而不是静默出一个错位的
    prompt 然后照样给你一个数。
    """
    prompt = sample["prompt"]
    m = parser.match(prompt)
    if not m:
        raise ValueError("prompt 和 AB_TEMPLATE 对不上，反解失败")
    g = m.groupdict()

    if template.format(query=g["query"], title_a=g["title_a"], title_b=g["title_b"]) != prompt:
        raise ValueError("往返渲染和原 prompt 不一致，模板已漂移或标题里含分隔符")

    images = list(sample.get("images") or [])
    if len(images) != 2:
        raise ValueError(f"images 长度是 {len(images)}，对调要求正好 2 张")

    chosen = sample.get("chosen")
    if chosen not in ("A", "B"):
        raise ValueError(f"chosen 是 {chosen!r}，不是 A/B")

    out = dict(sample)
    out["prompt"] = template.format(query=g["query"], title_a=g["title_b"], title_b=g["title_a"])
    out["images"] = [images[1], images[0]]
    out["chosen"] = "B" if chosen == "A" else "A"
    out["rejected"] = "A" if chosen == "A" else "B"
    meta = dict(sample.get("meta") or {})
    meta["label_a"], meta["label_b"] = meta.get("label_b"), meta.get("label_a")
    out["meta"] = meta
    return out

def build_swapped_set(pairs: list, template: str = AB_TEMPLATE, verbose: bool = True) -> list:
    """
    返回 pairs + 每一条的 A/B 对调副本，长度翻倍。任何一条造不出来就整体停，
    不做"跳过坏样本"这种事——跳过会让 chosen 的 A/B 不再精确各半，位置平衡
    这个前提就没了。
    """
    parser = build_prompt_parser(template)
    swapped, bad = [], []
    for i, s in enumerate(pairs):
        try:
            swapped.append(swap_sample(s, parser, template))
        except Exception as e:
            bad.append((i, str(e)))
    if bad:
        i, why = bad[0]
        raise SystemExit(
            f"A/B 对调前置检查失败，{len(bad)}/{len(pairs)} 条造不出副本。\n"
            f"第一条 [{i}] {why}\n"
            "先跑 --dry-run 看全量，把造不出对调副本的样本修掉再评测。")

    if verbose and pairs:
        print("\n" + "-" * 60)
        print("[自检] 第 0 条的对调副本，用眼睛过一遍标题和 images 是不是都换了")
        print(f"  原序 chosen={pairs[0].get('chosen')}  images={pairs[0].get('images')}")
        print(f"  对调 chosen={swapped[0].get('chosen')}  images={swapped[0].get('images')}")
        print("-" * 60)
        print(swapped[0]["prompt"])
        print("-" * 60 + "\n")

    return pairs + swapped

def evaluate_preference_pairs(pairs: list, ab_score,
                              swapped: bool = False) -> tuple[dict, list]:
    """
    在偏好对上评测：logp(A) vs logp(B)（干净的单前向打分），看预测是否等于
    chosen。产出单对准确率 / margin / 按分差准确率 / A-B 预测分布，不产列表级
    指标——这些对不是同一个 query 分组出来的候选集合，没有"排序"这个概念。
    """
    rows = []
    for sample in tqdm(pairs, desc="pref-pair-eval", dynamic_ncols=True):
        pil_images = [load_image(p) for p in sample.get("images", [])]
        lp_a, lp_b = ab_score(sample["prompt"], pil_images)
        pred = "A" if lp_a >= lp_b else "B"
        chosen = sample.get("chosen")
        lp_chosen = lp_a if chosen == "A" else lp_b
        lp_rejected = lp_b if chosen == "A" else lp_a
        _, _, diff = pair_meta(sample)
        rows.append({
            "pred": pred, "chosen": chosen, "correct": pred == chosen,
            "margin": lp_chosen - lp_rejected, "diff": diff,
        })

    # 判据的单位是"对"不是"行"。swapped=True 时前 half 条是原序、后 half 条是对调，
    # 一对必须两个顺序都答对才算对；两次答同一个槽位的那批，指向的是两个不同的商品，
    # 必然一对一错，按这个判据判错。swapped=False 时 half = n，退回逐条判。
    if swapped:
        if len(rows) % 2:
            raise SystemExit(f"swapped=True 但行数 {len(rows)} 是奇数")
        half = len(rows) // 2
        mism = sum(1 for i in range(half) if rows[i]["diff"] != rows[i + half]["diff"])
        if mism:
            raise SystemExit(f"前后两半的 diff 对不上 {mism} 条，不是 原序+对调 的排布")
    else:
        half = len(rows)

    hit, by_diff = [], defaultdict(lambda: [0, 0])
    for i in range(half):
        ok = rows[i]["correct"] and (not swapped or rows[i + half]["correct"])
        hit.append(ok)
        if rows[i]["diff"] is not None:
            by_diff[rows[i]["diff"]][0] += int(ok)
            by_diff[rows[i]["diff"]][1] += 1

    summary = {
        "n_pairs": half,
        "pairwise_acc": sum(hit) / half if half else 0.0,
        "mean_margin": float(np.mean([r["margin"] for r in rows])) if rows else 0.0,
        "pred_distribution": dict(Counter(r["pred"] for r in rows)),
        "by_diff": {str(d): {"acc": round(c / t, 4), "correct": c, "total": t}
                    for d, (c, t) in sorted(by_diff.items())},
    }
    return summary, rows

def print_preference_summary(summary: dict, tag: str = ""):
    print("\n" + "=" * 60)
    print(f"偏好对评测{(' [' + tag + ']') if tag else ''}  ({summary['n_pairs']} 对)")
    print("=" * 60)
    print(f"  pairwise_acc  : {summary['pairwise_acc']:.4f}")
    print(f"  mean_margin   : {summary['mean_margin']:+.4f}   "
          f"(logp_chosen - logp_rejected，>0 = 平均更偏好正确商品)")
    print(f"  预测分布      : {summary['pred_distribution']}   (严重偏一边 = 位置捷径)")
    print(f"  按分差的准确率:")
    for diff, stat in summary["by_diff"].items():
        print(f"    分差={diff}: {stat['acc']:.4f}  ({stat['correct']}/{stat['total']})")
    print("=" * 60)

def dry_run_pairs(pairs: list):
    print(f"偏好对: {len(pairs)} 条")
    resp = Counter((p.get("chosen"), p.get("rejected")) for p in pairs)
    print(f"chosen/rejected 分布: {dict(resp)}")
    diffs = Counter(pair_meta(p)[2] for p in pairs)
    print(f"分差分布(chosen-rejected): {dict(sorted((k, v) for k, v in diffs.items() if k is not None))}")
    print(f"images 长度分布: {dict(Counter(len(p.get('images', [])) for p in pairs))}")

    print("\n--- A/B 对调往返自检（全量，0 GPU）---")
    parser = build_prompt_parser()
    bad = []
    for i, s in enumerate(pairs):
        try:
            swap_sample(s, parser)
        except Exception as e:
            bad.append((i, str(e)))
    if bad:
        print(f"!! {len(bad)} 条造不出对调副本，前 5 条：")
        for i, why in bad[:5]:
            print(f"   [{i}] {why}")
        print("   严格口径造不出对调副本，先修数据或模板。")
    else:
        print(f"全部 {len(pairs)} 条往返渲染逐字节一致，严格口径可用，评测集会变成 "
              f"{len(pairs) * 2} 条、chosen 恰好各半。")

    print("\n--- 第一条样本，直接送进 score_ab_single 的 prompt ---")
    print(pairs[0]["prompt"])
    if not bad:
        print("\n--- 同一条对调之后 ---")
        print(swap_sample(pairs[0], parser)["prompt"])
    print("\n[dry-run] 数据校验通过，未加载模型。")

# ==================== CLI ====================
def main():
    ap = argparse.ArgumentParser(description="偏好对评测：logp(A) vs logp(B)，看是否等于 chosen")
    ap.add_argument("--data", "--data_path", dest="data", required=True,
                    help="偏好对 JSON（含 prompt/chosen/rejected/images/meta）")
    ap.add_argument("--base", "--base_model_path", dest="base", default=None, help="基座模型路径")
    ap.add_argument("--adapter", "--adapter_path", dest="adapter", default=None,
                    help="LoRA adapter；不传则评测原始基座")
    ap.add_argument("--adapter2", default=None,
                    help="可选：第二个 adapter，同进程跑完出并排对比")
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--max-pixels", "--max_pixels", dest="max_pixels", type=int,
                    default=PAIRWISE_MAX_PIXELS,
                    help=f"默认 {PAIRWISE_MAX_PIXELS}（与 A/B DPO 训练一致）")
    ap.add_argument("--output_dir", default=None, help="结果目录（默认文件名 ranking_results.json）")
    ap.add_argument("--json-out", dest="json_out", default=None, help="直接指定结果文件路径")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true",
                    help="只校验数据、跑全量对调往返自检、打印样例，不加载模型")
    ap.add_argument("--swap", action="store_true",
                    help="兼容旧命令保留，已无作用：严格成对口径（原序 + 对调各判一次）是唯一口径")
    args = ap.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    if not is_preference_pairs(raw_data):
        raise SystemExit(
            f"{args.data} 不是偏好对格式（缺 prompt/chosen 字段）。\n"
            "这个文件现在只评测偏好对（dpo_test.json 风格）；"
            "单图四分类评测请用 eval_classification.py。"
        )
    pairs = raw_data

    if args.dry_run:
        dry_run_pairs(pairs)
        return
    if not args.base:
        raise SystemExit("需要 --base 指定基座模型（或加 --dry-run 只校验数据）")

    args.swap = True    # 严格成对口径是本项目唯一的排序尺
    if args.swap:
        n0 = len(pairs)
        pairs = build_swapped_set(pairs)
        print(f"A/B 对调已开启：{n0} 对 -> {len(pairs)} 条（前 {n0} 条是原序，"
              f"后 {n0} 条是对调），chosen 恰好各半。前向次数翻倍。")

    out_path = Path(args.json_out) if args.json_out else (
        Path(args.output_dir) / "ranking_results.json" if args.output_dir else None)

    results = {}
    for tag, adapter in [("adapter", args.adapter), ("adapter2", args.adapter2)]:
        if adapter is None and tag == "adapter2":
            continue
        model, processor, device = load_eval_model(args.base, adapter, None, args.device_map)
        ab_score = make_ab_scorer(model, processor, device, args.max_pixels)

        summary, rows = evaluate_preference_pairs(pairs, ab_score, swapped=args.swap)
        label = adapter or "base"
        print_preference_summary(summary, tag=label)
        results[label] = {"summary": summary, "rows": rows}

        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    if len(results) == 2:
        (_, first), (_, second) = list(results.items())
        print("\n" + "=" * 60)
        print("并排对比（后者 - 前者）")
        for metric in ["pairwise_acc", "mean_margin"]:
            va, vb = first["summary"].get(metric, 0), second["summary"].get(metric, 0)
            print(f"  {metric:<13}: {va:.4f} -> {vb:.4f}  ({vb - va:+.4f})")
        print("=" * 60)

    if out_path:
        save_json(out_path, {"data": args.data, "format": "preference_pairs",
                             "swap": args.swap, "results": results})
        print(f"结果已写入: {out_path}")

if __name__ == "__main__":
    main()