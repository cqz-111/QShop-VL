"""
把 SFT 的 LoRA 合并进基座，产出第六、七课要用的底座
=====================================================
为什么要这一步：TRL 1.9.1 去掉了 ref_adapter_name，用 LoRA 训练时参考模型只能靠
disable_adapter() 取得——它露出来的是底座本身。要让"关掉 adapter"恰好露出 SFT，
SFT 就必须先烧进权重。

合并不是无损的：权重是 bf16，加完 BA 再存回 bf16 会有舍入。所以合并完立刻在
留出偏好对上判一遍，把预测翻转数报出来，不要默认它等于原模型。
**这个翻转数是"底座确实是 SFT"的唯一实证**——6.7 第 0 步那道断言证明不了这件事。

只依赖 src/eval/eval_classification.py（第五课就创建了）。打分逻辑是
eval_ranking.py::score_ab_single 的内联副本——本课 6.8 才创建那个文件，这里不能 import 它。
两处必须保持一致：单前向、只读最后位置上 "A"/"B" 两个 token 的 log-softmax。

产出：
  outputs/merged/sft_merged_q35/                   合并后的完整权重 + processor（约 9GB）
  outputs/merged/sft_merged_q35/qshop_merge.json   合并来源与翻转数，给后面的脚本核对

用法：
  QWEN_VL_ATTN_IMPL=sdpa python src/model/merge_sft.py
"""
import os
import sys
import json
import argparse

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.eval.eval_classification import (           # noqa: E402
    load_eval_model, load_image, build_vl_messages,
)

DEFAULT_BASE = "/root/autodl-tmp/models/Qwen3.5-4B"
DEFAULT_SFT = "./outputs/checkpoints/sft_q35/final_model"
DEFAULT_OUT = "./outputs/merged/sft_merged_q35"
MAX_PIXELS = 262144          # 512×512，与 A/B 训练和 eval_ranking 一致


def ab_token_ids(processor):
    tok = getattr(processor, "tokenizer", processor)
    return (tok.encode("A", add_special_tokens=False)[0],
            tok.encode("B", add_special_tokens=False)[0])


def score_ab(model, processor, prompt, pil_images, max_pixels, device, ab_ids):
    """单前向打分，只读 "A"/"B" 两个 token 的 log-softmax。
    与 eval_ranking.py::score_ab_single 逐行等价。"""
    messages = build_vl_messages(prompt, None, len(pil_images))
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(text=[text], images=pil_images or None,
                       return_tensors="pt", padding=False, max_pixels=max_pixels)
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    lp = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1)
    return lp[ab_ids[0]].item(), lp[ab_ids[1]].item()


def predict_pairs(model, processor, device, pairs, max_pixels, tag):
    ab_ids = ab_token_ids(processor)
    preds = []
    for p in tqdm(pairs, desc=tag, dynamic_ncols=True):
        pil = [load_image(x) for x in p.get("images", [])]
        lp_a, lp_b = score_ab(model, processor, p["prompt"], pil,
                              max_pixels, device, ab_ids)
        preds.append("A" if lp_a >= lp_b else "B")
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--sft", default=DEFAULT_SFT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--check-data", default="./data/dpo_test_ranking.json")
    ap.add_argument("--check-n", type=int, default=200)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    ap.add_argument("--skip-check", action="store_true",
                    help="跳过等价性核对（不建议：那样就没有底座正确的证据）")
    args = ap.parse_args()

    pairs = []
    if not args.skip_check:
        with open(args.check_data, "r", encoding="utf-8") as f:
            pairs = json.load(f)[: args.check_n]
        print(f"[merge] 等价性核对样本: {len(pairs)} 对")

    # ---- 1. 基座 + SFT adapter，先取一组预测 ----
    model, processor, device = load_eval_model(
        base_model_path=args.base, adapter_path=args.sft
    )
    before = predict_pairs(model, processor, device, pairs,
                           args.max_pixels, "合并前") if pairs else []

    # ---- 2. 合并 ----
    print("[merge] merge_and_unload() ...")
    merged = model.merge_and_unload()          # PeftModel -> 普通 HF 模型
    n_params = sum(p.numel() for p in merged.parameters())
    print(f"[merge] 合并后参数量: {n_params:,}")

    os.makedirs(args.out, exist_ok=True)
    merged.save_pretrained(args.out, safe_serialization=True)
    processor.save_pretrained(args.out)        # 第六、七课的 processor 从这里读
    print(f"[merge] 已写入: {args.out}")

    del model, merged
    torch.cuda.empty_cache()

    # ---- 3. 合并后再判一遍，报告翻转 ----
    flips, rate = None, None
    if pairs:
        m2, p2, d2 = load_eval_model(base_model_path=args.out, adapter_path=None)
        after = predict_pairs(m2, p2, d2, pairs, args.max_pixels, "合并后")
        flips = sum(1 for a, b in zip(before, after) if a != b)
        rate = flips / len(before)
        print(f"[merge] 等价性核对：{len(before)} 对中翻转 {flips} 对（{rate:.2%}）")
        if rate > 0.02:
            print("[merge] ⚠ 翻转率超过 2%，不像是 bf16 舍入，停下来查合并是否正确")

    meta = {
        "base_model_path": os.path.abspath(args.base),
        "sft_adapter_path": os.path.abspath(args.sft),
        "merged_params": n_params,
        "check_pairs": len(before),
        "flips": flips,
        "flip_rate": rate,
    }
    with open(os.path.join(args.out, "qshop_merge.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[merge] 已写 qshop_merge.json")


if __name__ == "__main__":
    main()