#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
打分式分类评测尺（scoring-based classification ruler）
====================================================
和现有 eval_classification.py 的关系：**新增一把尺，不动旧尺。**
11 格已有数据一格不作废，两把尺可以并列报。

它做什么
--------
单次前向，读最后一个位置上四个标签词【首 token】的 logit，
在这 4 个数上做 log_softmax，得到完整的四维后验 p(label | x)。

不调 generate() ⟹ 无解析失败、无采样、约 10 分钟/格（生成式是 18 分钟）。

它为什么值得建
--------------
拿到逐条的四维后验，本课用它做两件事：
  1) 训练集上取 argmax 当 SFT 的预测，找出答错的题来造偏好对（6.7）
  2) 测试集上取 argmax 算混淆矩阵，8 项业务指标和配对检验都从它来（6.9）
另外还能顺手画置信度直方图 / 校准曲线 / ECE。

用法
----
  # ① 自检 + 冒烟（32 条，1 分钟）——必须先跑，看首条 prompt
  python src/eval/eval_classification_score.py \
      --base_model_path /root/autodl-tmp/models/Qwen3.5-4B \
      --adapter_path ./outputs/checkpoints/sft_q35/final_model \
      --data_path ./data/reduced_20k/sft_test.json \
      --output_dir ./outputs/eval_results/sft_q35__score \
      --limit 32

  # ② 全量（5100 条，约 10 分钟）
  （去掉 --limit 即可）

硬闸门（脚本会自己停）
--------------------
  - 四个标签首 token 必须互异
  - 首条 prompt 打印出来给人眼比对（唯一需要肉眼判的一行）
  - --expect-acc 给了参考值时，argmax 准确率偏离超过 --acc-tol 直接报警

产出
----
  <output_dir>/score_results.json        聚合指标（schema 对齐生成式那份）
  <output_dir>/score_posteriors.json     逐条四维后验，第 2/3 步的原料
"""

import argparse
import json
import os
import sys
import time

import torch
from PIL import Image

# ---------------------------------------------------------------- 常量

LABELS = ["Exact", "Substitute", "Complement", "Irrelevant"]

# 已在本线验过互异（档 B）：plain 前缀，无空格
EXPECTED_FIRST_TOKENS = [56009, 3036, 1057, 46508]

IMAGE_PLACEHOLDER = "<image>"
MAX_PIXELS = 262144          # 硬性规则：全线统一
ATTN_IMPL = "sdpa"           # head_dim=256，FA2 反向在 sm_89 过不去


# ---------------------------------------------------------------- 工具

def log(msg):
    print(msg, flush=True)


def die(msg):
    log("\n[停] " + msg)
    sys.exit(1)


def blank_image():
    """和 eval_classification.py:89 逐字一致的缺图兜底。"""
    return Image.new("RGB", (224, 224), color=(255, 255, 255))


def load_image(path, image_root):
    if not path:
        return blank_image()
    p = path if os.path.isabs(path) else os.path.join(image_root, path)
    if not os.path.exists(p):
        return blank_image()
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        return blank_image()


def to_structured(content):
    """
    把 '<image>\nUser query: ...' 这种带占位符的字符串，
    转成 Qwen3.5 的结构化 content 列表。
    占位符出现几次就放几个 {"type": "image"}。
    """
    parts = []
    chunks = content.split(IMAGE_PLACEHOLDER)
    for i, chunk in enumerate(chunks):
        if i > 0:
            parts.append({"type": "image"})
        text = chunk.lstrip("\n") if i > 0 else chunk
        if text:
            parts.append({"type": "text", "text": text})
    return parts


def extract_user_and_gold(rec):
    """从 {'messages': [...], 'images': [...]} 里抠出 user 文本和 gold 标签。"""
    user_text, gold = None, None
    for m in rec.get("messages", []):
        c = m.get("content")
        if not isinstance(c, str):
            # 已经是结构化的，把 text 拼起来
            c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
        if m.get("role") == "user" and user_text is None:
            user_text = c
        elif m.get("role") == "assistant" and gold is None:
            gold = c.strip()
    return user_text, gold


# ---------------------------------------------------------------- 指标

def confusion(golds, preds):
    idx = {l: i for i, l in enumerate(LABELS)}
    M = [[0] * len(LABELS) for _ in LABELS]
    for g, p in zip(golds, preds):
        if g in idx and p in idx:
            M[idx[g]][idx[p]] += 1
    return M


def metrics_from_confusion(M):
    n = len(LABELS)
    total = sum(sum(r) for r in M)
    correct = sum(M[i][i] for i in range(n))
    per_class, f1s = {}, []
    for i, lab in enumerate(LABELS):
        tp = M[i][i]
        fp = sum(M[j][i] for j in range(n)) - tp
        fn = sum(M[i]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[lab] = {"precision": prec, "recall": rec, "f1": f1,
                          "support": sum(M[i])}
        f1s.append(f1)
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1s) / n,
        "per_class": per_class,
        "confusion_matrix": M,
        "confusion_matrix_labels": LABELS,
        "num_samples": total,
        "num_errors": total - correct,
    }


def ordinal_extras(M):
    """
    MAE 和远错率 —— 和档 B 里那几个数同口径，方便直接横比。
    score: Exact 3 / Substitute 2 / Complement 1 / Irrelevant 0 的序数距离。
    """
    n = len(LABELS)
    total = sum(sum(r) for r in M)
    dsum, far = 0, 0
    for i in range(n):
        for j in range(n):
            d = abs(i - j)
            dsum += d * M[i][j]
            if d >= 2:
                far += M[i][j]
    return {"MAE": dsum / total if total else 0.0,
            "far_error_rate": far / total if total else 0.0}


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser(description="打分式分类评测尺（输出四维后验）")
    ap.add_argument("--base_model_path", required=True)
    ap.add_argument("--adapter_path", default=None,
                    help="LoRA adapter 目录；不给就是裸基座")
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--image_root", default=".",
                    help="images 字段是相对路径时的根目录，默认项目根")
    ap.add_argument("--limit", type=int, default=0, help="冒烟用，只跑前 N 条")
    ap.add_argument("--expect-acc", type=float, default=None,
                    help="参考准确率（生成式那把尺的数），用于口径闸门")
    ap.add_argument("--acc-tol", type=float, default=0.005)
    args = ap.parse_args()

    os.environ.setdefault("QWEN_VL_ATTN_IMPL", ATTN_IMPL)
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- 加载 processor
    from transformers import AutoProcessor
    log("加载 processor …")
    processor = AutoProcessor.from_pretrained(
        args.base_model_path, trust_remote_code=True, max_pixels=MAX_PIXELS
    )
    tk = processor.tokenizer

    # ---- 闸门一：四个标签的首 token 必须互异
    first_ids = [tk.encode(w, add_special_tokens=False)[0] for w in LABELS]
    log(f"[闸门一] 标签首 token = {first_ids}  互异={len(set(first_ids)) == 4}")
    if len(set(first_ids)) != 4:
        die("四个标签的首 token 不互异，这把尺在这个 tokenizer 上不成立。")
    if first_ids != EXPECTED_FIRST_TOKENS:
        log(f"  ⚠ 与档案记录的 {EXPECTED_FIRST_TOKENS} 不一致。"
            f"不一定是错，但要先确认基座路径对不对。")

    # ---- 加载模型
    log("加载模型 …")
    model = None
    for cls_name in ("AutoModelForMultimodalLM",
                     "AutoModelForImageTextToText",
                     "AutoModelForCausalLM"):
        try:
            import transformers
            cls = getattr(transformers, cls_name)
        except AttributeError:
            continue
        try:
            model = cls.from_pretrained(
                args.base_model_path,
                dtype=torch.bfloat16,
                attn_implementation=ATTN_IMPL,
                device_map="cuda:0",
                trust_remote_code=True,
            )
            log(f"  用 {cls_name} 加载成功")
            break
        except Exception as e:
            log(f"  {cls_name} 失败：{type(e).__name__}: {str(e)[:120]}")
    if model is None:
        die("四种 AutoModel 类都加载不了，贴回上面的报错。")

    if args.adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter_path)
        log(f"  已挂 adapter: {args.adapter_path}")
    else:
        log("  ⚠ 没挂 adapter，这是裸基座那一格")
    model.eval()

    # ---- 数据
    data = json.load(open(args.data_path, encoding="utf-8"))
    if args.limit:
        data = data[: args.limit]
    log(f"样本数 {len(data)}")

    label_ids = torch.tensor(first_ids, device=model.device)

    golds, preds, rows = [], [], []
    t0 = time.time()

    for i, rec in enumerate(data):
        user_text, gold = extract_user_and_gold(rec)
        if user_text is None:
            die(f"第 {i} 条没有 user 轮，检查数据格式。")

        imgs = [load_image(p, args.image_root) for p in rec.get("images", [])]
        if not imgs:
            imgs = [blank_image()]

        messages = [{"role": "user", "content": to_structured(user_text)}]
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,          # 硬性规则，全线统一
        )

        # ---- 闸门二：首条 prompt 打印给人眼比对
        if i == 0:
            log("\n" + "=" * 72)
            log("[闸门二 · 唯一需要你用眼睛判的一行]")
            log("首条 prompt（repr，前 600 字符）：")
            log(repr(text)[:600])
            log("")
            log("它必须和 eval_classification.py 生成时喂进去的【完全一样】。")
            log("不一样的话下面所有数都不可与那把尺横比。")
            log("=" * 72 + "\n")

        inputs = processor(text=[text], images=imgs, return_tensors="pt")
        inputs = {k: (v.to(model.device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}

        with torch.no_grad():
            out = model(**inputs)
            last = out.logits[0, -1, :].float()          # [V]
            sel = last[label_ids]                        # [4]
            logp = torch.log_softmax(sel, dim=-1)        # 只在 4 个标签上归一

        p = logp.exp().tolist()
        k = int(torch.argmax(logp).item())
        pred = LABELS[k]

        golds.append(gold)
        preds.append(pred)
        rows.append({
            "idx": i,
            "gold": gold,
            "pred": pred,
            "p": p,                      # 四维后验，第 2/3 步的原料
            "p_top": max(p),
        })

        if (i + 1) % 500 == 0:
            el = time.time() - t0
            log(f"  {i+1}/{len(data)}   {el:.0f}s   "
                f"eta {el/(i+1)*(len(data)-i-1):.0f}s")

    # ---- 汇总
    M = confusion(golds, preds)
    res = metrics_from_confusion(M)
    res.update(ordinal_extras(M))
    res["num_parse_fail"] = 0            # 结构上不可能有
    res["parse_fail_rate"] = 0.0
    res["error_rate"] = res["num_errors"] / max(res["num_samples"], 1)
    res["ruler"] = "scoring"
    res["label_first_tokens"] = first_ids
    res["adapter_path"] = args.adapter_path
    res["data_path"] = args.data_path

    # 置信度概览（第 2 步的预览）
    tops = sorted(r["p_top"] for r in rows)
    n = len(tops)
    res["p_top_summary"] = {
        "median": tops[n // 2],
        "p25": tops[n // 4],
        "p75": tops[3 * n // 4],
        "frac_above_0.99": sum(1 for t in tops if t > 0.99) / n,
        "frac_above_0.999": sum(1 for t in tops if t > 0.999) / n,
    }

    json.dump(res, open(os.path.join(args.output_dir, "score_results.json"),
                        "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(rows, open(os.path.join(args.output_dir, "score_posteriors.json"),
                         "w", encoding="utf-8"), ensure_ascii=False)

    log("\n" + "=" * 72)
    log(f"accuracy   {res['accuracy']:.4f}")
    log(f"macro-F1   {res['macro_f1']:.4f}")
    log(f"MAE       {res['MAE']:.4f}     远错率 {res['far_error_rate']:.2%}")
    log(f"p_top      中位 {res['p_top_summary']['median']:.4f}   "
        f">0.99 占 {res['p_top_summary']['frac_above_0.99']:.1%}   "
        f">0.999 占 {res['p_top_summary']['frac_above_0.999']:.1%}")
    log("预测分布  " + "  ".join(
        f"{l}={sum(1 for p in preds if p == l)}" for l in LABELS))
    log("=" * 72)

    # ---- 闸门三：和生成式那把尺对口径
    if args.expect_acc is not None:
        d = abs(res["accuracy"] - args.expect_acc)
        log(f"\n[闸门三] 打分式 {res['accuracy']:.4f} vs 生成式 "
            f"{args.expect_acc:.4f}   差 {d:.4f}")
        if d > args.acc_tol:
            log(f"  ✗ 超出容差 {args.acc_tol}。**大概率是 prompt 口径错位**，"
                f"先比对闸门二那行，别急着往下走。")
        else:
            log("  ✓ 两把尺一致，后面的后验可信。")

    log(f"\n写出：{args.output_dir}/score_results.json")
    log(f"      {args.output_dir}/score_posteriors.json")


if __name__ == "__main__":
    main()