"""
分类评测（合并版）
==================
"分类口径"的唯一入口。合并了原来的三个文件：

  * src/eval/eval_classification.py   单图 ESCI 四分类推理 + 指标
  * src/eval/error_analysis.py        错误分析（标签 / 类目 / 图片质量三维度）
  * scripts/eval_base_or_lora.py      base / LoRA adapter 的模型加载逻辑

同时它是排序评测（src/eval/eval_ranking.py）的基础件来源：标签定义、图片加载、
VL 消息构造、字段抽取、模型加载、predict_single 都从这里 import，两个文件不再
各自复制一份。

指标：Accuracy / Macro-F1 / Weighted-F1 / Per-class P-R-F1 / 混淆矩阵，
外加标签、类目、图片质量三维度错误分析。

用法：
  # 基座模型
  python src/eval/eval_classification.py \
      --base_model_path /root/autodl-tmp/models/Qwen3.5-4B \
      --data_path ./data/reduced_20k/sft_test.json \
      --output_dir ./outputs/eval_results/base_q35

  # SFT / DPO / GRPO checkpoint（LoRA adapter）
  python src/eval/eval_classification.py \
      --base_model_path /root/autodl-tmp/models/Qwen3.5-4B \
      --adapter_path ./outputs/checkpoints/sft_q35/final_model \
      --data_path ./data/reduced_20k/sft_test.json \
      --output_dir ./outputs/eval_results/sft_q35

  # 只做错误分析（复用已保存的预测，不加载模型）
  python src/eval/eval_classification.py --analysis_only \
      --predictions_path ./outputs/eval_results/sft_q35/classification_predictions.json \
      --errors_path     ./outputs/eval_results/sft_q35/classification_errors.json \
      --output_dir ./outputs/error_cases
"""
import os
import re
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict, Counter

import torch
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.model.load_qwen_vl import load_model_and_processor

# ==================== 标签定义（全项目单一真值来源）====================
VALID_LABELS = ["Exact", "Substitute", "Complement", "Irrelevant"]

# 标签→相关性分数，排序评测按此把分类标签折算成 gain
LABEL_SCORE = {
    "Exact": 3,
    "Substitute": 2,
    "Complement": 1,
    "Irrelevant": 0,
}

# prompt 里可能出现的图片占位符（单图分类用 <image>，A/B 排序用 <image_a>/<image_b>）
IMAGE_PLACEHOLDERS = ("<image_a>", "<image_b>", "<image>")

DEFAULT_MAX_PIXELS = 512 * 512

# ==================== 共享小工具 ====================
def extract_label_from_text(text: str) -> str | None:
    """从模型输出文本中提取 ESCI 标签，未匹配返回 None。"""
    text = text.strip()
    for label in VALID_LABELS:
        if label.lower() in text.lower():
            return label
    return None

def load_image(path: str | None) -> Image.Image:
    """读图；路径缺失或文件不存在时返回 224×224 白底占位图（不中断评测）。"""
    if path and os.path.exists(path):
        return Image.open(path).convert("RGB")
    return Image.new("RGB", (224, 224), color=(255, 255, 255))

def to_vl_content(text: str, num_images: int) -> list:
    """
    把带占位符的纯文本 prompt 转成 Qwen-VL 期望的结构化 content。
    例：("<image>\\nUser query: ...", 1)
        -> [{"type": "image"}, {"type": "text", "text": "User query: ..."}]
    """
    for placeholder in IMAGE_PLACEHOLDERS:
        text = text.replace(placeholder, "")
    text = text.strip()
    content = [{"type": "image"} for _ in range(num_images)]
    if text:
        content.append({"type": "text", "text": text})
    return content

def build_vl_messages(prompt: str, answer: str | None, num_images: int) -> list:
    """
    A/B 任务的消息构造（镜像 train_dpo_*.py 的同名逻辑，保证评测与训练逐字一致）。
    answer=None 时只返回 user 轮，配合 add_generation_prompt=True 用于打分/生成。
    """
    messages = [{"role": "user", "content": to_vl_content(prompt, num_images)}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages

def normalize_sft_messages(messages: list, has_images: bool) -> list:
    """SFT 样本里的 <image> 是文本占位符，推理前转成结构化 image content。"""
    normalized = []
    for message in messages:
        message = dict(message)
        content = message.get("content", "")
        if isinstance(content, str):
            parts = to_vl_content(content, 1 if has_images else 0)
            message["content"] = parts if parts else content
        normalized.append(message)
    return normalized

def extract_field(messages: list, field: str) -> str:
    """从 user 消息里按 "字段名: 值" 抽取一行，如 extract_field(msgs, "User query")。"""
    pattern = re.compile(rf"{re.escape(field)}:\s*(.+?)(?:\n|$)")
    for m in messages:
        if m.get("role") != "user":
            continue
        content = m.get("content", "")
        if not isinstance(content, str):
            continue
        match = pattern.search(content)
        if match:
            return match.group(1).strip()
    return ""

def extract_gold_label(messages: list) -> str | None:
    """取最后一条 assistant 消息作为真值标签。"""
    for m in reversed(messages):
        if m.get("role") == "assistant":
            return str(m.get("content", "")).strip()
    return None

# ==================== 模型加载（base / LoRA / DPO 叠加）====================
def load_eval_model(
    base_model_path: str,
    adapter_path: str | None = None,
    sft_adapter_path: str | None = None,
    device_map: str = "auto",
):
    """
    加载待评测模型；base 与 LoRA 走同一条加载路径，保证两者严格可比。
    Args:
        base_model_path: 基座模型路径
        adapter_path: LoRA adapter；None 表示评测原始基座
        sft_adapter_path: 仅当 DPO 是"另起一组 LoRA"时才需要——先把 SFT 合并进权重
                          再叠 DPO adapter。本项目 DPO 是在 SFT adapter 上续训同一组
                          权重，**不要**传这个参数，否则 SFT 会被算两遍。
        device_map: transformers device_map
    Returns:
        (model, processor, device)
    """
    print("=" * 60)
    print("加载模型")
    print("=" * 60)
    print(f"  基座模型: {base_model_path}")
    print(f"  LoRA adapter: {adapter_path or '无（评测原始基座）'}")
    print(f"  device_map: {device_map}")

    model, processor = load_model_and_processor(
        model_path=base_model_path,
        use_lora=False,
        device_map=device_map,
    )

    if sft_adapter_path or adapter_path:
        from peft import PeftModel

        if sft_adapter_path:
            model = PeftModel.from_pretrained(model, sft_adapter_path)
            model = model.merge_and_unload()
            print(f"  ✓ 已合并 SFT adapter: {sft_adapter_path}")

        if adapter_path:
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
            print(f"  ✓ 已挂载 adapter: {adapter_path}")

    model.eval()
    device = next(model.parameters()).device
    return model, processor, device

# ==================== 单样本预测 ====================
def predict_single(model, processor, sample: dict, device: str = "cuda",
                   max_pixels: int = DEFAULT_MAX_PIXELS,
                   max_new_tokens: int = 10,
                   return_text: bool = False):
    """
    对单条 SFT 格式样本做分类预测。
    Args:
        sample: {"messages": [...], "images": [...]}
    Returns:
        Exact / Substitute / Complement / Irrelevant，无法解析返回 None
    """
    messages = sample.get("messages", [])
    images = sample.get("images", [])

    # 只留 user 轮（去掉 assistant 里的答案）
    user_messages = [m for m in messages if m["role"] == "user"]
    if not user_messages:
        user_messages = messages[:-1] if len(messages) > 1 else messages

    user_messages = normalize_sft_messages(user_messages, has_images=bool(images))
    text = processor.apply_chat_template(
        user_messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )

    pil_images = [load_image(p) for p in images]

    inputs = processor(
        text=[text],
        images=pil_images if pil_images else None,
        return_tensors="pt",
        padding=True,
        max_pixels=max_pixels,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # 贪婪解码，保证输出一致性
            pad_token_id=processor.tokenizer.pad_token_id,
        )

    generated_ids = output_ids[0][len(inputs.input_ids[0]):]
    pred_text = processor.decode(generated_ids, skip_special_tokens=True)
    label = extract_label_from_text(pred_text)
    return (label, pred_text) if return_text else label

# ==================== 分类评测 ====================
def evaluate_classification(
    model,
    processor,
    data_path: str,
    device: str = "cuda",
    max_pixels: int = DEFAULT_MAX_PIXELS,
    batch_size: int = 1,
) -> tuple[dict, list, list]:
    """
    分类评测主函数。
    Args:
        data_path: SFT 格式测试数据 JSON
        batch_size: 预留参数，当前逐条推理
    Returns:
        (results, errors, predictions)
        results     : 各项指标
        errors      : 预测错误的 case
        predictions : 每条样本的 {gold, pred, ...}，直接喂给错误分析
    """
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"测试集样本数: {len(data)}")

    y_true, y_pred = [], []
    errors, predictions = [], []

    for i, sample in enumerate(tqdm(data, desc="分类评测中")):
        messages = sample.get("messages", [])
        gold_label = extract_gold_label(messages)
        if gold_label not in VALID_LABELS:
            continue

        pred_label, raw_text = predict_single(
            model, processor, sample, device, max_pixels, return_text=True
        )
        parsed_ok = pred_label is not None
        if pred_label is None:
            pred_label = "Irrelevant"  # 兜底标签

        y_true.append(gold_label)
        y_pred.append(pred_label)

        images = sample.get("images", [])
        record = {
            "index": i,
            "gold": gold_label,
            "pred": pred_label,
            "query": extract_field(messages, "User query"),
            "product_title": extract_field(messages, "Product title"),
            "image_path": images[0] if images else "",
            "parsed_ok": parsed_ok,
            "raw": raw_text,
        }
        if sample.get("category"):
            record["category"] = sample["category"]
        predictions.append(record)

        if pred_label != gold_label:
            errors.append(record)

    labels_sorted = VALID_LABELS  # 固定标签顺序，混淆矩阵行列才对得上

    n_fail = sum(1 for r in predictions if not r["parsed_ok"])
    print(f"\n解析失败: {n_fail}/{len(predictions)} = "
          f"{n_fail / max(len(predictions), 1):.1%}")
    results = {
        "num_parse_fail": n_fail,
        "parse_fail_rate": n_fail / len(predictions) if predictions else 0.0,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels_sorted),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=labels_sorted),
        "per_class": {},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels_sorted).tolist(),
        "confusion_matrix_labels": labels_sorted,
        "classification_report": classification_report(
            y_true, y_pred, labels=labels_sorted, output_dict=True, zero_division=0
        ),
        "num_samples": len(y_true),
        "num_errors": len(errors),
        "error_rate": len(errors) / len(y_true) if y_true else 0,
    }

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_sorted, zero_division=0
    )
    for i, label in enumerate(labels_sorted):
        results["per_class"][label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    return results, errors, predictions

def print_classification_results(results: dict):
    """格式化打印分类评测结果。"""
    print(f"\n{'='*60}")
    print(f"分类评测结果")
    print(f"{'='*60}")
    print(f"  样本数: {results['num_samples']}")
    print(f"  Accuracy: {results['accuracy']:.4f}")
    print(f"  Macro-F1: {results['macro_f1']:.4f}")
    print(f"  Weighted-F1: {results['weighted_f1']:.4f}")
    print(f"  错误数: {results['num_errors']} ({results['error_rate']:.2%})")
    print(f"\n  各标签指标:")
    print(f"  {'Label':<15} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Support':<10}")
    print(f"  {'-'*55}")
    for label in VALID_LABELS:
        metrics = results["per_class"].get(label, {})
        print(f"  {label:<15} "
              f"{metrics.get('precision', 0):<10.4f} "
              f"{metrics.get('recall', 0):<10.4f} "
              f"{metrics.get('f1', 0):<10.4f} "
              f"{metrics.get('support', 0):<10}")

    print(f"\n  混淆矩阵:")
    labels = results.get("confusion_matrix_labels", VALID_LABELS)
    cm = results.get("confusion_matrix", [])
    header = " " * 12 + "".join(f"{l:<8}" for l in labels)
    print(f"  {header}")
    for i, row in enumerate(cm):
        print(f"  {labels[i]:<10}", "".join(f"{v:<8}" for v in row))
    print(f"{'='*60}\n")

# ==================== 错误分析（原 error_analysis.py）====================
def analyze_by_label(errors: list, all_predictions: list) -> dict:
    """维度 1：按 ESCI 标签看错误率与主要混淆方向。"""
    total = len(all_predictions)

    label_stats = {}
    for label in VALID_LABELS:
        label_total = sum(1 for p in all_predictions if p["gold"] == label)
        label_errors = sum(1 for e in errors if e["gold"] == label)
        label_stats[label] = {
            "total": label_total,
            "errors": label_errors,
            "error_rate": label_errors / label_total if label_total > 0 else 0,
        }

    confusion = defaultdict(Counter)
    for p in all_predictions:
        confusion[p["gold"]][p["pred"]] += 1

    key_confusions = []
    for gold_label in VALID_LABELS:
        for pred_label in VALID_LABELS:
            if gold_label == pred_label:
                continue
            count = confusion[gold_label].get(pred_label, 0)
            total_gold = label_stats[gold_label]["total"]
            if total_gold > 0 and count / total_gold > 0.05:  # 超过 5% 才关注
                key_confusions.append({
                    "gold": gold_label,
                    "pred": pred_label,
                    "count": count,
                    "rate": count / total_gold,
                })
    key_confusions.sort(key=lambda x: -x["rate"])

    return {
        "total_samples": total,
        "total_errors": len(errors),
        "overall_error_rate": len(errors) / total if total > 0 else 0,
        "per_label_stats": label_stats,
        "key_confusions": key_confusions,
    }

def analyze_by_category(errors: list, all_predictions: list,
                        category_field: str = "category") -> dict:
    """维度 2：按商品类目看错误率（需数据里带类目字段）。"""
    cat_stats = defaultdict(lambda: {"total": 0, "errors": 0})
    for p in all_predictions:
        cat = p.get(category_field, "未知")
        cat_stats[cat]["total"] += 1
        if p["gold"] != p["pred"]:
            cat_stats[cat]["errors"] += 1

    cat_results = {}
    for cat, stats in cat_stats.items():
        if stats["total"] >= 10:  # 样本数 < 10 的类目不统计
            cat_results[cat] = {
                "total": stats["total"],
                "errors": stats["errors"],
                "error_rate": stats["errors"] / stats["total"],
            }

    worst_categories = sorted(cat_results.items(), key=lambda x: -x[1]["error_rate"])

    return {
        "num_categories": len(cat_results),
        "worst_5": [{"category": cat, **stats} for cat, stats in worst_categories[:5]],
        "best_5": [{"category": cat, **stats} for cat, stats in worst_categories[-5:]],
        "all_categories": dict(worst_categories),
    }

def analyze_by_image_quality(errors: list, all_predictions: list,
                             image_dir: str = "./data/images") -> dict:
    """维度 3：按图片分辨率分档看错误率。"""
    def resolution_group(width: int, height: int) -> str:
        pixels = width * height
        if pixels == 0:
            return "不可用"
        if pixels < 50000:
            return "极低分辨率 (<50K)"
        if pixels < 100000:
            return "低分辨率 (50K-100K)"
        if pixels < 500000:
            return "中等分辨率 (100K-500K)"
        return "高分辨率 (>=500K)"

    def image_size(path: str) -> tuple[int, int]:
        if not path or not os.path.exists(path):
            return 0, 0
        try:
            with Image.open(path) as img:
                return img.width, img.height
        except Exception:
            return 0, 0

    res_stats = defaultdict(lambda: {"total": 0, "errors": 0})
    for p in all_predictions:
        width, height = image_size(p.get("image_path", ""))
        group = resolution_group(width, height)
        res_stats[group]["total"] += 1
        if p["gold"] != p["pred"]:
            res_stats[group]["errors"] += 1

    return {
        group: {
            "total": stats["total"],
            "errors": stats["errors"],
            "error_rate": stats["errors"] / stats["total"],
        }
        for group, stats in res_stats.items() if stats["total"] > 0
    }

def _maybe_load(obj):
    """参数可以是内存里的 list，也可以是 JSON 文件路径。"""
    if isinstance(obj, (str, Path)):
        with open(obj, "r", encoding="utf-8") as f:
            return json.load(f)
    return obj

def run_error_analysis(errors, predictions,
                       category_field: str = "category",
                       image_dir: str = "./data/images") -> dict:
    """
    跑完整的三维度错误分析。
    errors / predictions 既可传 list，也可传 JSON 文件路径。
    """
    errors = _maybe_load(errors)
    all_predictions = _maybe_load(predictions)

    print(f"总样本: {len(all_predictions)}, 错误: {len(errors)}")

    print("\n[维度 1] 按 ESCI 标签分析...")
    results = {"by_label": analyze_by_label(errors, all_predictions)}

    if any(category_field in p for p in all_predictions):
        print("[维度 2] 按商品类目分析...")
        results["by_category"] = analyze_by_category(errors, all_predictions, category_field)

    print("[维度 3] 按图片质量分析...")
    results["by_image_quality"] = analyze_by_image_quality(errors, all_predictions, image_dir)

    return results

def print_error_analysis(results: dict):
    """打印错误分析报告。"""
    print(f"\n{'='*60}")
    print(f"错误分析报告")
    print(f"{'='*60}")

    by_label = results.get("by_label", {})
    print(f"\n--- 按标签维度 ---")
    print(f"总错误率: {by_label.get('overall_error_rate', 0):.2%}")
    print(f"\n各标签错误率:")
    for label in VALID_LABELS:
        stats = by_label.get("per_label_stats", {}).get(label, {})
        print(f"  {label}: {stats.get('error_rate', 0):.2%} "
              f"({stats.get('errors', 0)}/{stats.get('total', 0)})")

    print(f"\n主要混淆方向（>5%）:")
    for conf in by_label.get("key_confusions", [])[:5]:
        print(f"  {conf['gold']} → {conf['pred']}: {conf['count']}次 ({conf['rate']:.1%})")

    by_cat = results.get("by_category", {})
    if by_cat:
        print(f"\n--- 按商品类目维度 ---")
        print(f"错误率最高的 5 个类目:")
        for item in by_cat.get("worst_5", []):
            print(f"  {item['category']}: {item['error_rate']:.1%} "
                  f"({item['errors']}/{item['total']})")

    by_quality = results.get("by_image_quality", {})
    if by_quality:
        print(f"\n--- 按图片质量维度 ---")
        for group, stats in by_quality.items():
            print(f"  {group}: {stats['error_rate']:.1%} "
                  f"({stats['errors']}/{stats['total']})")

    print(f"{'='*60}\n")

# ==================== CLI ====================
def save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

def main():
    parser = argparse.ArgumentParser(description="分类评测 + 错误分析")
    parser.add_argument("--base_model_path", "--model_path", dest="base_model_path",
                        type=str, default=None, help="基座模型路径")
    parser.add_argument("--adapter_path", type=str, default=None,
                        help="LoRA adapter；不传则评测原始基座")
    parser.add_argument("--sft_adapter_path", type=str, default=None,
                        help="仅当 DPO 另起一组 LoRA 时才需要；本项目续训同一组权重，别加")
    parser.add_argument("--data_path", type=str, default=None, help="SFT 格式测试数据 JSON")
    parser.add_argument("--output_dir", type=str, default="./outputs/eval_results")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--max_pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--image_dir", type=str, default="./data/images")
    parser.add_argument("--no_error_analysis", action="store_true", help="跳过错误分析")
    parser.add_argument("--analysis_only", action="store_true",
                        help="只跑错误分析，读已保存的预测结果，不加载模型")
    parser.add_argument("--predictions_path", type=str, default=None,
                        help="--analysis_only 用：classification_predictions.json")
    parser.add_argument("--errors_path", type=str, default=None,
                        help="--analysis_only 用：classification_errors.json")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- 只做错误分析 ---
    if args.analysis_only:
        if not (args.predictions_path and args.errors_path):
            raise SystemExit("--analysis_only 需要同时提供 --predictions_path 和 --errors_path")
        analysis = run_error_analysis(args.errors_path, args.predictions_path,
                                      image_dir=args.image_dir)
        print_error_analysis(analysis)
        save_json(output_dir / "error_analysis.json", analysis)
        print(f"分析结果已保存至: {output_dir}")
        return

    if not args.base_model_path or not args.data_path:
        raise SystemExit("需要 --base_model_path 与 --data_path（或用 --analysis_only）")

    model, processor, device = load_eval_model(
        base_model_path=args.base_model_path,
        adapter_path=args.adapter_path,
        sft_adapter_path=args.sft_adapter_path,
        device_map=args.device_map,
    )

    results, errors, predictions = evaluate_classification(
        model=model,
        processor=processor,
        data_path=args.data_path,
        device=device,
        max_pixels=args.max_pixels,
    )
    print_classification_results(results)

    save_json(output_dir / "classification_results.json", results)
    save_json(output_dir / "classification_errors.json", errors)
    save_json(output_dir / "classification_predictions.json", predictions)

    if not args.no_error_analysis:
        analysis = run_error_analysis(errors, predictions, image_dir=args.image_dir)
        print_error_analysis(analysis)
        save_json(output_dir / "error_analysis.json", analysis)

    print(f"结果已保存至: {output_dir}")

if __name__ == "__main__":
    main()