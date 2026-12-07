# data/preprocess_sft.py

"""
SFT 数据预处理模块：将清洗后的数据转换为指令微调格式
每份样本输出格式：messages + images
"""
import json
from typing import List, Dict

# ==================== Prompt 模板 ====================

# 系统提示词（可选），Qwen3.5 支持但不强制
SYSTEM_PROMPT = "你是一个电商商品搜索相关性判断助手。请根据用户搜索词、商品标题和商品图片，判断该商品与搜索词的相关性等级。"

# 用户提问模板
USER_TEMPLATE = """<image>
User query: {query}
Product title: {product_title}
Question: How relevant is this product to the user query? Choose one from Exact, Substitute, Complement, Irrelevant."""

# ==================== 预处理的标签映射 ====================
# ESCI 原始标签可能为小写或简写，统一映射到标准标签
LABEL_MAP = {
    "exact": "Exact",
    "substitute": "Substitute",
    "complement": "Complement",
    "irrelevant": "Irrelevant",
    "E": "Exact",
    "S": "Substitute",
    "C": "Complement",
    "I": "Irrelevant",
}

def normalize_label(label: str) -> str:
    """
    统一标签为标准格式
    Args:
        label: 原始标签
    Returns:
        标准化后的标签（Exact / Substitute / Complement / Irrelevant）
    """
    label = label.strip()
    # 先尝试直接映射
    if label in ("Exact", "Substitute", "Complement", "Irrelevant"):
        return label
    # 尝试小写映射
    mapped = LABEL_MAP.get(label, None)
    if mapped:
        return mapped
    # 尝试首字母大写映射
    mapped = LABEL_MAP.get(label.lower(), None)
    if mapped:
        return mapped
    raise ValueError(f"无法识别的标签: '{label}'，请检查数据")

def build_sft_sample(
    query: str,
    product_title: str,
    product_image: str,
    label: str,
    include_system: bool = False,
) -> dict:
    """
    构造单条 SFT 训练样本（HuggingFace messages 格式）
    Args:
        query: 用户搜索词
        product_title: 商品标题
        product_image: 商品图片本地路径
        label: ESCI 标签
        include_system: 是否包含 system prompt
    Returns:
        SFT 阶段样本 {"messages": [...], "images": [...]}
    """
    messages = []

    # 可选的系统提示
    if include_system:
        messages.append({
            "role": "system",
            "content": SYSTEM_PROMPT,
        })

    # 用户消息：包含图片占位符、query、title
    user_content = USER_TEMPLATE.format(
        query=query,
        product_title=product_title,
    )
    messages.append({
        "role": "user",
        "content": user_content,
    })

    # 助手回复：仅标签
    normalized_label = normalize_label(label)
    messages.append({
        "role": "assistant",
        "content": normalized_label,
    })

    return {
        "messages": messages,
        "images": [product_image],
    }

def preprocess_sft_data(
    data: List[dict],
    include_system: bool = False,
) -> List[dict]:
    """
    批量处理 SFT 数据
    Args:
        data: 原始数据列表，每条含 query / product_title / product_image / label
        include_system: 是否包含 system prompt
    Returns:
        SFT 阶段样本列表
    """
    sft_samples = []
    skipped = 0

    for i, item in enumerate(data):
        try:
            query = item.get("query", "")
            product_title = item.get("product_title", "")
            product_image = item.get("product_image", "")
            label = item.get("label", "")

            # 检查必填字段
            if not all([query, product_title, product_image, label]):
                skipped += 1
                continue

            sample = build_sft_sample(
                query=query,
                product_title=product_title,
                product_image=product_image,
                label=label,
                include_system=include_system,
            )
            sft_samples.append(sample)

        except Exception as e:
            skipped += 1
            if i < 5:  # 只打印前几个错误
                print(f"警告：第 {i} 条样本处理失败: {e}")

    print(f"SFT 数据预处理完成：成功 {len(sft_samples)} 条，跳过 {skipped} 条")
    return sft_samples

if __name__ == "__main__":
    # 加载训练数据
    with open("./data/train.json", "r", encoding="utf-8") as f:
        train_data = json.load(f)

    # 转换为 SFT 阶段使用的指令格式
    sft_train = preprocess_sft_data(train_data, include_system=False)

    # 保存
    with open("./data/sft_train.json", "w", encoding="utf-8") as f:
        json.dump(sft_train, f, ensure_ascii=False, indent=2)

    print(f"SFT 训练样本已保存: ./data/sft_train.json ({len(sft_train)} 条)")

    # 同样处理验证集和测试集
    for split in ["val", "test"]:
        with open(f"./data/{split}.json", "r", encoding="utf-8") as f:
            split_data = json.load(f)
        sft_split = preprocess_sft_data(split_data, include_system=False)
        with open(f"./data/sft_{split}.json", "w", encoding="utf-8") as f:
            json.dump(sft_split, f, ensure_ascii=False, indent=2)
        print(f"SFT {split} 样本已保存: ./data/sft_{split}.json ({len(sft_split)} 条)")