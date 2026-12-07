# data/split_by_query.py

"""
数据集划分模块：按 query 维度划分 train / val / test
防止同一 query 出现在多个 split 中造成数据泄漏
同时处理低频 query 的划分边界情况
"""
import json
import random
from collections import defaultdict
from typing import List, Dict, Tuple

def set_seed(seed: int = 42):
    """设置随机种子，保证划分可复现"""
    random.seed(seed)

def group_by_query(data: List[dict], query_field: str = "query") -> Dict[str, List[dict]]:
    """
    按 query 分组
    Args:
        data: 数据列表
        query_field: query 字段名
    Returns:
        {query: [样本列表]}
    """
    groups = defaultdict(list)
    for item in data:
        query = item.get(query_field, "")
        groups[query].append(item)
    return dict(groups)

def split_by_query(
    data: List[dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    query_field: str = "query",
    low_freq_threshold: int = 3,
    seed: int = 42,
) -> Tuple[List[dict], List[dict], List[dict], dict]:
    """
    按 query 维度划分数据集，含低频 query 处理
    Args:
        data: 原始数据列表
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        query_field: query 字段名
        low_freq_threshold: 低频 query 阈值（样本数少于此值视为低频）
        seed: 随机种子
    Returns:
        (train_data, val_data, test_data, 划分统计)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为 1.0"

    set_seed(seed)

    # 第一步：按 query 分组
    query_groups = group_by_query(data, query_field)
    queries = list(query_groups.keys())
    random.shuffle(queries)

    # 第二步：统计每个 query 的样本数，区分高频/低频
    high_freq_queries = []  # 样本数 >= low_freq_threshold
    low_freq_queries = []   # 样本数 < low_freq_threshold

    for q in queries:
        if len(query_groups[q]) >= low_freq_threshold:
            high_freq_queries.append(q)
        else:
            low_freq_queries.append(q)

    # 第三步：对高频 query 按比例划分
    total_high_freq = len(high_freq_queries)
    random.shuffle(high_freq_queries)

    train_end = int(total_high_freq * train_ratio)
    val_end = train_end + int(total_high_freq * val_ratio)

    train_queries = set(high_freq_queries[:train_end])
    val_queries = set(high_freq_queries[train_end:val_end])
    test_queries = set(high_freq_queries[val_end:])

    # 第四步：低频 query 随机分配到 train 保证训练覆盖度
    for q in low_freq_queries:
        train_queries.add(q)

    # 第五步：按分配的 query 集合收集样本
    train_data, val_data, test_data = [], [], []

    for q in train_queries:
        train_data.extend(query_groups[q])
    for q in val_queries:
        val_data.extend(query_groups[q])
    for q in test_queries:
        test_data.extend(query_groups[q])

    # 统计信息
    total = len(data)
    stats = {
        "total_samples": total,
        "unique_queries": len(queries),
        "high_freq_queries": len(high_freq_queries),
        "low_freq_queries": len(low_freq_queries),
        "train": {"samples": len(train_data), "queries": len(train_queries),
                   "ratio": len(train_data) / total},
        "val": {"samples": len(val_data), "queries": len(val_queries),
                 "ratio": len(val_data) / total},
        "test": {"samples": len(test_data), "queries": len(test_queries),
                  "ratio": len(test_data) / total},
    }

    return train_data, val_data, test_data, stats

def print_split_stats(stats: dict):
    """打印划分统计信息"""
    print(f"\n{'='*50}")
    print(f"数据集划分统计")
    print(f"{'='*50}")
    print(f"  总样本数: {stats['total_samples']}")
    print(f"  唯一 query 数: {stats['unique_queries']}")
    print(f"    高频 query (>=3样本): {stats['high_freq_queries']}")
    print(f"    低频 query (<3样本): {stats['low_freq_queries']}")
    print(f"  训练集: {stats['train']['samples']} 样本 "
          f"({stats['train']['ratio']:.1%}), "
          f"{stats['train']['queries']} queries")
    print(f"  验证集: {stats['val']['samples']} 样本 "
          f"({stats['val']['ratio']:.1%}), "
          f"{stats['val']['queries']} queries")
    print(f"  测试集: {stats['test']['samples']} 样本 "
          f"({stats['test']['ratio']:.1%}), "
          f"{stats['test']['queries']} queries")
    print(f"{'='*50}\n")

if __name__ == "__main__":
    # 加载已下载的清洗数据
    with open("./data/valid_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"加载数据: {len(data)} 条样本")

    # 按 query 划分
    train_data, val_data, test_data, stats = split_by_query(
        data,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
    )

    print_split_stats(stats)

    # 保存划分结果
    splits = {"train": train_data, "val": val_data, "test": test_data}
    for split_name, split_data in splits.items():
        output_path = f"./data/{split_name}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(split_data, f, ensure_ascii=False, indent=2)
        print(f"{split_name}: {len(split_data)} 样本 → {output_path}")