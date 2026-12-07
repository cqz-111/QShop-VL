# data/build_reduced_dataset.py

"""构建图片不重复、标签较均衡的小规模训练数据集。"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from preprocess_sft import preprocess_sft_data

SOURCE_DIR = Path("./data")
OUTPUT_DIR = SOURCE_DIR / "reduced_20k"
SEED = 42

SPLIT_TARGETS = {
    "train": {
        "Exact": 8000,
        "Substitute": 6000,
        "Irrelevant": 4000,
        "Complement": 2000,
    },
    "val": {
        "Exact": 800,
        "Substitute": 600,
        "Irrelevant": 400,
        "Complement": 200,
    },
    "test": {
        "Exact": 2000,
        "Substitute": 2000,
        "Irrelevant": 1000,
        "Complement": 100,
    },
}

# 先分配样本更少的类别，避免多标签商品过早被多数类占用。
LABEL_ORDER = ("Complement", "Irrelevant", "Substitute", "Exact")

def load_json(path: Path) -> list[dict]:
    """读取 JSON 数组。"""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)

def save_json(path: Path, data: object) -> None:
    """保存格式化 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

def sample_unique_products(
    rows: list[dict],
    quotas: dict[str, int],
    excluded_products: set[str],
    seed: int,
) -> list[dict]:
    """按标签配额抽样，保证每个 product_id 最多保留一条记录。"""
    rng = random.Random(seed)
    rows_by_label: dict[str, dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for row in rows:
        product_id = str(row.get("product_id", "")).strip()
        label = str(row.get("label", "")).strip()
        if product_id and label in quotas and product_id not in excluded_products:
            rows_by_label[label][product_id].append(row)

    selected: list[dict] = []
    used_products = set(excluded_products)

    for label in LABEL_ORDER:
        candidates = list(rows_by_label[label])
        rng.shuffle(candidates)
        available = [
            product_id
            for product_id in candidates
            if product_id not in used_products
        ]
        required = quotas[label]
        if len(available) < required:
            raise ValueError(
                f"{label} 可用唯一商品仅 {len(available)} 个，"
                f"无法满足目标 {required} 个"
            )

        for product_id in available[:required]:
            candidate_rows = rows_by_label[label][product_id]
            selected.append(rng.choice(candidate_rows))
            used_products.add(product_id)

    rng.shuffle(selected)
    return selected

def validate_splits(splits: dict[str, list[dict]]) -> dict:
    """检查图片唯一性、query 隔离和本地文件有效性。"""
    product_sets = {
        name: {row["product_id"] for row in rows}
        for name, rows in splits.items()
    }
    query_sets = {
        name: {row["query"] for row in rows}
        for name, rows in splits.items()
    }

    all_rows = [row for rows in splits.values() for row in rows]
    all_product_ids = [row["product_id"] for row in all_rows]
    missing_images = [
        row["product_image"]
        for row in all_rows
        if not Path(row["product_image"]).is_file()
    ]

    report = {
        "seed": SEED,
        "splits": {},
        "global": {
            "samples": len(all_rows),
            "unique_products": len(set(all_product_ids)),
            "duplicate_product_rows": (
                len(all_product_ids) - len(set(all_product_ids))
            ),
            "missing_images": len(missing_images),
            "query_overlap": {
                "train_val": len(query_sets["train"] & query_sets["val"]),
                "train_test": len(query_sets["train"] & query_sets["test"]),
                "val_test": len(query_sets["val"] & query_sets["test"]),
            },
            "product_overlap": {
                "train_val": len(product_sets["train"] & product_sets["val"]),
                "train_test": len(product_sets["train"] & product_sets["test"]),
                "val_test": len(product_sets["val"] & product_sets["test"]),
            },
        },
    }

    for name, rows in splits.items():
        report["splits"][name] = {
            "samples": len(rows),
            "unique_products": len(product_sets[name]),
            "unique_queries": len(query_sets[name]),
            "label_distribution": dict(
                Counter(row["label"] for row in rows)
            ),
        }

    if report["global"]["duplicate_product_rows"] != 0:
        raise RuntimeError("削减数据中仍存在重复 product_id")
    if report["global"]["missing_images"] != 0:
        raise RuntimeError("削减数据中存在失效图片路径")
    if any(report["global"]["query_overlap"].values()):
        raise RuntimeError("train/val/test 之间仍存在 query 泄漏")
    if any(report["global"]["product_overlap"].values()):
        raise RuntimeError("train/val/test 之间仍存在商品图片重复")

    return report

def main() -> None:
    """生成精简原始数据、SFT 数据及统计报告。"""
    source_splits = {
        name: load_json(SOURCE_DIR / f"{name}.json")
        for name in ("train", "val", "test")
    }

    reduced_splits: dict[str, list[dict]] = {}
    used_products: set[str] = set()

    # 先为规模较小的评估集保留稀缺类别，再从余下商品中抽训练集。
    for offset, name in enumerate(("val", "test", "train")):
        selected = sample_unique_products(
            source_splits[name],
            SPLIT_TARGETS[name],
            excluded_products=used_products,
            seed=SEED + offset,
        )
        reduced_splits[name] = selected
        used_products.update(row["product_id"] for row in selected)

    report = validate_splits(reduced_splits)

    for name, rows in reduced_splits.items():
        save_json(OUTPUT_DIR / f"{name}.json", rows)
        sft_rows = preprocess_sft_data(rows, include_system=False)
        save_json(OUTPUT_DIR / f"sft_{name}.json", sft_rows)

    save_json(OUTPUT_DIR / "sampling_report.json", report)

    print("\n精简数据生成完成")
    for name, stats in report["splits"].items():
        print(
            f"{name}: {stats['samples']} 条，"
            f"{stats['unique_products']} 张唯一图片，"
            f"{stats['unique_queries']} 个 query"
        )
        print(f"  标签分布: {stats['label_distribution']}")
    print(f"输出目录: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()