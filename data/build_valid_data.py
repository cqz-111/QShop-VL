"""
data/build_valid_data.py

本地图片数据整理模块。

图片已由用户手动上传至 ``data/images``，文件名格式为
``{product_id}.jpg``。本脚本只负责：

1. 扫描并校验本地图片；
2. 加载 ESCI 标注；
3. 按 product_id 关联标注与本地图片；
4. 丢弃缺少图片或字段不完整的样本；
5. 生成后续划分、SFT 和 DPO 阶段使用的 valid_data.json。

整个过程不会访问商品图片 URL，也不会下载或覆盖任何图片。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

ESCI_DATASET_NAME = "tasksource/esci"
ESCI_SPLIT = "train"
IMAGE_DIR = Path("./data/images")
IMAGE_FORMAT = ".jpg"

def get_env_int(name: str, default: int | None = None) -> int | None:
    """读取可选整数环境变量。"""
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)

def build_local_image_map(image_dir: Path) -> tuple[dict[str, str], list[str]]:
    """扫描本地图片，返回 product_id 到图片路径的映射。"""
    if not image_dir.is_dir():
        raise FileNotFoundError(f"本地图片目录不存在: {image_dir}")

    image_map: dict[str, str] = {}
    invalid_images: list[str] = []
    image_paths = sorted(image_dir.glob(f"*{IMAGE_FORMAT}"))
    iterator = (
        tqdm(image_paths, desc="校验本地图片", unit="img")
        if tqdm is not None
        else image_paths
    )

    for image_path in iterator:
        try:
            with Image.open(image_path) as image:
                image.verify()
        except Exception:
            invalid_images.append(str(image_path))
            continue

        product_id = image_path.stem.strip()
        if product_id:
            image_map[product_id] = str(image_path)

    print(f"本地 JPG 文件数: {len(image_paths)}")
    print(f"有效本地图片数: {len(image_map)}")
    print(f"损坏或无法读取: {len(invalid_images)}")
    return image_map, invalid_images

def load_local_esci_samples(
    image_map: dict[str, str],
    max_samples: int | None = None,
) -> tuple[list[dict], dict]:
    """加载 ESCI 标注，只保留具有有效本地图片的样本。"""
    from datasets import load_dataset

    print("正在加载 ESCI 标注并匹配本地图片...")
    # 容器内存上限为 2 GB，逐条读取可避免完整数据集常驻内存。
    dataset = load_dataset(ESCI_DATASET_NAME, split=ESCI_SPLIT, streaming=True)

    valid_data: list[dict] = []
    stats = {
        "scanned": 0,
        "valid_samples": 0,
        "missing_local_image": 0,
        "missing_required_fields": 0,
        "local_image_count": len(image_map),
    }

    progress = tqdm(desc="匹配ESCI标注", unit="sample") if tqdm is not None else None
    try:
        for sample in dataset:
            stats["scanned"] += 1

            product_id = str(sample.get("product_id", "")).strip()
            image_path = image_map.get(product_id)
            if image_path is None:
                stats["missing_local_image"] += 1
                if progress is not None:
                    progress.update(1)
                    progress.set_postfix(
                        valid=len(valid_data),
                        missing=stats["missing_local_image"],
                    )
                continue

            query = str(sample.get("query", "")).strip()
            product_title = str(sample.get("product_title", "")).strip()
            label = str(sample.get("esci_label", "")).strip()
            product_locale = str(sample.get("product_locale", "")).strip()

            if not all((query, product_id, product_title, label)):
                stats["missing_required_fields"] += 1
                if progress is not None:
                    progress.update(1)
                continue

            valid_data.append(
                {
                    "query": query,
                    "product_id": product_id,
                    "product_title": product_title,
                    "product_image": image_path,
                    "label": label,
                    "product_locale": product_locale,
                }
            )
            stats["valid_samples"] += 1

            if progress is not None:
                progress.update(1)
                progress.set_postfix(
                    valid=len(valid_data),
                    missing=stats["missing_local_image"],
                )

            if max_samples is not None and len(valid_data) >= max_samples:
                break
    finally:
        if progress is not None:
            progress.close()

    return valid_data, stats

def print_stats(stats: dict, invalid_images: list[str]) -> None:
    """打印本地图片与 ESCI 标注的匹配统计。"""
    print("\n" + "=" * 50)
    print("本地图片匹配完成")
    print(f"  扫描 ESCI 样本: {stats['scanned']}")
    print(f"  有效匹配样本: {stats['valid_samples']}")
    print(f"  缺少本地图片: {stats['missing_local_image']}")
    print(f"  必填字段缺失: {stats['missing_required_fields']}")
    print(f"  本地有效图片: {stats['local_image_count']}")
    print(f"  本地损坏图片: {len(invalid_images)}")
    print("  网络图片下载: 已禁用")
    print("=" * 50 + "\n")

def main() -> None:
    """生成只引用本地图片的有效标注数据。"""
    max_samples = get_env_int("SQID_MAX_SAMPLES")
    image_map, invalid_images = build_local_image_map(IMAGE_DIR)
    valid_data, stats = load_local_esci_samples(image_map, max_samples=max_samples)

    Path("./data").mkdir(parents=True, exist_ok=True)
    with open("./data/valid_data.json", "w", encoding="utf-8") as file:
        json.dump(valid_data, file, ensure_ascii=False, indent=2)

    stats["invalid_images"] = invalid_images
    with open("./data/download_stats.json", "w", encoding="utf-8") as file:
        json.dump(stats, file, ensure_ascii=False, indent=2)

    print_stats(stats, invalid_images)
    print(
        f"有效样本数: {len(valid_data)}，"
        "已保存至 ./data/valid_data.json"
    )

if __name__ == "__main__":
    main()

