#!/usr/bin/env python3
"""生成数据集清单快照，供训练追溯与跨代 diff。

用途：数据集每增一批图，划分结果与指标就会跟着变，事后想复核"某一代
到底用了哪些图、每张多少框"必须有留档。本脚本只读数据集，不修改任何
文件，产物是纯文本清单，可入库。

产物（默认写到 train/manifests/）：
    dataset_images.txt   图片文件名全量列表，排序，一行一个（diff 友好）
    dataset_index.tsv    逐图元信息：段、时段、尺寸、标签有无、框数、每类框数
    dataset_md5.tsv      仅 --md5 时生成，逐图 md5，用于校验数据集未被改动

用法：
    python3 train/dump_manifest.py --dataset ~/dataset/birds
    python3 train/dump_manifest.py --dataset ~/dataset/birds --md5
"""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

from PIL import Image

# 与 split_dataset.py 保持同一段口径：时段/日期/时刻
SEGMENT_PATTERN = re.compile(r"^(day|night)_(\d{8})_(\d{6})")

# 类别顺序与标注工程 project.json 一致
CLASS_NAMES = ["green", "blue", "mixed"]

INDEX_COLUMNS = [
    "filename", "segment", "period", "width", "height",
    "has_label", "boxes", "green", "blue", "mixed",
]


def parse_args():
    parser = argparse.ArgumentParser(description="生成数据集清单快照")
    parser.add_argument("--dataset", type=Path,
                        default=Path.home() / "dataset" / "birds",
                        help="数据集根目录，需含 images/ 与 labels/")
    parser.add_argument("--out-dir", type=Path, default=Path("train/manifests"),
                        help="清单输出目录")
    parser.add_argument("--md5", action="store_true",
                        help="额外计算图片 md5（读全量图片，较慢）")
    return parser.parse_args()


def read_label(label_path):
    """返回 (标签是否存在, 每类框数列表)。"""
    if not label_path.exists():
        return False, [0] * len(CLASS_NAMES)
    counts = [0] * len(CLASS_NAMES)
    for line in label_path.read_text().splitlines():
        fields = line.split()
        if len(fields) != 5:
            continue
        class_id = int(fields[0])
        if 0 <= class_id < len(CLASS_NAMES):
            counts[class_id] += 1
    return True, counts


def scan(dataset):
    images_dir = dataset / "images"
    labels_dir = dataset / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise SystemExit(f"数据集目录不完整: {dataset}")

    rows = []
    for image_path in sorted(images_dir.glob("*.jpg")):
        match = SEGMENT_PATTERN.match(image_path.stem)
        if match is None:
            raise SystemExit(f"文件名不符合视频段口径: {image_path.name}")
        has_label, counts = read_label(labels_dir / f"{image_path.stem}.txt")
        with Image.open(image_path) as image:
            width, height = image.size
        rows.append({
            "filename": image_path.name,
            "path": image_path,
            "segment": f"{match.group(1)}_{match.group(2)}_{match.group(3)}",
            "period": match.group(1),
            "width": width,
            "height": height,
            "has_label": int(has_label),
            "counts": counts,
            "boxes": sum(counts),
        })
    return rows


def summarize(title, rows):
    class_counter = Counter()
    box_hist = Counter()
    period_counter = Counter()
    size_counter = Counter()
    for row in rows:
        for class_id, count in enumerate(row["counts"]):
            class_counter[class_id] += count
        box_hist[row["boxes"]] += 1
        period_counter[row["period"]] += 1
        size_counter[f"{row['width']}x{row['height']}"] += 1

    segments = {row["segment"] for row in rows}
    print(f"--- {title} ---")
    print(f"  图片 {len(rows)}  框 {sum(class_counter.values())}  视频段 {len(segments)}")
    class_text = "  ".join(
        f"{CLASS_NAMES[cid]}={class_counter.get(cid, 0)}" for cid in range(len(CLASS_NAMES))
    )
    print(f"  每类框: {class_text}")
    print(f"  时段: " + "  ".join(f"{p}={n}" for p, n in sorted(period_counter.items())))
    print(f"  每图目标数: " + "  ".join(f"{k}只={v}" for k, v in sorted(box_hist.items())))
    print(f"  尺寸: " + "  ".join(f"{k}={v}" for k, v in size_counter.most_common()))
    missing = sum(1 for row in rows if not row["has_label"])
    empty = sum(1 for row in rows if row["has_label"] and row["boxes"] == 0)
    print(f"  缺标签文件 {missing}  空标签(负样本) {empty}")


def write_image_list(path, rows):
    path.write_text("\n".join(row["filename"] for row in rows) + "\n")


def write_index(path, rows):
    lines = ["\t".join(INDEX_COLUMNS)]
    for row in rows:
        lines.append("\t".join(str(value) for value in [
            row["filename"], row["segment"], row["period"],
            row["width"], row["height"], row["has_label"], row["boxes"],
            *row["counts"],
        ]))
    path.write_text("\n".join(lines) + "\n")


def write_md5(path, rows):
    lines = []
    for row in rows:
        digest = hashlib.md5(row["path"].read_bytes()).hexdigest()
        lines.append(f"{digest}\t{row['filename']}")
    path.write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    rows = scan(args.dataset)
    if not rows:
        raise SystemExit(f"数据集为空: {args.dataset}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    images_path = args.out_dir / "dataset_images.txt"
    index_path = args.out_dir / "dataset_index.tsv"
    write_image_list(images_path, rows)
    write_index(index_path, rows)
    print(f"数据集: {args.dataset.resolve()}")
    summarize("全量", rows)

    print(f"--- 产物 ---")
    print(f"  {images_path}  ({len(rows)} 行)")
    print(f"  {index_path}  ({len(INDEX_COLUMNS)} 列)")

    if args.md5:
        md5_path = args.out_dir / "dataset_md5.tsv"
        write_md5(md5_path, rows)
        print(f"  {md5_path}  ({len(rows)} 行)")


if __name__ == "__main__":
    main()
