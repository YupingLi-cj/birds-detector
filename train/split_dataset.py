#!/usr/bin/env python3
"""按视频段分层划分训练集与验证集，产出 ultralytics 清单与数据集配置。

视频段口径：文件名前缀为 ``<时段>_<日期>_<时刻>_ev``，例如
``day_20261118_075510_ev_2067.jpg`` 属于段 ``day_20261118_075510``。

同一段内的相邻帧间隔只有几秒，画面几乎相同，因此必须整段落在同一侧；
按帧随机划分会让验证帧在训练集中出现近乎重复的副本，验证指标虚高。

用法：
    python3 train/split_dataset.py --dataset dataset/birds --out-dir dataset/split
"""

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

# 段解析：时段/日期/时刻。旧素材带 _ev_ 事件标记，实测截图不带，两者都要兼容
SEGMENT_PATTERN = re.compile(r"^(day|night)_(\d{8})_(\d{6})")

# 类别顺序与标注工程 project.json 一致
CLASS_NAMES = ["green", "blue", "mixed"]


def parse_args():
    parser = argparse.ArgumentParser(description="按视频段分层划分鹦鹉检测数据集")
    parser.add_argument("--dataset", type=Path, required=True,
                        help="数据集根目录，需含 images/ 与 labels/")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="划分产物输出目录（清单与 yaml）")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="验证集段占比，默认 0.15")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子，默认 42")
    parser.add_argument("--freeze-val-from", type=Path, default=None,
                        help="沿用已有 val 清单，按其视频段冻结验证集。段内新增的图一并进验证集，"
                             "保证段级一致与跨代可比；不再随机抽取")
    parser.add_argument("--holdout-from", type=Path, default=None,
                        help="额外留出到验证集的图片清单（按帧指定，不扩展到整段），"
                             "产物另存 val_holdout.txt 以便单独评估")
    return parser.parse_args()


def load_name_list(path):
    """读取文件名清单，返回 basename 集合。清单可含绝对路径，只取文件名。"""
    names = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            names.add(Path(line).name)
    return names


def collect_items(dataset):
    """扫描图片与标签，返回逐图索引。"""
    images_dir = dataset / "images"
    labels_dir = dataset / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise SystemExit(f"数据集目录不完整: {dataset}")

    items = []
    missing_label = []
    for image_path in sorted(images_dir.glob("*.jpg")):
        label_path = labels_dir / f"{image_path.stem}.txt"
        class_ids = []
        if label_path.exists():
            for line in label_path.read_text().splitlines():
                fields = line.split()
                if len(fields) == 5:
                    class_ids.append(int(fields[0]))
        else:
            missing_label.append(image_path.name)

        match = SEGMENT_PATTERN.match(image_path.stem)
        if match is None:
            raise SystemExit(f"文件名不符合视频段口径: {image_path.name}")

        items.append({
            "image": image_path,
            "segment": f"{match.group(1)}_{match.group(2)}_{match.group(3)}",
            "period": match.group(1),
            "class_ids": class_ids,
            "box_count": len(class_ids),
        })

    if missing_label:
        raise SystemExit(
            f"存在无标签文件的图片 {len(missing_label)} 张，需先剔除或补空标签: "
            f"{missing_label[:5]}"
        )
    return items


def group_by_segment(items):
    segments = defaultdict(list)
    for item in items:
        segments[item["segment"]].append(item)
    return segments


def pick_val_segments(segments, val_ratio, seed):
    """按时段分层，段级随机抽取验证集。"""
    rng = random.Random(seed)
    val_segments = set()
    periods = sorted({segment.split("_")[0] for segment in segments})
    for period in periods:
        pool = sorted(segment for segment in segments if segment.startswith(f"{period}_"))
        rng.shuffle(pool)
        count = max(1, round(len(pool) * val_ratio))
        val_segments.update(pool[:count])
    return val_segments


def ensure_coverage(segments, val_segments, seed):
    """补齐验证集的特殊样本段，缺一类就没法统计对应指标。

    负样本段用于统计误报率；三目标段用于观测拥挤场景的漏检倾向。
    这里只增不减，实际验证比例可能略高于目标值，由输出统计如实反映。
    """
    rng = random.Random(seed + 1)

    def is_negative(segment):
        return all(item["box_count"] == 0 for item in segments[segment])

    def has_three(segment):
        return any(item["box_count"] >= 3 for item in segments[segment])

    for checker in (is_negative, has_three):
        if any(checker(segment) for segment in val_segments):
            continue
        candidates = sorted(
            segment for segment in segments
            if checker(segment) and segment not in val_segments
        )
        if candidates:
            val_segments.add(rng.choice(candidates))
    return val_segments


def summarize(title, items):
    class_counter = Counter()
    box_hist = Counter()
    period_counter = Counter()
    for item in items:
        class_counter.update(item["class_ids"])
        box_hist[item["box_count"]] += 1
        period_counter[item["period"]] += 1

    print(f"--- {title} ---")
    print(f"  图片 {len(items)}  框 {sum(class_counter.values())}"
          f"  视频段 {len({item['segment'] for item in items})}")
    class_text = "  ".join(
        f"{CLASS_NAMES[cid]}={class_counter.get(cid, 0)}" for cid in range(len(CLASS_NAMES))
    )
    print(f"  每类框: {class_text}")
    period_text = "  ".join(f"{p}={n}" for p, n in sorted(period_counter.items()))
    print(f"  时段图片: {period_text}")
    box_text = "  ".join(f"{k}只={v}" for k, v in sorted(box_hist.items()))
    print(f"  每图目标数: {box_text}")


def write_list(path, items):
    lines = [str(item["image"].resolve()) for item in items]
    path.write_text("\n".join(lines) + "\n")
    return len(lines)


def write_yaml(path, dataset, out_dir):
    lines = [
        f"path: {dataset.resolve()}",
        f"train: {(out_dir / 'train.txt').resolve()}",
        f"val: {(out_dir / 'val.txt').resolve()}",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    lines.extend(f"  {cid}: {name}" for cid, name in enumerate(CLASS_NAMES))
    path.write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    items = collect_items(args.dataset)
    segments = group_by_segment(items)

    all_names = {item["image"].name for item in items}
    if args.freeze_val_from:
        frozen_names = load_name_list(args.freeze_val_from)
        val_segments = {item["segment"] for item in items if item["image"].name in frozen_names}
        vanished = frozen_names - all_names
        print(f"冻结验证段 {len(val_segments)} 个（沿用 {args.freeze_val_from}），"
              f"清单 {len(frozen_names)} 张，其中已不存在 {len(vanished)} 张")
    else:
        val_segments = pick_val_segments(segments, args.val_ratio, args.seed)
        val_segments = ensure_coverage(segments, val_segments, args.seed)

    holdout_names = set()
    if args.holdout_from:
        holdout_names = load_name_list(args.holdout_from)
        unknown = holdout_names - all_names
        if unknown:
            raise SystemExit(
                f"holdout 清单有 {len(unknown)} 张不在数据集里: {sorted(unknown)[:5]}"
            )
        conflict = {item["image"].name for item in items
                    if item["segment"] in val_segments} & holdout_names
        if conflict:
            raise SystemExit(
                f"holdout 与冻结验证段冲突 {len(conflict)} 张: {sorted(conflict)[:5]}"
            )

    train_items, val_items, holdout_items = [], [], []
    for item in items:
        if item["image"].name in holdout_names:
            holdout_items.append(item)
        elif item["segment"] in val_segments:
            val_items.append(item)
        else:
            train_items.append(item)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_count = write_list(args.out_dir / "train.txt", train_items)
    val_count = write_list(args.out_dir / "val.txt", val_items)
    if holdout_items:
        write_list(args.out_dir / "val_holdout.txt", holdout_items)
    write_yaml(args.out_dir / "birds.yaml", args.dataset, args.out_dir)

    total_box = sum(item["box_count"] for item in items)
    print(f"数据集: {args.dataset.resolve()}")
    print(f"段总数 {len(segments)}  验证段 {len(val_segments)}"
          f"  实际验证图占比 {val_count / (train_count + val_count):.3f}")
    summarize("全部", items)
    summarize("训练集", train_items)
    summarize("验证集", val_items)
    if holdout_items:
        summarize("难例留出集", holdout_items)
    print(f"--- 产物 ---")
    print(f"  {args.out_dir / 'train.txt'}  ({train_count} 行)")
    print(f"  {args.out_dir / 'val.txt'}  ({val_count} 行)")
    if holdout_items:
        print(f"  {args.out_dir / 'val_holdout.txt'}  ({len(holdout_items)} 行)")
    print(f"  {args.out_dir / 'birds.yaml'}  (共 {total_box} 个框)")

    overlap = set(item["segment"] for item in train_items) & val_segments
    if overlap:
        raise SystemExit(f"存在跨集视频段，划分失败: {sorted(overlap)[:5]}")


if __name__ == "__main__":
    main()
