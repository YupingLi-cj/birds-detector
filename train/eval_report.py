#!/usr/bin/env python3
"""验证集对账报告：按 design.md §6 L1 的口径统计逐类混淆、漏检、误报与帧级数量正确率。

与 ultralytics 的 mAP 互补：mAP 看整体排序质量，本脚本看"conf 过线之后到底判对没有"。

用法：
    python3 train/eval_report.py --model runs/yolov8n_640/weights/best.pt \
        --list dataset/split/val.txt --labels dataset/birds/labels
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ultralytics import YOLO

CLASS_NAMES = ["green", "blue", "mixed"]


def parse_args():
    parser = argparse.ArgumentParser(description="验证集逐类对账")
    parser.add_argument("--model", type=Path, required=True, help="权重路径")
    parser.add_argument("--list", type=Path, required=True, help="验证集图片清单（每行一个绝对路径）")
    parser.add_argument("--labels", type=Path, required=True, help="标签目录")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.5, help="输出检测的置信度门限")
    parser.add_argument("--match-iou", type=float, default=0.5, help="GT 与预测匹配的 IoU 门限")
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def load_ground_truth(label_path, width, height):
    """读取 YOLO 格式标签，转成像素坐标框。"""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        fields = line.split()
        if len(fields) != 5:
            continue
        class_id = int(fields[0])
        cx, cy, bw, bh = (float(value) for value in fields[1:])
        boxes.append((class_id, np.array([
            (cx - bw / 2.0) * width,
            (cy - bh / 2.0) * height,
            (cx + bw / 2.0) * width,
            (cy + bh / 2.0) * height,
        ])))
    return boxes


def box_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_frame(gt_boxes, pred_boxes, iou_threshold):
    """贪心一对一匹配，IoU 从高到低占位。"""
    pairs = []
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return pairs
    candidates = []
    for gt_index, (_, gt_box) in enumerate(gt_boxes):
        for pred_index, pred_box in enumerate(pred_boxes):
            score = box_iou(gt_box, pred_box)
            if score >= iou_threshold:
                candidates.append((score, gt_index, pred_index))
    candidates.sort(reverse=True)

    used_gt, used_pred = set(), set()
    for _, gt_index, pred_index in candidates:
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        pairs.append((gt_index, pred_index))
    return pairs


def frame_period(image_path):
    return "night" if image_path.name.startswith("night_") else "day"


def format_matrix(matrix, missed, spurious):
    header = "| GT \\ 预测 | " + " | ".join(CLASS_NAMES) + " | 漏检 |"
    lines = [header, "|" + "---|" * (len(CLASS_NAMES) + 2)]
    for gt_id, name in enumerate(CLASS_NAMES):
        row = [str(matrix[gt_id][pred_id]) for pred_id in range(len(CLASS_NAMES))]
        lines.append(f"| {name} | " + " | ".join(row) + f" | {missed[gt_id]} |")
    lines.append("| 误报 | " + " | ".join(
        str(spurious[pred_id]) for pred_id in range(len(CLASS_NAMES))
    ) + " | - |")
    return "\n".join(lines)


def main():
    args = parse_args()
    image_paths = [
        Path(line.strip()) for line in args.list.read_text().splitlines() if line.strip()
    ]
    model = YOLO(str(args.model))

    matrix = defaultdict(Counter)
    missed = Counter()
    spurious = Counter()
    missed_details = []
    spurious_details = []
    frame_stats = defaultdict(lambda: {"frames": 0, "count_ok": 0, "gt": 0, "pred": 0})
    background_frames = []
    total_gt = 0
    total_matched = 0
    total_identity_error = 0

    results = model.predict(
        source=[str(path) for path in image_paths],
        imgsz=args.imgsz,
        conf=args.conf,
        iou=0.7,
        device=args.device,
        verbose=False,
        stream=True,
    )

    for image_path, result in zip(image_paths, results):
        height, width = result.orig_shape
        gt_boxes = load_ground_truth(
            args.labels / f"{image_path.stem}.txt", width, height
        )

        pred_boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.zeros((0, 4))
        pred_classes = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else np.zeros(0, int)

        pairs = match_frame(gt_boxes, pred_boxes, args.match_iou)
        matched_gt = {gt_index for gt_index, _ in pairs}
        matched_pred = {pred_index for _, pred_index in pairs}

        for gt_index, pred_index in pairs:
            gt_class = gt_boxes[gt_index][0]
            pred_class = int(pred_classes[pred_index])
            matrix[gt_class][pred_class] += 1
            total_matched += 1
            if gt_class != pred_class:
                total_identity_error += 1

        for gt_index, (gt_class, gt_box) in enumerate(gt_boxes):
            if gt_index not in matched_gt:
                missed[gt_class] += 1
                missed_details.append({
                    "image": image_path.name,
                    "class_id": gt_class,
                    "width": gt_box[2] - gt_box[0],
                    "height": gt_box[3] - gt_box[1],
                    "area": (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1]),
                })
        total_gt += len(gt_boxes)

        for pred_index, pred_class in enumerate(pred_classes):
            if pred_index not in matched_pred:
                spurious[int(pred_class)] += 1
                spurious_details.append({"image": image_path.name, "class_id": int(pred_class)})

        period = frame_period(image_path)
        n_gt, n_pred = len(gt_boxes), len(pred_boxes)
        stats = frame_stats[period]
        stats["frames"] += 1
        stats["gt"] += n_gt
        stats["pred"] += n_pred
        if n_gt == n_pred:
            stats["count_ok"] += 1

        bucket = frame_stats[f"{period}_{n_gt}只"]
        bucket["frames"] += 1
        bucket["gt"] += n_gt
        bucket["pred"] += n_pred
        if n_gt == n_pred:
            bucket["count_ok"] += 1

        if n_gt == 0:
            background_frames.append((image_path.name, n_pred))

    print(f"验证图片 {len(image_paths)} 张，GT 框 {total_gt} 个，conf 门限 {args.conf}，匹配 IoU {args.match_iou}")
    print()
    print("## 匹配矩阵（GT 类 × 预测类）")
    print(format_matrix(matrix, missed, spurious))
    print()

    print("## 逐类指标")
    print("| 类别 | GT 数 | 匹配 | 漏检 | 漏检率 | 身份错 | 误报 |")
    print("|---|---|---|---|---|---|---|")
    for class_id, name in enumerate(CLASS_NAMES):
        gt_count = sum(matrix[class_id][pred] for pred in range(len(CLASS_NAMES))) + missed[class_id]
        matched = sum(matrix[class_id][pred] for pred in range(len(CLASS_NAMES)))
        identity_error = sum(
            matrix[class_id][pred] for pred in range(len(CLASS_NAMES)) if pred != class_id
        )
        miss_rate = missed[class_id] / gt_count if gt_count else 0.0
        print(f"| {name} | {gt_count} | {matched} | {missed[class_id]} | {miss_rate:.3f} "
              f"| {identity_error} | {spurious[class_id]} |")
    print()

    identity_rate = total_identity_error / total_matched if total_matched else 0.0
    print(f"## 门线判定")
    print(f"- 总体身份错误率（匹配框中判错类别的比例）：{total_identity_error}/{total_matched} = **{identity_rate:.4f}**")
    for class_id, name in enumerate(CLASS_NAMES):
        target_total = sum(matrix[class_id][pred] for pred in range(len(CLASS_NAMES))) + missed[class_id]
        leak = sum(matrix[class_id][pred] for pred in range(len(CLASS_NAMES)) if pred != class_id)
        rate = leak / target_total if target_total else 0.0
        print(f"- {name} 被判成其它类：{leak}/{target_total} = {rate:.4f}")
    print()

    print("## 帧级数量正确率（预测框数 == GT 框数）")
    print("| 分组 | 图片数 | 数量全对 | 正确率 | GT 框 | 预测框 |")
    print("|---|---|---|---|---|---|")
    for key in sorted(frame_stats):
        stats = frame_stats[key]
        rate = stats["count_ok"] / stats["frames"] if stats["frames"] else 0.0
        print(f"| {key} | {stats['frames']} | {stats['count_ok']} | {rate:.3f} "
              f"| {stats['gt']} | {stats['pred']} |")
    print()

    print("## 无鸟图（负样本）误报")
    if not background_frames:
        print("- 验证集中没有无鸟图")
    for name, n_pred in background_frames:
        print(f"- {name}: 输出 {n_pred} 个框")

    print()
    print(f"## 漏检明细（共 {len(missed_details)} 条，按框面积升序最多 15 条）")
    for detail in sorted(missed_details, key=lambda item: item["area"])[:15]:
        print(f"- {detail['image']} {CLASS_NAMES[detail['class_id']]} "
              f"{detail['width']:.0f}×{detail['height']:.0f}px")

    if spurious_details:
        print()
        print(f"## 误报明细（共 {len(spurious_details)} 条）")
        for detail in spurious_details[:15]:
            print(f"- {detail['image']} 多报 {CLASS_NAMES[detail['class_id']]}")


if __name__ == "__main__":
    main()
