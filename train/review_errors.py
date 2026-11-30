#!/usr/bin/env python3
"""导出验证集错例的可视化图，供人工复核。

按匹配结果把图分成两类落盘，框的配色约定：

- 绿色细框：人工标注（GT），已正确检出
- 黄色粗框：人工标注，但模型漏检了
- 红色细框：模型预测，与 GT 匹配成功
- 品红粗框：模型预测，没有对应 GT（误报）

用法：
    python3 train/review_errors.py --model runs/yolov8n_640_v2/weights/best.pt \
        --list dataset/split/val.txt --labels dataset/birds/labels --out-dir review
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

CLASS_NAMES = ["green", "blue", "mixed"]

COLOR_GT = (0, 200, 0)
COLOR_MISSED = (0, 255, 255)
COLOR_PRED = (0, 0, 255)
COLOR_SPURIOUS = (255, 0, 255)


def parse_args():
    parser = argparse.ArgumentParser(description="导出漏检与误报的可视化图")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--list", type=Path, required=True, help="图片清单 txt")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--batch", type=int, default=8,
                        help="推理批大小；全量清单必须显式限制，否则 ultralytics 按图数推断会 OOM")
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def load_ground_truth(label_path, width, height):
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
    return used_gt, used_pred


def draw_box(image, box, color, label, thickness):
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    font_scale = max(0.6, min(1.2, (x2 - x1) / 320.0))
    text_y = y1 - 8 if y1 > 28 else y2 + 24
    cv2.putText(image, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)


def main():
    args = parse_args()
    image_paths = [
        Path(line.strip()) for line in args.list.read_text().splitlines() if line.strip()
    ]

    missed_dir = args.out_dir / "missed"
    spurious_dir = args.out_dir / "false_positive"
    for directory in (missed_dir, spurious_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)

    model = YOLO(str(args.model))
    records = []

    results = model.predict(
        # 传清单文件而非路径列表：ultralytics 对 list 输入走 LoadPilAndNumpy，
        # 会把整个列表当一批（忽略 batch 参数），全量清单时直接 OOM
        source=str(args.list),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=0.7,
        batch=args.batch,
        device=args.device,
        verbose=False,
        stream=True,
    )

    for image_path, result in zip(image_paths, results):
        height, width = result.orig_shape
        gt_boxes = load_ground_truth(args.labels / f"{image_path.stem}.txt", width, height)

        if result.boxes is None or len(result.boxes) == 0:
            pred_boxes = np.zeros((0, 4))
            pred_classes = np.zeros(0, int)
            pred_confs = np.zeros(0)
        else:
            pred_boxes = result.boxes.xyxy.cpu().numpy()
            pred_classes = result.boxes.cls.cpu().numpy().astype(int)
            pred_confs = result.boxes.conf.cpu().numpy()

        used_gt, used_pred = match_frame(gt_boxes, pred_boxes, args.match_iou)

        missed = [index for index in range(len(gt_boxes)) if index not in used_gt]
        spurious = [index for index in range(len(pred_boxes)) if index not in used_pred]
        if not missed and not spurious:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        for index, (class_id, box) in enumerate(gt_boxes):
            if index in used_gt:
                draw_box(image, box, COLOR_GT, f"GT {CLASS_NAMES[class_id]}", 2)
            else:
                draw_box(image, box, COLOR_MISSED, f"MISSED {CLASS_NAMES[class_id]}", 5)

        for index, pred_box in enumerate(pred_boxes):
            class_id = int(pred_classes[index])
            conf = float(pred_confs[index])
            text = f"{CLASS_NAMES[class_id]} {conf:.2f}"
            if index in used_pred:
                draw_box(image, pred_box, COLOR_PRED, text, 2)
            else:
                draw_box(image, pred_box, COLOR_SPURIOUS, f"FALSE {text}", 5)

        missed_names = sorted({CLASS_NAMES[gt_boxes[index][0]] for index in missed})
        spurious_names = sorted({CLASS_NAMES[int(pred_classes[index])] for index in spurious})

        if missed:
            target = missed_dir / f"{image_path.stem}__miss_{'-'.join(missed_names)}.jpg"
            cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if spurious:
            target = spurious_dir / f"{image_path.stem}__fp_{'-'.join(spurious_names)}.jpg"
            cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, 90])

        records.append({
            "image": image_path.name,
            "gt": len(gt_boxes),
            "pred": len(pred_boxes),
            "missed": missed_names,
            "spurious": spurious_names,
        })

    print(f"复核图输出到 {args.out_dir.resolve()}")
    print(f"  漏检图 {len(list(missed_dir.glob('*.jpg')))} 张 -> {missed_dir}")
    print(f"  误报图 {len(list(spurious_dir.glob('*.jpg')))} 张 -> {spurious_dir}")

    lines = ["# 验证集错例清单", "",
             "配色：绿色细框=正确检出，黄色粗框=漏检的标注，红色细框=正确预测，品红粗框=误报", "",
             "| 图片 | GT 数 | 预测数 | 漏检 | 误报 |", "|---|---|---|---|---|"]
    for record in records:
        lines.append(
            f"| {record['image']} | {record['gt']} | {record['pred']} "
            f"| {','.join(record['missed']) or '-'} | {','.join(record['spurious']) or '-'} |"
        )
    (args.out_dir / "review_list.md").write_text("\n".join(lines) + "\n")
    print(f"  清单 -> {args.out_dir / 'review_list.md'}")


if __name__ == "__main__":
    main()
