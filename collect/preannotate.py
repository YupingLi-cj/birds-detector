#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C1b 预标注器 —— 视频段 → COCO 推理 → 抽帧去重 → 原图 + YOLO txt 归档

扫描 dataset/videos/{day,night}/*.mp4 中未处理（无 .done 标记）的视频段：
    每 MIN_INTERVAL 秒抽一帧 → Detector(COCO engine) → 命中 bird（COCO id=14）
    的帧保存 jpg + 同名 txt（class 0 = bird，YOLO 归一化坐标）

归档:
    dataset/raw/{period}/images/{视频段stem}_{帧毫秒}.jpg
    dataset/raw/{period}/labels/{同stem}.txt

幂等: 段处理完整结束才写 dataset/videos/.done/{stem}；
      中断的段无 .done 标记，重跑时从头覆盖写同名帧文件，无重复产出风险。

用法:
    python3 collect/preannotate.py [--conf 0.30] [--interval 2.0] [--engine PATH]
"""

from __future__ import print_function

import argparse
import glob
import io
import os
import subprocess
import sys
import time

# TX2 未配置 locale 时 Python3.6 stdout 为 ASCII，中文输出会炸（3.7+ 才自动切 UTF-8）
if sys.version_info < (3, 7) and \
        sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8',
                                  errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8',
                                  errors='replace')

import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from detector.core import Detector  # noqa: E402

# COCO 80 类（标准顺序，id=14 为 bird）
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
    'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
    'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv',
    'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair drier', 'toothbrush',
]
BIRD_ID = COCO_CLASSES.index('bird')  # 14

# 支持的视频容器（record.sh 产出 .mp4；手动录制常为 .mkv/.avi）
VIDEO_EXTS = ('*.mp4', '*.mkv', '*.avi', '*.mov')

VIDEO_DIR = os.path.join(BASE_DIR, 'dataset', 'videos')
RAW_DIR = os.path.join(BASE_DIR, 'dataset', 'raw')
DONE_DIR = os.path.join(VIDEO_DIR, '.done')
DEFAULT_ENGINE = os.path.join(BASE_DIR, 'models', 'yolov8n_coco.engine')


def probe_real_fps(video_path):
    """用 ffprobe 探测真实帧率。返回 (real_fps, duration_sec)，失败返回 (None, None)。

    实测问题（2026-11-13）: USB 摄像头低光下自动降帧，实际输出 ~15.8fps，
    但 mkv 容器时间戳按 30fps 标记。cv2 的 CAP_PROP_FPS / FRAME_COUNT
    均来自容器元数据，按它算时间轴会使抽帧间隔翻倍（2s → 4s）。
    改用 ffprobe 的 duration + packet 数计算（不解码，速度快且准确）。
    """
    try:
        dur = subprocess.check_output(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'csv=p=0', video_path], stderr=subprocess.STDOUT)
        duration = float(dur.strip().decode('utf-8').strip())
        pk = subprocess.check_output(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
             '-count_packets', '-show_entries', 'stream=nb_read_packets',
             '-of', 'csv=p=0', video_path], stderr=subprocess.STDOUT)
        packets = int(pk.strip().decode('utf-8').strip())
        if duration > 0 and packets > 0:
            return packets / duration, duration
    except (subprocess.CalledProcessError, ValueError, OSError):
        pass
    return None, None


def process_video(detector, video_path, period, args):
    """处理单个视频段。返回 (抽取帧数, bird命中保存数) 或失败返回 None。"""
    stem = os.path.splitext(os.path.basename(video_path))[0]
    images_dir = os.path.join(RAW_DIR, period, 'images')
    labels_dir = os.path.join(RAW_DIR, period, 'labels')
    if not os.path.isdir(images_dir):
        os.makedirs(images_dir)
    if not os.path.isdir(labels_dir):
        os.makedirs(labels_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('  [跳过] 无法打开（可能损坏）: %s' % video_path)
        return None

    fps, duration = probe_real_fps(video_path)
    if fps:
        print('  真实帧率 %.2f fps，时长 %.1f s' % (fps, duration))
    else:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or fps != fps:  # NaN/0 防护
            fps = 30.0
        print('  [警告] ffprobe 探测失败，回退 cv2 fps=%.1f（时间轴可能不准）' % fps)

    sampled = 0
    saved = 0
    frame_idx = 0
    next_t = 0.0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = frame_idx / fps
        frame_idx += 1
        if t < next_t:
            continue
        next_t = t + args.interval
        sampled += 1

        dets = detector.infer(frame)
        birds = [d for d in dets if d['cls'] == BIRD_ID]
        if not birds:
            continue

        h, w = frame.shape[:2]
        lines = []
        for b in birds:
            x1, y1, x2, y2 = b['box']
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append('0 %.6f %.6f %.6f %.6f' % (cx, cy, bw, bh))

        frame_name = '%s_%d' % (stem, int(round(t * 1000)))
        jpg_path = os.path.join(images_dir, frame_name + '.jpg')
        txt_path = os.path.join(labels_dir, frame_name + '.txt')
        cv2.imwrite(jpg_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY),
                                      args.jpg_quality])
        with open(txt_path, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        saved += 1

    cap.release()
    return sampled, saved


def main():
    parser = argparse.ArgumentParser(description='阶段0 预标注器')
    parser.add_argument('--conf', type=float, default=0.30,
                        help='预标注置信度阈值（默认 0.30，宁多勿漏，人工分拣时删）')
    parser.add_argument('--nms', type=float, default=0.45,
                        help='NMS IoU 阈值（默认 0.45）')
    parser.add_argument('--interval', type=float, default=2.0,
                        help='抽帧最小间隔秒（默认 2.0，设计定稿口径）')
    parser.add_argument('--jpg-quality', type=int, default=90,
                        help='jpg 质量（默认 90）')
    parser.add_argument('--engine', default=DEFAULT_ENGINE,
                        help='COCO engine 路径')
    args = parser.parse_args()

    if not os.path.isfile(args.engine):
        print('错误: engine 不存在: %s\n'
              '（先运行 scripts/setup_env.sh 完成 ONNX→engine 转换）' % args.engine)
        sys.exit(1)

    # 收集未处理的视频段（period 从目录名继承）
    pending = []
    for period in ('day', 'night'):
        done_flag_dir = DONE_DIR
        for ext in VIDEO_EXTS:
            for path in sorted(glob.glob(
                    os.path.join(VIDEO_DIR, period, ext))):
                stem = os.path.splitext(os.path.basename(path))[0]
                if os.path.exists(os.path.join(done_flag_dir, stem)):
                    continue
                pending.append((path, period))

    if not pending:
        print('无未处理的视频段（dataset/videos/{day,night}/*.mp4 无新增）')
        return

    print('载入 engine: %s' % args.engine)
    t0 = time.time()
    detector = Detector(args.engine, COCO_CLASSES,
                        conf_th=args.conf, nms_th=args.nms)
    print('engine 就绪（载入耗时 %.1fs，conf=%.2f nms=%.2f interval=%.1fs）'
          % (time.time() - t0, args.conf, args.nms, args.interval))

    if not os.path.isdir(DONE_DIR):
        os.makedirs(DONE_DIR)

    total_saved = 0
    for path, period in pending:
        print('[处理] %s (period=%s)' % (os.path.basename(path), period))
        try:
            result = process_video(detector, path, period, args)
        except Exception as e:  # noqa: BLE001 单段失败不中断整体
            print('  [失败] %s: %s（跳过，其余段继续）' % (path, e))
            continue
        if result is None:
            continue
        sampled, saved = result
        total_saved += saved
        print('  抽帧 %d，bird 命中保存 %d' % (sampled, saved))
        # 完整处理结束才写 done 标记（幂等）
        stem = os.path.splitext(os.path.basename(path))[0]
        open(os.path.join(DONE_DIR, stem), 'w').close()

    print('== 完成: %d 个段，共保存 %d 张 bird 命中帧 ==' % (len(pending), total_saved))
    for period in ('day', 'night'):
        imgs = glob.glob(os.path.join(RAW_DIR, period, 'images', '*.jpg'))
        print('  dataset/raw/%s/images: %d 张' % (period, len(imgs)))


if __name__ == '__main__':
    main()
