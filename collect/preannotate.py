#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C1b 预标注器 —— 视频段 → 检测推理 → 抽帧 → 原图 + YOLO txt 归档

扫描 dataset/videos/{day,night}/ 下未处理（无 .done 标记）的视频段：
    每 MIN_INTERVAL 秒抽一帧 → Detector 推理 → 命中目标类别的帧保存 jpg + 同名 txt

两种工作模式（渐进式 bootstrap，见实现文档 R4）:
  M1 COCO 预标注（默认，阶段0 冷启动）：
     用 COCO engine，仅保留 bird(14)，所有框写 class 0
  M2 专用模型预标注（阶段1 之后）：
     --classes green,blue,mixed --engine models/bird_3cls.engine
     保留模型所有类别，txt 写模型原始 class id（人工只需纠错，无需全选）

归档:
    dataset/raw/{period}/images/{视频段stem}_{帧毫秒}.jpg
    dataset/raw/{period}/labels/{同stem}.txt

幂等: 段处理完整结束才写 dataset/videos/.done/{stem}；
      中断的段无 .done 标记，重跑时从头覆盖写同名帧文件，无重复产出风险。
      --force 可忽略 .done 强制重处理（调参后重跑用）。

用法:
    python3 collect/preannotate.py                      # COCO 模式，conf=0.10 + CLAHE
    python3 collect/preannotate.py --force              # 忽略已完成标记重跑
    python3 collect/preannotate.py --engine models/bird_3cls.engine \\
            --classes green,blue,mixed                 # 专用模型模式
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
DEFAULT_CLASSES_3 = 'green,blue,mixed'


NET_FS = ('fuse', 'nfs', 'cifs', 'smb', '9p')


def mount_fstype(path):
    """返回覆盖 path 的挂载点文件系统类型（/proc/mounts 最长前缀匹配）。"""
    best_len, fstype = -1, ''
    try:
        with open('/proc/mounts') as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = parts[1].replace('\\040', ' ')
                if path == mp or path.startswith(mp.rstrip('/') + '/'):
                    if len(mp) > best_len:
                        best_len, fstype = len(mp), parts[2]
    except IOError:
        return ''
    return fstype


def check_video_dir(allow_local):
    """素材库体检：dataset/videos 指向 NAS 时，未挂载必须拒绝跑（见 docs/storage.md）。

    未挂载时软链断链，放任下去会读/写本机 eMMC 上的同名目录，录到错地方。
    """
    if not os.path.isdir(VIDEO_DIR):
        print('错误: 素材库目录不可访问: %s' % VIDEO_DIR)
        if os.path.islink(VIDEO_DIR):
            print('  dataset/videos 是软链 -> %s' % os.readlink(VIDEO_DIR))
            print('  目标不存在 = 素材盘未挂载（或挂载已失效）')
        print('  处理: 先挂载素材盘（nas / nas status），再重试；说明见 docs/storage.md')
        sys.exit(1)
    if not os.path.islink(VIDEO_DIR):
        return                    # 普通本地目录，不管

    real = os.path.realpath(VIDEO_DIR)
    fstype = mount_fstype(real)
    if fstype.startswith(NET_FS):
        return
    if not allow_local:
        print('错误: 素材库落盘位置不在网络挂载上，拒绝运行')
        print('  软链: %s -> %s' % (VIDEO_DIR, os.readlink(VIDEO_DIR)))
        print('  实际: %s  (fstype=%s)' % (real, fstype or 'unknown'))
        print('  可能原因: NAS 未挂载，~/nas 只是本地空目录')
        print('  处理: 先 nas 挂载并确认 nas status 正常；确实要读本地盘加 --allow-local')
        sys.exit(1)
    print('警告: --allow-local 已启用，素材库读自本地盘 %s' % real)


def make_clahe():
    """CLAHE 增强器（可选，--clahe 开启）。

    实测警告（实现文档 R6）: 在真实素材上 14 张对比测试发现，CLAHE 会
    系统性把画面背景的蓝色塑料盆误检为 bird（9/14 张，0.06~0.18），
    而原图模式 14/14 张零误检。且部分帧检出反而倒退（0.409→0.098）。
    因此默认关闭，仅保留作实验开关。"""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def apply_clahe(img, clahe):
    """LAB 空间对 L 通道做 CLAHE，返回增强后的 BGR 图。"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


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

        # CLAHE 只用于推理；保存的永远是原图（标注坐标不受影响）
        infer_frame = apply_clahe(frame, args._clahe) if args.clahe else frame
        dets = detector.infer(infer_frame)

        # 类别筛选: COCO 模式仅保留 bird；专用模型模式保留全部
        if args._keep_ids is None:
            targets = dets
        else:
            targets = [d for d in dets if d['cls'] in args._keep_ids]
        if not targets:
            continue

        h, w = frame.shape[:2]
        lines = []
        for b in targets:
            x1, y1, x2, y2 = b['box']
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            # COCO 模式统一写 0（=bird，人工在 makesense 里下拉改类）；
            # 专用模型模式写原始 class id（人工只需纠错）
            cls_out = 0 if args._remap_to_zero else b['cls']
            lines.append('%d %.6f %.6f %.6f %.6f'
                         % (cls_out, cx, cy, bw, bh))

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
    parser.add_argument('--conf', type=float, default=0.10,
                        help='置信度阈值（默认 0.10：实测 COCO 对低头吃食姿态只有'
                             '0.10~0.23，宁多勿漏，误检人工删）')
    parser.add_argument('--nms', type=float, default=0.45,
                        help='NMS IoU 阈值（默认 0.45）')
    parser.add_argument('--interval', type=float, default=2.0,
                        help='抽帧最小间隔秒（默认 2.0，设计定稿口径）')
    parser.add_argument('--jpg-quality', type=int, default=90,
                        help='jpg 质量（默认 90）')
    parser.add_argument('--engine', default=DEFAULT_ENGINE,
                        help='engine 路径（默认 COCO engine）')
    parser.add_argument('--classes', default=None,
                        help='逗号分隔类别名，用于自家模型（如 green,blue,mixed）。'
                             '不指定则用 COCO 80 类且仅保留 bird')
    parser.add_argument('--clahe', action='store_true',
                        help='启用 CLAHE 增强（默认关闭；实测会引入背景误检，见文档 R6）')
    parser.add_argument('--force', action='store_true',
                        help='忽略 .done 标记，强制重处理所有视频段')
    parser.add_argument('--allow-local', action='store_true',
                        help='允许素材库落在本地盘（默认拒绝，防止 NAS 未挂载时读错目录）')
    args = parser.parse_args()

    check_video_dir(args.allow_local)

    # --- 模式判定 ---
    if args.classes:
        class_names = [c.strip() for c in args.classes.split(',') if c.strip()]
        args._keep_ids = None          # 保留全部类别
        args._remap_to_zero = False    # 写原始 class id
        mode_desc = '专用模型（%d 类: %s）' % (len(class_names), ','.join(class_names))
    else:
        class_names = COCO_CLASSES
        args._keep_ids = set([BIRD_ID])  # 仅保留 bird
        args._remap_to_zero = True       # 统一写 0
        mode_desc = 'COCO 预标注（仅 bird → class 0）'
    args._clahe = make_clahe() if args.clahe else None

    if not os.path.isfile(args.engine):
        print('错误: engine 不存在: %s\n'
              '（先运行 scripts/setup_env.sh 完成 ONNX→engine 转换）' % args.engine)
        sys.exit(1)

    # 收集待处理的视频段（period 从目录名继承）
    pending = []
    for period in ('day', 'night'):
        for ext in VIDEO_EXTS:
            for path in sorted(glob.glob(
                    os.path.join(VIDEO_DIR, period, ext))):
                stem = os.path.splitext(os.path.basename(path))[0]
                if not args.force and os.path.exists(
                        os.path.join(DONE_DIR, stem)):
                    continue
                pending.append((path, period))

    if not pending:
        print('无未处理的视频段（dataset/videos/{day,night}/ 下没有新增素材）')
        print('提示: 调参后想重跑请加 --force')
        return

    print('载入 engine: %s' % args.engine)
    print('模式: %s' % mode_desc)
    t0 = time.time()
    detector = Detector(args.engine, class_names,
                        conf_th=args.conf, nms_th=args.nms)
    print('engine 就绪（载入 %.1fs，conf=%.2f nms=%.2f interval=%.1fs clahe=%s）'
          % (time.time() - t0, args.conf, args.nms, args.interval,
             'on' if args.clahe else 'off'))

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
        print('  抽帧 %d，命中保存 %d' % (sampled, saved))
        # 完整处理结束才写 done 标记（幂等）
        stem = os.path.splitext(os.path.basename(path))[0]
        open(os.path.join(DONE_DIR, stem), 'w').close()

    print('== 完成: %d 个段，共保存 %d 张命中帧 ==' % (len(pending), total_saved))
    for period in ('day', 'night'):
        imgs = glob.glob(os.path.join(RAW_DIR, period, 'images', '*.jpg'))
        print('  dataset/raw/%s/images: %d 张' % (period, len(imgs)))


if __name__ == '__main__':
    main()
