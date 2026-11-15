#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C1b 预标注器 —— 视频段 → 检测推理 → 抽帧 → 原图 + YOLO txt 归档

扫描 dataset/raw/videos/{day,night}/ 下未处理（无 .done 标记）的视频段：
    每 MIN_INTERVAL 秒抽一帧 → Detector 推理 → 命中目标类别的帧保存 jpg + 同名 txt

两种工作模式（渐进式 bootstrap，见实现文档 R4）:
  M1 COCO 预标注（默认，阶段0 冷启动）：
     用 COCO engine，仅保留 bird(14)，所有框写 class 0
  M2 专用模型预标注（阶段1 之后）：
     --classes green,blue,mixed --engine models/bird_3cls.engine
     保留模型所有类别，txt 写模型原始 class id（人工只需纠错，无需全选）

ROI 裁图模式（默认开启，R10 实测）:
    鸟活动区只占全图约 1/3。先裁 ROI 再送 640 输入，鸟宽 87px→173px：
    同一段 145s 素材命中帧 29%→64%、多框帧 5→22、conf 中位 0.15→0.35。
    产物是**裁剪图**，txt 坐标相对裁剪图；--roi none 回到全图（旧行为）。
    已知限制：夜间暗光下多鸟同框时 COCO 置信度崩塌（0.006~0.03），
    只能收到单鸟高置信帧；gamma/CLAHE 提亮实测反而更差，见 R10。

归档:
    {out_dir}/{period}/images/{视频段stem}_{帧毫秒}.jpg
    {out_dir}/{period}/labels/{同stem}.txt
    out_dir 默认 dataset/raw_roi（ROI 模式）/ dataset/raw（--roi none）；
    可用 --out-dir 指到 NAS（如 ~/nas/dataset/raw_roi），方便 Mac 直接标注。

幂等: 段处理完整结束才写 .done 标记（ROI 模式写在 out_dir/.done/，
      全图模式沿用 dataset/raw/videos/.done/）；
      中断的段无标记，重跑时从头覆盖写同名帧文件，无重复产出风险。
      --force 可忽略标记强制重处理（调参后重跑用）。

用法:
    python3 collect/preannotate.py                      # ROI 裁图模式，conf=0.10
    python3 collect/preannotate.py --out-dir ~/nas/dataset/raw_roi   # 产物写 NAS
    python3 collect/preannotate.py --roi none           # 旧全图模式（兼容）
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detector.core import Detector  # noqa: E402
import fscheck                      # noqa: E402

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

VIDEO_DIR = os.path.join(BASE_DIR, 'dataset', 'raw', 'videos')
RAW_DIR = os.path.join(BASE_DIR, 'dataset', 'raw')
RAW_DIR_ROI = os.path.join(BASE_DIR, 'dataset', 'raw_roi')
DONE_DIR = os.path.join(VIDEO_DIR, '.done')
DEFAULT_ENGINE = os.path.join(BASE_DIR, 'models', 'yolov8n_coco.engine')
DEFAULT_CLASSES_3 = 'green,blue,mixed'

# ROI 标定（R10）：96 个已检出框的 2%~98% 分位 + 8% margin，覆盖鸟活动区。
# 机位固定；换角度/换镜头后需重标，方法见 docs/phase0-implementation.md R10。
DEFAULT_ROI = '536,378,1498,1079'


class OutputError(Exception):
    """输出盘不可写（NAS 断线/磁盘满）——与单段视频损坏不同，应停止跑批。"""


def parse_roi(s):
    """'x1,y1,x2,y2' → (x1,y1,x2,y2)；'none'/'off'/'' → None（全图模式）。"""
    if s is None or s.strip().lower() in ('none', 'off', ''):
        return None
    try:
        v = [int(round(float(x))) for x in s.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError('ROI 格式应为 x1,y1,x2,y2: %r' % s)
    if len(v) != 4 or v[0] >= v[2] or v[1] >= v[3] or v[0] < 0 or v[1] < 0:
        raise argparse.ArgumentTypeError(
            'ROI 非法（需 x1<x2、y1<y2、非负）: %r' % s)
    return tuple(v)


def probe_writable(dirpath):
    """写探针：确认输出目录当前可写。

    rclone FUSE 断线时 cv2.imwrite 可能只返回 False 而不抛异常，
    所以每段开始前探一次；失败由 main 停止跑批。"""
    probe = os.path.join(dirpath, '.write_probe')
    try:
        with open(probe, 'w') as f:
            f.write('ok')
        os.remove(probe)
        return True
    except OSError:
        return False


def suppress_contained(dets, ratio=2.5, overlap=0.8):
    """抑制「大框套小框」的重复检测（R10）。

    A 覆盖 B 的面积比例 >= overlap 且 area(A)/area(B) >= ratio → 丢弃 A。
    实测暗光/小目标下同一只鸟常输出一大一小两个框，IoU 仅 ~0.3，
    NMS(0.45) 合并不掉；大框往往把垃圾桶/食槽边缘包进去，按 Gate0
    IoU>=0.7 口径属于不合格框。返回 (保留列表, 丢弃数)。
    """
    if len(dets) < 2:
        return dets, 0
    boxes = [d['box'] for d in dets]
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    keep = [True] * len(dets)
    for i in range(len(dets)):
        for j in range(len(dets)):
            if i == j or not keep[i] or not keep[j]:
                continue
            if areas[j] <= 0 or areas[i] < areas[j] * ratio:
                continue
            ix1 = max(boxes[i][0], boxes[j][0])
            iy1 = max(boxes[i][1], boxes[j][1])
            ix2 = min(boxes[i][2], boxes[j][2])
            iy2 = min(boxes[i][3], boxes[j][3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / areas[j] >= overlap:
                keep[i] = False
                break
    return [d for d, k in zip(dets, keep) if k], keep.count(False)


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
    """处理单个视频段。

    返回 (抽样帧数, 命中保存数, 重复框抑制数)；视频无法打开返回 None。
    输出盘不可写时抛 OutputError（main 捕获后停止跑批，不跳过）。"""
    stem = os.path.splitext(os.path.basename(video_path))[0]
    images_dir = os.path.join(args._out_root, period, 'images')
    labels_dir = os.path.join(args._out_root, period, 'labels')
    if not os.path.isdir(images_dir):
        os.makedirs(images_dir)
    if not os.path.isdir(labels_dir):
        os.makedirs(labels_dir)
    if not probe_writable(images_dir):
        raise OutputError('输出目录不可写: %s（NAS 断线？）' % images_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('  [跳过] 无法打开（可能损坏）: %s' % video_path)
        return None

    if args._roi is not None:
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if vw and vh and (args._roi[2] > vw or args._roi[3] > vh):
            print('  [警告] ROI %r 超出视频画面 %dx%d，超出部分会被截断'
                  % (args._roi, vw, vh))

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
    dropped = 0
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

        # ROI 裁图：鸟在 640 输入下的宽度约翻倍（R10）
        img = frame
        if args._roi is not None:
            rx1, ry1, rx2, ry2 = args._roi
            img = frame[ry1:ry2, rx1:rx2]
            if img.size == 0:
                raise ValueError('ROI 超出画面: %r' % (args._roi,))

        # CLAHE 只用于推理；保存的永远是原图（标注坐标不受影响）
        infer_frame = apply_clahe(img, args._clahe) if args.clahe else img
        dets = detector.infer(infer_frame)

        # 类别筛选: COCO 模式仅保留 bird；专用模型模式保留全部
        if args._keep_ids is None:
            targets = dets
        else:
            targets = [d for d in dets if d['cls'] in args._keep_ids]
        if not targets:
            continue
        # 重复框抑制（R10）：暗光/小目标下同一只鸟常输出一大一小两个框
        if args._contain:
            targets, n_drop = suppress_contained(
                targets, args._contain_ratio, args._contain_overlap)
            dropped += n_drop
            if not targets:
                continue

        h, w = img.shape[:2]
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
        if not cv2.imwrite(jpg_path, img, [int(cv2.IMWRITE_JPEG_QUALITY),
                                           args.jpg_quality]):
            raise OutputError('写入失败: %s（NAS 断线或磁盘满？）' % jpg_path)
        with open(txt_path, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        saved += 1

    cap.release()
    return sampled, saved, dropped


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
    parser.add_argument('--roi', type=parse_roi, default=parse_roi(DEFAULT_ROI),
                        help='ROI 裁图区域 x1,y1,x2,y2（默认 %s）；'
                             'none = 全图模式（旧行为，不裁图）' % DEFAULT_ROI)
    parser.add_argument('--out-dir', default=None,
                        help='输出根目录（默认 ROI 模式 dataset/raw_roi、'
                             '全图模式 dataset/raw）。可指到 NAS，'
                             '如 ~/nas/dataset/raw_roi')
    parser.add_argument('--contain-ratio', type=float, default=2.5,
                        help='重复框抑制的面积比阈值（默认 2.5，仅 ROI 模式）')
    parser.add_argument('--contain-overlap', type=float, default=0.8,
                        help='重复框抑制的被覆盖面积比例阈值（默认 0.8）')
    parser.add_argument('--no-contain-suppress', action='store_true',
                        help='关闭重复框抑制（ROI 模式默认开启）')
    parser.add_argument('--force', action='store_true',
                        help='忽略 .done 标记，强制重处理所有视频段')
    parser.add_argument('--allow-local', action='store_true',
                        help='允许素材库落在本地盘（默认拒绝，防止 NAS 未挂载时读错目录）')
    args = parser.parse_args()

    if not fscheck.check_video_dir(VIDEO_DIR, args.allow_local):
        sys.exit(1)

    # --- 输出根目录与幂等标记 ---
    if args.out_dir:
        out_root = os.path.abspath(os.path.expanduser(args.out_dir))
    elif args.roi is not None:
        out_root = RAW_DIR_ROI
    else:
        out_root = RAW_DIR
    args._out_root = out_root
    args._roi = args.roi
    args._contain = args.roi is not None and not args.no_contain_suppress
    args._contain_ratio = args.contain_ratio
    args._contain_overlap = args.contain_overlap
    # ROI 模式的 .done 放在 out_dir 内：换输出目录时幂等标记天然隔离，
    # 不会出现「换了目录却被旧标记挡住不跑」；全图模式沿用旧位置（兼容）。
    if args.roi is not None:
        args._done_dir = os.path.join(out_root, '.done')
    else:
        args._done_dir = DONE_DIR

    if not os.path.isdir(out_root):
        try:
            os.makedirs(out_root)
        except OSError as e:
            print('错误: 无法创建输出目录 %s: %s' % (out_root, e))
            sys.exit(1)
    if not probe_writable(out_root):
        print('错误: 输出目录不可写: %s' % out_root)
        print('  若指向 NAS: 确认已挂载且未断线（nas status）；见 docs/storage.md')
        sys.exit(1)
    ok_free, free_gb = fscheck.check_free_space(out_root, 1.0)
    if not ok_free:
        sys.exit(1)
    # 预建 {day,night}/{images,labels}：makesense 导入时目录结构齐全
    for period in ('day', 'night'):
        for sub in ('images', 'labels'):
            d = os.path.join(out_root, period, sub)
            if not os.path.isdir(d):
                os.makedirs(d)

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
                try:
                    if time.time() - os.path.getmtime(path) < 10.0:
                        print('[跳过] 文件刚写入/可能正在录制: %s'
                              % os.path.basename(path))
                        continue
                except OSError:
                    pass
                if not args.force and os.path.exists(
                        os.path.join(args._done_dir, stem)):
                    continue
                pending.append((path, period))

    if not pending:
        print('无未处理的视频段（dataset/raw/videos/{day,night}/ 下没有新增素材）')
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
    if args._roi is None:
        print('ROI: none（全图模式）')
    else:
        print('ROI: %r → 裁剪图 %dx%d'
              % (args._roi, args._roi[2] - args._roi[0],
                 args._roi[3] - args._roi[1]))
    print('输出: %s（剩余 %.1fGB）' % (out_root, free_gb))
    if args._contain:
        print('重复框抑制: on（ratio=%.1f overlap=%.2f）'
              % (args._contain_ratio, args._contain_overlap))

    if not os.path.isdir(args._done_dir):
        os.makedirs(args._done_dir)

    total_saved = 0
    total_dropped = 0
    for path, period in pending:
        print('[处理] %s (period=%s)' % (os.path.basename(path), period))
        try:
            result = process_video(detector, path, period, args)
        except OutputError as e:
            print('  [致命] %s' % e)
            print('  输出盘不可写 —— 停止跑批；已完成的段保留 .done 标记')
            sys.exit(2)
        except Exception as e:  # noqa: BLE001 单段失败不中断整体
            print('  [失败] %s: %s（跳过，其余段继续）' % (path, e))
            continue
        if result is None:
            continue
        sampled, saved, dropped = result
        total_saved += saved
        total_dropped += dropped
        print('  抽帧 %d，命中保存 %d，重复框抑制 %d'
              % (sampled, saved, dropped))
        # 完整处理结束才写 done 标记（幂等）
        stem = os.path.splitext(os.path.basename(path))[0]
        open(os.path.join(args._done_dir, stem), 'w').close()

    print('== 完成: %d 个段，共保存 %d 张命中帧，抑制重复框 %d 个 =='
          % (len(pending), total_saved, total_dropped))
    for period in ('day', 'night'):
        idir = os.path.join(out_root, period, 'images')
        imgs = glob.glob(os.path.join(idir, '*.jpg'))
        total_mb = sum(os.path.getsize(p) for p in imgs) / (1024.0 * 1024.0)
        print('  %s: %d 张（%.1fMB）' % (idir, len(imgs), total_mb))
    if fscheck.mount_fstype(out_root).startswith(fscheck.NET_FS):
        print('提示: 产物在 NAS —— rclone 写缓存，文件关闭后才上传。'
              '等 30 秒后在 Mac 上核对:  find %s -name "*.jpg" | wc -l'
              % out_root)


if __name__ == '__main__':
    main()
