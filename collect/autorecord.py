#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C1c 自动事件录制器 —— 白天无人值守，检测到鸟才写视频（阶段0 数据采集）

设计见 docs/autorecord.md。核心行为：
  - 常开摄像头（mjpeg 1080p 15fps），每 0.5s 用 COCO engine 检测一次 bird
  - 命中 → 开写 MJPG AVI；鸟在就连续写同一个文件
  - 最少录 10s；最后一次命中后连续 3s 无鸟才停（避免低头吃食被误判离开）
  - 单文件满 500MB 或 180s 切 part（AVI 2GB 上限 + rclone 2GB 写缓存约束）
  - 不编码 H.264；MJPG 帧内编码，CPU 可控，画质是摄像头原始质量

产物: dataset/raw/videos/{period}/{period}_%Y%m%d_%H%M%S_ev.avi
      （同一事件切分: ..._ev_p2.avi, ..._ev_p3.avi）
下游: preannotate.py 照常扫描抽帧，无需改动。

用法:
    python3 collect/autorecord.py --period day --hours 4
    python3 collect/autorecord.py --period day --dry-run     # 只检测不写盘
    Ctrl-C / SIGTERM 正常收尾（写 AVI 索引）。

与 record.sh 的区别: record.sh 是有人值守的连续录制；本脚本是事件触发，
无鸟不写盘。两者共用同一素材库和落盘检查（collect/fscheck.py）。
"""

from __future__ import print_function

import argparse
import io
import logging
import os
import signal
import sys
import time

# TX2 未配 locale 时 Python3.6 stdout 为 ASCII，中文输出会炸（同 preannotate）
if sys.version_info < (3, 7) and \
        sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8',
                                  errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8',
                                  errors='replace')

import cv2  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(HERE)
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, HERE)

from detector.core import Detector              # noqa: E402
from preannotate import COCO_CLASSES, BIRD_ID   # noqa: E402
import fscheck                                  # noqa: E402

VIDEO_DIR = os.path.join(BASE_DIR, 'dataset', 'raw', 'videos')
DEFAULT_ENGINE = os.path.join(BASE_DIR, 'models', 'yolov8n_coco.engine')
DEFAULT_LOG_DIR = os.path.join(BASE_DIR, 'logs')

START_MIN_GB = 10.0      # 启动前：MJPG 约 10GB/小时，留够余量
RUN_MIN_GB = 2.0         # 运行中：低于此值停止，避免写爆盘
RECONNECT_SEC = 2.0      # 摄像头掉线重连间隔
MAX_READ_FAILS = 10      # 连续读帧失败多少次触发重连（约 0.7s @15fps）
MAX_INFER_FAILS = 3      # 连续推理失败多少次退出（TRT 状态不可信）


def setup_logger(log_dir):
    if not os.path.isdir(log_dir):
        os.makedirs(log_dir)
    path = os.path.join(log_dir, 'autorecord_%s.log'
                        % time.strftime('%Y%m%d_%H%M%S'))
    logger = logging.getLogger('autorecord')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s',
                            '%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(path, encoding='utf-8')
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger, path


def device_name(device):
    """读 /sys 里的 V4L2 设备名，读不到返回空串。"""
    try:
        with open('/sys/class/video4linux/%s/name' % os.path.basename(device)) as f:
            return f.read().strip()
    except IOError:
        return ''


def check_device(device, logger):
    if not os.path.exists(device):
        logger.error('摄像头设备不存在: %s', device)
        logger.error('提示: 插着 USB 摄像头开机时应为 /dev/video0'
                     '（/dev/video1 是板载 CSI）')
        return False
    name = device_name(device)
    if name.startswith('vi-output') or 'ov5693' in name:
        logger.error('%s 是板载 CSI 摄像头（%s），不支持本方案', device, name)
        logger.error('请用 --device /dev/video0 指定 USB 摄像头')
        return False
    logger.info('摄像头: %s (%s)', device, name or 'unknown')
    return True


def open_camera(device, fps):
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


class Recorder(object):
    """事件文件管理：开/写/切/停。时间轴按墙钟补帧，保证 AVI 时长真实。"""

    def __init__(self, args, logger):
        self.args = args
        self.log = logger
        self.active = False
        self.writer = None
        self.path = None
        self.part = 0
        self.event_start = 0.0
        self.event_wall = 0.0
        self.file_start = 0.0
        self.next_ts = 0.0
        self.frames = 0
        self.event_frames = 0
        self.event_bytes = 0
        self.dup = 0
        self.rolls = 0
        self.total_sec = 0.0
        self.total_frames = 0
        self.total_events = 0
        self.last_size_check = 0.0
        self.last_size = 0

    def _make_path(self, part):
        name = '%s_%s_ev' % (self.args.period,
                             time.strftime('%Y%m%d_%H%M%S',
                                           time.localtime(self.event_wall)))
        if part > 1:
            name += '_p%d' % part
        return os.path.join(self.args.out_dir, name + '.avi')

    def _open(self, now):
        self.part += 1
        self.path = self._make_path(self.part)
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        self.writer = cv2.VideoWriter(
            self.path, fourcc, self.args.fps,
            (self.args.width, self.args.height))
        if not self.writer.isOpened():
            raise RuntimeError('VideoWriter 打开失败: %s' % self.path)
        if hasattr(cv2, 'VIDEOWRITER_PROP_QUALITY'):
            self.writer.set(cv2.VIDEOWRITER_PROP_QUALITY,
                            self.args.jpeg_quality)
        self.file_start = now
        self.next_ts = now
        self.frames = 0
        self.last_size = 0
        self.last_size_check = now
        self.log.info('  写文件 part=%d: %s', self.part,
                      os.path.basename(self.path))

    def start(self, now, wall, frame, conf):
        self.active = True
        self.event_start = now
        self.event_wall = wall
        self.event_frames = 0
        self.event_bytes = 0
        self.dup = 0
        self.part = 0
        self.total_events += 1
        self.log.info('事件 #%d 开始: conf=%.2f', self.total_events, conf)
        self._open(now)
        self.write(frame, now)

    def write(self, frame, now):
        if not self.active:
            return
        # 按墙钟补齐帧数：处理慢时重复当前帧，AVI 时长不缩水（R3 教训）
        budget = 0
        while self.next_ts <= now and budget < 10:
            self.writer.write(frame)
            self.frames += 1
            self.event_frames += 1
            if budget > 0:
                self.dup += 1
            self.next_ts += 1.0 / self.args.fps
            budget += 1
        if budget >= 10:
            self.next_ts = now

        # 切文件：每秒查一次大小（字节上限优先于时间上限）
        if now - self.last_size_check >= 1.0:
            self.last_size_check = now
            size = self._size()
            self.last_size = size
            limit = self.args.max_file_mb * 1024 * 1024
            if size >= limit:
                self._roll(now, 'size %.0fMB' % (size / 1048576.0))
            elif now - self.file_start >= self.args.max_file_sec:
                self._roll(now, 'time %.0fs' % (now - self.file_start))

    def _size(self):
        try:
            return os.path.getsize(self.path)
        except OSError:
            return self.last_size

    def _roll(self, now, reason):
        self.event_bytes += self._close_file()
        self.rolls += 1
        self.log.info('  切文件（%s）', reason)
        self._open(now)

    def _close_file(self):
        size = 0
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            size = self._size()
        return size

    def stop(self, now, reason):
        if not self.active:
            return
        self.event_bytes += self._close_file()
        dur = now - self.event_start
        self.total_sec += dur
        self.total_frames += self.event_frames
        self.log.info('事件 #%d 结束（%s）: 时长 %.1fs 帧 %d 补帧 %d '
                      '文件 %d 个 %.1fMB',
                      self.total_events, reason, dur, self.event_frames,
                      self.dup, self.part, self.event_bytes / 1048576.0)
        self.active = False
        self.path = None


def reconnect(device, fps, logger, stop_flag):
    logger.warning('摄像头断开，每 %.0fs 重连一次 ...', RECONNECT_SEC)
    while not stop_flag['flag']:
        time.sleep(RECONNECT_SEC)
        cap = open_camera(device, fps)
        if cap is not None:
            logger.info('摄像头重连成功')
            return cap
        logger.warning('重连失败，继续重试')
    return None


def run(args, logger):
    if not check_device(args.device, logger):
        return 1

    if not os.path.isfile(args.engine):
        logger.error('engine 不存在: %s', args.engine)
        logger.error('先运行 scripts/setup_env.sh 完成 ONNX→engine 转换')
        return 1

    if not fscheck.check_video_dir(VIDEO_DIR, args.allow_local):
        return 1

    args.out_dir = os.path.join(VIDEO_DIR, args.period)
    try:
        if not os.path.isdir(args.out_dir):
            os.makedirs(args.out_dir)
    except OSError as e:
        logger.error('无法创建输出目录 %s: %s', args.out_dir, e)
        return 1

    ok, gb = fscheck.check_free_space(args.out_dir, START_MIN_GB)
    if not ok:
        return 1
    logger.info('素材库: %s（剩余 %.1fGB）', args.out_dir, gb)

    cap = open_camera(args.device, args.fps)
    if cap is None:
        logger.error('无法打开摄像头: %s', args.device)
        return 1
    gw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    gh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if gw <= 0 or gh <= 0:
        gw, gh = 1920, 1080
    args.width, args.height = gw, gh
    logger.info('摄像头协商: %dx%d, 目标 %.1ffps', gw, gh, args.fps)

    logger.info('载入 engine: %s', args.engine)
    t0 = time.time()
    try:
        detector = Detector(args.engine, COCO_CLASSES,
                            conf_th=args.conf, nms_th=args.nms)
    except Exception as e:  # noqa: BLE001
        logger.error('engine 载入失败: %s', e)
        cap.release()
        return 1
    logger.info('engine 就绪（%.1fs, conf=%.2f, 检测间隔=%.1fs）',
                time.time() - t0, args.conf, args.infer_interval)

    recorder = Recorder(args, logger)
    stop_flag = {'flag': False}

    def on_signal(signum, frame):  # noqa: ARG001
        logger.info('收到信号 %d，准备停止 ...', signum)
        stop_flag['flag'] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    mono0 = time.monotonic()
    wall0 = time.time()
    t_start = mono0
    last_infer = 0.0
    last_seen = 0.0
    last_health = mono0
    last_frames = 0
    stall = 0
    read_fail = 0
    infer_fail = 0
    hit = False
    last_conf = 0.0
    n_infer = 0
    n_hits = 0
    reconnects = 0

    logger.info('== 开始 %s 自动事件录制%s ==',
                args.period, '（dry-run，不写盘）' if args.dry_run else '')

    rc = 0
    try:
        while not stop_flag['flag']:
            now = time.monotonic()
            if args.hours > 0 and now - t_start >= args.hours * 3600.0:
                logger.info('到达 --hours 时限，停止')
                break

            ret, frame = cap.read()
            if not ret:
                read_fail += 1
                if read_fail == 1:
                    logger.warning('读帧失败，累计 %d 次后重连', MAX_READ_FAILS)
                if read_fail >= MAX_READ_FAILS:
                    if recorder.active:
                        recorder.stop(time.monotonic(), 'camera_lost')
                    cap.release()
                    reconnects += 1
                    cap = reconnect(args.device, args.fps, logger, stop_flag)
                    read_fail = 0
                    last_infer = 0.0
                    if cap is None:
                        break
                continue
            read_fail = 0
            now = time.monotonic()
            wall = wall0 + (now - mono0)

            # --- 每 0.5s 检测 ---
            if now - last_infer >= args.infer_interval:
                last_infer = now
                try:
                    dets = detector.infer(frame)
                    infer_fail = 0
                except Exception as e:  # noqa: BLE001
                    infer_fail += 1
                    logger.error('推理失败 (%d/%d): %s',
                                 infer_fail, MAX_INFER_FAILS, e)
                    if infer_fail >= MAX_INFER_FAILS:
                        rc = 2
                        break
                    dets = None
                if dets is not None:
                    confs = [d['conf'] for d in dets if d['cls'] == BIRD_ID]
                    best = max(confs) if confs else 0.0
                    hit = best >= args.conf
                    n_infer += 1
                    if hit:
                        last_seen = now
                        last_conf = best
                        n_hits += 1
                    if args.dry_run:
                        logger.info('%s conf=%.2f',
                                    '命中' if hit else '无鸟', best)
                    elif hit:
                        logger.debug('命中 conf=%.2f', best)

            # --- 状态机 ---
            if args.dry_run:
                pass
            elif recorder.active:
                recorder.write(frame, now)
                if (now - last_seen >= args.gap and
                        now - recorder.event_start >= args.min_record):
                    recorder.stop(now, 'no_bird')
            elif hit:
                try:
                    recorder.start(now, wall, frame, last_conf)
                except Exception as e:  # noqa: BLE001
                    logger.error('开始录制失败: %s', e)
                    rc = 2
                    break

            # --- 每 60s 健康检查：NAS / 空间 / 写入是否停滞 ---
            if now - last_health >= 60.0:
                last_health = now
                if not os.path.isdir(args.out_dir):
                    logger.error('素材库不可访问（NAS 断线？）: %s', args.out_dir)
                    if recorder.active:
                        recorder.stop(now, 'storage_lost')
                    rc = 2
                    break
                gb = fscheck.free_gb(args.out_dir)
                if gb < RUN_MIN_GB:
                    logger.error('素材库剩余 %.1fGB < %.1fGB，停止',
                                 gb, RUN_MIN_GB)
                    if recorder.active:
                        recorder.stop(now, 'disk_full')
                    rc = 2
                    break
                if recorder.active and recorder.event_frames == last_frames:
                    stall += 1
                    logger.warning('录制中 60s 无新帧 (%d/2)', stall)
                    if stall >= 2:
                        logger.error('录制写入停滞，停止（可能是 NAS 写失败）')
                        recorder.stop(now, 'write_stall')
                        rc = 2
                        break
                else:
                    stall = 0
                last_frames = recorder.event_frames
    finally:
        if recorder.active:
            recorder.stop(time.monotonic(), 'exit')
        if cap is not None:
            cap.release()

    run_min = (time.monotonic() - t_start) / 60.0
    logger.info('== 结束 ==')
    logger.info('运行 %.1f 分钟, 检测 %d 次, 命中 %d 次, 事件 %d 个, '
                '录制 %.1fs, 写入 %d 帧, 切文件 %d, 重连 %d',
                run_min, n_infer, n_hits, recorder.total_events,
                recorder.total_sec, recorder.total_frames, recorder.rolls,
                reconnects)
    return rc


def main():
    parser = argparse.ArgumentParser(
        description='阶段0 自动事件录制器：检测到鸟才写 MJPG AVI')
    parser.add_argument('--period', required=True, choices=['day', 'night'],
                        help='归档时段（必填）')
    parser.add_argument('--hours', type=float, default=0,
                        help='运行小时数，0=不限（默认 0）')
    parser.add_argument('--device', default='/dev/video0',
                        help='摄像头设备（默认 /dev/video0）')
    parser.add_argument('--fps', type=float, default=15.0,
                        help='AVI 帧率/处理目标（默认 15）')
    parser.add_argument('--infer-interval', type=float, default=0.5,
                        help='检测间隔秒（默认 0.5）')
    parser.add_argument('--conf', type=float, default=0.05,
                        help='bird 触发阈值（默认 0.05；低于预标注的 0.10，'
                             '因为触发优先保召回，误触发只是多录一段）')
    parser.add_argument('--nms', type=float, default=0.45,
                        help='NMS IoU（默认 0.45）')
    parser.add_argument('--min-record', type=float, default=10.0,
                        help='最短录制秒数（默认 10）')
    parser.add_argument('--gap', type=float, default=3.0,
                        help='无鸟宽限秒数（默认 3）')
    parser.add_argument('--max-file-mb', type=float, default=500.0,
                        help='单文件大小上限 MB（默认 500，见 docs/autorecord.md）')
    parser.add_argument('--max-file-sec', type=float, default=180.0,
                        help='单文件时长上限秒（默认 180）')
    parser.add_argument('--jpeg-quality', type=int, default=85,
                        help='JPEG 质量（默认 85）')
    parser.add_argument('--engine', default=DEFAULT_ENGINE,
                        help='engine 路径（默认 COCO engine）')
    parser.add_argument('--dry-run', action='store_true',
                        help='只检测并打印，不写盘（现场调阈值用）')
    parser.add_argument('--allow-local', action='store_true',
                        help='允许素材库落在本地盘（默认拒绝）')
    parser.add_argument('--log-dir', default=DEFAULT_LOG_DIR,
                        help='日志目录（默认 logs/）')
    args = parser.parse_args()

    if args.fps <= 0 or args.infer_interval <= 0:
        parser.error('--fps / --infer-interval 必须 > 0')
    if args.min_record < 0 or args.gap < 0:
        parser.error('--min-record / --gap 不能为负')
    if args.max_file_mb <= 0 or args.max_file_sec <= 0:
        parser.error('--max-file-mb / --max-file-sec 必须 > 0')

    logger, log_path = setup_logger(args.log_dir)
    logger.info('日志: %s', log_path)
    logger.info('参数: period=%s hours=%s device=%s fps=%.1f '
                'infer=%.1fs conf=%.2f min_record=%.0fs gap=%.0fs '
                'max_file=%.0fMB/%.0fs dry_run=%s',
                args.period, args.hours, args.device, args.fps,
                args.infer_interval, args.conf, args.min_record, args.gap,
                args.max_file_mb, args.max_file_sec, args.dry_run)
    try:
        return run(args, logger)
    except Exception:  # noqa: BLE001 顶层兜底，保证写完整日志
        logger.exception('未捕获异常，退出')
        return 2


if __name__ == '__main__':
    sys.exit(main())
