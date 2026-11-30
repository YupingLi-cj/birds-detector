#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""临时实时预览服务：USB 摄像头 -> YOLOv8n TensorRT -> 浏览器 MJPEG

定位（见 docs/phase1-training.md 之后的讨论）：A 路线，临时验证用，不进正式结构。
浏览器端只有一张 <img>，画框与统计条全部在服务端完成，零前端依赖。

用法:
    python3 tools/live_preview.py
    浏览器打开 http://<TX2-IP>:8080/

路由:
    /          内嵌 HTML
    /stream    multipart/x-mixed-replace MJPEG 流（画框图）
    /snapshot  当前画框图（单张 JPEG，方便截图存档）
    /raw       当前原始帧（不带框，按需编码，用于对照）
    /stats     当前统计与检测结果 JSON

依赖: python3-opencv 3.2 / tensorrt 8.2（TX2 apt 已装），本文件不用新库。
"""

import argparse
import io
import json
import logging
import os
import socketserver
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from detector.core import Detector

LOG = logging.getLogger('preview')

# 训练时的类别顺序（green=0, blue=1, mixed=2），颜色按 BGR 给
CLASS_COLORS = [
    (0, 200, 0),      # green
    (255, 128, 0),    # blue（BGR 里 B 分量最大）
    (0, 165, 255),    # mixed（橙）
]

INDEX_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>bird live preview</title>
<style>
  html, body { margin: 0; height: 100%; background: #111; overflow: hidden; }
  #wrap { display: flex; align-items: center; justify-content: center; height: 100%; }
  img { max-width: 100%; max-height: 100%; }
  #links { position: fixed; right: 8px; bottom: 6px; font: 12px monospace; }
  #links a { color: #ddd; background: rgba(0,0,0,.65); padding: 2px 8px;
             margin-left: 4px; text-decoration: none; }
</style>
</head>
<body>
<div id="wrap"><img src="/stream" alt="stream"></div>
<div id="links">
  <a href="/snapshot" target="_blank">snapshot</a>
  <a href="/raw" target="_blank">raw</a>
  <a href="/stats" target="_blank">stats</a>
</div>
</body>
</html>
"""


class PreviewState(object):
    """采集线程与推理线程、HTTP 线程之间的共享状态。"""

    def __init__(self):
        self.stop = threading.Event()

        # 最新原始帧（采集线程写，推理线程读）
        self.frame_lock = threading.Lock()
        self.frame = None
        self.frame_seq = 0
        self.frame_ts = 0.0
        self.cam_fps = 0.0

        # 最新产物（推理线程写，HTTP 线程读）
        self.cond = threading.Condition()
        self.jpeg = None          # 画框后的编码结果（bytes）
        self.jpeg_seq = 0
        self.raw_small = None     # 与 jpeg 同源同时刻、未画框的缩放帧
        self.stats = None         # dict，/stats 直接序列化


def _ensure_utf8_stdio():
    """TX2 默认 locale 可能是 ASCII，argparse 中文 help 与中文日志会崩。

    在 basicConfig 之前把 stdout/stderr 换成 UTF-8 包装，未设置 locale 也能用。
    """
    for name in ('stdout', 'stderr'):
        stream = getattr(sys, name)
        encoding = (getattr(stream, 'encoding', '') or '').lower()
        if 'utf-8' not in encoding and 'utf8' not in encoding:
            try:
                setattr(sys, name, io.TextIOWrapper(
                    stream.buffer, encoding='utf-8', errors='replace',
                    line_buffering=True))
            except AttributeError:
                pass


def _fps(recent):
    """由时间戳 deque 估算帧率。"""
    if len(recent) < 2:
        return 0.0
    span = recent[-1] - recent[0]
    return (len(recent) - 1) / span if span > 1e-6 else 0.0


def open_camera(args):
    """打开 USB 摄像头并协商 1080p MJPG。失败返回 None。"""
    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)
    cap.set(cv2.CAP_PROP_FPS, args.cam_fps)
    # V4L2 后端若不支持会静默忽略，不影响使用
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    real_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    LOG.info('摄像头协商: %dx%d @ %.1f fps（请求 %dx%d @ %.1f）',
             real_w, real_h, real_fps, args.cam_width, args.cam_height,
             args.cam_fps)
    if real_w != args.cam_width or real_h != args.cam_height:
        LOG.warning('摄像头实际分辨率与请求不一致，框坐标仍按实际尺寸换算')
    return cap


def capture_loop(state, cap, args):
    """持续读帧，只保留最新一帧（覆盖式，天然丢帧）。"""
    recent = deque(maxlen=40)
    fails = 0
    try:
        while not state.stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                fails += 1
                if fails == 1:
                    LOG.warning('读帧失败，重试中')
                if fails >= args.max_read_fails:
                    LOG.warning('连续读帧失败 %d 次，重开摄像头', fails)
                    cap.release()
                    cap = None
                    time.sleep(1.0)
                    cap = open_camera(args)
                    fails = 0
                    if cap is None:
                        LOG.error('摄像头重开失败，1s 后继续重试')
                        time.sleep(1.0)
                    continue
                time.sleep(0.05)
                continue

            fails = 0
            now = time.time()
            recent.append(now)
            with state.frame_lock:
                state.frame = frame
                state.frame_seq += 1
                state.frame_ts = now
                state.cam_fps = _fps(recent)
    finally:
        if cap is not None:
            cap.release()


def _make_vis(frame, stream_width):
    """按显示宽度缩放，返回 (新帧, sx, sy)。不会返回原帧引用。"""
    h, w = frame.shape[:2]
    if stream_width <= 0 or stream_width >= w:
        return frame.copy(), 1.0, 1.0
    nw = int(stream_width)
    nh = max(1, int(round(h * nw / float(w))))
    vis = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return vis, nw / float(w), nh / float(h)


def _draw_detections(frame, dets, sx, sy):
    """在缩放后的画面上画框 + 类别 + conf。"""
    for d in dets:
        x1, y1, x2, y2 = d['box']
        p1 = (int(round(x1 * sx)), int(round(y1 * sy)))
        p2 = (int(round(x2 * sx)), int(round(y2 * sy)))
        color = CLASS_COLORS[d['cls'] % len(CLASS_COLORS)]
        cv2.rectangle(frame, p1, p2, color, 2)

        label = '%s %.2f' % (d['name'], d['conf'])
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = p1[1] - 4
        if ty - th < 0:          # 框贴顶时把标签放到框内
            ty = p1[1] + th + 6
        cv2.rectangle(frame, (p1[0], ty - th - 4),
                      (p1[0] + tw + 6, ty + base), color, -1)
        cv2.putText(frame, label, (p1[0] + 3, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_hud(frame, stats, names, args, cam_fps):
    """左上角两行统计条。"""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 52), (0, 0, 0), -1)
    line1 = 'infer %.0fms  avg %.0f  max %.0f  |  %.1f fps  |  det %d' % (
        stats['infer_ms'], stats['infer_ms_avg'], stats['infer_ms_max'],
        stats['infer_fps'], stats['det_count'])
    line2 = 'cam %.1f fps  |  %dx%d  |  %s  conf %.2f' % (
        cam_fps, w, h, ','.join(names), args.conf)
    cv2.putText(frame, line1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, line2, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)


def infer_loop(state, detector, args):
    """固定节拍取最新帧推理，画框后编码为 JPEG 发布。"""
    interval = 1.0 / args.infer_fps
    next_t = time.monotonic()
    infer_ms_hist = deque(maxlen=30)
    ts_hist = deque(maxlen=30)
    fails = 0
    last_log = 0.0

    while not state.stop.is_set():
        now = time.monotonic()
        if now < next_t:
            time.sleep(min(next_t - now, 0.05))
            continue
        next_t += interval
        if next_t <= now:            # 落后太多就重置节拍，不追赶
            next_t = now + interval

        with state.frame_lock:
            frame = state.frame
            frame_seq = state.frame_seq
        if frame is None:
            time.sleep(0.02)
            continue

        t0 = time.monotonic()
        try:
            dets = detector.infer(frame)
            fails = 0
        except Exception as e:
            fails += 1
            LOG.warning('推理失败 (%d/5): %s', fails, e)
            if fails >= 5:
                LOG.error('推理连续失败 5 次，停止服务')
                state.stop.set()
                with state.cond:
                    state.cond.notify_all()
                break
            continue
        infer_ms = (time.monotonic() - t0) * 1000.0
        infer_ms_hist.append(infer_ms)
        ts_hist.append(time.monotonic())

        vis, sx, sy = _make_vis(frame, args.stream_width)
        raw_small = vis.copy()       # 画框前留一份，供 /raw 对照

        stats = {
            'ts': round(time.time(), 3),
            'frame_seq': frame_seq,
            'infer_ms': round(infer_ms, 1),
            'infer_ms_avg': round(sum(infer_ms_hist) / len(infer_ms_hist), 1),
            'infer_ms_max': round(max(infer_ms_hist), 1),
            'infer_fps': round(_fps(ts_hist), 1),
            'det_count': len(dets),
            'detections': dets,
        }

        _draw_detections(vis, dets, sx, sy)
        _draw_hud(vis, stats, detector.class_names, args, state.cam_fps)
        ok, buf = cv2.imencode(
            '.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
        if not ok:
            LOG.warning('JPEG 编码失败，跳过本帧')
            continue

        with state.cond:
            state.jpeg = buf.tobytes()
            state.jpeg_seq += 1
            state.raw_small = raw_small
            state.stats = stats
            state.cond.notify_all()

        if now - last_log >= 10.0:
            last_log = now
            LOG.info('infer %.1fms avg %.1f | %.1f fps | det %d | cam %.1f fps',
                     infer_ms, stats['infer_ms_avg'], stats['infer_fps'],
                     len(dets), state.cam_fps)


class PreviewHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'
    state = None                 # 由 main() 注入

    def log_message(self, fmt, *args):
        pass                     # /stream 会刷屏，默认访问日志静默

    def do_GET(self):
        path = self.path.split('?', 1)[0]
        try:
            if path == '/':
                self._send_body(INDEX_HTML.encode('utf-8'),
                                'text/html; charset=utf-8')
            elif path == '/stream':
                self._stream()
            elif path == '/snapshot':
                self._snapshot()
            elif path == '/raw':
                self._raw()
            elif path == '/stats':
                self._stats()
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass                 # 浏览器关页面/刷新，正常现象

    def _send_body(self, body, ctype, cache=False):
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        if not cache:
            self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _stream(self):
        """multipart/x-mixed-replace：每个客户端独立线程，共享最新 JPEG。"""
        state = self.state
        self.send_response(200)
        self.send_header('Content-Type',
                         'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        self.send_header('Pragma', 'no-cache')
        self.end_headers()

        last_seq = -1
        while not state.stop.is_set():
            with state.cond:
                if state.jpeg is None or state.jpeg_seq == last_seq:
                    state.cond.wait(timeout=1.0)
                jpeg = state.jpeg
                seq = state.jpeg_seq
            if jpeg is None or seq == last_seq:
                continue
            last_seq = seq
            self.wfile.write(b'--frame\r\n')
            self.wfile.write(b'Content-Type: image/jpeg\r\n')
            self.wfile.write(
                ('Content-Length: %d\r\n\r\n' % len(jpeg)).encode('ascii'))
            self.wfile.write(jpeg)
            self.wfile.write(b'\r\n')
            self.wfile.flush()

    def _snapshot(self):
        with self.state.cond:
            jpeg = self.state.jpeg
        if jpeg is None:
            self.send_error(503, 'no frame yet')
            return
        self._send_body(jpeg, 'image/jpeg')

    def _raw(self):
        with self.state.cond:
            frame = self.state.raw_small
        if frame is None:
            self.send_error(503, 'no frame yet')
            return
        ok, buf = cv2.imencode('.jpg', frame,
                               [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            self.send_error(500, 'encode failed')
            return
        self._send_body(buf.tobytes(), 'image/jpeg')

    def _stats(self):
        with self.state.cond:
            stats = self.state.stats
        if stats is None:
            self.send_error(503, 'no result yet')
            return
        body = json.dumps(stats, ensure_ascii=False, indent=2).encode('utf-8')
        self._send_body(body, 'application/json; charset=utf-8')


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='临时实时预览：摄像头 -> YOLOv8n TRT -> 浏览器 MJPEG')
    p.add_argument('--engine',
                   default=os.path.join(BASE_DIR, 'models',
                                        'birds_yolov8n_640_v2.engine'),
                   help='TensorRT engine 路径')
    p.add_argument('--cols', default='green,blue,mixed',
                   help='类别名，顺序必须与训练一致')
    p.add_argument('--conf', type=float, default=0.5, help='置信度阈值')
    p.add_argument('--nms', type=float, default=0.45, help='NMS IoU 阈值')
    p.add_argument('--device', default='/dev/video0')
    p.add_argument('--cam-width', type=int, default=1920)
    p.add_argument('--cam-height', type=int, default=1080)
    p.add_argument('--cam-fps', type=float, default=15.0)
    p.add_argument('--infer-fps', type=float, default=5.0)
    p.add_argument('--stream-width', type=int, default=960,
                   help='显示宽度，0 表示原始尺寸')
    p.add_argument('--jpeg-quality', type=int, default=80)
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--bind', default='0.0.0.0')
    p.add_argument('--max-read-fails', type=int, default=10)
    args = p.parse_args(argv)

    if args.infer_fps <= 0:
        p.error('--infer-fps 必须 > 0')
    if not 0.0 <= args.conf <= 1.0:
        p.error('--conf 必须在 [0,1]')
    if args.stream_width < 0:
        p.error('--stream-width 不能为负')
    if not 0 <= args.jpeg_quality <= 100:
        p.error('--jpeg-quality 必须在 [0,100]')
    return args


def main(argv=None):
    _ensure_utf8_stdio()
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s',
                        datefmt='%H:%M:%S')

    cols = [c.strip() for c in args.cols.split(',') if c.strip()]
    if not cols:
        LOG.error('--cols 不能为空')
        return 2

    if not os.path.isfile(args.engine):
        LOG.error('engine 不存在: %s', args.engine)
        LOG.error('先转换: /usr/src/tensorrt/bin/trtexec '
                  '--onnx=models/birds_yolov8n_640.onnx '
                  '--saveEngine=%s --fp16 --workspace=1024', args.engine)
        return 2

    LOG.info('载入 engine: %s', args.engine)
    try:
        detector = Detector(args.engine, cols, conf_th=args.conf,
                            nms_th=args.nms)
    except Exception as e:
        LOG.error('engine 载入失败: %s', e)
        return 2
    LOG.info('engine 就绪: input=%d, classes=%s',
             detector.input_size, ','.join(cols))
    LOG.info('类别顺序必须与训练一致，否则框会标错名（本次: %s）',
             ','.join(cols))

    cap = open_camera(args)
    if cap is None:
        LOG.error('无法打开摄像头 %s（检查是否被 record.sh / autorecord.py 占用）',
                  args.device)
        return 2

    state = PreviewState()
    capture_t = threading.Thread(target=capture_loop,
                                 args=(state, cap, args), name='capture')
    infer_t = threading.Thread(target=infer_loop,
                               args=(state, detector, args), name='infer')
    capture_t.daemon = True
    infer_t.daemon = True

    PreviewHandler.state = state
    try:
        server = ThreadingHTTPServer((args.bind, args.port), PreviewHandler)
    except OSError as e:
        LOG.error('端口 %d 无法监听: %s', args.port, e)
        cap.release()
        return 2

    capture_t.start()
    infer_t.start()
    LOG.info('服务已启动，浏览器打开 http://<TX2-IP>:%d/', args.port)
    LOG.info('  /stream MJPEG   /snapshot 单张   /raw 原图   /stats JSON')
    server.timeout = 0.5        # 让主循环能感知 stop（推理线程 fatal 时会置位）
    try:
        while not state.stop.is_set():
            server.handle_request()
    except KeyboardInterrupt:
        LOG.info('收到 Ctrl-C，退出')
    finally:
        state.stop.set()
        with state.cond:
            state.cond.notify_all()
        server.server_close()
        capture_t.join(timeout=2.0)
        infer_t.join(timeout=2.0)
        LOG.info('已退出')
    return 0


if __name__ == '__main__':
    sys.exit(main())
