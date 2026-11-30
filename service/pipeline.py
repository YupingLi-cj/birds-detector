#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四个工作循环：采集、推理、编码、存图。

线程模型见 docs/service.md §2.2。所有循环共享 service.state.State。
"""

import logging
import os
import queue
import time
from collections import deque

import cv2

LOG = logging.getLogger('service.pipeline')

# 训练类别顺序：green=0, blue=1, mixed=2（BGR）
CLASS_COLORS = [
    (0, 200, 0),
    (255, 128, 0),
    (0, 165, 255),
]

MAX_READ_FAILS = 10
RECONNECT_DELAY_S = 2.0


def _fps(recent):
    if len(recent) < 2:
        return 0.0
    span = recent[-1] - recent[0]
    return (len(recent) - 1) / span if span > 1e-6 else 0.0


def _avg(values):
    return sum(values) / float(len(values)) if values else 0.0


def open_camera(cfg):
    """打开 USB 摄像头并协商 MJPG。失败返回 None。"""
    cap = cv2.VideoCapture(cfg['device'])
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg['cam_width'])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg['cam_height'])
    cap.set(cv2.CAP_PROP_FPS, cfg['cam_fps'])
    # OpenCV 3.2 不支持 CAP_PROP_BUFFERSIZE，驱动会打无关警告，不设置
    real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    real_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    LOG.info('摄像头协商: %dx%d @ %.1f fps（请求 %dx%d @ %.1f）',
             real_w, real_h, real_fps, cfg['cam_width'], cfg['cam_height'],
             cfg['cam_fps'])
    if real_w != cfg['cam_width'] or real_h != cfg['cam_height']:
        LOG.warning('摄像头实际分辨率与请求不一致，框坐标按实际尺寸换算')
    return cap


def capture_loop(state, cap, cfg):
    """持续读帧，只保留最新一帧（覆盖式，天然丢帧）。"""
    recent = deque(maxlen=40)
    fails = 0
    try:
        while not state.stop.is_set():
            if cap is None:
                state.mark_camera(False)
                cap = open_camera(cfg)
                if cap is None:
                    LOG.error('摄像头重开失败，%.0fs 后继续重试',
                              RECONNECT_DELAY_S)
                    time.sleep(RECONNECT_DELAY_S)
                    continue
                fails = 0

            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                fails += 1
                if fails == 1:
                    LOG.warning('读帧失败，重试中')
                if fails >= MAX_READ_FAILS:
                    LOG.warning('连续读帧失败 %d 次，重开摄像头', fails)
                    cap.release()
                    cap = None
                    time.sleep(1.0)
                    continue
                time.sleep(0.05)
                continue

            fails = 0
            now = time.monotonic()
            recent.append(now)
            state.cam_fps = _fps(recent)
            state.publish_frame(frame, now, time.time())
    finally:
        if cap is not None:
            cap.release()


def infer_loop(state, detector, tracker, cfg):
    """固定节拍取最新帧推理，跟踪后发布观测。落后重置节拍，不追帧。"""
    interval = 1.0 / cfg['infer_fps']
    next_t = time.monotonic()
    ts_hist = deque(maxlen=30)
    fails = 0
    last_log = 0.0

    while not state.stop.is_set():
        now = time.monotonic()
        if now < next_t:
            time.sleep(min(next_t - now, 0.02))
            continue
        next_t += interval
        if next_t <= now:
            next_t = now + interval

        frame, frame_seq, frame_ts, frame_mono = state.get_frame()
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
                state.exit_code = 4
                state.stop.set()
                with state.cond:
                    state.cond.notify_all()
                break
            continue

        t1 = time.monotonic()
        infer_ms = (t1 - t0) * 1000.0
        latency_ms = (t1 - frame_mono) * 1000.0
        detections, tracks = tracker.update(dets, t1)

        state.infer_ms_hist.append(infer_ms)
        state.latency_ms_hist.append(latency_ms)
        state.tracks_total = tracker.next_id - 1
        ts_hist.append(t1)
        state.infer_fps = _fps(ts_hist)

        obs = {
            'schema': 1,
            'session': state.session,
            'ts': round(frame_ts, 3),
            'frame_id': frame_seq,
            'infer_seq': 0,          # 由 publish_observation 分配
            'latency_ms': round(latency_ms, 1),
            'infer_ms': round(infer_ms, 1),
            'fps': round(state.infer_fps, 1),
            'count': len(detections),
            'detections': detections,
            'tracks': tracks,
        }
        state.publish_observation(obs, frame)

        if t1 - last_log >= 10.0:
            last_log = t1
            LOG.info('infer %.1fms avg %.1f | %.1f fps | det %d | cam %.1f fps',
                     infer_ms, _avg(state.infer_ms_hist), state.infer_fps,
                     len(detections), state.cam_fps)


def _make_vis(frame, stream_width):
    """按显示宽度缩放，返回 (新帧, sx, sy)。"""
    h, w = frame.shape[:2]
    if stream_width <= 0 or stream_width >= w:
        return frame.copy(), 1.0, 1.0
    nw = int(stream_width)
    nh = max(1, int(round(h * nw / float(w))))
    vis = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return vis, nw / float(w), nh / float(h)


def _draw_detections(frame, dets, sx, sy):
    for d in dets:
        x1, y1, x2, y2 = d['box']
        p1 = (int(round(x1 * sx)), int(round(y1 * sy)))
        p2 = (int(round(x2 * sx)), int(round(y2 * sy)))
        color = CLASS_COLORS[d['cls_id'] % len(CLASS_COLORS)]
        cv2.rectangle(frame, p1, p2, color, 2)

        label = '%s %.2f' % (d['cls'], d['conf'])
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = p1[1] - 4
        if ty - th < 0:
            ty = p1[1] + th + 6
        cv2.rectangle(frame, (p1[0], ty - th - 4),
                      (p1[0] + tw + 6, ty + base), color, -1)
        cv2.putText(frame, label, (p1[0] + 3, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_hud(frame, obs, cfg, cam_fps, infer_avg):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 52), (0, 0, 0), -1)
    line1 = 'infer %.0fms  avg %.0f  |  %.1f fps  |  det %d  |  %.0fms' % (
        obs['infer_ms'], infer_avg, obs['fps'], obs['count'],
        obs['latency_ms'])
    line2 = 'cam %.1f fps  |  %dx%d  |  %s  |  conf %.2f' % (
        cam_fps, w, h, ','.join(cfg['class_names']), cfg['conf'])
    cv2.putText(frame, line1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, line2, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)


def encode_loop(state, cfg):
    """独立线程：取最新观测+原帧，画框、缩放、编码 MJPEG。"""
    last_seq = -1
    while not state.stop.is_set():
        with state.cond:
            if state.obs_seq == last_seq:
                state.cond.wait(timeout=0.5)
            pair = state.encode_pair
            seq = state.obs_seq
        if pair is None or seq == last_seq:
            continue

        frame, obs = pair
        vis, sx, sy = _make_vis(frame, cfg['stream_width'])
        _draw_detections(vis, obs['detections'], sx, sy)
        _draw_hud(vis, obs, cfg, state.cam_fps,
                  _avg(state.infer_ms_hist))
        ok, buf = cv2.imencode(
            '.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), cfg['jpeg_quality']])
        if not ok:
            LOG.warning('JPEG 编码失败，跳过本帧')
            last_seq = seq
            continue

        state.publish_jpeg(buf.tobytes(), frame, seq)
        last_seq = seq


def save_loop(state, cfg):
    """串行写盘。编码与 imwrite 都在此线程，避免连点抢推理 CPU。"""
    while True:
        try:
            task = state.save_q.get(timeout=0.5)
        except queue.Empty:
            if state.stop.is_set() and state.save_q.empty():
                return
            continue
        if task is None:
            return

        try:
            ok = cv2.imwrite(task.path, task.frame, [
                int(cv2.IMWRITE_JPEG_QUALITY), cfg['save_jpeg_quality']])
            if not ok:
                task.error = 'imwrite failed'
        except Exception as e:
            task.error = str(e)

        if task.error:
            LOG.warning('存图失败 %s: %s', task.filename, task.error)
            with state.save_lock:
                if state.last_frame_seq == task.frame_seq:
                    state.last_frame_seq = -1
        else:
            size = os.path.getsize(task.path)
            with state.save_lock:
                state.saves_total += 1
                state.last_file = task.filename
            LOG.info('存图 %s (%.0f KB)', task.filename, size / 1024.0)
        task.done.set()
