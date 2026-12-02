#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""进程内共享状态：帧、观测、MJPEG、存图队列、计数。

线程约定：
  - capture 线程 publish_frame()
  - infer 线程 publish_observation()
  - encode 线程 publish_jpeg()
  - HTTP 线程读 latest / jpeg，入 save 队列
  - save 线程消费队列
"""

import queue
import threading
import time
from collections import deque


class SaveTask(object):
    """一次存图请求：HTTP 线程入队，save 线程写完置位 done。"""

    __slots__ = ('frame', 'path', 'filename', 'frame_seq', 'error', 'done')

    def __init__(self, frame, path, filename, frame_seq):
        self.frame = frame
        self.path = path
        self.filename = filename
        self.frame_seq = frame_seq
        self.error = None
        self.done = threading.Event()


class State(object):

    def __init__(self, session, save_dir, ring_size=6000):
        self.stop = threading.Event()
        self.exit_code = 0
        self.session = session
        self.save_dir = save_dir
        self.started_mono = time.monotonic()

        # 最新帧（capture 写，infer 读）
        self.frame_lock = threading.Lock()
        self.frame = None
        self.frame_seq = 0
        self.frame_ts = 0.0        # epoch 秒
        self.frame_mono = 0.0      # monotonic 秒
        self.cam_fps = 0.0
        self.frames_in = 0
        self.camera_connected = False

        # 最新观测 / 画面（infer / encode 写，HTTP 读）
        self.cond = threading.Condition()
        self.latest_obs = None
        self.obs_seq = 0
        self.last_obs_mono = 0.0
        self.encode_pair = None    # (frame, obs)，供 encode 取用
        self.jpeg = None
        self.jpeg_seq = 0
        self.raw_full = None       # 与 jpeg 同源的原帧
        self.raw_full_seq = 0
        self.infer_fps = 0.0

        # 轻量摘要：10 FPS × 10 分钟
        self.ring = deque(maxlen=ring_size)

        # 累计计数
        self.frames_inferred = 0
        self.detections_total = 0
        self.tracks_total = 0
        self.saves_total = 0
        self.infer_ms_hist = deque(maxlen=300)
        self.latency_ms_hist = deque(maxlen=300)

        # 存图队列
        self.save_lock = threading.Lock()
        self.save_q = queue.Queue(maxsize=8)
        self.next_seq = 0
        self.last_file = ''
        self.last_frame_seq = -1

        # 客户端计数
        self.clients_lock = threading.Lock()
        self.clients_sse = 0
        self.clients_mjpeg = 0

    # ------------------------------------------------------------------
    # capture 线程
    # ------------------------------------------------------------------
    def publish_frame(self, frame, mono, epoch):
        with self.frame_lock:
            self.frame = frame
            self.frame_seq += 1
            self.frame_mono = mono
            self.frame_ts = epoch
            self.frames_in += 1
            self.camera_connected = True

    def get_frame(self):
        with self.frame_lock:
            return (self.frame, self.frame_seq, self.frame_ts,
                    self.frame_mono)

    def mark_camera(self, connected):
        with self.frame_lock:
            self.camera_connected = connected

    # ------------------------------------------------------------------
    # infer 线程
    # ------------------------------------------------------------------
    def publish_observation(self, obs, frame):
        """obs 的 infer_seq 由本方法分配，保证单调。"""
        with self.cond:
            self.obs_seq += 1
            obs['infer_seq'] = self.obs_seq
            self.latest_obs = obs
            self.last_obs_mono = time.monotonic()
            self.encode_pair = (frame, obs)
            ids = tuple(sorted(d['track_id'] for d in obs['detections']))
            self.ring.append((obs['ts'], obs['count'], ids))
            self.frames_inferred += 1
            self.detections_total += obs['count']
            self.cond.notify_all()

    def get_latest(self):
        with self.cond:
            return self.latest_obs, self.last_obs_mono

    # ------------------------------------------------------------------
    # encode 线程
    # ------------------------------------------------------------------
    def publish_jpeg(self, jpeg, raw_full, obs_seq):
        with self.cond:
            self.jpeg = jpeg
            self.jpeg_seq += 1
            self.raw_full = raw_full
            self.raw_full_seq = obs_seq
            self.cond.notify_all()

    # ------------------------------------------------------------------
    # 客户端计数
    # ------------------------------------------------------------------
    def client_open(self, kind):
        with self.clients_lock:
            if kind == 'sse':
                self.clients_sse += 1
            else:
                self.clients_mjpeg += 1

    def client_close(self, kind):
        with self.clients_lock:
            if kind == 'sse':
                self.clients_sse = max(0, self.clients_sse - 1)
            else:
                self.clients_mjpeg = max(0, self.clients_mjpeg - 1)
