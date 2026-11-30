#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""服务配置：默认值 + JSON 文件 + CLI 覆盖。

Python 3.6，只用标准库。配置文件字段见 docs/service.md §6。
"""

import argparse
import copy
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    # engine
    'engine_path': 'models/birds_yolov8n_640_v3.engine',
    'class_names': ['green', 'blue', 'mixed'],
    'conf': 0.5,
    'nms': 0.45,
    # camera
    'device': '/dev/video0',
    'cam_width': 1920,
    'cam_height': 1080,
    'cam_fps': 15.0,
    # pipeline
    'infer_fps': 10.0,
    'stream_width': 960,
    'jpeg_quality': 80,
    'save_jpeg_quality': 95,
    'no_stream': False,
    # tracker
    'track_iou_th': 0.3,
    'track_lost_s': 1.5,
    # server
    'bind': '0.0.0.0',
    'port': 8080,
    # capture
    'out_dir': 'dataset/captures',
    'period': None,
    # log
    'log_dir': 'logs',
    'log_level': 'INFO',
}

_PATH_KEYS = ('engine_path', 'out_dir', 'log_dir')
_LOG_LEVELS = ('DEBUG', 'INFO', 'WARNING', 'ERROR')


def _check(cond, msg):
    if not cond:
        raise ValueError(msg)


def _as_number(cfg, key):
    try:
        cfg[key] = float(cfg[key])
    except (TypeError, ValueError):
        raise ValueError('%s 必须是数字: %r' % (key, cfg[key]))


def _as_int(cfg, key):
    try:
        cfg[key] = int(cfg[key])
    except (TypeError, ValueError):
        raise ValueError('%s 必须是整数: %r' % (key, cfg[key]))


def validate(cfg):
    """校验并就地规范化配置，非法时抛 ValueError。"""
    names = cfg.get('class_names')
    _check(isinstance(names, list) and names and
           all(isinstance(n, str) and n for n in names),
           'class_names 必须是非空字符串列表')

    for key in ('conf', 'nms', 'track_iou_th'):
        _as_number(cfg, key)
        _check(0.0 <= cfg[key] <= 1.0, '%s 必须在 [0,1]' % key)

    for key in ('cam_fps', 'infer_fps', 'track_lost_s'):
        _as_number(cfg, key)
        _check(cfg[key] > 0, '%s 必须 > 0' % key)

    for key in ('cam_width', 'cam_height', 'stream_width', 'jpeg_quality',
                'save_jpeg_quality', 'port'):
        _as_int(cfg, key)
    _check(cfg['cam_width'] > 0 and cfg['cam_height'] > 0,
           'cam_width/cam_height 必须 > 0')
    _check(cfg['stream_width'] >= 0, 'stream_width 不能为负')
    _check(0 <= cfg['jpeg_quality'] <= 100, 'jpeg_quality 必须在 [0,100]')
    _check(0 <= cfg['save_jpeg_quality'] <= 100,
           'save_jpeg_quality 必须在 [0,100]')
    _check(1 <= cfg['port'] <= 65535, 'port 必须在 [1,65535]')

    _check(bool(cfg.get('device')), 'device 不能为空')
    _check(bool(cfg.get('engine_path')), 'engine_path 不能为空')
    _check(bool(cfg.get('bind')), 'bind 不能为空')
    _check(cfg.get('period') in (None, 'day', 'night'),
           'period 只能是 null/day/night')

    level = str(cfg.get('log_level', 'INFO')).upper()
    _check(level in _LOG_LEVELS, 'log_level 必须是 %s' % '/'.join(_LOG_LEVELS))
    cfg['log_level'] = level

    cfg['no_stream'] = bool(cfg.get('no_stream'))
    return cfg


def resolve_paths(cfg):
    """相对路径按项目根目录解析，原地修改并返回。"""
    for key in _PATH_KEYS:
        path = os.path.expanduser(str(cfg[key]))
        if not os.path.isabs(path):
            path = os.path.join(BASE_DIR, path)
        cfg[key] = os.path.normpath(path)
    return cfg


def default_config():
    """返回默认配置的深拷贝（已解析路径）。"""
    return resolve_paths(validate(copy.deepcopy(DEFAULTS)))


def load_config(path=None, overrides=None):
    """默认值 <- JSON 文件 <- overrides（只覆盖非 None 值）。

    :param path: JSON 配置文件路径，None 表示只用默认值
    :param overrides: dict，CLI 覆盖项
    """
    cfg = copy.deepcopy(DEFAULTS)

    if path:
        path = os.path.expanduser(path)
        if not os.path.isabs(path):
            path = os.path.join(BASE_DIR, path)
        with open(path, 'rb') as f:
            data = json.loads(f.read().decode('utf-8'))
        if not isinstance(data, dict):
            raise ValueError('配置文件必须是 JSON 对象: %s' % path)
        unknown = [k for k in data if k not in DEFAULTS]
        if unknown:
            raise ValueError('配置文件含未知字段: %s' % ','.join(unknown))
        cfg.update(data)

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                cfg[key] = value

    return resolve_paths(validate(cfg))


def build_arg_parser():
    p = argparse.ArgumentParser(
        description='鹦鹉检测服务：摄像头 -> YOLOv8n TRT -> HTTP 观测')
    p.add_argument('--config', default=None,
                   help='JSON 配置文件（默认只用内置默认值）')
    p.add_argument('--engine', dest='engine_path', default=None,
                   help='TensorRT engine 路径')
    p.add_argument('--conf', type=float, default=None, help='置信度阈值')
    p.add_argument('--nms', type=float, default=None, help='NMS IoU 阈值')
    p.add_argument('--device', default=None, help='摄像头设备')
    p.add_argument('--infer-fps', dest='infer_fps', type=float, default=None,
                   help='推理帧率（默认 10）')
    p.add_argument('--stream-width', dest='stream_width', type=int,
                   default=None, help='MJPEG 显示宽度（0 表示原始尺寸）')
    p.add_argument('--no-stream', dest='no_stream', action='store_true',
                   default=None, help='关闭 MJPEG 编码与画面')
    p.add_argument('--port', type=int, default=None, help='HTTP 端口')
    p.add_argument('--bind', default=None, help='HTTP 绑定地址')
    p.add_argument('--out-dir', dest='out_dir', default=None,
                   help='存图父目录')
    p.add_argument('--period', choices=('day', 'night'), default=None,
                   help='段前缀，默认按启动时刻判断')
    p.add_argument('--log-dir', dest='log_dir', default=None,
                   help='日志目录')
    p.add_argument('--log-level', dest='log_level', default=None,
                   choices=('DEBUG', 'INFO', 'WARNING', 'ERROR'))
    return p


def cli_overrides(args):
    """argparse Namespace -> 覆盖 dict（只保留非 None）。"""
    keys = ('engine_path', 'conf', 'nms', 'device', 'infer_fps',
            'stream_width', 'no_stream', 'port', 'bind', 'out_dir',
            'period', 'log_dir', 'log_level')
    return dict((k, getattr(args, k)) for k in keys)
