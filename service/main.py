#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检测服务入口。

用法:
    python3 service/main.py --config service/config.json
    python3 service/main.py --engine models/xxx.engine --no-stream

退出码:
    0 正常退出（SIGTERM/SIGINT）
    2 启动失败（配置/engine/摄像头/端口）
    4 运行中推理连续失败，由 systemd 重启
"""

import io
import logging
import logging.handlers
import os
import signal
import socket
import sys
import threading
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from service import __version__                     # noqa: E402
from service.config import (build_arg_parser,      # noqa: E402
                            cli_overrides, load_config)
from service.pipeline import (capture_loop, encode_loop, infer_loop,  # noqa: E402
                              open_camera, save_loop)
from service.state import State                    # noqa: E402
from service.tracker import Tracker                # noqa: E402
from service.web import make_server                # noqa: E402

LOG = logging.getLogger('service.main')


def _ensure_utf8_stdio():
    """TX2 默认 locale 可能是 ASCII，argparse 中文 help 与中文日志会崩。"""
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


def _sd_notify(msg):
    """标准库实现 sd_notify。NOTIFY_SOCKET 不存在时静默跳过。"""
    addr = os.environ.get('NOTIFY_SOCKET')
    if not addr:
        return
    if addr.startswith('@'):
        addr = '\0' + addr[1:]
    s = None
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        s.connect(addr)
        s.sendall(msg.encode('utf-8'))
    except OSError:
        pass
    finally:
        if s is not None:
            s.close()


def setup_logging(cfg):
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s',
                            '%H:%M:%S')
    root = logging.getLogger()
    root.setLevel(getattr(logging, cfg['log_level']))
    root.handlers = []

    stream = sys.stderr
    enc = (getattr(stream, 'encoding', '') or '').lower().replace('-', '')
    if enc not in ('utf8', 'utf_8'):
        try:
            stream = io.TextIOWrapper(stream.buffer, encoding='utf-8',
                                      errors='replace', line_buffering=True)
            sys.stderr = stream
        except AttributeError:
            stream = sys.stderr
    sh = logging.StreamHandler(stream)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    try:
        os.makedirs(cfg['log_dir'], exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            os.path.join(cfg['log_dir'], 'service.log'),
            maxBytes=5 * 1024 * 1024, backupCount=5, encoding='utf-8')
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except (IOError, OSError) as e:
        LOG.warning('日志文件不可写，仅输出到 stderr: %s', e)


def load_detector(cfg):
    """延迟导入，避免假帧测试/HTTP 测试被迫加载 tensorrt。"""
    from detector.core import Detector
    return Detector(cfg['engine_path'], cfg['class_names'],
                    conf_th=cfg['conf'], nms_th=cfg['nms'])


def _auto_period():
    return 'day' if 6 <= time.localtime().tm_hour < 18 else 'night'


def _session_name(cfg):
    period = cfg['period'] or _auto_period()
    return '%s_%s' % (period, time.strftime('%Y%m%d_%H%M%S'))


def main(argv=None):
    _ensure_utf8_stdio()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, cli_overrides(args))
    except (ValueError, IOError, OSError) as e:
        print('配置错误: %s' % e, file=sys.stderr)
        return 2

    setup_logging(cfg)
    LOG.info('启动 bird-detector %s', __version__)
    LOG.info('engine=%s conf=%.2f nms=%.2f infer_fps=%.1f no_stream=%s',
             cfg['engine_path'], cfg['conf'], cfg['nms'], cfg['infer_fps'],
             cfg['no_stream'])

    if not os.path.isfile(cfg['engine_path']):
        LOG.error('engine 不存在: %s', cfg['engine_path'])
        LOG.error('先转换: /usr/src/tensorrt/bin/trtexec --onnx=<model>.onnx '
                  '--saveEngine=%s --fp16 --workspace=1024',
                  cfg['engine_path'])
        return 2
    try:
        detector = load_detector(cfg)
    except Exception as e:
        LOG.error('engine 载入失败: %s', e)
        return 2
    LOG.info('engine 就绪: input=%d classes=%s',
             detector.input_size, ','.join(detector.class_names))

    cap = open_camera(cfg)
    if cap is None:
        LOG.error('无法打开摄像头 %s（检查是否被 record.sh / autorecord.py '
                  '/ live_preview.py 占用）', cfg['device'])
        return 2

    session = _session_name(cfg)
    save_dir = os.path.join(cfg['out_dir'], session)
    state = State(session, save_dir)
    tracker = Tracker(cfg['class_names'], cfg['track_iou_th'],
                      cfg['track_lost_s'])
    info = {
        'version': __version__,
        'engine': cfg['engine_path'],
        'input_size': detector.input_size,
        'classes': list(detector.class_names),
    }

    try:
        server = make_server(cfg, state, info)
    except OSError as e:
        LOG.error('端口 %d 无法监听: %s', cfg['port'], e)
        cap.release()
        return 2

    threads = [
        threading.Thread(target=capture_loop, args=(state, cap, cfg),
                         name='capture'),
        threading.Thread(target=infer_loop,
                         args=(state, detector, tracker, cfg), name='infer'),
        threading.Thread(target=save_loop, args=(state, cfg), name='save'),
    ]
    if not cfg['no_stream']:
        threads.append(threading.Thread(target=encode_loop,
                                        args=(state, cfg), name='encode'))
    for t in threads:
        t.daemon = True
        t.start()

    def _on_signal(signum, frame):
        LOG.info('收到信号 %d，准备退出', signum)
        state.stop.set()
        with state.cond:
            state.cond.notify_all()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    _sd_notify('READY=1')
    LOG.info('服务已启动: session=%s', session)
    LOG.info('页面 http://<TX2-IP>:%d/  '
             '/latest /observations /stats /healthz', cfg['port'])
    LOG.info('存图目录: %s', save_dir)

    last_check = time.monotonic()
    last_obs_seq = state.obs_seq
    try:
        while not state.stop.is_set():
            server.handle_request()
            now = time.monotonic()
            if now - last_check >= 5.0:
                progressed = state.obs_seq > last_obs_seq
                last_obs_seq = state.obs_seq
                last_check = now
                # 推理停滞且摄像头正常 -> 不发心跳，交给 systemd 重启
                if progressed or not state.camera_connected:
                    _sd_notify('WATCHDOG=1')
    finally:
        state.stop.set()
        with state.cond:
            state.cond.notify_all()
        try:
            state.save_q.put_nowait(None)
        except Exception:
            pass
        server.server_close()
        _sd_notify('STOPPING=1')
        for t in threads:
            t.join(timeout=2.0)
        LOG.info('已退出')
    return state.exit_code


if __name__ == '__main__':
    sys.exit(main())
