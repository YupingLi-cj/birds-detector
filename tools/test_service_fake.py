#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""假帧集成测试：不依赖摄像头 / TensorRT / engine。

覆盖 docs/service.md §9.1、§9.2 的离线部分。

用法:
    python3 tools/test_service_fake.py
"""

import json
import os
import queue
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import cv2                                   # noqa: E402
import numpy as np                           # noqa: E402

from service import config, pipeline, state, tracker, web   # noqa: E402

CLASSES = ['green', 'blue', 'mixed']


def _make_obs(**over):
    obs = {
        'schema': 1,
        'session': 'day_20261201_000000',
        'ts': time.time(),
        'frame_id': 1,
        'infer_seq': 0,
        'latency_ms': 12.3,
        'infer_ms': 9.9,
        'fps': 10.0,
        'count': 1,
        'detections': [{
            'track_id': 1, 'cls_id': 0, 'cls': 'green', 'conf': 0.9,
            'box': [10.0, 20.0, 110.0, 220.0],
        }],
        'tracks': [{
            'track_id': 1, 'cls_id': 0, 'cls': 'green',
            'box': [10.0, 20.0, 110.0, 220.0],
            'age_s': 1.0, 'hits': 10, 'lost_s': 0.0,
        }],
    }
    obs.update(over)
    return obs


def _get(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(url, headers=None, timeout=3):
    req = urllib.request.Request(url, data=b'', method='POST')
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class Env(object):
    """临时目录 + 真实 HTTP server + save 线程。"""

    def __init__(self, no_stream=False):
        self.tmp = tempfile.mkdtemp(prefix='birdtest_')
        self.cfg = config.default_config()
        self.cfg['bind'] = '127.0.0.1'
        self.cfg['port'] = 0
        self.cfg['out_dir'] = self.tmp
        self.cfg['no_stream'] = no_stream
        self.cfg['save_jpeg_quality'] = 95
        self.state = state.State('day_20261201_000000',
                                 os.path.join(self.tmp,
                                              'day_20261201_000000'))
        self.frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.info = {
            'version': 'test',
            'engine': 'fake.engine',
            'input_size': 640,
            'classes': CLASSES,
        }
        self.server = web.make_server(self.cfg, self.state, self.info)
        self.port = self.server.server_address[1]
        self.server_t = threading.Thread(
            target=self.server.serve_forever,
            kwargs={'poll_interval': 0.05})
        self.server_t.daemon = True
        self.server_t.start()
        self.save_t = threading.Thread(
            target=pipeline.save_loop, args=(self.state, self.cfg))
        self.save_t.daemon = True
        self.save_t.start()

    def publish(self, **over):
        obs = _make_obs(**over)
        self.state.publish_frame(self.frame, time.monotonic(), time.time())
        self.state.publish_observation(obs, self.frame)
        self.state.publish_jpeg(b'\xff\xd8\xff\xd9', self.frame,
                                self.state.obs_seq)

    def url(self, path):
        return 'http://127.0.0.1:%d%s' % (self.port, path)

    def close(self):
        self.state.stop.set()
        with self.state.cond:
            self.state.cond.notify_all()
        try:
            self.state.save_q.put_nowait(None)
        except Exception:
            pass
        self.server.shutdown()
        self.server.server_close()
        self.save_t.join(timeout=2.0)
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestTracker(unittest.TestCase):

    def setUp(self):
        self.t = tracker.Tracker(CLASSES, iou_th=0.3, lost_s=1.5)

    @staticmethod
    def det(cls=0, box=(0, 0, 100, 100), conf=0.9):
        return {'cls': cls, 'name': CLASSES[cls], 'conf': conf,
                'box': list(box)}

    def test_same_box_keeps_id(self):
        d1, _ = self.t.update([self.det()], 0.0)
        d2, t2 = self.t.update([self.det()], 0.1)
        self.assertEqual(d1[0]['track_id'], d2[0]['track_id'])
        self.assertEqual(t2[0]['hits'], 2)

    def test_lost_kept_then_closed(self):
        self.t.update([self.det()], 0.0)
        _, tr = self.t.update([], 1.0)
        self.assertEqual(len(tr), 1)
        self.assertGreater(tr[0]['lost_s'], 0.0)
        _, tr = self.t.update([], 2.0)
        self.assertEqual(len(tr), 0)

    def test_new_id_not_reused(self):
        d1, _ = self.t.update([self.det()], 0.0)
        first = d1[0]['track_id']
        self.t.update([], 5.0)
        d2, _ = self.t.update([self.det(box=(0, 0, 80, 80))], 5.1)
        self.assertNotEqual(d2[0]['track_id'], first)
        self.assertGreater(d2[0]['track_id'], first)

    def test_class_change_new_track(self):
        d1, _ = self.t.update([self.det(0)], 0.0)
        d2, tr = self.t.update([self.det(1)], 0.1)
        self.assertNotEqual(d1[0]['track_id'], d2[0]['track_id'])
        self.assertEqual(len(tr), 2)   # 旧 track 未超时

    def test_two_same_class(self):
        dets = [self.det(0, (0, 0, 100, 100)),
                self.det(0, (200, 200, 300, 300))]
        d, _ = self.t.update(dets, 0.0)
        self.assertEqual(len(set(x['track_id'] for x in d)), 2)

    def test_greedy_one_to_one(self):
        self.t.update([self.det()], 0.0)
        d, tr = self.t.update([self.det(), self.det(box=(80, 80, 180, 180))],
                              0.1)
        self.assertEqual(len(d), 2)
        self.assertEqual(len(tr), 2)
        self.assertNotEqual(d[0]['track_id'], d[1]['track_id'])


class TestConfig(unittest.TestCase):

    def test_defaults(self):
        c = config.default_config()
        self.assertEqual(c['infer_fps'], 10.0)
        self.assertTrue(os.path.isabs(c['engine_path']))
        self.assertTrue(os.path.isabs(c['out_dir']))
        self.assertFalse(c['no_stream'])

    def test_bad_conf(self):
        with self.assertRaises(ValueError):
            config.load_config(None, {'conf': 1.5})

    def test_bad_period(self):
        with self.assertRaises(ValueError):
            config.load_config(None, {'period': 'noon'})

    def test_cli_override(self):
        c = config.load_config(None, {'conf': 0.7, 'infer_fps': 8})
        self.assertEqual(c['conf'], 0.7)
        self.assertEqual(c['infer_fps'], 8.0)

    def test_unknown_field(self):
        f = tempfile.NamedTemporaryFile(mode='w', suffix='.json',
                                        delete=False)
        try:
            f.write(json.dumps({'nope': 1}))
            f.close()
            with self.assertRaises(ValueError):
                config.load_config(f.name)
        finally:
            os.unlink(f.name)

    def test_json_file(self):
        f = tempfile.NamedTemporaryFile(mode='w', suffix='.json',
                                        delete=False)
        try:
            f.write(json.dumps({'conf': 0.6, 'no_stream': True}))
            f.close()
            c = config.load_config(f.name)
            self.assertEqual(c['conf'], 0.6)
            self.assertTrue(c['no_stream'])
        finally:
            os.unlink(f.name)


class TestState(unittest.TestCase):

    def test_ring_capacity(self):
        st = state.State('s', '/tmp/unused', ring_size=3)
        for i in range(5):
            st.publish_observation(_make_obs(count=i), None)
        self.assertEqual(len(st.ring), 3)
        self.assertEqual(st.ring[-1][1], 4)

    def test_obs_seq_monotonic(self):
        st = state.State('s', '/tmp/unused')
        st.publish_observation(_make_obs(), None)
        st.publish_observation(_make_obs(), None)
        self.assertEqual(st.obs_seq, 2)
        obs, _ = st.get_latest()
        self.assertEqual(obs['infer_seq'], 2)


class TestHttp(unittest.TestCase):

    def setUp(self):
        self.env = Env()

    def tearDown(self):
        self.env.close()

    def test_index(self):
        code, body = _get(self.env.url('/'))
        self.assertEqual(code, 200)
        text = body.decode('utf-8')
        for token in ('viewport', 'id="cap"', 'EventSource',
                      'X-Requested-With', '保存原图', 'id="hud2"',
                      'setInterval', 'renderList'):
            self.assertIn(token, text)

    def test_latest_no_observation(self):
        code, body = _get(self.env.url('/latest'))
        self.assertEqual(code, 503)
        self.assertEqual(json.loads(body)['error'], 'no_observation')

    def test_latest_ok(self):
        self.env.publish()
        code, body = _get(self.env.url('/latest'))
        self.assertEqual(code, 200)
        obs = json.loads(body)
        self.assertEqual(obs['schema'], 1)
        self.assertEqual(obs['count'], 1)
        self.assertEqual(obs['infer_seq'], 1)
        self.assertEqual(obs['detections'][0]['track_id'], 1)

    def test_latest_stale(self):
        self.env.publish()
        with self.env.state.cond:
            self.env.state.last_obs_mono -= 10.0
        code, body = _get(self.env.url('/latest'))
        self.assertEqual(code, 503)
        self.assertEqual(json.loads(body)['error'], 'stale')

    def test_healthz_ok(self):
        self.env.publish()
        code, body = _get(self.env.url('/healthz'))
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body)['ok'])

    def test_healthz_camera_lost(self):
        self.env.publish()
        self.env.state.mark_camera(False)
        code, body = _get(self.env.url('/healthz'))
        self.assertEqual(code, 503)
        self.assertEqual(json.loads(body)['reason'], 'camera_lost')

    def test_stats(self):
        self.env.publish()
        code, body = _get(self.env.url('/stats'))
        self.assertEqual(code, 200)
        s = json.loads(body)
        for key in ('service', 'pipeline', 'camera', 'system', 'clients'):
            self.assertIn(key, s)
        self.assertFalse(s['service']['no_stream'])
        self.assertIn('clock_ok', s['service'])
        self.assertEqual(s['service']['conf'], 0.5)
        self.assertEqual(s['camera']['width'], 1920)
        self.assertEqual(s['camera']['height'], 1080)
        self.assertEqual(s['pipeline']['frames_inferred'], 1)

    def test_capture_ok(self):
        self.env.publish()
        code, body = _post(self.env.url('/capture'),
                           {'X-Requested-With': 'fetch'})
        self.assertEqual(code, 200)
        j = json.loads(body)
        self.assertTrue(j['ok'])
        path = os.path.join(self.env.state.save_dir, j['file'])
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(cv2.imread(path).shape, (1080, 1920, 3))

    def test_capture_csrf(self):
        self.env.publish()
        code, body = _post(self.env.url('/capture'))
        self.assertEqual(code, 403)

    def test_capture_no_frame(self):
        code, body = _post(self.env.url('/capture'),
                           {'X-Requested-With': 'fetch'})
        self.assertEqual(code, 503)
        self.assertEqual(json.loads(body)['error'], 'no frame')

    def test_capture_duplicate(self):
        self.env.publish()
        code1, _ = _post(self.env.url('/capture'),
                         {'X-Requested-With': 'fetch'})
        code2, body = _post(self.env.url('/capture'),
                            {'X-Requested-With': 'fetch'})
        self.assertEqual((code1, code2), (200, 200))
        self.assertTrue(json.loads(body)['duplicate'])

    def test_capture_disk_low(self):
        self.env.publish()
        with mock.patch.object(web, 'free_gb', return_value=0.4):
            code, body = _post(self.env.url('/capture'),
                               {'X-Requested-With': 'fetch'})
        self.assertEqual(code, 507)

    def test_capture_busy(self):
        self.env.publish()
        with mock.patch.object(self.env.state.save_q, 'put_nowait',
                               side_effect=queue.Full):
            code, body = _post(self.env.url('/capture'),
                               {'X-Requested-With': 'fetch'})
        self.assertEqual(code, 429)

    def test_capture_imwrite_fail(self):
        self.env.publish()
        with mock.patch.object(cv2, 'imwrite', return_value=False):
            code, body = _post(self.env.url('/capture'),
                               {'X-Requested-With': 'fetch'})
        self.assertEqual(code, 500)

    def test_get_capture_405(self):
        code, _ = _get(self.env.url('/capture'))
        self.assertEqual(code, 405)

    def test_sse(self):
        self.env.publish()
        r = urllib.request.urlopen(self.env.url('/observations'), timeout=3)
        lines = []
        try:
            for _ in range(4):
                line = r.readline()
                if not line:
                    break
                lines.append(line.decode('utf-8'))
        finally:
            r.close()
        text = ''.join(lines)
        self.assertIn('event: observation', text)
        self.assertIn('data:', text)
        self.assertIn('"schema":1', text)


class TestEncode(unittest.TestCase):
    """MJPEG 编码：保留检测框，不再叠加 HUD 黑条。"""

    def test_detections_without_hud(self):
        tmp = tempfile.mkdtemp(prefix='birdtest_')
        st = state.State('day_20261201_000000',
                         os.path.join(tmp, 'day_20261201_000000'))
        cfg = config.default_config()
        cfg['stream_width'] = 960
        cfg['jpeg_quality'] = 80
        frame = np.full((1080, 1920, 3), 128, dtype=np.uint8)
        st.publish_frame(frame, time.monotonic(), time.time())
        st.publish_observation(_make_obs(), frame)
        t = threading.Thread(target=pipeline.encode_loop, args=(st, cfg))
        t.daemon = True
        t.start()
        jpeg = None
        try:
            deadline = time.time() + 3.0
            while time.time() < deadline:
                with st.cond:
                    if st.jpeg_seq > 0:
                        jpeg = st.jpeg
                        break
                    st.cond.wait(timeout=0.1)
            self.assertIsNotNone(jpeg)
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8),
                               cv2.IMREAD_COLOR)
            self.assertEqual(img.shape, (540, 960, 3))

            # 顶部 52px 不再被黑条覆盖（灰底编码后仍接近 128）
            for c in range(3):
                self.assertLess(abs(int(img[2, 2, c]) - 128), 12)

            # 检测框仍被绘制：原图 (10,20) 缩放到 (5,10)，类色绿色
            self.assertGreater(int(img[10, 5, 1]), 140)
            self.assertLess(int(img[10, 5, 0]), 110)
        finally:
            st.stop.set()
            with st.cond:
                st.cond.notify_all()
            t.join(timeout=2.0)
            shutil.rmtree(tmp, ignore_errors=True)


class TestNoStream(unittest.TestCase):

    def setUp(self):
        self.env = Env(no_stream=True)

    def tearDown(self):
        self.env.close()

    def test_stream_503(self):
        code, _ = _get(self.env.url('/stream'))
        self.assertEqual(code, 503)

    def test_capture_503(self):
        self.env.publish()
        code, body = _post(self.env.url('/capture'),
                           {'X-Requested-With': 'fetch'})
        self.assertEqual(code, 503)
        self.assertEqual(json.loads(body)['error'], 'stream disabled')

    def test_stats_flag(self):
        code, body = _get(self.env.url('/stats'))
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body)['service']['no_stream'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
