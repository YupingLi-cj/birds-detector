#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HTTP 层：只读观测 + MJPEG + 存图。

路由与行为见 docs/service.md §4、docs/api.md。
Python 3.6：http.server.ThreadingHTTPServer 不存在（3.7+），沿用自定义类。
"""

import glob
import json
import logging
import os
import queue
import socketserver
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from service.state import SaveTask

LOG = logging.getLogger('service.web')

MIN_FREE_GB = 1.0
SAVE_QUEUE_SIZE = 8
STALE_MS = 3000.0
SSE_PING_S = 15.0

INDEX_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#111111">
<title>bird detector</title>
<style>
  html, body { margin: 0; height: 100%; background: #111; overflow: hidden;
               -webkit-user-select: none; user-select: none; }
  body { display: flex; flex-direction: column; color: #eee;
         font-family: monospace; }
  #hud { flex: 0 0 auto; padding: 6px 56px 6px 10px; background: #000;
         overflow: hidden; }
  #hud1 { font-size: 13px; color: #9ad; line-height: 1.4;
          white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #hud1.err { color: #ff7b7b; }
  #hud2 { font-size: 11px; color: #789; line-height: 1.4; margin-top: 1px;
          white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #wrap { flex: 1 1 auto; min-height: 0; display: flex;
          align-items: center; justify-content: center; }
  #wrap img { display: block; width: 100%; height: 100%;
              object-fit: contain; }
  #nostream { display: none; flex: 1 1 auto; align-items: center;
              justify-content: center; color: #888; font-size: 16px; }
  #list { flex: 0 0 auto; height: 87px; box-sizing: border-box;
          overflow-y: auto; padding: 0 10px; }
  .row { display: flex; align-items: center; gap: 8px; height: 29px;
         box-sizing: border-box; border-bottom: 1px solid #222;
         font-size: 14px; }
  .row .id { color: #9ad; width: 3em; }
  .row .cls { width: 5em; }
  .row .conf { width: 4em; text-align: right; }
  .row .age { flex: 1; text-align: right; color: #8a8; }
  .row.lost { opacity: .45; }
  .empty { color: #666; height: 29px; line-height: 29px; font-size: 14px; }
  footer { flex: 0 0 auto;
           padding: 8px 12px calc(8px + env(safe-area-inset-bottom)); }
  #cap { display: block; width: 100%; min-height: 64px; border: 0;
         border-radius: 12px; background: #2ecc71; color: #06381a;
         font-size: 20px; font-weight: 600;
         touch-action: manipulation; -webkit-tap-highlight-color: transparent; }
  #cap:disabled { background: #555; color: #aaa; }
  #toast { position: fixed; left: 50%;
           bottom: calc(96px + env(safe-area-inset-bottom));
           transform: translateX(-50%); max-width: 88vw; padding: 10px 16px;
           border-radius: 8px; background: rgba(0,0,0,.88); color: #eee;
           font: 14px monospace; opacity: 0; transition: opacity .2s;
           pointer-events: none; word-break: break-all; }
  #toast.show { opacity: 1; }
  #stats { position: fixed; right: 10px; top: 6px; font: 12px monospace;
           color: #666; text-decoration: none; }
</style>
</head>
<body>
<div id="hud">
  <div id="hud1">连接中…</div>
  <div id="hud2">cam — · — · conf —</div>
</div>
<div id="wrap"><img id="stream" src="/stream" alt="stream"></div>
<div id="nostream">流已关闭（no_stream）</div>
<div id="list"><div class="empty">等待观测…</div></div>
<footer><button id="cap">📷 保存原图</button></footer>
<div id="toast"></div>
<a id="stats" href="/stats" target="_blank">stats</a>
<script>
(function () {
  var hud1 = document.getElementById('hud1');
  var hud2 = document.getElementById('hud2');
  var list = document.getElementById('list');
  var img = document.getElementById('stream');
  var wrap = document.getElementById('wrap');
  var nostream = document.getElementById('nostream');
  var btn = document.getElementById('cap');
  var toast = document.getElementById('toast');
  var timer = null;
  var noStream = false;

  var rows = {};          // track_id -> 行元素，增量更新，避免滚动位置重置
  var emptyEl = document.querySelector('#list .empty');

  function makeRow() {
    var el = document.createElement('div');
    el.className = 'row';
    var r = {el: el};
    var names = ['id', 'cls', 'conf', 'age'];
    var i;
    for (i = 0; i < names.length; i++) {
      r[names[i]] = document.createElement('span');
      r[names[i]].className = names[i];
      el.appendChild(r[names[i]]);
    }
    return r;
  }

  function clearRows() {
    var ids = Object.keys(rows);
    var i;
    for (i = 0; i < ids.length; i++) {
      list.removeChild(rows[ids[i]].el);
    }
    rows = {};
  }

  function renderList(obs) {
    var tracks = obs.tracks || [];
    var i, t, r, lost, conf;
    if (!tracks.length) {
      clearRows();
      if (!emptyEl) {
        emptyEl = document.createElement('div');
        emptyEl.className = 'empty';
      }
      emptyEl.textContent = '画面中暂无鸟';
      if (emptyEl.parentNode !== list) {
        list.appendChild(emptyEl);
      }
      return;
    }
    if (emptyEl && emptyEl.parentNode === list) {
      list.removeChild(emptyEl);
    }

    var confMap = {};
    var d;
    for (i = 0; i < obs.detections.length; i++) {
      d = obs.detections[i];
      confMap[d.track_id] = d.conf;
    }
    tracks = tracks.slice(0).sort(function (a, b) {
      return a.track_id - b.track_id;
    });
    var seen = {};
    for (i = 0; i < tracks.length; i++) {
      t = tracks[i];
      seen[t.track_id] = true;
      r = rows[t.track_id];
      if (!r) {
        r = makeRow();
        rows[t.track_id] = r;
      }
      lost = t.lost_s > 0;
      conf = confMap[t.track_id];
      r.el.className = 'row' + (lost ? ' lost' : '');
      r.id.textContent = '#' + t.track_id;
      r.cls.textContent = t.cls;
      r.conf.textContent = conf === undefined ? ''
        : (conf * 100).toFixed(0) + '%';
      r.age.textContent = lost ? '-' + t.lost_s.toFixed(1) + 's'
                               : t.age_s.toFixed(1) + 's';
      if (list.children[i] !== r.el) {
        list.insertBefore(r.el, list.children[i] || null);
      }
    }
    var ids = Object.keys(rows);
    for (i = 0; i < ids.length; i++) {
      if (!seen[ids[i]]) {
        list.removeChild(rows[ids[i]].el);
        delete rows[ids[i]];
      }
    }
  }

  function render(obs) {
    hud1.className = '';
    hud1.textContent = obs.fps.toFixed(1) + 'fps · ' +
      obs.infer_ms.toFixed(0) + 'ms · ' + obs.count + '只 · ' +
      obs.latency_ms.toFixed(0) + 'ms';
    renderList(obs);
  }

  function show(text, ok) {
    toast.textContent = text;
    toast.style.color = ok ? '#7ef29b' : '#ff9b9b';
    toast.classList.add('show');
    clearTimeout(timer);
    timer = setTimeout(function () { toast.classList.remove('show'); }, 2200);
  }

  function refreshStats() {
    fetch('/stats', {cache: 'no-store'})
      .then(function (r) { return r.json(); })
      .then(function (s) {
        noStream = !!(s.service && s.service.no_stream);
        if (noStream) {
          wrap.style.display = 'none';
          nostream.style.display = 'flex';
        }
        var cam = s.pipeline && typeof s.pipeline.cam_fps === 'number'
          ? s.pipeline.cam_fps : null;
        var c = s.camera || {};
        var size = c.width && c.height ? c.width + '×' + c.height : '—';
        var conf = s.service && typeof s.service.conf === 'number'
          ? s.service.conf : null;
        hud2.textContent = 'cam ' +
          (cam === null ? '—' : cam.toFixed(1) + 'fps') + ' · ' +
          size + ' · conf ' + (conf === null ? '—' : conf.toFixed(2));
      })
      .catch(function () {});
  }

  refreshStats();
  setInterval(refreshStats, 5000);

  fetch('/latest', {cache: 'no-store'})
    .then(function (r) { return r.json(); })
    .then(function (obs) {
      if (obs && typeof obs.fps === 'number') { render(obs); }
    })
    .catch(function () {});

  var es = new EventSource('/observations');
  es.addEventListener('observation', function (ev) {
    try { render(JSON.parse(ev.data)); } catch (e) {}
  });
  es.onopen = function () {
    hud1.className = '';
    hud1.textContent = '已连接，等待观测…';
  };
  es.onerror = function () {
    hud1.className = 'err';
    hud1.textContent = '观测断开，重连中…';
  };

  img.onerror = function () {
    if (noStream) { return; }
    setTimeout(function () { img.src = '/stream?t=' + Date.now(); }, 3000);
  };

  function save() {
    var label = btn.textContent;
    btn.disabled = true;
    btn.textContent = '保存中…';
    var ctl = null;
    try { ctl = new AbortController(); } catch (e) {}
    var tid = setTimeout(function () { if (ctl) { ctl.abort(); } }, 4000);
    fetch('/capture', {method: 'POST', cache: 'no-store',
                       headers: {'X-Requested-With': 'fetch'},
                       signal: ctl ? ctl.signal : undefined})
      .then(function (r) {
        return r.json().then(function (j) { return [r.status, j]; });
      })
      .then(function (res) {
        var code = res[0], j = res[1];
        if (!j || j.ok !== true) {
          show('✗ ' + ((j && j.error) || ('HTTP ' + code)), false);
        } else if (j.duplicate) {
          show('＝ 同一帧已存 ' + j.file, true);
        } else if (j.pending) {
          show('… 写入中 ' + j.file, true);
        } else {
          show('✓ 已存 ' + j.file, true);
        }
      })
      .catch(function (err) {
        show('✗ ' + (err && err.name === 'AbortError' ? '请求超时' : '网络错误'),
             false);
      })
      .then(function () {
        clearTimeout(tid);
        btn.disabled = false;
        btn.textContent = label;
      });
  }

  btn.addEventListener('click', save);
})();
</script>
</body>
</html>
"""


def free_gb(path):
    """path 或其最近存在祖先所在文件系统的可用空间（GB），失败 -1。"""
    probe = path
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            return -1.0
        probe = parent
    try:
        st = os.statvfs(probe)
        return st.f_bavail * st.f_frsize / float(1024 ** 3)
    except OSError:
        return -1.0


def _pct(values, p):
    if not values:
        return None
    vs = sorted(values)
    idx = int(round((len(vs) - 1) * p))
    return vs[idx]


def _read_rss_mb():
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except (IOError, OSError, ValueError):
        pass
    return None


def _read_load1():
    try:
        with open('/proc/loadavg') as f:
            return float(f.read().split()[0])
    except (IOError, OSError, ValueError):
        return None


def _read_temp_c():
    best = None
    for d in glob.glob('/sys/class/thermal/thermal_zone*'):
        try:
            with open(os.path.join(d, 'type')) as f:
                typ = f.read().strip().lower()
            with open(os.path.join(d, 'temp')) as f:
                val = int(f.read().strip()) / 1000.0
        except (IOError, OSError, ValueError):
            continue
        if 'cpu' in typ:
            return val
        if best is None or val > best:
            best = val
    return best


class ServiceHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    state = None
    cfg = None
    info = None

    def log_message(self, fmt, *args):
        pass

    # ------------------------------------------------------------------
    def do_GET(self):
        path = self.path.split('?', 1)[0]
        try:
            if path == '/':
                self._send_body(INDEX_HTML.encode('utf-8'),
                                'text/html; charset=utf-8')
            elif path == '/stream':
                self._stream()
            elif path == '/latest':
                self._latest()
            elif path == '/observations':
                self._sse()
            elif path == '/stats':
                self._stats()
            elif path == '/healthz':
                self._healthz()
            elif path == '/capture':
                self.send_error(405)
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        path = self.path.split('?', 1)[0]
        try:
            if path == '/capture':
                self._capture()
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ------------------------------------------------------------------
    def _send_body(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self._send_body(body, 'application/json; charset=utf-8', code=code)

    # ------------------------------------------------------------------
    def _stream(self):
        if self.cfg['no_stream']:
            self.send_error(503, 'stream disabled')
            return
        state = self.state
        self.send_response(200)
        self.send_header('Content-Type',
                         'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control',
                         'no-cache, no-store, must-revalidate')
        self.end_headers()
        state.client_open('mjpeg')
        last = -1
        try:
            while not state.stop.is_set():
                with state.cond:
                    if state.jpeg_seq == last:
                        state.cond.wait(timeout=1.0)
                    jpeg = state.jpeg
                    seq = state.jpeg_seq
                if jpeg is None or seq == last:
                    continue
                last = seq
                self.wfile.write(b'--frame\r\n')
                self.wfile.write(b'Content-Type: image/jpeg\r\n')
                self.wfile.write(
                    ('Content-Length: %d\r\n\r\n' % len(jpeg)).encode('ascii'))
                self.wfile.write(jpeg)
                self.wfile.write(b'\r\n')
                self.wfile.flush()
        finally:
            state.client_close('mjpeg')

    def _sse(self):
        state = self.state
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control',
                         'no-cache, no-store, must-revalidate')
        self.send_header('Connection', 'close')
        self.end_headers()
        state.client_open('sse')
        last = -1
        last_send = time.monotonic()
        try:
            while not state.stop.is_set():
                with state.cond:
                    if state.obs_seq == last:
                        state.cond.wait(timeout=1.0)
                    obs = state.latest_obs
                    seq = state.obs_seq
                if obs is None:
                    continue
                if seq != last:
                    data = json.dumps(obs, ensure_ascii=False,
                                      separators=(',', ':'))
                    chunk = ('event: observation\nid: %d\ndata: %s\n\n'
                             % (seq, data))
                    self.wfile.write(chunk.encode('utf-8'))
                    self.wfile.flush()
                    last = seq
                    last_send = time.monotonic()
                elif time.monotonic() - last_send >= SSE_PING_S:
                    self.wfile.write(b': ping\n\n')
                    self.wfile.flush()
                    last_send = time.monotonic()
        finally:
            state.client_close('sse')

    # ------------------------------------------------------------------
    def _latest(self):
        obs, obs_mono = self.state.get_latest()
        if obs is None:
            self._send_json(503, {'error': 'no_observation'})
            return
        age_ms = (time.monotonic() - obs_mono) * 1000.0
        if age_ms > STALE_MS:
            self._send_json(503, {'error': 'stale',
                                  'age_ms': round(age_ms, 0)})
            return
        body = json.dumps(obs, ensure_ascii=False).encode('utf-8')
        self._send_body(body, 'application/json; charset=utf-8')

    def _healthz(self):
        state = self.state
        if not state.camera_connected:
            self._send_json(503, {'ok': False, 'reason': 'camera_lost'})
            return
        obs, obs_mono = state.get_latest()
        if obs is None:
            self._send_json(503, {'ok': False, 'reason': 'infer_stalled',
                                  'age_ms': None})
            return
        age_ms = (time.monotonic() - obs_mono) * 1000.0
        if age_ms > STALE_MS:
            self._send_json(503, {'ok': False, 'reason': 'infer_stalled',
                                  'age_ms': round(age_ms, 0)})
            return
        self._send_json(200, {'ok': True})

    def _stats(self):
        state = self.state
        now = time.monotonic()
        frame, _, _, frame_mono = state.get_frame()
        obs, _ = state.get_latest()

        infer_hist = list(state.infer_ms_hist)
        latency_hist = list(state.latency_ms_hist)

        service = {
            'version': self.info.get('version'),
            'session': state.session,
            'engine': self.info.get('engine'),
            'input_size': self.info.get('input_size'),
            'classes': self.info.get('classes'),
            'conf': self.cfg['conf'],
            'no_stream': bool(self.cfg['no_stream']),
            'clock_ok': time.localtime().tm_year >= 2025,
            'uptime_s': round(now - state.started_mono, 1),
        }
        pipeline = {
            'cam_fps': round(state.cam_fps, 1),
            'infer_fps': round(state.infer_fps, 1),
            'infer_ms_avg': round(sum(infer_hist) / len(infer_hist), 1)
                            if infer_hist else None,
            'infer_ms_p95': round(_pct(infer_hist, 0.95), 1)
                            if infer_hist else None,
            'infer_ms_max': round(max(infer_hist), 1) if infer_hist else None,
            'latency_ms_avg': round(sum(latency_hist) / len(latency_hist), 1)
                              if latency_hist else None,
            'frames_in': state.frames_in,
            'frames_inferred': state.frames_inferred,
            'detections_total': state.detections_total,
            'tracks_total': state.tracks_total,
            'saves_total': state.saves_total,
        }
        camera = {
            'connected': bool(state.camera_connected),
            'width': int(frame.shape[1]) if frame is not None else None,
            'height': int(frame.shape[0]) if frame is not None else None,
            'last_frame_age_ms': round((now - frame_mono) * 1000.0, 0)
                                 if frame is not None else None,
        }
        system = {
            'rss_mb': _read_rss_mb(),
            'disk_free_gb': round(free_gb(state.save_dir), 2),
            'temp_c': _read_temp_c(),
            'load1': _read_load1(),
        }
        with state.clients_lock:
            clients = {'sse': state.clients_sse,
                       'mjpeg': state.clients_mjpeg}
        self._send_json(200, {
            'service': service,
            'pipeline': pipeline,
            'camera': camera,
            'system': system,
            'clients': clients,
        })

    # ------------------------------------------------------------------
    def _capture(self):
        state = self.state
        if self.headers.get('X-Requested-With') != 'fetch':
            self._send_json(403, {'ok': False,
                                  'error': 'missing X-Requested-With'})
            return
        if self.cfg['no_stream']:
            self._send_json(503, {'ok': False, 'error': 'stream disabled'})
            return
        if state.stop.is_set():
            self._send_json(503, {'ok': False, 'error': 'stopping'})
            return

        with state.cond:
            frame = state.raw_full
            seq = state.raw_full_seq
        if frame is None:
            self._send_json(503, {'ok': False, 'error': 'no frame'})
            return

        free = free_gb(state.save_dir)
        if 0 <= free < MIN_FREE_GB:
            self._send_json(507, {'ok': False,
                                  'error': 'free %.2fGB < %.1fGB'
                                           % (free, MIN_FREE_GB)})
            return

        duplicate = False
        filename = ''
        err = None
        with state.save_lock:
            if seq == state.last_frame_seq:
                duplicate = True
                filename = state.last_file
            else:
                try:
                    os.makedirs(state.save_dir, exist_ok=True)
                except OSError as e:
                    err = 'mkdir: %s' % e
                if err is None:
                    n = state.next_seq + 1
                    filename = '%s_%04d.jpg' % (state.session, n)
                    while os.path.exists(
                            os.path.join(state.save_dir, filename)):
                        n += 1
                        filename = '%s_%04d.jpg' % (state.session, n)
                    state.next_seq = n
                    state.last_frame_seq = seq   # 先认领防并发重复

        if duplicate:
            self._send_json(200, {'ok': True, 'duplicate': True,
                                  'file': filename})
            return
        if err is not None:
            self._send_json(500, {'ok': False, 'error': err})
            return

        task = SaveTask(frame, os.path.join(state.save_dir, filename),
                        filename, seq)
        try:
            state.save_q.put_nowait(task)
        except queue.Full:
            with state.save_lock:
                if state.last_frame_seq == seq:
                    state.last_frame_seq = -1
            self._send_json(429, {'ok': False, 'error': 'busy'})
            return

        if not task.done.wait(2.0):
            self._send_json(202, {'ok': True, 'pending': True,
                                  'file': filename})
            return
        if task.error:
            self._send_json(500, {'ok': False, 'error': task.error,
                                  'file': filename})
            return

        self._send_json(200, {'ok': True, 'file': filename,
                              'bytes': os.path.getsize(task.path)})


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(cfg, state, info):
    """创建 HTTP server；bind/port 来自 cfg，测试可用 port=0。"""
    class _Handler(ServiceHandler):
        pass

    _Handler.state = state
    _Handler.cfg = cfg
    _Handler.info = info
    server = ThreadingHTTPServer((cfg['bind'], cfg['port']), _Handler)
    server.timeout = 0.5
    return server
