# 检测服务 · 下游接口契约

- 版本：v1.1（对应观测 `schema = 1`；v1.1 仅新增 `/stats` 字段，兼容）
- 日期：2026-12-01
- 服务实现：[`service.md`](service.md)
- 适用对象：同机喂食器进程、局域网调试脚本、手机页面

## 1 通用约定

| 项 | 约定 |
|---|---|
| 基础地址 | 同机 `http://127.0.0.1:8080`；局域网 `http://<TX2-IP>:8080` |
| 编码 | UTF-8 JSON；响应头 `Content-Type: application/json; charset=utf-8` |
| 鉴权 | 无。局域网内只读接口 + 存图接口全部开放；服务启停走 SSH + systemd |
| CORS | 不开。浏览器页面与 API 同源；非浏览器客户端不受影响 |
| 缓存 | 所有接口 `Cache-Control: no-store`（流为 `no-cache`） |
| 错误格式 | 非 2xx 返回 `{"error": "<code>"}` 或 `{"ok":false,"error":"<reason>"}`，见各接口 |
| 时间 | `ts` 为 epoch 秒（float）；TX2 无 RTC，**客户端应容忍时间跳变** |

## 2 `GET /latest` —— 拉取最新观测

成功：`200`，返回观测对象（§6）。响应体是裸 JSON，没有 `ok` 信封。

失败：

| HTTP | 响应 | 含义 |
|---|---|---|
| 503 | `{"error":"no_observation"}` | 服务刚启动，尚无观测 |
| 503 | `{"error":"stale","age_ms":4200}` | 最近观测距今 >3s（摄像头断线或推理停滞） |

**下游必须处理 503**，不能假设永远 200。轮询间隔建议 100ms（与 10 FPS 对齐）；不需要更密，服务端不会产生更快的观测。

## 3 `GET /observations` —— SSE 推送

`Content-Type: text/event-stream`，每帧一条：

```
event: observation
id: 1207
data: {"schema":1,"session":"day_20261201_153000",...}

```

| 项 | 约定 |
|---|---|
| 事件名 | `observation`（浏览器用 `addEventListener('observation', ...)`，不是 `onmessage`） |
| `id` | `infer_seq`，单调递增，仅供客户端检测跳号 |
| 心跳 | 每 15s 无数据发注释行 `: ping`，客户端解析器会自动忽略 |
| 断线 | 服务端**不补发**断线期间的观测；重连从当前最新开始 |
| `Last-Event-ID` | 服务端忽略。客户端不要依赖续传 |
| 背压 | 服务端只保留最新观测；慢客户端醒来只会拿到最新一条，中间帧丢弃 |

SSE 适合"实时消费、允许丢中间帧"的下游；需要一条不漏就用 `/latest` 自己轮询并检查 `infer_seq` 连续性（同样无法补历史）。

## 4 `POST /capture` —— 保存当前画面原图

请求头必须带 `X-Requested-With: fetch`，否则 `403`（防跨站表单误触发）。

| HTTP | 响应 | 含义 |
|---|---|---|
| 200 | `{"ok":true,"file":"day_..._0007.jpg","bytes":523141}` | 已写盘 |
| 200 | `{"ok":true,"duplicate":true,"file":"..."}` | 同一帧重复点击，未重复写盘 |
| 202 | `{"ok":true,"pending":true,"file":"..."}` | 2s 内未写完，已入队 |
| 403 | `{"ok":false,"error":"missing X-Requested-With"}` | 缺少防 CSRF 头 |
| 429 | `{"ok":false,"error":"busy"}` | 写盘队列满（8 个待写） |
| 500 | `{"ok":false,"error":"imwrite failed"}` | 写盘失败 |
| 503 | `{"ok":false,"error":"no frame"}` | 尚无画面 |
| 503 | `{"ok":false,"error":"stream disabled"}` | 服务以 `no_stream` 运行 |
| 507 | `{"ok":false,"error":"free 0.40GB < 1.0GB"}` | 磁盘不足 |

存的是与 MJPEG 画面同源的 1920×1080 未画框原图（q95），落在 `{out_dir}/{session}/`。

## 5 `GET /stats` 与 `GET /healthz`

### 5.1 `/stats`

```json
{
  "service": {
    "version": "1.1.0", "session": "day_20261201_153000",
    "engine": "models/birds_yolov8n_640_v3.engine",
    "input_size": 640, "classes": ["green","blue","mixed"],
    "conf": 0.5,
    "no_stream": false, "clock_ok": true, "uptime_s": 3600
  },
  "pipeline": {
    "cam_fps": 14.9, "infer_fps": 9.8,
    "infer_ms_avg": 27.1, "infer_ms_p95": 31.2, "infer_ms_max": 45.0,
    "latency_ms_avg": 38.4,
    "frames_in": 54000, "frames_inferred": 36000,
    "detections_total": 1200, "tracks_total": 42, "saves_total": 7
  },
  "camera": {"connected": true, "width": 1920, "height": 1080,
             "last_frame_age_ms": 67},
  "system": {"rss_mb": 180.2, "disk_free_gb": 12.3, "temp_c": 58.0, "load1": 1.8},
  "clients": {"sse": 1, "mjpeg": 1}
}
```

- `infer_ms_p95` 基于最近 300 帧；验收看尾部。
- `service.conf`：运行时的置信度阈值。
- `camera.width/height`：最新原帧像素尺寸，无帧时为 `null`。
- `clock_ok=false` 表示系统年份 <2025，`ts`/`session` 不可信（TX2 无 RTC）。
- `system` 各字段读不到时为 `null`。
- 该接口不返回观测内容，避免与 `/latest` 重复。

### 5.2 `/healthz`

| HTTP | 响应 | 含义 |
|---|---|---|
| 200 | `{"ok":true}` | 摄像头在线且最近 3s 内有观测 |
| 503 | `{"ok":false,"reason":"camera_lost","age_ms":...}` | 摄像头断线，服务正在重连 |
| 503 | `{"ok":false,"reason":"infer_stalled","age_ms":...}` | 推理停滞，systemd 看门狗会重启 |

**注意**：摄像头断线时 503 是预期行为，不是服务故障；恢复后自动变回 200。

## 6 观测对象字段表

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema` | int | 契约版本，当前 `1`；不兼容变更时递增 |
| `session` | str | 会话 ID `{day\|night}_{YYYYMMDD}_{HHMMSS}`；重启即变 |
| `ts` | float | **帧采集时刻** epoch 秒 |
| `frame_id` | int | 摄像头帧序号，会跳号（10 FPS 采样自 15 FPS） |
| `infer_seq` | int | 观测序号，单调递增 |
| `latency_ms` | float | 采集 → 发布，含排队与推理 |
| `infer_ms` | float | 纯推理耗时 |
| `fps` | float | 近期推理帧率 |
| `count` | int | `len(detections)` |
| `detections` | array | 本帧检出的目标，见下 |
| `tracks` | array | 所有活跃 track，含本帧未检出的，见下 |

`detections[]`：

| 字段 | 类型 | 说明 |
|---|---|---|
| `track_id` | int | 会话内唯一，从 1 递增，不复用 |
| `cls_id` | int | 0=green / 1=blue / 2=mixed |
| `cls` | str | 类别名，与 `cls_id` 对应 |
| `conf` | float | 模型置信度，未平滑 |
| `box` | [float×4] | `[x1,y1,x2,y2]` 原图像素，已裁剪 |

`tracks[]`（不含 `conf`）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `track_id` / `cls_id` / `cls` | int/int/str | 同上 |
| `box` | [float×4] | 最后已知框；`lost_s>0` 时可能过时 |
| `age_s` | float | track 创建至今秒数 |
| `hits` | int | 累计命中帧数 |
| `lost_s` | float | 距最后命中秒数；`0.0` = 本帧命中 |

## 7 语义与已知限制

### 7.1 `track_id` 只保证"画面内连续"

- 鸟离开画面再回来 → **新 ID**；
- 两只同类鸟交叉 → ID 可能互换；
- 鸟快速飞过 → 可能换新 ID；
- 服务重启 → ID 从 1 重新开始，用 `session` 区分；
- 丢失超过 `track_lost_s`（默认 1.5s）→ track 关闭，ID 不复用。

**不要把 `track_id` 当身份唯一标识**。需要"同一只鸟"的确定语义时，本期接口不提供，等事件化/ReID 需求明确后再扩展。

### 7.2 推荐的下游判断方式

- "现在有几只在吃"：`count` 或 `len(detections)`；
- "某只还在不在"：在 `tracks` 里找 `track_id`，看 `lost_s`；
- "这只待了多久"：看 `age_s`；
- "是不是同一只"：`session` + `track_id` 相同且 `lost_s` 未超窗口；
- "数据新不新鲜"：`latency_ms` 与 `ts`，或 `/latest` 是否 503。

### 7.3 下游不应依赖

- 观测一定以 10 FPS 到达（推理会降频、摄像头会断线）；
- `track_id` 跨重启稳定；
- 断线期间的 SSE 帧可补发；
- 框的像素级稳定性（模型抖动正常）。

## 8 示例

### 8.1 同机轮询（Python 3.6，仅标准库）

```python
import json
import time
import urllib.request

URL = 'http://127.0.0.1:8080/latest'

while True:
    try:
        with urllib.request.urlopen(URL, timeout=2) as r:
            obs = json.load(r)
        birds = [d['cls'] for d in obs['detections']]
        print(obs['ts'], obs['count'], birds,
              [t['track_id'] for t in obs['tracks']])
    except urllib.error.HTTPError as e:
        print('no observation:', e.code)
    except Exception as e:
        print('service unreachable:', e)
    time.sleep(0.1)
```

### 8.2 SSE 消费（浏览器 / Node）

```js
const es = new EventSource('/observations');
es.addEventListener('observation', (ev) => {
  const obs = JSON.parse(ev.data);
  console.log(obs.count, obs.detections.map(d => d.cls));
});
es.onerror = () => console.warn('SSE 断开，浏览器会自动重连');
```

### 8.3 存图（手机页面同款）

```js
fetch('/capture', {
  method: 'POST',
  headers: { 'X-Requested-With': 'fetch' },
  cache: 'no-store'
}).then(r => r.json()).then(j => console.log(j));
```

## 9 错误码汇总

| HTTP | 场景 |
|---|---|
| 200 | 正常 |
| 202 | 存图已入队、2s 内未写完 |
| 403 | `POST /capture` 缺少 `X-Requested-With: fetch` |
| 404 | 未知路径 |
| 405 | `GET /capture`（只接受 POST） |
| 429 | 存图队列满 |
| 500 | 存图写盘失败 |
| 503 | 无观测 / 观测过期 / 无画面 / `no_stream` / 摄像头断线 / 推理停滞 |
| 507 | 磁盘剩余 <1GB，拒绝存图 |

## 10 变更记录

| 日期 | 版本 | 说明 |
|---|---|---|
| 2026-12-01 | v1.0 | 首版：`/latest` + SSE + `/capture` + `/stats` + `/healthz`；`schema=1` |
| 2026-12-01 | v1.1 | `/stats` 新增 `service.conf`、`camera.width/height`；MJPEG 不再叠加 HUD 黑条（检测框保留）；观测字段与 `schema=1` 不变 |
