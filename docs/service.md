# 检测服务（C5）· 设计方案

- 版本：v1.1
- 日期：2026-12-01
- 状态：v1.0 已实现；v1.1 可视化修订已实现（HUD 移出画面、列表固定高度）
- 上游：[`design.md`](design.md) §3.1 / §4 C5、[`phase1-training.md`](phase1-training.md)
- 下游契约：[`api.md`](api.md)
- 取代：`tools/live_preview.py` 的正式服务定位（该工具保留为临时调试用）

## 1 背景与定位

### 1.1 目标

在 TX2 上常驻一个检测服务：摄像头 → YOLOv8n TRT → 逐帧观测（含跨帧 `track_id`）→ HTTP 提供给同机喂食器进程和局域网手机。可视化是内嵌的只读观测面，用于现场调试。

核心职责只有一条：**把画面里的鸟变成带 `track_id` 的逐帧观测**。不做到访事件、不做喂食决策、不做历史回看。

### 1.2 对 `design.md` C5 的修订

| 项 | design.md 定稿 | 本方案 | 理由 |
|---|---|---|---|
| 输出通道 | stdout JSON-lines，将来切 Unix socket | **HTTP**：`GET /latest` 拉取 + `GET /observations` SSE 推送 | 服务本身要开 HTTP 做可视化，再搞第二套通道等于两个状态源；systemd 下 stdout 进 journald，速率限制与缓冲不可控，不适合机器接口 |
| 输出语义 | 阶段 A：每帧状态流 | **每帧状态流 + 会话内 `track_id`** | 下游需要"同一只鸟连续在场多久"，逐帧框让下游重复实现视觉关联；不做 ReID，不做事件化 |
| 帧率 | 5 FPS（可配） | **10 FPS**（可配） | 手机观看体验与跟踪稳定性；资源预算见 §2.3 |

其余结论（单摄像头、TRT fp16、systemd 托管、conf 阈值、不输出低置信度）不变。

### 1.3 范围边界（明确不做）

- 到访事件（`arrive` / `leave`）、跨帧外观 ReID、跨重启稳定 ID
- 在线调参、切 engine、重启等服务控制接口
- 片段录制、历史回看、观测数据落盘
- 公网暴露、HTTPS、鉴权、CORS
- 多摄像头、PWA、消息推送

## 2 架构与线程模型

### 2.1 数据流

```
摄像头 /dev/video0 (1080p MJPG, 15fps 输入)
        │
   capture 线程 ──最新帧 + seq + ts──► state.frame
        │                                  │
        │                            10fps 节拍（落后重置，不追帧）
        │                                  ▼
        │                            infer 线程 ──► Detector.infer ──► Tracker.update
        │                                  │
        │                                  ▼
        │                          Observation（本帧检测 + 活跃 track + 统计）
        │                             │              │
        │                             │              ├──► state.latest ──► GET /latest
        │                             │              ├──► SSE 广播 ─────► GET /observations
        │                             │              └──► state.ring（轻量摘要，10 分钟）
        │                             ▼
        │                          encode 线程（独立节拍）：缩放 + 画框 + JPEG
        │                             │
        │                             ▼
        │                          state.jpeg + state.raw_full
        │                             ├──► GET /stream（MJPEG，手机）
        │                             └──► POST /capture（与画面同源原图）
        │
        └──► save 线程（队列）◄── POST /capture
```

### 2.2 线程模型

| 线程 | 数量 | 职责 | 节拍 | 关键约束 |
|---|---|---|---|---|
| capture | 1 | `cap.read()` 持续读帧，覆盖式保留最新 | 跟随摄像头 15fps | 读失败重连，不阻塞其他线程 |
| infer | 1 | 取最新帧 → TRT → 跟踪 → 发布观测 | 10fps（可配） | 落后重置节拍，绝不追帧 |
| encode | 1 | 取最新"帧 + 观测"→ 缩放 → 画框 → JPEG（不叠加 HUD） | 跟随 infer，可降频 | 与推理解耦，编码慢不拖推理；`--no-stream` 时不启动 |
| save | 1 | 串行写存图队列 | 事件驱动 | 队列上限 8，磁盘 <1GB 拒绝 |
| HTTP | 按客户端 | MJPEG / SSE 长连接，普通请求 | — | `ThreadingHTTPServer`，daemon 线程 |
| main | 1 | accept 循环、信号处理、看门狗通知 | 0.5s | 退出时按序停线程并 join |

合计 **4 个常驻工作线程** + main 线程 + HTTP 线程池。工作线程均为 daemon，主线程退出时统一 `stop.set()`、唤醒 Condition、投递队列哨兵并 join。

### 2.3 10 FPS 资源预算

推理数据来自 `phase1-training.md` §4.2 的 640 输入估算，实际以 TX2 实测为准。

| 环节 | 每帧成本 | 10 FPS 预算占用 |
|---|---|---|
| TRT 推理（640 fp16） | 25~40 ms | 25~40% |
| letterbox + 前后处理 | 5~10 ms（CPU） | 5~10% |
| 画框 + 960 宽 JPEG 编码 | 10~20 ms（CPU） | 10~20% |
| 跟踪（纯 Python IoU） | 1~3 ms | ~3% |
| **合计** | **~40~75 ms** | **< 100 ms** |

应对尾部风险的三条设计：

1. **节拍不排队**：推理落后就重置节拍、只取最新帧（与 `live_preview.py` 相同策略）。
2. **画框/编码与推理解耦**：encode 线程按自己的节奏取最新结果；编码慢只降流帧率，不降观测帧率。
3. **可视化可关**：`no_stream=true` 时 encode 线程不启动，正式无人值守省 CPU；调试时再开。

### 2.4 目录结构

```
service/
  __init__.py          # __version__
  config.py            # JSON 配置加载 + CLI 覆盖 + 校验
  state.py             # 观测模型、latest、环形摘要、Condition 发布
  tracker.py           # IoU 跟踪
  pipeline.py          # capture / infer / encode / save 四个循环
  web.py               # HTTP 路由 + SSE + 内嵌页面
  main.py              # 入口：加载 → 开摄像头 → 绑端口 → 起线程 → 等信号
  config.example.json  # 入库；config.json 不入库
deploy/
  bird-detector.service
docs/
  service.md           # 本文
  api.md               # 下游契约
tools/
  test_service_fake.py # 假帧集成测试
  live_preview.py      # 保留，临时调试工具
```

不新增第三方依赖：标准库 + `detector/core.py` + OpenCV（apt）。

### 2.5 关键决策

1. **推理与编码解耦**：infer 只产观测；encode 独立取最新结果出流。
2. **观测发布用 `Condition` + 单调递增 `obs_seq`**：`/latest` 读最新；SSE 每客户端记自己的 `seq`，慢客户端不拖累快客户端。
3. **环形缓冲只存轻量摘要**：`(ts, det_count, track_ids)`，6000 条（10 FPS × 10 分钟）约 600 KB；完整观测只保留最新一帧。
4. **存图与画面同源**：encode 发布 JPEG 时原子地发布原帧引用；`POST /capture` 只读该引用，所见即所存。
5. **可视化可关**：`no_stream=true` 时不启动 encode，`/stream` 与 `/capture` 返回 503，页面隐藏画面但 HUD/列表仍可用。

## 3 观测 schema 与跟踪策略

### 3.1 观测对象

`GET /latest` 返回体、SSE 每帧的 `data` 都是这个对象：

```json
{
  "schema": 1,
  "session": "day_20261201_153000",
  "ts": 1764574200.123,
  "frame_id": 8421,
  "infer_seq": 1207,
  "latency_ms": 38.4,
  "infer_ms": 27.1,
  "fps": 9.8,
  "count": 2,
  "detections": [
    {"track_id": 3, "cls_id": 0, "cls": "green", "conf": 0.94,
     "box": [120.5, 300.2, 890.1, 760.8]},
    {"track_id": 4, "cls_id": 1, "cls": "blue", "conf": 0.88,
     "box": [910.0, 280.4, 1600.7, 740.2]}
  ],
  "tracks": [
    {"track_id": 3, "cls_id": 0, "cls": "green", "age_s": 4.2,
     "hits": 41, "lost_s": 0.0, "box": [120.5, 300.2, 890.1, 760.8]},
    {"track_id": 4, "cls_id": 1, "cls": "blue", "age_s": 1.1,
     "hits": 11, "lost_s": 0.0, "box": [910.0, 280.4, 1600.7, 740.2]},
    {"track_id": 2, "cls_id": 2, "cls": "mixed", "age_s": 12.7,
     "hits": 120, "lost_s": 0.5, "box": [1650.0, 310.0, 1899.0, 700.0]}
  ]
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema` | int | 契约版本，本期 `1` |
| `session` | str | 会话 ID；服务重启即变，用于区分重启前后的 `track_id` |
| `ts` | float | **帧采集时刻** epoch 秒，不是发布时刻 |
| `frame_id` | int | 摄像头帧序号；10 FPS 采样下会跳号，可用于判断丢帧 |
| `infer_seq` | int | 观测序号，单调递增；下游去重、SSE 判断跳号 |
| `latency_ms` | float | 采集 → 观测发布（含排队 + 推理），>200 说明系统吃紧 |
| `infer_ms` | float | 纯推理耗时（含 letterbox/NMS） |
| `fps` | float | 近期推理帧率（最近 30 帧滑动窗口） |
| `count` | int | `len(detections)`，冗余字段，方便下游 |
| `detections[]` | array | **本帧**检出的目标 |
| `tracks[]` | array | **所有活跃** track，含本帧未检出的（`lost_s > 0`） |

`detections[]` 字段：

| 字段 | 说明 |
|---|---|
| `track_id` | 会话内唯一，从 1 递增，不复用 |
| `cls_id` / `cls` | 0/1/2 与 `green`/`blue`/`mixed`，两者都给，避免下游硬编码 |
| `conf` | 模型置信度（原始值，未经 track 平滑） |
| `box` | `[x1,y1,x2,y2]` 原图像素，已裁剪到画面内 |

`tracks[]` 字段（**不含 `conf`**）：

| 字段 | 说明 |
|---|---|
| `track_id` / `cls_id` / `cls` | 同 detections |
| `box` | 最后一次命中的框；`lost_s > 0` 时可能已过时 |
| `age_s` | track 创建至今秒数 |
| `hits` | 累计命中帧数 |
| `lost_s` | 距最后一次命中秒数；`0.0` = 本帧命中 |

`conf` 和 `cls` 始终忠实反映模型本帧输出，不做平滑——平滑后的值会误导调试。

### 3.2 跟踪规则

```
每帧：
1. 检测按 conf 降序
2. 同类检测 × 活跃 track 计算 IoU 矩阵
3. 贪心匹配：取全局最大 IoU 且 >= iou_th(0.3)，一对一，循环直到无可用对
4. 匹配上：更新 box / last_seen / hits
5. 未匹配检测：新建 track（next_id++）
6. 未匹配 track：lost_s = now - last_seen；lost_s > lost_s 阈值(1.5s) → 删除，ID 永不复用
7. 输出 detections（带 track_id）+ tracks 摘要
```

参数 `track_iou_th = 0.3`、`track_lost_s = 1.5` 可在配置中修改。丢失窗口按时间计，不按帧计，推理帧率变化时行为一致。

### 3.3 已知限制

| 现象 | 原因 | 下游应对 |
|---|---|---|
| 两只同类鸟交叉后 ID 可能互换 | 无 ReID，纯几何匹配 | 不要把 `track_id` 当作身份唯一标识，只当"连续在场"标识 |
| 鸟快速飞过时换新 ID | 帧间位移 > 框尺寸，IoU=0 | 接受；或调大丢失窗口 |
| 单帧类别误判会导致短暂双 track | 类别不同不匹配，旧 track 1.5s 后消失 | 用 `cls` + `conf` 自行过滤低置信度 |
| 鸟离开再回来是新 ID | 不做 ReID，重进即新 track | 需要"同一只"语义时用 `session` + 时间 + 人工判断 |
| 服务重启 `track_id` 归零 | 不持久化 track 状态 | 用 `session` 字段区分 |

### 3.4 `/latest` 与 SSE 的响应约定

- `/latest` 成功：`200` + 观测对象（裸 JSON，不包 `ok` 信封）。
- `/latest` 失败：`503` + 两种错误体：
  - `{"error":"no_observation"}`：服务刚启动，尚无观测；
  - `{"error":"stale","age_ms":4200}`：最近观测距今 >3s（摄像头断线或推理停滞）。
- SSE：`Content-Type: text/event-stream`，每帧：
  ```
  event: observation
  id: <infer_seq>
  data: {…}

  ```
  每 15 秒无数据发 `: ping` 心跳。服务端**忽略** `Last-Event-ID`——只保留最新观测，断线期间的帧不补发，重连从当前最新开始；`id` 仅供客户端检测跳号。

## 4 HTTP 接口

### 4.1 路由表

| 方法 | 路径 | 返回 | 说明 |
|---|---|---|---|
| GET | `/` | HTML | 内嵌页面，无外部资源 |
| GET | `/stream` | MJPEG | 带检测框画面（无 HUD 叠加）；`no_stream` 时 503 |
| GET | `/latest` | 观测 JSON | 无观测/过期 → 503（§3.4） |
| GET | `/observations` | SSE | 每帧一条 `event: observation`，15s 心跳 |
| GET | `/stats` | 统计 JSON | §4.2 |
| GET | `/healthz` | 健康 JSON | §4.3 |
| GET | `/capture` | 405 | 只接受 POST，防浏览器预取 |
| POST | `/capture` | 存图 JSON | §4.4；`no_stream` 时 503 |
| 其他 | — | 404 | — |

所有响应 `Cache-Control: no-store`（流为 `no-cache`）。不开 CORS：手机页面与 API 同源；下游是同机进程或局域网脚本。

### 4.2 `GET /stats`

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

- `infer_ms_p95` 用最近 300 帧计算，验收看尾部而非平均值。
- `service.conf`：运行时的置信度阈值。
- `camera.width/height`：最新原帧像素尺寸，无帧时为 `null`。
- `clock_ok`：系统年份 ≥ 2025。TX2 无 RTC，时钟错误会让 `session` 和存图文件名失去意义。
- `system` 各项读 `/proc`、`statvfs`、`/sys/class/thermal`；读不到返回 `null`，统计接口本身不失败。
- `clients` 用于排查"手机多标签页把线程占满"。

### 4.3 `GET /healthz`

- 正常：`200 {"ok":true}`
- 摄像头断线，或最近观测距今 >3s：`503 {"ok":false,"reason":"camera_lost"|"infer_stalled","age_ms":4200}`

**摄像头断线时 healthz 503 是预期行为**：服务内部每 2s 重连，systemd 看门狗不重启（§7.3）。只有"摄像头正常但推理停滞"才停发看门狗、由 systemd 杀掉重启。

### 4.4 `POST /capture`

要求请求头 `X-Requested-With: fetch`，否则 `403`。跨站表单无法设置该头，用于防 CSRF。

| 情况 | HTTP | 响应 |
|---|---|---|
| 成功 | 200 | `{"ok":true,"file":"<session>_0007.jpg","bytes":523141}` |
| 同帧重复点 | 200 | `{"ok":true,"duplicate":true,"file":"..."}` |
| 无帧 | 503 | `{"ok":false,"error":"no frame"}` |
| `no_stream` | 503 | `{"ok":false,"error":"stream disabled"}` |
| 磁盘 <1GB | 507 | `{"ok":false,"error":"free 0.40GB < 1.0GB"}` |
| 队列满（8） | 429 | `{"ok":false,"error":"busy"}` |
| 写盘失败 | 500 | `{"ok":false,"error":"imwrite failed"}` |
| 2s 未写完 | 202 | `{"ok":true,"pending":true,"file":"..."}` |

目录与命名：`{out_dir}/{session}/{session}_{序号}.jpg`，`session = {period}_{YYYYMMDD}_{HHMMSS}`，启动时固定一次。存 1920×1080 未画框原图，JPEG q95。一次启动 = 一个会话（= 一个视频段）；**跨天不切换 period，需要切换请重启服务**。

### 4.5 连接管理

- `ThreadingHTTPServer`，`daemon_threads = True`，`allow_reuse_address = True`。
- MJPEG 客户端等待 `jpeg_seq` 变化，`Condition.wait(timeout=1.0)`；SSE 客户端等待 `obs_seq` 变化，超时 1s，累计 15s 无数据发心跳。
- 非流接口 socket 超时 10s；流接口不设。
- 客户端数量不做硬限制，`/stats.clients` 可见。

## 5 手机页面

### 5.1 布局（竖屏优先）

```
┌──────────────────────────────────────┐
│ 9.8fps · 27ms · 2只 · 38ms          │  ← #hud1：SSE 每帧，断线变红
│ cam 14.9fps · 1920×1080 · conf 0.50 │  ← #hud2：/stats 每 5s
├──────────────────────────────────────┤
│                                      │
│             [MJPEG 画面]             │  ← 无 HUD 黑条，仅检测框
│              （带框）                │
│                                      │
├──────────────────────────────────────┤
│ #3  green  94%                4.2s   │  ← 列表固定 3 行高
│ #4  blue   88%                1.1s   │
│ #2  mixed  76%  -0.5s(灰)            │  ← lost_s>0 置灰
├──────────────────────────────────────┤
│           [ 📷 保存原图 ]            │  ← 固定底部，safe-area-inset
└──────────────────────────────────────┘
```

| 项 | 设计 |
|---|---|
| 可视区 | `viewport-fit=cover`；画面 `flex:1`，列表固定 3 行高（87px）可滚动，不随 track 数变化 |
| HUD #hud1 | 每帧从 SSE 更新；`onerror` 显示"观测断开"，重连后恢复 |
| HUD #hud2 | 每 5s 从 `/stats` 刷新 `cam fps · 原图尺寸 · conf`；失败保留上次值 |
| track 列表 | 全部活跃 track（通常 0~3 条）；固定 3 行，第 4 行起内部滚动；空状态显示“画面中暂无鸟”；按 `track_id` 增量更新 DOM，不重置滚动位置 |
| 画面叠加 | MJPEG 仅烧录检测框和 `cls conf` 标签，不再叠加 HUD 黑条 |
| 存图按钮 | `min-height:64px`、20px 字、`touch-action:manipulation`，沿用现有 toast 交互 |
| stats | 右上角小字链接，打开裸 JSON |
| 点击画面 | 不存图（防误触）；只有按钮触发 |
| 外部依赖 | 零。无 CDN、无字体、无 JS 库 |
| `no_stream` | 页面加载时先 `fetch('/stats')`，`service.no_stream=true` 则隐藏画面区并显示"流已关闭" |

### 5.2 前端数据流

```
页面加载 → fetch('/stats') 判断 no_stream，同时填充 HUD 第二行
        → fetch('/latest') 初始化 HUD/列表
        → new EventSource('/observations') 每帧更新 HUD 第一行/列表
        → setInterval(5s) fetch('/stats') 刷新 cam fps/尺寸/conf
        → <img src="/stream"> 独立 MJPEG（仅检测框，无 HUD 黑条）
```

画面与数据是两条独立连接：画面断了不影响数据，SSE 断了画面照常。EventSource 自带重连；MJPEG 的 `<img>` 不会自动重连，`onerror` 后 3s 重新设置 `src`（带 `?t=` 防缓存），避免手机锁屏后永久黑屏。

### 5.3 存图交互

按钮 `disabled` 显示"保存中…"，`fetch('/capture', {method:'POST', headers:{'X-Requested-With':'fetch'}})`，4s 超时（AbortController，不支持时降级无超时）。返回后 toast 2.2s 显示文件名或失败原因。

## 6 配置

`service/config.json`（示例入库，实际配置不入库），CLI 参数覆盖。相对路径相对项目根目录解析。

| 组 | 字段 | 默认 |
|---|---|---|
| engine | `engine_path` | `models/birds_yolov8n_640_v3.engine` |
| | `class_names` | `["green","blue","mixed"]` |
| | `conf` / `nms` | `0.5` / `0.45` |
| camera | `device` | `/dev/video0` |
| | `cam_width` / `cam_height` / `cam_fps` | `1920` / `1080` / `15.0` |
| pipeline | `infer_fps` | `10.0` |
| | `stream_width` / `jpeg_quality` | `960` / `80` |
| | `no_stream` | `false` |
| tracker | `track_iou_th` / `track_lost_s` | `0.3` / `1.5` |
| server | `bind` / `port` | `0.0.0.0` / `8080` |
| capture | `out_dir` / `period` / `save_jpeg_quality` | `dataset/captures` / 自动 / `95` |
| log | `log_dir` / `log_level` | `logs` / `INFO` |

`period` 默认按启动时刻判断（6:00–18:00 为 `day`）。

启动失败（配置非法、engine 缺失、摄像头打不开、端口占用）统一退出码 **2**，日志写清原因。

## 7 部署与 systemd

### 7.1 unit

`deploy/bird-detector.service`：

```ini
[Unit]
Description=Bird Detector Service (YOLOv8n TRT)
After=network.target
StartLimitBurst=5
StartLimitIntervalSec=60

[Service]
Type=notify
User=<user>
WorkingDirectory=/home/<user>/birds_detector
ExecStart=/usr/bin/python3 service/main.py --config service/config.json
Restart=on-failure
RestartSec=5
WatchdogSec=15
SupplementaryGroups=video
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
```

- `SupplementaryGroups=video` 保证摄像头权限；部署前用 `groups <user>` 确认。
- `Type=notify` 用标准库 `socket` 发 Unix datagram 实现 `sd_notify`，不引入 `systemd-python`。启动完成后发 `READY=1`，退出前发 `STOPPING=1`；`NOTIFY_SOCKET` 不存在时（前台手动运行）静默跳过，不影响服务。

### 7.2 部署步骤

```bash
# 1) 训练机导出 v3 ONNX 后 scp 到 TX2 models/
# 2) TX2 上转 engine（不入库）
/usr/src/tensorrt/bin/trtexec --onnx=models/birds_yolov8n_640_v3.onnx \
  --saveEngine=models/birds_yolov8n_640_v3.engine --fp16 --workspace=1024
# 3) 配置
cp service/config.example.json service/config.json   # 按需修改
# 4) systemd
sudo cp deploy/bird-detector.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now bird-detector
# 5) 验证
curl -s http://127.0.0.1:8080/healthz
journalctl -u bird-detector -f          # 或 tail -f logs/service.log
```

手机访问 `http://<TX2-IP>:8080/`。**服务运行期间不要启动 `record.sh` / `autorecord.py` / `live_preview.py`**——摄像头独占，后启动者会因打不开设备而失败。

### 7.3 看门狗规则

主循环每 5s 判断：

- 最近 10s 内 `obs_seq` 有增长 → 发 `WATCHDOG=1`；
- 摄像头确认断线（已知可恢复状态）→ 发 `WATCHDOG=1`，靠服务内部重连；
- 摄像头正常但观测停滞 → **不发**，15s 后 systemd 杀掉重启。

这样"推理卡死"会自愈，"摄像头拔掉"不会引发无意义的重启循环。

### 7.4 日志

- 双写：stdout → journald；`logs/service.log` 用 `RotatingFileHandler`（5 MB × 5，最多 25 MB）。
- 内容：启动参数与 engine 信息、摄像头协商、每 10s 运行摘要（fps / infer_ms / det / clients）、存图、重连、异常。
- 不写逐帧观测。日志写失败（磁盘满）捕获后降级到 stderr，不影响主循环。

## 8 错误处理矩阵

| 场景 | 行为 | 结果 |
|---|---|---|
| 配置/engine/端口错误 | 启动期报错退出 | 退出码 2；systemd 5 次后 failed，需人工 |
| 摄像头打开失败（被占用/不存在） | 报错退出，日志提示检查采集工具 | 2 |
| 运行中读帧失败 | release → 每 2s 重开，**无限重试**；`/healthz` 503 | 恢复后自动继续，不退出 |
| 推理连续失败 5 次 | 退出（TRT 状态不可信） | 4，systemd 重启 |
| 编码失败 | 跳过本帧，计数告警 | 继续 |
| 存图失败 | 500，释放帧号允许重试 | 继续 |
| 磁盘 <1GB | `/capture` 507；日志轮转兜底 | 推理继续 |
| 客户端断开 | 捕获 `BrokenPipe` / `ConnectionReset` | 继续 |
| SIGTERM / SIGINT | 停线程 → 关摄像头 → `STOPPING=1` | 0，不重启 |
| 推理停滞但摄像头正常 | 停发看门狗 | systemd 杀进程重启 |

## 9 测试与验收

### 9.1 离线单测（不碰摄像头/engine）

| 对象 | 用例 |
|---|---|
| tracker | 匹配、新建、丢失关闭、ID 不复用、类别不同不匹配、同帧多只贪心匹配、丢失窗口按时间计 |
| config | 缺字段、非法值、CLI 覆盖优先级、相对路径解析 |
| state | 环形缓冲容量、摘要内容、Condition 发布不漏帧 |

### 9.2 集成测试（假帧注入）

`tools/test_service_fake.py` 不导入 tensorrt：注入 1920×1080 假帧与假观测，启动真实 HTTP server（随机端口），用 `urllib` 验证：

| 检查 | 期望 |
|---|---|
| `/latest` | 200 + 字段齐全；无观测时 503 `no_observation`；过期时 503 `stale` |
| `/observations` | 收到 `event: observation`；空闲 15s 收到心跳；客户端断开不报错 |
| `/capture` | 200 / duplicate / 503 / 507 / 429 / 500 全覆盖；落盘 shape `(1080,1920,3)` |
| `/capture` CSRF | 缺 `X-Requested-With` → 403 |
| `/stats` / `/healthz` | 字段齐全（含 `service.conf`、`camera.width/height`）；断线/停滞 → 503 |
| `/stream` 编码 | 不再叠加 HUD 黑条；检测框仍绘制；输出 960×540 |
| `/` | 含 viewport、按钮、SSE 脚本、两行 HUD、固定 3 行列表；无外部资源引用 |

### 9.3 TX2 实机验收

固定配置：流开启、960 宽、JPEG q80，否则数据不可比。

| 项 | 门线 | 方法 |
|---|---|---|
| 推理帧率 | `infer_fps ≥ 9.0` | `/stats` 连续 10 分钟 |
| 推理时延 | `infer_ms_p95 ≤ 60ms` | `/stats` |
| 端到端延迟 | `latency_ms_p95 ≤ 150ms` | `/stats` |
| 24h 稳定 | 无人工干预；拔插摄像头 + reboot 各一次自愈 | 日志 + `/healthz` |
| 内存 | 24h RSS 增长 <10% | `/stats` 定时采样 |
| 温度 | 峰值 <75℃，无节流 | `tegrastats` |
| track ID | 单鸟连续 60s 内切换 ≤1 次；两只同类交叉 10 分钟混淆 ≤3 次 | 现场录制人工核对 |
| 下游模拟 | 同机 Python 轮询 `/latest` 10 分钟，字段/延迟/503 行为符合 `api.md` | 测试脚本 |
| 手机 | Android Chrome 竖屏/横屏、存图、SSE/MJPEG 断线恢复、亮屏 30 分钟、0~3 只鸟切换画面不跳动 | 人工 |
| 互斥 | 服务运行时启动 `autorecord.py` → 报摄像头占用；反向亦然 | 人工 |

track ID 口径：**切换** = `track_id` 变化；**混淆** = 两只同类交叉后 ID 互换。

v2/v3 对比：L2 以 v3 为主；若现场漏检可感知，同场景切 v2 录 10 分钟对比，结论写回 `phase1-training.md` §5.3。

### 9.4 初步实测（2026-12-01，TX2 本机，约 20 秒）

| 项 | 实测 | 门线 |
|---|---|---|
| 启动到 READY | 约 7s（engine 加载约 6s） | — |
| 摄像头协商 | 1920×1080 @ 30fps（驱动强制，实际内容约 15.8fps） | — |
| `infer_fps` | 10.0 | ≥9.0 ✅ |
| `infer_ms` avg / p95 | 39.0 / 41.9 ms | p95 ≤60ms ✅ |
| `infer_ms_max` | 219.1 ms（首帧预热） | — |
| `latency_ms` avg | 70.5 ms | — |
| 进程 RSS | 1213 MB（design 预估 <1GB 偏乐观） | 24h 增长 <10% 待测 |
| 温度 | 33.5℃（短时、未满载） | <75℃ 待 24h |
| `POST /capture` | 1920×1080，177KB（空画面） | ✅ |
| `GET /stream` | 2s 约 720KB | ✅ |

**尚未验证**：24h 稳定、拔插摄像头重连、reboot 自启、手机端交互、与采集工具互斥。以上均为 24h 验收项，本次只验证链路与 10 FPS 预算。

## 10 明确不做

事件化/到访事件、ReID、跨重启 track、在线调参、切 engine、重启接口、片段录制、历史回看、观测数据落盘、公网/HTTPS/鉴权、CORS、多摄像头、PWA/推送、前端框架。

## 11 遗留待办

| # | 事项 | 触发时机 |
|---|---|---|
| 1 | NTP 时间同步（TX2 无 RTC，重启后 `ts`/`session` 不可信） | 服务上线前至少人工校时；`/stats.clock_ok` 告警 |
| 2 | 曝光/白平衡锁定（design.md 待办 #3/#4） | 摄像头定角度后 |
| 3 | 夜间补光/阈值 | Gate 2 后视情况 |
| 4 | 下游事件化需求 | 喂食器控制逻辑确定后 |
| 5 | 摄像头 udev 自动重挂 | 若 USB 掉线后重连仍失败 |

## 12 自我审查记录

定稿前的修正（详见会话记录）：

1. **线程数**：初稿写"5 个常驻工作线程"，实际为 4 个（capture / infer / encode / save）。
2. **SSE 等待语义**：初稿 `cond.wait(timeout=1/15)` 有歧义，改为 MJPEG 等 `jpeg_seq`、SSE 等 `obs_seq`，超时 1s，15s 心跳。
3. **`tracks[]` 字段**：明确不含 `conf`；`box` 为最后已知框。
4. **鉴权**：因可视化只做只读档，控制接口不存在，本期不做鉴权（Q3 的分级方案作废）。
5. **JSONL 观测日志**：Q2 曾提，Q6 取消；本文只保留运行日志与内存环形摘要。
6. **no_stream 行为**：`/stream`、`/capture` 503；页面隐藏画面；`/stats.service.no_stream` 供页面判断。
7. **MJPEG 断线重连**：`<img>` 不自动重连，页面 `onerror` 后 3s 重连。
8. **healthz 与看门狗**：摄像头断线 503 是预期，systemd 不重启；推理停滞才触发看门狗。
9. **CSRF**：`POST /capture` 要求 `X-Requested-With: fetch`，否则 403。
10. **Python 3.6 约束**：无 `http.server.ThreadingHTTPServer`、无 `dataclasses`，沿用自定义线程服务器与普通类。
11. **时钟**：新增 `/stats.service.clock_ok`，NTP 仍列待办。
12. **period 跨天**：一次启动 = 一个会话，跨天不切换，写入 `api.md`。
13. **HUD 移出画面**：删除 `_draw_hud`，MJPEG 不再叠加顶部 52px 黑条；`cam fps/尺寸/conf` 改由页面 `#hud2` 每 5s 从 `/stats` 刷新。
14. **列表固定高度**：`#list` 从 `max-height:30vh` 改为固定 3 行（87px），track 增减不再改变画面尺寸；行元素按 `track_id` 增量更新，滚动位置不再被重置。
15. **`/stats` 增字段**：`service.conf`、`camera.width/height`；观测 schema 仍为 1，向后兼容。
