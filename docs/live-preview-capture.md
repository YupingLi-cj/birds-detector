# 实时预览 · 单帧存图方案

- 版本：v1.0
- 日期：2026-11-30
- 状态：已实现（本地假帧验证通过，待 TX2 实机验收）
- 相关代码：`tools/live_preview.py`

## 1 背景与目标

`tools/live_preview.py` 原本只用于临时验证：摄像头 → YOLOv8n TRT → 浏览器 MJPEG，页面右下角有三个 12px 文字链接（`/snapshot`、`/raw`、`/stats`）。

TX2 实测中发现误检（换食时的人手、蓝色食盒、饲料袋）后，需要**看到误报就立刻存一帧原图**，积累负样本/难例。现状有三个障碍：

1. 手机端无法操作：页面缺 `viewport`，按 980px 虚拟宽渲染，12px 链接实际只有约 5px 高；
2. `/snapshot` 返回的是**画过框并缩到 960 宽**的 JPEG，框已烧进像素，不能用于训练；`/raw` 也只有 960 宽缩放图；
3. 存图走 `<a target="_blank">`，手机上会跳到新标签页显示图片，还要长按"存储图像"，不是"点一下存下来"。

目标：手机浏览器上**一指点击**，把**当前屏幕那一帧的 1920×1080 原图（未画框）**写进 TX2 eMMC 的指定目录。不做标签、不做图库管理。

## 2 约束（实测确认）

| # | 约束 | 来源 | 影响 |
|---|---|---|---|
| 1 | 训练集要求「每张 jpg 必须有同名 txt」，负样本用**空 txt** | `train/split_dataset.py:73`（缺 txt 直接整批 `SystemExit`） | 采集端不写 txt，但**导入训练集前必须补空 txt**；README 注明 |
| 2 | 文件名必须匹配 `^(day\|night)_(\d{8})_(\d{6})` | `train/split_dataset.py:21` `SEGMENT_PATTERN` | 文件名带完整段前缀，可直接被段划分解析 |
| 3 | 按视频段整段划分 train/val | `docs/phase1-training.md` §3.2 | 一次服务启动 = 一个会话目录 = 一个段；换场景就重启，避免同场景碎片化造成 val 泄漏 |
| 4 | 原帧只在采集线程手里，推理线程发布的是缩放 JPEG | `tools/live_preview.py` `infer_loop` | 需在推理线程保留**与发布 JPEG 同源**的原帧引用，否则存图与屏幕差 0~200ms |
| 5 | eMMC 可用 13GB，原始视频库在 NAS | `docs/storage.md` / `design.md` §2 | 存图默认落 eMMC，长期采集需定期转移（README 提示，不做功能） |
| 6 | Python 3.6.9 / OpenCV 3.2 / 无新依赖 | TX2 环境 | 只用标准库 `queue`、`threading`，沿用 `%` 格式化 |

## 3 方案

### 3.1 存哪一帧

`infer_loop` 发布 JPEG 时，把同一帧的 `frame` 引用存进 `state.raw_full`：

```python
with state.cond:
    state.jpeg = buf.tobytes()
    state.raw_full = frame        # 引用，不 copy
    state.raw_full_seq = frame_seq
```

`cap.read()` 每帧返回新数组，采集线程替换 `state.frame` 不会原地修改旧数组，引用安全；常驻内存增加约 6MB。`POST /capture` 只读 `state.raw_full`，因此**所见即所存**。

### 3.2 目录与命名

```
dataset/captures/                            --out-dir（默认，可指定）
└── night_20261130_221500/                   会话目录 = 段 ID（启动时生成）
    ├── night_20261130_221500_0001.jpg       1920×1080，未画框，q95，约 300~700KB
    ├── night_20261130_221500_0002.jpg
    └── ...
```

- 会话名 `{period}_{YYYYMMDD}_{HHMMSS}` 在服务启动时固定一次；`period` 默认按启动时刻判断（6:00–18:00 为 `day`），可用 `--period` 覆盖
- 文件名 = 会话名 + 4 位序号。目录名与文件名前缀一致，文件名**全局唯一**，避免标注系统按 stem 汇总时不同会话的 `0001.jpg` 互相覆盖
- 会话目录**懒创建**（首次存图才建），没存过图不留空目录
- 序号从 0001 起，若目标文件已存在则递增跳过（防同秒重启覆盖）

### 3.3 接口

`POST /capture`（`GET` 返回 405，防浏览器预取误存）：

| 情况 | HTTP | 响应 |
|---|---|---|
| 成功 | 200 | `{"ok":true,"file":"night_20261130_221500_0007.jpg","bytes":523141}` |
| 同一帧重复点 | 200 | `{"ok":true,"duplicate":true,"file":"<上一张>"}` |
| 尚无帧 | 503 | `{"ok":false,"error":"no frame"}` |
| 剩余空间 <1GB | 507 | `{"ok":false,"error":"free 0.40GB < 1.0GB"}` |
| 队列满（8 个待写） | 429 | `{"ok":false,"error":"busy"}` |
| 写盘失败 | 500 | `{"ok":false,"error":"imwrite failed"}` |
| 等 2s 未写完 | 202 | `{"ok":true,"pending":true,"file":"..."}` |

已有路由 `/`、`/stream`、`/snapshot`、`/raw`、`/stats` 全部保留（旧书签不坏）。`/stats` 追加 `save_dir`、`saved`、`last_file` 三个字段。

磁盘检查读不到空间（`statvfs` 失败）时放行，避免因异常路径拒绝存图。

### 3.4 线程模型

```
capture_loop ──state.frame──► infer_loop ──state.raw_full / state.jpeg──► HTTP 线程
                                                                            │ 入队
                                                                   save_worker 线程
                                                                            │ cv2.imwrite
                                                                            ▼
                                                              dataset/captures/<session>/*.jpg
```

- 写盘由**单线程队列**串行执行（`Queue(maxsize=8)`），避免连点并发编码抢推理 CPU，序号顺序可预测
- HTTP 线程入队后用 `Event` 等结果，最长 2s；`ThreadingHTTPServer` 下不会阻塞 MJPEG 流
- 写盘前检查 `statvfs` 剩余空间，低于 1GB 直接 507
- 关闭服务时向队列放哨兵 `None`，worker 写完队列中剩余任务后退出

### 3.5 前端

- 新增 `viewport` meta（`viewport-fit=cover`），页面改 flex 纵向布局：画面占剩余空间，底部固定操作栏
- 主按钮全宽、`min-height:64px`、20px 字（满足 Android 触控目标）；`touch-action:manipulation` 禁双击缩放，禁长按选中
- `fetch('/capture',{method:'POST'})` + 4s 超时（`AbortController`，不支持时降级为无超时）；点击后按钮 disabled 显示「保存中…」，返回后 toast 2.2s 显示 `✓ 已存 <文件名>` 或失败原因
- 图片 `object-fit: contain`；点画面本身不存图（防误触）
- `padding-bottom: env(safe-area-inset-bottom)` 适配全面屏手势条
- 页面只保留右下角 `stats` 小字链接；`snapshot` / `raw` 链接移除（路由仍可用）

### 3.6 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--out-dir` | `dataset/captures` | 存图父目录，自动建会话子目录 |
| `--period` | 自动 | 覆盖段前缀 `day` / `night` |
| `--save-jpeg-quality` | 95 | 存图质量，与 `--jpeg-quality`（流质量 80）无关 |

## 4 明确不做

- 图片列表 / 缩略图 / 删除 / 任何 Web 端管理
- 采集端写 txt 或 jsonl 元数据
- 自动连拍、近重复去重（只忽略同一 `frame_seq` 的重复点击）
- MJPEG fallback（使用端为 Android Chrome，原生支持 `multipart/x-mixed-replace`）
- `promote_captures.py` 等导入脚本（后续标注由自有标注系统处理）

## 5 验收

| # | 检查 | 期望 |
|---|---|---|
| 1 | `python3 -m py_compile tools/live_preview.py` | 通过 |
| 2 | 手机 Chrome 打开页面 | 画面正常、按钮一指可点、无双击缩放 |
| 3 | 点一次 | toast 显示文件名；`ls -l` 300~700KB；`cv2.imread(...).shape == (1080,1920,3)` |
| 4 | 连点 5 次 | 5 张、序号连续、无完全相同帧 |
| 5 | `--out-dir /dev/shm` 小容量 | 返回 507，toast 提示磁盘不足 |
| 6 | 停止服务后点按钮 | toast 显示网络错误，不卡死 |
| 7 | 横竖屏旋转 | 布局正常，按钮不被手势条遮挡 |
| 8 | 旧路由 `/snapshot` `/raw` `/stats` | 仍可用，`/stats` 含保存字段 |

**本地假帧验证（2026-11-30，不碰摄像头/engine）**：向 `PreviewState` 注入 1920×1080 假帧后直接请求，22 项全部通过 ——
首页含 viewport 与 `#cap` 按钮；`POST /capture` 落盘尺寸 `(1080,1920,3)`、`bytes` 与实际一致；同帧重复返回 `duplicate`；换帧后序号递增；`GET /capture` 返回 405；`/stats` 含 `saved/save_dir/last_file`；507 / 429 / 500（父目录只读）/ 503（无帧）均按约定返回。

## 6 后续

1. 导入训练集前：会话目录内的 jpg 已符合 `<session>_<序号>.jpg` 命名，只需补空 txt（YOLO「已检查、无目标」标记）；缺 txt 会让 `train/split_dataset.py` 整批退出
2. 长期采集注意 eMMC 容量（13GB / 约 2.6 万张），定期 rsync 到 NAS 或训练机；若 `--out-dir` 指向 NAS，先执行 `nas` 确认已挂载，否则会落到本地同名目录
3. 若白天误报仍多，按 `docs/phase1-training.md` §8 的待办补白天、多角度食盒负样本

## 7 变更记录

| 日期 | 版本 | 说明 |
|---|---|---|
| 2026-11-30 | v1.0 | 初稿：单帧存原图 + 移动端 UI 改造方案确认 |
