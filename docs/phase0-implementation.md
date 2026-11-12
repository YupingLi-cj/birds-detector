# 阶段 0 · 数据采集 —— 实现方案

- 版本：v1.0（已确认）
- 日期：2026-11-12
- 上游文档：`docs/design.md`（设计方案 v1.0）
- 状态：用户已逐节确认，开始实现

## 0. 前置对齐结论（实现前与用户确认的 5 项）

| # | 事项 | 结论 |
|---|---|---|
| 1 | 摄像头角度 | 未架好最终角度；本次只交付**代码就绪 + 当前角度试跑验证**，正式批量采集等架好角度后再启动 |
| 2 | 采集节奏 | 有人值守、手动起停；**不做自动轮转**（eMMC 18GB 不足以支撑连续录制长期保存，见上游 §5.2 修正） |
| 3 | COCO ONNX | 用户手动下载放入 `models/yolov8n.onnx`（已验证：12.8MB，ONNX 头正常，pytorch 2.1.0 导出） |
| 4 | day/night 归档 | 起录时人工指定 `--period day|night`；文件名保留真实时间戳，事后可审计 |
| 5 | 环境安装 | sudo 由助手执行；顺带配置 NTP 时钟同步 |

## 1. 交付物与目录结构

```
birds_detector/
├── collect/
│   ├── record.sh            # C1a 录制器（bash + ffmpeg）
│   └── preannotate.py       # C1b 预标注器（读视频段→COCO推理→抽帧归档）
├── detector/
│   └── core.py              # C2 推理器核心：Detector 类（阶段2复用）
├── scripts/
│   └── setup_env.sh         # 环境安装 + ONNX→engine 转换
├── models/
│   └── yolov8n.onnx         # COCO 预训练模型（用户提供）
├── dataset/
│   ├── videos/{day,night}/  # 原始视频段，命名 {period}_%Y%m%d_%H%M%S.mp4（段起录时刻）
│   └── raw/{day,night}/
│       ├── images/          # 抽出的 jpg，命名 {视频段stem}_{帧毫秒}.jpg
│       └── labels/          # 同名 txt（YOLO 格式，class 全部写 0=bird）
└── .gitignore               # dataset/、*.engine 不入库；models/*.onnx 入库作资产备份
```

与上游文档的差异说明：上游写"原图+txt 按 day/night 归档"，实现细分为 `images/` + `labels/` 平行子目录——makesense.ai 导入时正好分别拖两个文件夹。

## 2. 组件设计

### C2 · `detector/core.py`（核心资产，写一次三处用）

- 接口：`Detector(engine_path, class_names, conf_th, nms_th).infer(frame_bgr) → [{cls, name, conf, box}]`
- 流程：letterbox（灰边填充保比例，640×640）→ TRT `execute_v2` → numpy 解码 `[1,84,8400]` 输出 + 自写逐类 NMS
- 依赖：`tensorrt`(8.2) / `cv2` / `numpy`（apt）+ **`detector/cuda_mem.py`**（ctypes 直调 libcuda 做显存分配，替代 pycuda——实测 bionic arm64 无 python3-pycuda 包、无 pip3，见 cuda_mem.py 头注）
- 兼容 Python 3.6 / numpy 1.13 / cv2 3.2（apt 提供的版本）
- COCO 预标注时传 COCO 80 类名；阶段 2 上线时传 3 类名——同一份代码

### C1a · `collect/record.sh`

- 用法：`./collect/record.sh --period day [--minutes N]`，Ctrl-C 随时停
- ffmpeg：mjpeg 输入 1080p → x264 软编；**10 分钟自动分段**（`-f segment -segment_time 600`），`-strftime` 按段起录时刻命名
- 起录前检查：摄像头设备存在、磁盘剩余 > 2GB，不满足即拒绝并明确报错

### C1b · `collect/preannotate.py`

- 用法：`python3 collect/preannotate.py`（自动扫 `dataset/videos/` 未处理段，period 从目录名继承）
- 每 ≥2.0s 抽一帧 → COCO 推理 → 命中 bird（COCO class 14）→ 存 jpg（quality 90）+ 同名 txt
- **幂等**：`dataset/videos/.done/{stem}` 标记文件，段处理完整结束才写；中断的段重跑从头覆盖，安全
- 结束打印统计：各段抽帧数、bird 命中数

## 3. 关键参数（默认值可配）

| 参数 | 默认 | 理由 |
|---|---|---|
| 录制分辨率/帧率 | 1080p / 15fps | mjpeg 输入 USB 带宽无压力；抽帧只需 0.5fps，15fps 省一半磁盘且保素材流畅度 |
| 编码 | x264 ultrafast / crf 23 | TX2 CPU 实时性优先；画质对训练抽帧足够 |
| 分段时长 | 10 分钟 | 上游定稿 |
| COCO engine 输入尺寸 | 640 | 官方模型原生尺寸，预标注精度优先 |
| 预标注 conf | 0.30（≠上线的 0.5） | 宁多勿漏：误检帧人工几秒删掉，漏检帧标注员根本看不到 |
| 预标注 NMS | 0.45 | YOLO 默认值 |
| 抽帧间隔 | 2.0s | 上游定稿口径 |

## 4. 数据流（一次完整使用）

```
用户: ./collect/record.sh --period day        # 鸟在时录，Ctrl-C 停
 →  dataset/videos/day/day_20261112_1700.mp4 ...
用户: python3 collect/preannotate.py          # 离线跑
 →  dataset/raw/day/images/*.jpg + labels/*.txt
用户: 拖 makesense.ai → bird 改 green/blue/mixed → 导出（C3，不在本次范围）
```

## 5. 错误处理

| 异常 | 行为 |
|---|---|
| 摄像头不存在/被占用 | 起录即失败退出，明确报错 |
| 磁盘 < 2GB | 拒绝起录并提示 |
| ONNX→engine 转换失败（opset 不兼容） | 明确报错；退路：训练机重导 `opset=13`（命令随错误信息提示） |
| 某视频段损坏 | 跳过该段记日志，不中断整体 |
| 重复运行 preannotate | 幂等跳过（.done 标记） |
| 全程无 bird 命中 | 不是错误（鸟不在画面），正常产出 0 张 |

## 6. 试跑验收标准（本次"跑通"的定义）

| # | 项 | 门线 |
|---|---|---|
| T1 | 环境安装 | trtexec 可执行；`import tensorrt/cv2` 全通 |
| T2 | engine 转换 | 转换成功；trtexec benchmark 时延 < 50ms（fp16 预期 ~20ms） |
| T3 | 推理正确性 | 现场抓一帧（有鸟）→ 检出 bird、框贴合肉眼判断 |
| T4 | 录制 | 录 1 分钟 → ffprobe 校验时长/分辨率/帧率 |
| T5 | 端到端 | 录 1 分钟（鸟在画面）→ 预标注产出 jpg+txt → 抽查 5 张框贴合 |
| T6 | 幂等 | 重跑 preannotate 零重复产出 |

## 7. 环境安装清单

```
apt: nvidia-tensorrt（含 trtexec + python3-libnvinfer 8.2.1）
     python3-opencv  v4l-utils
     （注：python3-pycuda 在 bionic arm64 无包 → 自写 ctypes 版 detector/cuda_mem.py；
      systemd-timesyncd 内嵌于 systemd 237 主包，实测已 active，NTP 已同步）
转换: trtexec --onnx=models/yolov8n.onnx --saveEngine=models/yolov8n_coco.engine --fp16
```

风险点：`nvidia-tensorrt` 走 NVIDIA Jetson 源（repo.download.nvidia.com），连通性安装时即知；若不通有 JetPack 本地 repo 备选方案，到时再议。
