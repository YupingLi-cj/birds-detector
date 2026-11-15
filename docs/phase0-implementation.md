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
│   ├── record.sh            # C1a 录制器（bash + ffmpeg，连续录制）
│   ├── preannotate.py       # C1b 预标注器（读视频段→COCO推理→抽帧归档）
│   ├── autorecord.py        # C1c 自动事件录制器（检测到鸟才写 MJPG AVI）
│   └── fscheck.py           # 素材库落盘检查（preannotate/autorecord 共用）
├── detector/
│   └── core.py              # C2 推理器核心：Detector 类（阶段2复用）
├── scripts/
│   └── setup_env.sh         # 环境安装 + ONNX→engine 转换
├── models/
│   └── yolov8n.onnx         # COCO 预训练模型（用户提供）
├── dataset/
│   └── raw/
│       ├── videos/{day,night}/  # **软链** → ~/nas/videos（NAS，见 docs/storage.md）
│       │                        # 连续: {period}_%Y%m%d_%H%M%S.mp4
│       │                        # 事件: {period}_%Y%m%d_%H%M%S_ev.avi
│       └── {day,night}/
│           ├── images/          # 抽出的 jpg，命名 {视频段stem}_{帧毫秒}.jpg
│           └── labels/          # 同名 txt（YOLO 格式，class 全部写 0=bird）
└── .gitignore               # dataset/、*.engine 不入库；models/*.onnx 入库作资产备份
```

`dataset/raw/videos` 是**指向 NAS 的软链**（`~/nas/videos`），2026-11-13 引入（eMMC 可用仅 13GB 撑不住阶段 0 采集量）。抽帧图仍留本地 eMMC。挂载、排障、风险见 `docs/storage.md`。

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
- 起录前检查：摄像头设备存在、**素材库落盘位置可用**（软链目标可达且落在网络挂载上，见 R8）、**实际输出目录**剩余 > 2GB；不满足即拒绝并明确报错
- 素材库落盘检查是硬门禁：未挂载时 `mkdir` 会在本机 eMMC 建出 `~/nas/videos` 并把录像写进去（挂载后还被遮挡看不见）。确实要写本地盘加 `--allow-local`

### C1b · `collect/preannotate.py`

- 用法：`python3 collect/preannotate.py`（自动扫 `dataset/raw/videos/` 未处理段，period 从目录名继承）
- 2026-11-13 起默认 **ROI 裁图 + 保存裁剪图**（`dataset/raw_roi/`，鸟宽 87px→173px，命中帧 29%→64%），`--roi none` 回到全图旧行为；详见 R10
- 每 ≥2.0s 抽一帧 → COCO 推理 → 命中 bird（COCO class 14）→ 存 jpg（quality 90）+ 同名 txt
- **幂等**：`dataset/raw/videos/.done/{stem}` 标记文件，段处理完整结束才写；中断的段重跑从头覆盖，安全
- 启动前同样的素材库落盘检查（`check_video_dir`，见 R8）：读错目录会产出脏标注，同样硬退出；`--allow-local` 可放行
- 结束打印统计：各段抽帧数、bird 命中数

### C1c · `collect/autorecord.py`

- 定位：白天无人值守自动采集；**检测到鸟才写盘**，无鸟不占存储
- 用法：`python3 collect/autorecord.py --period day --hours 4`（tmux 前台）
- 检测：复用 C2 `Detector` + COCO engine，每 0.5s 一帧，只认 bird；触发阈值 **0.05**（低于预标注的 0.10，优先保召回）
- 录制：MJPG AVI（不编码 H.264），最少 10s；最后一次命中后 3s 无鸟才停；单文件 500MB/180s 切 part
- 产物：`dataset/raw/videos/{period}/{period}_%Y%m%d_%H%M%S_ev.avi`
- 前置检查：`collect/fscheck.py`（与 C1b 共用；C1a 为 bash 等价实现）
- 详细设计、参数、实测与限制见 [`docs/autorecord.md`](autorecord.md)

## 3. 关键参数（默认值可配）

| 参数 | 默认 | 理由 |
|---|---|---|
| 录制分辨率/帧率 | 1080p / 15fps | mjpeg 输入 USB 带宽无压力；抽帧只需 0.5fps，15fps 省一半磁盘且保素材流畅度 |
| 编码 | x264 ultrafast / crf 23 | TX2 CPU 实时性优先；画质对训练抽帧足够 |
| 分段时长 | 10 分钟 | 上游定稿 |
| COCO engine 输入尺寸 | 640 | 官方模型原生尺寸，预标注精度优先 |
| 预标注 conf | **0.10**（≠上线的 0.5） | 宁多勿漏：实测 COCO 对低头吃食姿态只有 0.10~0.23（见 R4），原定 0.30 会漏掉多数帧 |
| 预标注 NMS | 0.45 | YOLO 默认值 |
| 抽帧间隔 | 2.0s | 上游定稿口径 |
| 自动录制触发 conf | **0.05** | 触发优先召回；误触发只多录一段，漏检丢不可重演素材（`autorecord.md §3`） |
| 自动录制切文件 | 500MB / 180s | AVI 2GB 上限 + rclone 2GB 写缓存约束 |

## 4. 数据流（一次完整使用）

```
用户: ./collect/record.sh --period day        # 有人值守连续录，Ctrl-C 停
 →  dataset/raw/videos/day/day_20261112_1700.mp4 ...
或:   python3 collect/autorecord.py --period day --hours 4   # 无人值守，有鸟才写
 →  dataset/raw/videos/day/day_..._ev.avi
用户: python3 collect/preannotate.py          # 离线跑
 →  dataset/raw/day/images/*.jpg + labels/*.txt
用户: 拖 makesense.ai → bird 改 green/blue/mixed → 导出（C3，不在本次范围）
```

## 5. 错误处理

| 异常 | 行为 |
|---|---|
| 摄像头不存在/被占用 | 起录即失败退出，明确报错 |
| 磁盘 < 2GB | 拒绝起录并提示（查的是**实际输出目录**所在盘，不是项目盘） |
| 素材盘未挂载 / 软链目标不存在 | 拒绝起录/拒绝跑批，提示先 `nas`（R8） |
| 软链目标落在本地盘 | 拒绝并提示（防 eMMC 被写满 / 读到残留脏数据），`--allow-local` 可显式放行 |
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

自动事件录制（C1c）的 P1 编码原型、P2 阈值标定、T1~T11 功能验收见 [`docs/autorecord.md §7`](autorecord.md)，已通过（T3 鸟短暂出现、T9 物理拔插待现场补验）。

## 7. 环境安装清单

```
apt: nvidia-tensorrt（含 trtexec + python3-libnvinfer 8.2.1）
     python3-opencv  v4l-utils
     （注：python3-pycuda 在 bionic arm64 无包 → 自写 ctypes 版 detector/cuda_mem.py；
      systemd-timesyncd 内嵌于 systemd 237 主包，实测已 active，NTP 已同步）
转换: trtexec --onnx=models/yolov8n.onnx --saveEngine=models/yolov8n_coco.engine --fp16
```

风险点：`nvidia-tensorrt` 走 NVIDIA Jetson 源（repo.download.nvidia.com），连通性安装时即知；若不通有 JetPack 本地 repo 备选方案，到时再议。

---

# 实测修订与发现（2026-11-13 首轮试跑）

## R1 · 环境类（已修复）

| # | 实测发现 | 处置 |
|---|---|---|
| R1.1 | bionic arm64 源**无 `python3-pycuda`**（amd64 才有），本机也无 pip3 | 自写 `detector/cuda_mem.py`（ctypes 直调 libcuda，~80 行）替代 |
| R1.2 | Tegra 驱动符号差异：**ctx 用无后缀**（`cuDevicePrimaryCtxRetain`/`cuCtxSetCurrent`），**内存用 `_v2`**（无后缀版返回 201 invalid context 空壳） | 已在 `cuda_mem.py` 头注记录，勿改 |
| R1.3 | `systemd-timesyncd` 在 arm64 内嵌于 systemd 237 主包，无独立包 | 实测已 active、时钟已同步，无需安装 |
| R1.4 | TX2 未配 locale，Python 3.6 stdout 编码为 ASCII，中文 print 报错 | preannotate.py 内加 UTF-8 wrapper 防御 + `~/.bashrc` 配 `LANG=C.UTF-8` |

## R2 · 摄像头设备号（**设计文档错误，已修正**）

| 项 | 实测 |
|---|---|
| `/dev/video0` | **USB HD Camera**（本方案要用的） |
| `/dev/video1` | TX2 板载 CSI `vi-output, ov5693`，**不支持 mjpeg，ffmpeg 会段错误** |

设计文档 §1.3/§2 原写 `/dev/video1`，实为按设备枚举顺序的误解。`record.sh` 默认值已改 `/dev/video0`，并加了板载 CSI 拒绝逻辑（防止误用段错误）。

## R3 · 帧率时间轴坑（**已修复，影响所有下游**）

实测现象：

1. 输入侧 `-framerate 15` 被驱动强行改成 30：`The driver changed the time per frame from 1/15 to 1/30`
2. 但实际只产出 **~15.8 fps** 内容 → 容器时间戳与实际内容**错位 2 倍**
3. 后果：cv2 的 `CAP_PROP_FPS`/`FRAME_COUNT` 全不可信，按它算抽帧间隔会从 2s 变成 4s
4. 且 OpenCV 只能解出约一半帧数（113 → 59），`ffprobe -count_frames` 同样只有 59

修复（两处）：

- **录制端**：输出侧强制 CFR —— `-r 15`（移除了输入侧 `-framerate`）。实测 23.5s → 353 帧 = 15.00 fps，时间轴准确
- **预标注端**：`probe_real_fps()` 用 `ffprobe format=duration` + `-count_packets` 算真实帧率（不解码，快），失败才回退 cv2

附带收益：x264 crf23 压制后码率 **1.46 Mbps**，而 mjpeg 直存是 ~22 Mbps（小 15 倍）。

## R4 · COCO 预标注能力实测（**影响阶段 1 数据质量，需决策**）

在真实素材（4 段 / 69 秒 / night）上的实测结果：

| 阈值 | 命中帧比例 | 说明 |
|---|---|---|
| conf > 0.30 | ~25% | 原方案阈值 |
| conf > 0.10 | ~36% | |
| conf > 0.05 | ~50% | 误检增多（人工删） |

**关键规律：检出能力高度依赖姿态**

- 侧面站立姿态 → 0.75~0.89 高置信度，框贴合良好
- **低头趴着吃食姿态 → 0.10~0.23，多数低于 0.30** ← 而这是部署场景的核心姿态
- 裁剪放大后置信度反而下降（0.117→0.095→0.002），证明**不是分辨率瓶颈**，是 COCO 的 bird 分布不含"笼养鹦鹉趴食"这类样本

**两个必须正视的后果：**

1. **漏检 = 负样本污染**：实测一帧画面有 3 只鸟，只检出 1 只。漏掉的鸟在 txt 里无标注 → 训练时被当作背景 → 模型学会"忽略吃食中的鸟"。这比误检严重得多。
2. **姿态分布偏差**：若只保留命中帧，训练集会系统性偏向站立姿态，与部署场景（吃食）不匹配。

可选对策（待用户决策）：

- **A. 降阈值到 0.10（不加 CLAHE）**：实测 10 张 → **16 张产出**，且零系统性误检
- **A′. CLAHE 预处理**：小样本上看着提升，**已被大样本证伪**，详见 R6
- **B. 双轨抽帧**：命中帧带框；长时间无命中的时段补无框图（空 txt），保证吃食姿态覆盖
- **C. 渐进式 bootstrap**：先人工标 200~300 张 → 训练机训初版专用模型 → 用它预标注剩余数据（准确率远高于 COCO）→ 迭代。改变"先收完再训"的线性流程，但数据质量最高

**已采用：A + C**（用户确认）。`--conf` 默认已改 0.10；`--classes` + `--engine` 已支持切到自家模型。

## R6 · CLAHE 方案被证伪（重要教训）

初版试验（47 帧抽样，只看"每帧最高分"）得出"CLAHE 使命中率 28%→45%"的结论，**这个结论是错的**。

在 14 张实际产出图上做 CLAHE vs 原图逐张对比后：

| 指标 | CLAHE | 原图（raw） |
|---|---|---|
| 背景蓝盆被误检为 bird | **9/14 张**（0.06~0.18） | **0/14 张** |
| 部分帧检出倒退 | 2036.jpg：0.409 → **0.098**<br>2026.jpg：0.376 → **0.111**<br>6077.jpg：0.244 → **0.110** | 稳定 |
| 高置信检出数（>0.39） | 4 张 | **5 张** |

**结论**：CLAHE 提升的是对比度，也同时把背景蓝盆提升到了“像鸟”的程度；而且会破坏某些帧。已改为**默认关闭**（保留 `--clahe` 作实验开关）。

**方法论教训**：评估预标注质量不能只看“最高分”，必须同时统计误检；且样本量要足够大（看逐张图，而不是只看聚合数字）。

## R7 · 预标注策略最终配置

```
conf  = 0.10   （宁多勿漏；COCO 对吃食姿态只有 0.10~0.23）
clahe = off    （默认关闭，R6）
nms   = 0.45
```

实测产出对比（同一批 4 段 69 秒素材）：

| 配置 | 产出图 | 框数 | 系统性误检 |
|---|---|---|---|
| conf=0.30（原方案） | 10 | 11 | 无 |
| conf=0.10 + CLAHE | 14 | 20 | **蓝盆 9 张** |
| **conf=0.10（最终）** | **16** | **19** | **无** |

## R5 · 验收结果（本次离线可验证部分）

| # | 项 | 结果 |
|---|---|---|
| T1 | 环境安装 | ✅ trtexec 可用；tensorrt 8.2.1.9 / cv2 3.2.0 / numpy 1.13.3；cuda_mem roundtrip 测试通过 |
| T2 | engine 转换 | ✅ 515s 转出 13MB engine；**GPU 时延 23.1ms**、42 qps（门线 50ms） |
| T3 | 推理正确性 | ✅ 代码正确（person/bird 框坐标精准）；⚠️ COCO 对吃食姿态检出能力有限（见 R4） |
| T4 | 录制 | ✅ 1080p / 15.00 fps / H264 / 1.46 Mbps / duration 准确 |
| T5 | 端到端 | ✅ 4 段素材 → 36 帧抽帧 → **16 张带框产出**（conf=0.10）/ 19 个框，零系统性误检；框贴合良好 |
| T6 | 幂等 | ✅ 重跑全部跳过，零重复产出；无鸟视频正常产出 0 张且不报错 |

在线验证（T3 实测有鸟画面 / 白天光照）待角度架好后补做。

## R8 · 素材库迁移到 NAS（**已修复**）

eMMC 可用仅 13GB，按实测 1.46Mbps（≈0.66GB/小时）撑不住阶段 0 的采集量 → 原始视频库改存局域网 NAS，抽帧图与标注仍留本地。完整运维说明见 `docs/storage.md`。

接入方式：`dataset/raw/videos → /home/<user>/nas/videos`（rclone SMB → FUSE，可用 660GB）；挂载使用 `~/bin/nas`（个人运维工具，**不在本仓库**，理由见 R8 末段）。

迁移时发现两处缺陷，均会静默把录像写进 28GB 系统盘：

| # | 缺陷 | 修复 |
|---|---|---|
| R8.1 | `record.sh` 的 `df` 查 `$BASE_DIR`（项目盘 = eMMC），而实际写入在 NAS，**磁盘水位检查对真实写入盘失效** | 改查 `$OUT_DIR`（mkdir 之后）；顺手给空值加保护 |
| R8.2 | 素材盘未挂载时软链断链，`mkdir -p "$VIDEO_DIR/$PERIOD"` 会在本机建出 `~/nas/videos/` 并往里录；挂载后该目录又被 NAS 遮挡，**不可见且占满系统盘** | `record.sh` 新增 `check_storage()`：①软链目标不可达即拒绝；②目标必须落在 `fuse*/nfs*/cifs*/smb*/9p*` 挂载上，否则拒绝（fstype 取自 `/proc/mounts` 最长前缀匹配）；`preannotate.py` 新增等价 `check_video_dir()`（读错目录会产出脏标注）；两者均可用 `--allow-local` 显式放行 |

验证（2026-11-13）：`record.sh`、`preannotate.py` 的落盘体检在 5 种场景下均如预期——真实 NAS 软链通过、本地盘软链拒绝、断链拒绝、普通本地目录通过、`--allow-local` 警告后通过；`storage_fstype()` 对 `~/nas/videos` 返回 `fuse.rclone`、对本地路径返回 `ext4`。

rclone `--vfs-cache-mode writes` 的 2GB 写缓存 vs 单段 40~66MB：余量充足，ffmpeg 分段写 mp4 安全；代价是**未关闭的尾段可能只在本地缓存**，录制务必 Ctrl-C 正常收尾（`storage.md §3`）。

**挂载脚本不进仓库**：`~/bin/nas` 是个人运维工具，与 `rclone`/`ffmpeg` 同层级的外部依赖，不是项目交付物。放进仓库会变成两份副本互相漂移（改了一份另一份还是旧行为），而用软链反向安装又使日常命令反向依赖仓库目录。仓库只负责**检查**素材盘是否可用（`check_storage` / `check_video_dir`），**挂载**本身由环境提供；核心命令已写入 `storage.md §3`，脚本丢失可据以重建。

---

## R9 · 自动事件录制 C1c 与素材路径修正（2026-11-13）

**发现的上下文不一致（已修复）**：`storage.md`/`README` 与实际软链是 `dataset/raw/videos`，但 `record.sh`、`preannotate.py` 里写的是 `dataset/videos`。按 storage.md 建软链后两个旧脚本找不到素材（今早素材是手动录的，没暴露）。三处代码统一为 `dataset/raw/videos`，相关文档同步；Python 侧的落盘检查抽到 `collect/fscheck.py`，C1b/C1c 共用；C1a 保留 bash 等价实现。

**P1 编码原型**（60s）：实际读 14.95fps（驱动协商 30fps 但内容 15fps，同 R3）；写 14.89fps；文件 18.1Mbps；CPU 2.10 核 / 50°C；ffprobe 59.6s vs 墙钟 60.1s（0.8%）。

**P2 阈值标定**：今早 4 段 134s，0.5s 采样。conf 0.05 命中帧 65.3/83.8/57.9/4.4%；0.10 命中 45.3/77.9/40.4/4.4%。0.04~0.08 低分帧逐张看图，框均落在低头吃食的鸟身上，无蓝盆误检（CLAHE 关闭）。定 0.05。

**端到端**：事件 AVI 38.3s / 563 帧 / 85MB；preannotate 抽 19 帧命中 14；今早 4 段新增 43 张，night 既有 16 张不变。切文件、SIGINT 收尾、NAS 卸载拒绝（rc=1）均验证通过。

**已知限制**：单线程 + NAS FUSE 写入，实测处理 10~13fps，靠墙钟补帧保持时间轴（补帧 12~26%），快速动作略顿；不做 pre-roll；崩溃残缺少 AVI 索引。优化后手见 `docs/autorecord.md §8`。

**环境**：tmux 2.6 已安装（`sudo apt-get install tmux`），用于前台托管几小时的采集会话。

**新增文件**：`collect/autorecord.py`、`collect/fscheck.py`、`docs/autorecord.md`。

---

## R10 · 预标注改 ROI 裁图（2026-11-13，feat/roi-preannotate）

**背景**：机位定稿后鸟只占画面约 2.4%（框宽中位 264px / 1080p），远低于设计假设的 1/8。全图 letterbox 到 640 后鸟宽仅 87px，COCO 对"低头吃食"姿态**零输出**（conf 降到 0.005 仍无框）：145s 素材只命中 21/73 帧，且画面有 2 只鸟时常只框出 1 只。

**ROI 标定**：用已产出的 96 个框统计 2%~98% 分位边界 + 8% margin。机位固定；换角度/镜头后须重标（方法：跑一次 `--roi none`，统计 `labels/` 里框的归一化中心与边界，取 2%~98% 分位再加 margin）。

| 项 | 值 |
|---|---|
| 框中心分布 | x 788~1249，y 586~945 |
| **ROI** | **x 536~1498, y 378~1079（962×701）** |
| letterbox 缩放 | 0.333 → 0.665（鸟宽 87px → **173px**，面积 4×） |

**实测对比**（同一段 `day_20261113_160020_ev.avi`，145s，conf=0.10）：

| 指标 | 全图 | ROI 裁图 |
|---|---|---|
| 命中帧 | 21/73（29%） | **47/73（64%）** |
| 总框数 | 26 | 71（抑制重复框后 67） |
| ≥2 框的帧 | 5 | 22 |
| conf 中位 | ~0.15 | **0.354** |
| 产出图大小 | ~210KB | **87KB** |
| 处理 145s 耗时 | 110s | **97s**（预处理更少） |

关键改善：全图下"绿鸟低头在食槽"零输出，ROI 下 conf 0.10~0.30 稳定检出。

**重复框抑制**（默认开启，仅 ROI 模式）：A 覆盖 B ≥80% 面积且 `area(A)/area(B) ≥ 2.5` → 丢弃 A（保留更紧的框）。实测同一只鸟常输出一大一小两个框（IoU ~0.3，NMS(0.45) 合并不掉），大框把垃圾桶/食槽边缘包进去，按 Gate0 IoU≥0.7 口径不合格。占比约 6%。

**夜间限制（重要）**：夜间两段实测命中 57% / 33%，单鸟可用；但**多鸟同框时置信度崩塌**——3 只鸟都在、框位置也对，conf 只有 0.030/0.017/0.006。gamma 提亮反而更差（1.5→1 个，2.0→0 个）。结论：夜间只收单鸟高置信帧，多鸟留给初版 3 类模型 bootstrap 第二轮；根因是光照不足，加补光灯（`design.md §7` 待办 7）才能根治。

**代码改动**（`collect/preannotate.py`）：

| 参数 | 说明 |
|---|---|
| `--roi x1,y1,x2,y2` | 默认 `536,378,1498,1079`；`none` = 旧全图模式（完全兼容） |
| `--out-dir` | 输出根目录。默认 ROI 模式 `dataset/raw_roi`、全图模式 `dataset/raw`；可指到 NAS（如 `~/nas/dataset/raw_roi`），方便 Mac 直接标注 |
| `--contain-ratio` / `--contain-overlap` / `--no-contain-suppress` | 重复框抑制参数 |

产物形态与安全：

- 保存的是**裁剪图**，txt 坐标相对裁剪图（训练/部署输入一致）
- `.done` 标记写在 `out_dir/.done/`：换输出目录时幂等标记天然隔离，不会出现"换了目录却被旧标记挡住不跑"
- 输出盘写探针（每段开始前）+ `cv2.imwrite` 返回值检查：NAS 断线立即停止（退出码 2），不静默丢图
- 旧的 `dataset/raw/{day,night}/` 原图产物保留不动（坐标体系不同，禁止与新产物混用）
