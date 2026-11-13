# 鹦鹉个体识别系统

Jetson TX2 上识别三只虎皮鹦鹉个体（green / blue / mixed）并统计数量，为喂食器控制提供输入。
当前进度：**阶段 0 · 数据采集**（录制 + COCO 预标注已跑通，待摄像头定角度后批量采集）。

## 文档

| 文档 | 内容 |
|---|---|
| [`docs/design.md`](docs/design.md) | 设计方案 v1.0（定稿）：需求、架构、验收门线 |
| [`docs/phase0-implementation.md`](docs/phase0-implementation.md) | 阶段 0 采集实现方案 + 实测修订记录 |
| [`docs/storage.md`](docs/storage.md) | NAS 素材库：挂载、排障、风险 |

## 环境

- 识别端：Jetson TX2 / JetPack 4.6.1（L4T R32.7.1）/ Python 3.6 / TensorRT 8.2
- 摄像头：USB `/dev/video0`，1080p mjpeg（`/dev/video1` 是板载 CSI，勿用）
- 训练端：独立 NVIDIA 显卡 PC（ultralytics，YOLOv8n）

## 常用命令

```bash
nas                                        # 挂载 NAS 素材盘（录制前必须先做）
./collect/record.sh --period day           # 录制，Ctrl-C 停（输出到 NAS）
python3 collect/preannotate.py             # 抽帧 + COCO 预标注 → dataset/raw/
./scripts/setup_env.sh                     # 环境安装 + ONNX→engine（首次）
```

## 数据

- `dataset/` 与 `*.engine` 不入库（见 `.gitignore`），`models/*.onnx` 作为资产入库备份
- 原始视频在 NAS（`~/nas/videos`），经 `dataset/raw/videos` 软链入项目
- 抽帧图与标注留本地 eMMC：`dataset/raw/{day,night}/{images,labels}/`
