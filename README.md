# 鹦鹉个体识别系统

Jetson TX2 上识别三只虎皮鹦鹉个体（green / blue / mixed）并统计数量，为喂食器控制提供输入。
当前进度：**阶段 1 · 训练**（v1.0 ~ v5.0 已完成，L1 门线通过；**v5.0 待 TX2 实测**，见 `docs/phase1-training.md` §5.5）。
> v5.0 在老域冻结口径（826 张 / 1073 框，与 v4.0 同验证段）上持平略增：mAP50 0.991 vs 0.987、mAP50-95 0.869 vs 0.863，混淆矩阵逐格相同。真正的收益在独立难例留出集（66 张）：漏检 18.6% → 1.2%，3 只同框白天 39.1% → 87.0%。

当前进度：**阶段 2 · 检测服务**（C5 检测服务 v1.1 已实现，10 FPS 实测达标，待 24h 验收；部署候选模型 v4.0，v5.0 待 L2 实测后替换）。

## 文档

| 文档 | 内容 |
|---|---|
| [`docs/design.md`](docs/design.md) | 设计方案 v1.0（定稿）：需求、架构、验收门线 |
| [`docs/phase0-implementation.md`](docs/phase0-implementation.md) | 阶段 0 采集实现方案 + 实测修订记录 |
| [`docs/phase1-training.md`](docs/phase1-training.md) | 阶段 1 训练方案：数据现状、按段划分、超参选型、门线可执行性、v1~v5 迭代记录 |
| [`train/manifests/`](train/manifests/readme.md) | 数据集清单快照：逐代文件名清单、v4 基线、划分清单、跨代 diff |
| [`docs/storage.md`](docs/storage.md) | NAS 素材库：挂载、排障、风险 |
| [`docs/autorecord.md`](docs/autorecord.md) | 自动事件录制（C1c）：检测到鸟才写盘、参数、存储约束、实测 |
| [`docs/live-preview-capture.md`](docs/live-preview-capture.md) | 实时预览单帧存图：目录约定、`POST /capture` 接口、移动端 UI（临时工具） |
| [`docs/service.md`](docs/service.md) | 检测服务 C5 设计方案（定稿）：HTTP 观测、10 FPS、track_id、systemd、验收 |
| [`docs/api.md`](docs/api.md) | 下游接口契约：`/latest`、SSE、`/capture`、字段表、错误码、已知限制 |

## 环境

- 识别端：Jetson TX2 / JetPack 4.6.1（L4T R32.7.1）/ Python 3.6 / TensorRT 8.2
- 摄像头：USB `/dev/video0`，1080p mjpeg（`/dev/video1` 是板载 CSI，勿用）
- 训练端：独立 NVIDIA 显卡 PC（ultralytics，YOLOv8n），接入方式见 `docs/phase1-training.md` §2（局域网直连 / 局域网外隧道）

## 常用命令

```bash
nas                                        # 挂载 NAS 素材盘（录制前必须先做）
./collect/record.sh --period day           # 有人值守连续录制，Ctrl-C 停
python3 collect/autorecord.py --period day --hours 4   # 无人值守事件录制（tmux 前台）
python3 collect/preannotate.py             # ROI 裁图预标注 → dataset/raw_roi/
python3 collect/preannotate.py --out-dir ~/nas/dataset/raw_roi   # 产物写 NAS（Mac 直接标注）
./scripts/setup_env.sh                     # 环境安装 + ONNX→engine（首次）

# 正式检测服务（摄像头独占；运行期间不要启动下面的采集/预览工具）
python3 service/main.py --config service/config.json   # 前台调试
sudo systemctl start bird-detector                      # systemd 托管
curl -s http://127.0.0.1:8080/latest                    # 下游接口

python3 tools/live_preview.py              # 临时预览：摄像头→TRT→浏览器 MJPEG；手机点「保存原图」
python3 tools/live_preview.py --out-dir ~/captures --period night   # 指定存图目录与段前缀
```

## 数据

- `dataset/` 与 `*.engine` 不入库（见 `.gitignore`），`models/*.onnx` 作为资产入库备份
- 数据集文件名清单快照在 `train/manifests/`（纯文本，入库）；每代增删数据后按 `train/manifests/readme.md` 重新生成，否则无法复现当时的 diff
- 原始视频在 NAS（`~/nas/videos`），经 `dataset/raw/videos` 软链入项目
- 预标注产物：`dataset/raw_roi/{day,night}/{images,labels}/`（ROI 裁剪图 962×701，可直接拖 makesense.ai）
- 存图（检测服务与 `live_preview.py` 共用格式）：`dataset/captures/<day|night>_<YYYYMMDD>_<HHMMSS>/`，1920×1080 未画框原图；一次启动一个会话目录（= 一个视频段），换场景请重启服务。采集端不写 txt，进训练集前需补空 txt（否则 `train/split_dataset.py` 整批退出）
- **摄像头独占**：检测服务、`record.sh`、`autorecord.py`、`live_preview.py` 共用 `/dev/video0`，同一时刻只能跑一个；后启动者会因打不开设备而失败
- 服务配置：`service/config.example.json` 复制为 `service/config.json`（不入库）后修改；systemd unit 见 `deploy/bird-detector.service`
- 旧全图模式产物在 `dataset/raw/`（坐标体系不同，勿与新产物混用）
