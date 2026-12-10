#!/usr/bin/env bash
# YOLOv8n 鹦鹉三分类检测训练（单卡）
#
# 建议在 tmux 中运行，SSH 断开不影响训练：
#   tmux new -s bird
#   bash train/run_train.sh 2>&1 | tee /dev/stderr    # 或在脚本外重定向
#   Ctrl-b d 脱离，tmux attach -t bird 回到前台
#
# 可用环境变量覆盖：
#   RUN_NAME   实验名，默认 yolov8n_640
#   GPU_ID     显卡编号，默认 0
#   EPOCHS     训练轮数，默认 150（已验证足够，见 docs/phase1-training.md §5.4）
#   PATIENCE   早停耐心，默认 30；设 0 关闭早停跑满 EPOCHS（仅诊断用）
#   DATA       数据集配置，默认 dataset/split/birds.yaml（相对工作区）
#
# 注意：cos_lr 按 EPOCHS 规划退火终点，改轮数会连带改变学习率轨迹，
# 不同 EPOCHS 的两组结果不是“只差轮数”的严格对照。
set -euo pipefail

workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
run_name="${RUN_NAME:-yolov8n_640}"
gpu_id="${GPU_ID:-0}"
epochs="${EPOCHS:-150}"
patience="${PATIENCE:-30}"
data="${DATA:-dataset/split/birds.yaml}"
case "${data}" in
  /*) ;;
  *) data="${workspace_root}/${data}" ;;
esac
log_dir="${workspace_root}/logs"
mkdir -p "${log_dir}"
log_file="${log_dir}/${run_name}_$(date +%Y%m%d_%H%M%S).log"

# 配置与权重缓存收敛在工作区内，不污染家目录
export YOLO_CONFIG_DIR="${workspace_root}/.ultralytics"
# 训练机出口无法访问 GitHub，联网检查会卡在 ESTABLISHED 上几十秒到超时；
# 权重与依赖均已本地就绪，全部走离线模式
export YOLO_OFFLINE=1

echo "== 训练开始：${run_name}，GPU ${gpu_id}，${epochs} 轮，patience ${patience}，数据 ${data} =="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

cd "${workspace_root}"
"${workspace_root}/venv_bird/bin/yolo" detect train \
  model="${workspace_root}/weights/yolov8n.pt" \
  data="${data}" \
  imgsz=640 \
  epochs="${epochs}" \
  batch=32 \
  device="${gpu_id}" \
  workers=8 \
  patience="${patience}" \
  optimizer=SGD \
  lr0=0.01 \
  lrf=0.01 \
  cos_lr=True \
  warmup_epochs=3 \
  hsv_h=0.008 \
  hsv_s=0.4 \
  hsv_v=0.4 \
  degrees=0 \
  translate=0.1 \
  scale=0.5 \
  shear=0 \
  perspective=0 \
  flipud=0 \
  fliplr=0.5 \
  mosaic=1.0 \
  mixup=0 \
  copy_paste=0 \
  close_mosaic=10 \
  cache=ram \
  pretrained=True \
  amp=True \
  seed=42 \
  deterministic=True \
  project="${workspace_root}/runs" \
  name="${run_name}" \
  exist_ok=False \
  plots=True \
  val=True \
  2>&1 | tee "${log_file}"

echo "== 训练结束，权重与曲线见 ${workspace_root}/runs/${run_name} =="
