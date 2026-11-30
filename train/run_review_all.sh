#!/usr/bin/env bash
# 全量数据集异常筛查：用当前最优模型把整份数据集推理一遍，
# 输出漏检/误报可视化，供人工挑出标注错误。
#
# 只读数据集、只写 review 目录，不改动任何 label 或图片。
#
# 用法（建议 tmux 中运行）：
#   bash train/run_review_all.sh [模型路径] [清单文件] [输出目录]
#
# 默认值：模型 runs/yolov8n_640_v2/weights/best.pt
#         清单 dataset/split/all.txt（全量，由本脚本自动生成）
#         输出 review_all/
set -euo pipefail

workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${workspace_root}"

model_path="${1:-runs/yolov8n_640_v2/weights/best.pt}"
list_path="${2:-dataset/split/all.txt}"
out_dir="${3:-review_all}"

# 配置与缓存收敛在工作区内，不写家目录
export YOLO_CONFIG_DIR="${workspace_root}/.ultralytics"
export YOLO_OFFLINE=1
export MPLCONFIGDIR="${workspace_root}/.mplcache"
export XDG_CACHE_HOME="${workspace_root}/.mplcache"

# 全量清单：每次重生成，保证与磁盘现状一致
ls "${workspace_root}"/dataset/birds/images/*.jpg > "${list_path}"
echo "== 清单 ${list_path}：$(wc -l < "${list_path}") 张 =="

# batch 必须显式限制：ultralytics 会按清单长度推断，
# 全量 4094 张时 warmup 直接索要 15 GiB 显存而 OOM
"${workspace_root}/venv_bird/bin/python" train/review_errors.py \
    --model "${model_path}" \
    --list "${list_path}" \
    --labels "${workspace_root}/dataset/birds/labels" \
    --out-dir "${out_dir}" \
    --imgsz 640 \
    --conf 0.5 \
    --match-iou 0.5 \
    --batch 8 \
    --device 0
