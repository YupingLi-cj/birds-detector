#!/bin/bash
# 阶段0 环境安装（幂等，可重复执行）
# 详见 docs/phase0-implementation.md §7
#
# 内容:
#   1. apt 安装 TensorRT 8.2 / OpenCV / pycuda / v4l-utils / NTP
#   2. 依赖自检
#   3. COCO ONNX → TensorRT engine（fp16）
#
# 注意: 脚本内 sudo 需要调用者已具备 sudo 凭证（先执行 sudo -v）

set -e

BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TRTEXEC=/usr/src/tensorrt/bin/trtexec
ONNX="$BASE_DIR/models/yolov8n.onnx"
ENGINE="$BASE_DIR/models/yolov8n_coco.engine"

echo "== [1/3] apt 安装 =="
# 注: systemd-timesyncd 在 arm64 上内嵌于 systemd 237 主包（无独立包条目），实测已 active
# 注: python3-pycuda 在 bionic arm64 源无包 → 已改用 ctypes 直调 libcuda（detector/cuda_mem.py）
sudo apt-get update -qq || echo "警告: apt-get update 部分源失败，继续尝试安装"
sudo apt-get install -y \
    nvidia-tensorrt \
    python3-libnvinfer \
    python3-opencv \
    v4l-utils

echo "== NTP 时钟同步（TX2 无 RTC 电池，防重启时钟归零）=="
sudo timedatectl set-ntp true
timedatectl | grep -E "synchronized|Time zone" || true

echo "== [2/3] 依赖自检 =="
[ -x "$TRTEXEC" ] || { echo "错误: trtexec 未安装于 $TRTEXEC"; exit 1; }
"$TRTEXEC" --version 2>&1 | head -2
python3 -c "import tensorrt; print('tensorrt', tensorrt.__version__)"
python3 -c "import cv2; print('cv2', cv2.__version__)"
python3 -c "import numpy; print('numpy', numpy.__version__)"
python3 -c "import sys; sys.path.insert(0,'$BASE_DIR'); from detector.cuda_mem import DeviceMemory; DeviceMemory(1024).free(); print('cuda_mem (ctypes/libcuda) ok')"

echo "== [3/3] COCO ONNX → TensorRT engine (fp16) =="
[ -f "$ONNX" ] || { echo "错误: 未找到 $ONNX（见 docs/phase0-implementation.md §0 下载途径）"; exit 1; }
if [ -f "$ENGINE" ]; then
    echo "engine 已存在，跳过转换: $ENGINE"
else
    "$TRTEXEC" --onnx="$ONNX" --saveEngine="$ENGINE" --fp16
fi

echo "== 环境安装完成 =="
