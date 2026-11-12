#!/bin/bash
# C1a 录制器 —— 有人值守分段采集（阶段0 数据采集）
# 详见 docs/phase0-implementation.md §2
#
# 用法:
#   ./collect/record.sh --period day            # Ctrl-C 停止
#   ./collect/record.sh --period night --minutes 30   # 30 分钟后自动停
#
# 可选参数:
#   --fps N          录制帧率（默认 15，抽帧只需 0.5fps，15fps 省磁盘）
#   --device PATH    摄像头设备（默认 /dev/video1）
#
# 产出: dataset/videos/{period}/{period}_%Y%m%d_%H%M%S.mp4（每段以起录时刻命名，
#       每 10 分钟自动分段）

set -e

PERIOD=""
MINUTES=0
FPS=15
DEVICE=/dev/video1
SEGMENT_SEC=600
MIN_FREE_MB=2048
BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VIDEO_DIR="$BASE_DIR/dataset/videos"

while [ $# -gt 0 ]; do
    case "$1" in
        --period)  PERIOD="$2";  shift 2 ;;
        --minutes) MINUTES="$2"; shift 2 ;;
        --fps)     FPS="$2";     shift 2 ;;
        --device)  DEVICE="$2";  shift 2 ;;
        *) echo "未知参数: $1（用法: $0 --period day|night [--minutes N]）"; exit 1 ;;
    esac
done

if [ "$PERIOD" != "day" ] && [ "$PERIOD" != "night" ]; then
    echo "错误: --period 必填，取值 day 或 night（归档依据，见实现方案 §0.4）"
    echo "用法: $0 --period day|night [--minutes N] [--fps N] [--device PATH]"
    exit 1
fi

# --- 前置检查 ----------------------------------------------------------
if [ ! -e "$DEVICE" ]; then
    echo "错误: 摄像头设备 $DEVICE 不存在"
    exit 1
fi

FREE_MB=$(df -BM --output=avail "$BASE_DIR" | tail -1 | tr -dc '0-9')
if [ "$FREE_MB" -le "$MIN_FREE_MB" ]; then
    echo "错误: 磁盘剩余 ${FREE_MB}MB，低于安全线 ${MIN_FREE_MB}MB，拒绝起录"
    exit 1
fi

OUT_DIR="$VIDEO_DIR/$PERIOD"
mkdir -p "$OUT_DIR"

LIMIT_ARGS=()
if [ "$MINUTES" -gt 0 ] 2>/dev/null; then
    LIMIT_ARGS=(-t $((MINUTES * 60)))
    echo "== 录制 ${MINUTES} 分钟（每 10 分钟自动分段），到时自动停止，Ctrl-C 可随时停 =="
else
    echo "== 开始录制（每 10 分钟自动分段），Ctrl-C 停止 =="
fi
echo "== 输出目录: $OUT_DIR =="
echo "== 设备: $DEVICE  1080p mjpeg → x264 ultrafast crf23  ${FPS}fps =="

# --- 录制 --------------------------------------------------------------
# Ctrl-C: ffmpeg 收到 SIGINT 后正常收尾当前段，退出码 255/130 视为正常停止
set +e
ffmpeg -hide_banner \
    -f v4l2 -input_format mjpeg -framerate "$FPS" -video_size 1920x1080 -i "$DEVICE" \
    -an -c:v libx264 -preset ultrafast -crf 23 \
    -f segment -segment_time "$SEGMENT_SEC" -reset_timestamps 1 -strftime 1 \
    "${LIMIT_ARGS[@]}" \
    "$OUT_DIR/${PERIOD}_%Y%m%d_%H%M%S.mp4"
RC=$?
set -e

if [ "$RC" -ne 0 ] && [ "$RC" -ne 255 ] && [ "$RC" -ne 130 ]; then
    echo "错误: ffmpeg 异常退出 (rc=$RC)，请检查上方日志"
    exit "$RC"
fi

echo "== 录制完成 =="
ls -lh "$OUT_DIR" | tail -n +2
