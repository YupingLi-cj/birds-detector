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
#   --device PATH    摄像头设备（默认 /dev/video0）
#   --allow-local    允许素材库落在本地盘（默认拒绝，见下）
#
# 存储（2026-11-13 起）: dataset/raw/videos 是指向 NAS ~/nas/videos 的软链。
#   素材盘未挂载时软链断链，若不管就会在本机 eMMC（28GB 系统盘）上建目录
#   把录像写进去 —— 因此起录前强制检查素材库落盘位置，未挂载即拒绝。
#   细节与排障见 docs/storage.md。
#
# 设备号注意（2026-11-13 实测）: 插着 USB 摄像头开机时它是 /dev/video0；
#   /dev/video1 是 TX2 板载 CSI 摄像头（ov5693，不支持 mjpeg，本方案不用）。
#
# 产出: dataset/raw/videos/{period}/{period}_%Y%m%d_%H%M%S.mp4（每段以起录时刻命名，
#       每 10 分钟自动分段）

set -e

PERIOD=""
MINUTES=0
FPS=15
DEVICE=/dev/video0
SEGMENT_SEC=600
MIN_FREE_MB=2048
ALLOW_LOCAL=0
BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VIDEO_DIR="$BASE_DIR/dataset/raw/videos"

while [ $# -gt 0 ]; do
    case "$1" in
        --period)      PERIOD="$2";  shift 2 ;;
        --minutes)     MINUTES="$2"; shift 2 ;;
        --fps)         FPS="$2";     shift 2 ;;
        --device)      DEVICE="$2";  shift 2 ;;
        --allow-local) ALLOW_LOCAL=1; shift ;;
        *) echo "未知参数: $1（用法: $0 --period day|night [--minutes N]）"; exit 1 ;;
    esac
done

if [ "$PERIOD" != "day" ] && [ "$PERIOD" != "night" ]; then
    echo "错误: --period 必填，取值 day 或 night（归档依据，见实现方案 §0.4）"
    echo "用法: $0 --period day|night [--minutes N] [--fps N] [--device PATH]"
    exit 1
fi

# --- 前置检查 ----------------------------------------------------------

# 取覆盖路径 p 的挂载点的文件系统类型（/proc/mounts 最长前缀匹配）
storage_fstype() {
    awk -v p="$1" '
        {
            m = $2
            if ((m == "/" || p == m || index(p, m "/") == 1) && length(m) > best) {
                best = length(m); type = $3
            }
        }
        END { print type }' /proc/mounts
}

# 素材库落盘体检：dataset/raw/videos 指向 NAS 时，未挂载必须拒绝起录，
# 否则 mkdir 会在本机新建 ~/nas/videos 把录像写进 28GB 系统盘。
check_storage() {
    if [ ! -d "$VIDEO_DIR" ]; then
        echo "错误: 素材库目录不可访问: $VIDEO_DIR"
        if [ -L "$VIDEO_DIR" ]; then
            echo "  dataset/raw/videos 是软链 -> $(readlink "$VIDEO_DIR")"
            echo "  目标不存在 = 素材盘未挂载（或挂载已失效）"
        fi
        echo "  处理: 先挂载素材盘（nas   或   nas status 查看状态），再重试"
        echo "  说明: docs/storage.md"
        exit 1
    fi
    [ -L "$VIDEO_DIR" ] || return 0   # 普通本地目录，不管

    real=$(readlink -f "$VIDEO_DIR")
    fstype=$(storage_fstype "$real")
    case "$fstype" in
        fuse*|nfs*|cifs*|smb*|9p*) return 0 ;;
    esac
    if [ "$ALLOW_LOCAL" -ne 1 ]; then
        echo "错误: 素材库落盘位置不在网络挂载上，拒绝起录"
        echo "  软链: $VIDEO_DIR -> $(readlink "$VIDEO_DIR")"
        echo "  实际: $real  (fstype=${fstype:-unknown})"
        echo "  可能原因: NAS 未挂载，~/nas 只是本地空目录"
        echo "  处理: 先 nas 挂载并确认 nas status 正常；确实要写本地盘加 --allow-local"
        exit 1
    fi
    echo "警告: --allow-local 已启用，素材将写入本地盘 $real"
}

if [ ! -e "$DEVICE" ]; then
    echo "错误: 摄像头设备 $DEVICE 不存在"
    echo "提示: 插着 USB 摄像头开机时应为 /dev/video0（/dev/video1 是板载 CSI）"
    exit 1
fi
# 拒绝板载 CSI 摄像头（不支持 mjpeg，ffmpeg 会段错误）
DEV_NAME=$(cat "/sys/class/video4linux/$(basename "$DEVICE")/name" 2>/dev/null || true)
case "$DEV_NAME" in
    vi-output*|ov5693*)
        echo "错误: $DEVICE 是板载 CSI 摄像头（$DEV_NAME），不支持 mjpeg录制"
        echo "请用 --device /dev/video0 指定 USB 摄像头"
        exit 1 ;;
esac

check_storage

OUT_DIR="$VIDEO_DIR/$PERIOD"
if ! mkdir -p "$OUT_DIR"; then
    echo "错误: 无法创建输出目录 $OUT_DIR"
    exit 1
fi

# 磁盘水位查实际写入盘（不必是项目盘 —— 素材库在 NAS 上）
FREE_MB=$(df -BM --output=avail "$OUT_DIR" | tail -1 | tr -dc '0-9')
if [ -z "$FREE_MB" ] || [ "$FREE_MB" -le "$MIN_FREE_MB" ]; then
    echo "错误: $OUT_DIR 所在磁盘剩余 ${FREE_MB:-未知}MB，低于安全线 ${MIN_FREE_MB}MB，拒绝起录"
    exit 1
fi

LIMIT_ARGS=()
if [ "$MINUTES" -gt 0 ] 2>/dev/null; then
    LIMIT_ARGS=(-t $((MINUTES * 60)))
    echo "== 录制 ${MINUTES} 分钟（每 10 分钟自动分段），到时自动停止，Ctrl-C 可随时停 =="
else
    echo "== 开始录制（每 10 分钟自动分段），Ctrl-C 停止 =="
fi
echo "== 输出目录: $OUT_DIR =="
echo "== 设备: $DEVICE (${DEV_NAME:-unknown})  1080p mjpeg → x264 ultrafast crf23  ${FPS}fps =="

# --- 录制 --------------------------------------------------------------
# 帧率关键坑（2026-11-13 实测）：
#   1) 输入侧 -framerate 15 会被驱动强行改成 30（"driver changed the time per
#      frame from 1/15 to 1/30"），而实际内容只有 ~15.8fps → 容器时间戳与实际
#      内容错位 2 倍，下游抽帧间隔跟着翻倍（实测踩过）。
#   2) 所以只在输出侧用 -r 强制 CFR，输出文件时间轴才准确（实测 15s → 225 帧）。
# Ctrl-C: ffmpeg 收到 SIGINT 后正常收尾当前段，退出码 255/130 视为正常停止
set +e
ffmpeg -hide_banner \
    -f v4l2 -input_format mjpeg -video_size 1920x1080 -i "$DEVICE" \
    -an -r "$FPS" -c:v libx264 -preset ultrafast -crf 23 \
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
