#!/bin/bash
# ONNX → TensorRT engine（TX2 本地执行，默认 fp16）
#
# 用法:
#   ./scripts/build_engine.sh v4                 # 简写，对应 models/birds_yolov8n_640_v4.onnx
#   ./scripts/build_engine.sh models/x.onnx      # 指定 ONNX，engine 输出到同目录同名 .engine
#   ./scripts/build_engine.sh v4 -f              # 覆盖已存在的 engine
#
# engine 与机器/TRT 版本绑定，不入库（*.engine 已在 .gitignore）；ONNX 才是源。

set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
LOG_DIR="$BASE_DIR/logs"

FORCE=0
PREC=fp16
WORKSPACE=1024
TEST_IMAGE=""
ARG=""

usage() {
    cat <<EOF
用法: $(basename "$0") <v1|v2|v3|v4|path/to/x.onnx> [选项]

参数:
  vN                  models/birds_yolov8n_640[_vN].onnx 的简写（v1 无后缀）
  path/to/x.onnx      ONNX 路径，engine 写到同目录同名 .engine

选项:
  -f, --force         覆盖已存在的 .engine
  --fp32              以 fp32 构建（默认 fp16）
  --workspace=MB      TensorRT workspace，默认 1024
  --test-image=PATH   自检用图（默认 .verify/s_night.jpg）
  -h, --help          显示本帮助

日志: logs/build_engine_<名字>_<时间>.log
EOF
}

die() { echo "错误: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
    case "$1" in
        -f|--force)      FORCE=1; shift ;;
        --fp16)          PREC=fp16; shift ;;
        --fp32)          PREC=fp32; shift ;;
        --workspace=*)   WORKSPACE="${1#*=}"; shift ;;
        --test-image=*)  TEST_IMAGE="${1#*=}"; shift ;;
        --test-image)    [ $# -ge 2 ] || die "--test-image 缺少路径"
                         TEST_IMAGE="$2"; shift 2 ;;
        -h|--help)       usage; exit 0 ;;
        -*)              die "未知选项: $1（-h 查看帮助）" ;;
        *)               [ -z "$ARG" ] || die "多余的参数: $1"
                         ARG="$1"; shift ;;
    esac
done
[ -n "$ARG" ] || { usage; exit 1; }

# 解析 ONNX 路径
case "$ARG" in
    v1)     ONNX="$BASE_DIR/models/birds_yolov8n_640.onnx" ;;
    v[2-9]) ONNX="$BASE_DIR/models/birds_yolov8n_640_${ARG}.onnx" ;;
    */*)    ONNX="$ARG" ;;
    *.onnx) ONNX="$BASE_DIR/models/$ARG" ;;
    *)      die "无法识别的参数: $ARG（应为 vN 或 .onnx 路径）" ;;
esac
[ -f "$ONNX" ] || die "ONNX 不存在: $ONNX"

ENGINE="${ONNX%.onnx}.engine"
if [ -f "$ENGINE" ] && [ "$FORCE" -ne 1 ]; then
    die "engine 已存在: $ENGINE（加 -f 覆盖）"
fi
[ -x "$TRTEXEC" ] || die "trtexec 不存在或不可执行: $TRTEXEC"

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/build_engine_$(basename "${ENGINE%.engine}")_$(date +%Y%m%d_%H%M%S).log"

echo "== ONNX → engine =="
echo "onnx:     $ONNX"
echo "engine:   $ENGINE"
echo "精度:     $PREC   workspace: ${WORKSPACE} MiB"
echo "日志:     $LOG"

if systemctl is-active --quiet bird-detector 2>/dev/null; then
    echo "警告: bird-detector 正在运行，构建期间推理会变慢；建议先 sudo systemctl stop bird-detector"
fi

TRT_ARGS=(--onnx="$ONNX" --saveEngine="$ENGINE" --workspace="$WORKSPACE")
if [ "$PREC" = "fp16" ]; then
    TRT_ARGS+=(--fp16)
fi

START=$(date +%s)
set +e
"$TRTEXEC" "${TRT_ARGS[@]}" 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
set -e
[ "$RC" -eq 0 ] || die "trtexec 失败（退出码 $RC，日志: $LOG）"
ELAPSED=$(( $(date +%s) - START ))

[ -f "$ENGINE" ] || die "trtexec 结束但未生成 engine: $ENGINE"
echo
echo "构建完成: $(du -h "$ENGINE" | cut -f1)  耗时 ${ELAPSED}s"
echo "md5: $(md5sum "$ENGINE" | cut -d' ' -f1)"

# 自检：加载 engine + 单帧推理，确认 shape 与类别数正确
echo
echo "== 自检 =="
if [ -z "$TEST_IMAGE" ]; then
    TEST_IMAGE="$BASE_DIR/.verify/s_night.jpg"
fi
# LANG 未设置时 Python 3.6 的 stdout 会退化成 ASCII，显式指定 UTF-8
if PYTHONIOENCODING=utf-8 python3 - "$ENGINE" "$TEST_IMAGE" "$BASE_DIR" <<'PY'
import sys, os, time

engine, test_image, base = sys.argv[1:4]
sys.path.insert(0, base)
import cv2
import numpy as np
from detector.core import Detector

NAMES = ['green', 'blue', 'mixed']
try:
    t0 = time.time()
    det = Detector(engine, NAMES, conf_th=0.5, nms_th=0.45)
    load_s = time.time() - t0
except Exception as e:
    print('自检失败: %s' % e)
    sys.exit(1)

print('加载 %.1fs  输入 %d  类别 %d  anchors %d'
      % (load_s, det.input_size, det.num_classes, det.num_anchors))
if det.input_size != 640:
    print('警告: engine 输入为 %d，与项目口径 640 不一致' % det.input_size)

if test_image and os.path.isfile(test_image):
    frame = cv2.imread(test_image)
    if frame is None:
        print('警告: 无法读取 %s，改用黑图' % test_image)
        frame = np.zeros((1080, 1920, 3), np.uint8)
    else:
        print('测试图: %s (%dx%d)' % (test_image, frame.shape[1], frame.shape[0]))
else:
    print('测试图不存在 (%s)，改用 1920x1080 黑图' % test_image)
    frame = np.zeros((1080, 1920, 3), np.uint8)

t0 = time.time()
dets = det.infer(frame)
ms = (time.time() - t0) * 1000
text = ', '.join('%s %.2f' % (d['name'], d['conf']) for d in dets) or '(无)'
print('推理 %.1f ms  检出 %d: %s' % (ms, len(dets), text))
sys.exit(0)
PY
then
    echo "自检通过"
else
    die "自检失败（engine 可能损坏，见上方输出）"
fi

echo
echo "== 完成 =="
echo "切换服务模型: 修改 service/config.json 的 engine_path → ${ENGINE#"$BASE_DIR"/}"
