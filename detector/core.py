#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C2 推理器核心 —— TensorRT 8.2 + numpy 前后处理（代码资产核心，写一次三处用）

使用位置:
  - 阶段0 预标注: COCO engine（models/yolov8n_coco.engine）+ COCO 80 类
  - 阶段2 上线:   自家 3 类 engine + ['green', 'blue', 'mixed']
  - 调试工具

依赖（全部来自 apt，兼容 Python 3.6 / numpy 1.13 / cv2 3.2）:
  python3-libnvinfer (TensorRT 8.2) / python3-pycuda / python3-opencv

接口:
    det = Detector(engine_path, class_names, conf_th=0.5, nms_th=0.45)
    results = det.infer(frame_bgr)
    # results: [{'cls': int, 'name': str, 'conf': float, 'box': [x1,y1,x2,y2]}, ...]
    # box 为原图像素坐标；conf < conf_th 的检测不返回
"""

from __future__ import print_function

import numpy as np
import cv2
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401  # 进程级 CUDA context 初始化


class Detector(object):
    """TensorRT YOLOv8 检测器（单输入单输出 engine）。

    :param engine_path: trtexec 生成的 .engine 路径
    :param class_names:  类别名列表，如 COCO 80 类或 ['green', 'blue', 'mixed']
    :param conf_th:     置信度阈值，低于此值的检测丢弃
    :param nms_th:      NMS IoU 阈值
    :param verbose:     True 时 TRT 日志级别提升为 INFO
    """

    def __init__(self, engine_path, class_names, conf_th=0.5, nms_th=0.45,
                 verbose=False):
        self.class_names = list(class_names)
        self.conf_th = float(conf_th)
        self.nms_th = float(nms_th)

        self.logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            engine_data = f.read()
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_data)
        if self.engine is None:
            raise RuntimeError('engine 反序列化失败: %s' % engine_path)
        self.context = self.engine.create_execution_context()

        # 识别输入/输出 binding（YOLOv8 导出图恒为单输入单输出）
        self.input_idx = None
        self.output_idx = None
        for i in range(self.engine.num_bindings):
            if self.engine.binding_is_input(i):
                if self.input_idx is not None:
                    raise RuntimeError('engine 有多个输入 binding，不支持')
                self.input_idx = i
            else:
                if self.output_idx is not None:
                    raise RuntimeError('engine 有多个输出 binding，不支持')
                self.output_idx = i
        if self.input_idx is None or self.output_idx is None:
            raise RuntimeError('engine binding 识别失败（期望单输入单输出）')

        in_shape = tuple(self.engine.get_binding_shape(self.input_idx))
        if len(in_shape) != 4 or in_shape[2] != in_shape[3]:
            raise RuntimeError('意外的输入 shape: %s（期望 NCHW 正方形）' % (in_shape,))
        self.input_size = int(in_shape[2])  # 以 engine 实际尺寸为准，而非假设 640

        out_shape = tuple(self.engine.get_binding_shape(self.output_idx))
        # YOLOv8 输出: (1, 4+num_classes, num_anchors)
        self.num_classes = int(out_shape[1]) - 4
        self.num_anchors = int(out_shape[2])
        if self.num_classes != len(self.class_names):
            raise RuntimeError('engine 类别数 %d 与 class_names 数量 %d 不符'
                               % (self.num_classes, len(self.class_names)))

        # 显存分配 + binding 表（fp16 flag 只影响内部层，IO binding 保持 float32）
        self.d_input = cuda.mem_alloc(int(np.prod(in_shape)) * 4)
        self.d_output = cuda.mem_alloc(int(np.prod(out_shape)) * 4)
        self.bindings = [None] * self.engine.num_bindings
        self.bindings[self.input_idx] = int(self.d_input)
        self.bindings[self.output_idx] = int(self.d_output)
        self._output_host = np.empty(out_shape, dtype=np.float32)

    # ------------------------------------------------------------------
    # 前处理
    # ------------------------------------------------------------------
    def _letterbox(self, frame_bgr):
        """保持长宽比缩放到 input_size 见方，灰边(114)居中填充。

        返回 (canvas, scale, pad_x, pad_y)。"""
        h0, w0 = frame_bgr.shape[:2]
        size = self.input_size
        scale = min(size / float(h0), size / float(w0))
        new_w = int(round(w0 * scale))
        new_h = int(round(h0 * scale))
        resized = cv2.resize(frame_bgr, (new_w, new_h))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        return canvas, scale, pad_x, pad_y

    @staticmethod
    def _preprocess(canvas):
        """BGR canvas → float32 NCHW RGB /255，连续内存。"""
        img = canvas[:, :, ::-1]                  # BGR -> RGB
        img = img.transpose(2, 0, 1)[np.newaxis]  # HWC -> 1CHW
        img = np.ascontiguousarray(img, dtype=np.float32)
        img *= (1.0 / 255.0)
        return img

    # ------------------------------------------------------------------
    # 后处理
    # ------------------------------------------------------------------
    def _nms(self, boxes_xyxy, scores, nms_th):
        """贪心 NMS。boxes: (N,4) xyxy, scores: (N,)。返回保留索引列表。"""
        idxs = np.argsort(scores)[::-1]
        keep = []
        while idxs.size > 0:
            i = int(idxs[0])
            keep.append(i)
            if idxs.size == 1:
                break
            rest = idxs[1:]
            xx1 = np.maximum(boxes_xyxy[i, 0], boxes_xyxy[rest, 0])
            yy1 = np.maximum(boxes_xyxy[i, 1], boxes_xyxy[rest, 1])
            xx2 = np.minimum(boxes_xyxy[i, 2], boxes_xyxy[rest, 2])
            yy2 = np.minimum(boxes_xyxy[i, 3], boxes_xyxy[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_i = (boxes_xyxy[i, 2] - boxes_xyxy[i, 0]) * \
                     (boxes_xyxy[i, 3] - boxes_xyxy[i, 1])
            area_r = (boxes_xyxy[rest, 2] - boxes_xyxy[rest, 0]) * \
                     (boxes_xyxy[rest, 3] - boxes_xyxy[rest, 1])
            iou = inter / (area_i + area_r - inter + 1e-9)
            idxs = rest[iou <= nms_th]
        return keep

    def _postprocess(self, raw_output, scale, pad_x, pad_y, frame_hw):
        """解析 TRT 原始输出 (1, 4+C, A) → 检测列表（原图像素坐标）。

        raw_output 中前 4 通道为 letterbox 坐标系下的 cxcywh（像素），
        其后 C 通道为各类分数（已 sigmoid）。逐类 NMS。"""
        pred = raw_output[0]                    # (4+C, A)
        boxes_lb = pred[:4, :].T                # (A, 4) cxcywh
        cls_scores = pred[4:, :]                # (C, A)

        cls_ids = np.argmax(cls_scores, axis=0)  # (A,)
        max_scores = np.max(cls_scores, axis=0)  # (A,)
        mask = max_scores >= self.conf_th
        if not np.any(mask):
            return []

        boxes_lb = boxes_lb[mask]
        scores = max_scores[mask]
        cls_ids = cls_ids[mask]

        # cxcywh -> xyxy（letterbox 坐标系）
        xyxy = np.empty_like(boxes_lb)
        xyxy[:, 0] = boxes_lb[:, 0] - boxes_lb[:, 2] / 2.0
        xyxy[:, 1] = boxes_lb[:, 1] - boxes_lb[:, 3] / 2.0
        xyxy[:, 2] = boxes_lb[:, 0] + boxes_lb[:, 2] / 2.0
        xyxy[:, 3] = boxes_lb[:, 1] + boxes_lb[:, 3] / 2.0

        # 逐类 NMS：不同类不互相抑制
        final = []
        for c in np.unique(cls_ids):
            m = cls_ids == c
            sub = xyxy[m]
            sub_scores = scores[m]
            sub_local = self._nms(sub, sub_scores, self.nms_th)
            for li in sub_local:
                final.append((sub[li], sub_scores[li], int(c)))

        if not final:
            return []

        # letterbox 坐标 → 原图像素坐标，并裁剪到画面内
        h0, w0 = frame_hw
        results = []
        for box, conf, c in final:
            x1 = (float(box[0]) - pad_x) / scale
            y1 = (float(box[1]) - pad_y) / scale
            x2 = (float(box[2]) - pad_x) / scale
            y2 = (float(box[3]) - pad_y) / scale
            x1 = min(max(x1, 0.0), float(w0 - 1))
            y1 = min(max(y1, 0.0), float(h0 - 1))
            x2 = min(max(x2, 0.0), float(w0 - 1))
            y2 = min(max(y2, 0.0), float(h0 - 1))
            results.append({
                'cls': c,
                'name': self.class_names[c],
                'conf': float(conf),
                'box': [x1, y1, x2, y2],
            })
        return results

    # ------------------------------------------------------------------
    def infer(self, frame_bgr):
        """对一帧 BGR 图像推理。

        返回 [{'cls', 'name', 'conf', 'box'}]（box 为原图像素 xyxy，
        conf < conf_th 的检测不出现）。"""
        canvas, scale, pad_x, pad_y = self._letterbox(frame_bgr)
        inp = self._preprocess(canvas)

        cuda.memcpy_htod(self.d_input, inp)
        ok = self.context.execute_v2(self.bindings)
        if not ok:
            raise RuntimeError('TRT execute_v2 执行失败')
        cuda.memcpy_dtoh(self._output_host, self.d_output)

        return self._postprocess(self._output_host, scale, pad_x, pad_y,
                                 frame_bgr.shape[:2])
