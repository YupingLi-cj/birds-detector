#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IoU 跟踪：把逐帧检测关联成会话内 track。

语义见 docs/service.md §3.2：
  - 类别相同 + IoU >= iou_th 才能匹配，宁可换 ID 不静默合并
  - 丢失超过 lost_s 秒关闭 track，ID 永不复用
  - 不做 ReID，鸟离开再回来是新 ID
"""


def iou(a, b):
    """两个 [x1,y1,x2,y2] 框的 IoU，退化框返回 0。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = ax1 if ax1 > bx1 else bx1
    iy1 = ay1 if ay1 > by1 else by1
    ix2 = ax2 if ax2 < bx2 else bx2
    iy2 = ay2 if ay2 < by2 else by2
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    return inter / (area_a + area_b - inter + 1e-9)


class Track(object):
    __slots__ = ('track_id', 'cls_id', 'box', 'created', 'last_seen', 'hits')

    def __init__(self, track_id, cls_id, box, created, last_seen, hits):
        self.track_id = track_id
        self.cls_id = cls_id
        self.box = box
        self.created = created
        self.last_seen = last_seen
        self.hits = hits


class Tracker(object):
    """贪心 IoU 跟踪器。时间统一用 time.monotonic() 秒。"""

    def __init__(self, class_names, iou_th=0.3, lost_s=1.5):
        self.class_names = list(class_names)
        self.iou_th = float(iou_th)
        self.lost_s = float(lost_s)
        self.tracks = []
        self.next_id = 1

    def update(self, dets, now):
        """dets: Detector.infer 的输出。

        返回 (detections, tracks)：
          detections 带 track_id，顺序按 conf 降序；
          tracks 为所有活跃 track（含本帧未命中的）。
        """
        dets = sorted(dets, key=lambda d: d['conf'], reverse=True)

        # 先清掉已经超时的 track，避免参与本帧匹配
        self.tracks = [t for t in self.tracks
                       if now - t.last_seen <= self.lost_s]

        # 候选对：同类 + IoU 达标
        pairs = []
        for di, d in enumerate(dets):
            for ti, t in enumerate(self.tracks):
                if t.cls_id != d['cls']:
                    continue
                v = iou(d['box'], t.box)
                if v >= self.iou_th:
                    pairs.append((v, di, ti))
        pairs.sort(reverse=True)

        used_d = set()
        used_t = set()
        det_tid = {}
        for v, di, ti in pairs:
            if di in used_d or ti in used_t:
                continue
            used_d.add(di)
            used_t.add(ti)
            t = self.tracks[ti]
            t.box = list(dets[di]['box'])
            t.last_seen = now
            t.hits += 1
            det_tid[di] = t.track_id

        # 未匹配的检测新建 track
        for di, d in enumerate(dets):
            if di in det_tid:
                continue
            t = Track(self.next_id, d['cls'], list(d['box']), now, now, 1)
            self.next_id += 1
            self.tracks.append(t)
            det_tid[di] = t.track_id

        # 防御性清理（匹配过程不改变 last_seen 之外的时间）
        self.tracks = [t for t in self.tracks
                       if now - t.last_seen <= self.lost_s]

        detections = []
        for di, d in enumerate(dets):
            detections.append({
                'track_id': det_tid[di],
                'cls_id': d['cls'],
                'cls': d['name'],
                'conf': d['conf'],
                'box': list(d['box']),
            })

        tracks = []
        for t in sorted(self.tracks, key=lambda x: x.track_id):
            tracks.append({
                'track_id': t.track_id,
                'cls_id': t.cls_id,
                'cls': self.class_names[t.cls_id],
                'box': list(t.box),
                'age_s': round(now - t.created, 3),
                'hits': t.hits,
                'lost_s': round(now - t.last_seen, 3),
            })

        return detections, tracks
