from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from cortex.counter.types import _CLASS_NAME_TO_ID

if TYPE_CHECKING:
    from cortex.inference.yolo import DetectResult


class TiledDetector:
    def __init__(self, yolo_runtime, tiled: bool) -> None:
        self._yolo_runtime = yolo_runtime
        self._tiled = tiled

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._tiled:
            return self._detect_tiled(frame)
        result = self._yolo_runtime.detect(frame)
        return self._detect_result_to_arrays(result)

    @staticmethod
    def _detect_result_to_arrays(
        result: DetectResult,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not result.detections:
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)
        xyxy = np.array([d.bbox for d in result.detections], dtype=np.float64)
        confs = np.array([d.confidence for d in result.detections], dtype=np.float64)
        class_ids = np.array(
            [_CLASS_NAME_TO_ID.get(d.class_name, -1) for d in result.detections],
            dtype=int,
        )
        return xyxy, confs, class_ids

    def _detect_tiled(
        self,
        frame: np.ndarray,
        tiles: tuple[int, int] = (2, 2),
        overlap: float = 0.3,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = frame.shape[:2]
        rows, cols = tiles
        step_h, step_w = h // rows, w // cols
        all_boxes, all_confs, all_classes = [], [], []

        for r in range(rows):
            for c in range(cols):
                y1 = max(0, r * step_h - int(step_h * overlap / 2))
                x1 = max(0, c * step_w - int(step_w * overlap / 2))
                y2 = min(h, y1 + int(step_h * (1 + overlap)))
                x2 = min(w, x1 + int(step_w * (1 + overlap)))
                tile = frame[y1:y2, x1:x2]
                result = self._yolo_runtime.detect(tile)
                xyxy, conf, cids = self._detect_result_to_arrays(result)
                if len(xyxy) > 0:
                    xyxy[:, [0, 2]] += x1
                    xyxy[:, [1, 3]] += y1
                    all_boxes.append(xyxy)
                    all_confs.append(conf)
                    all_classes.append(cids)

        result = self._yolo_runtime.detect(frame)
        xyxy, conf, cids = self._detect_result_to_arrays(result)
        if len(xyxy) > 0:
            all_boxes.append(xyxy)
            all_confs.append(conf)
            all_classes.append(cids)

        if not all_boxes:
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

        boxes = np.vstack(all_boxes)
        confs = np.concatenate(all_confs)
        classes = np.concatenate(all_classes)

        keep = self._nms(boxes, confs, iou_threshold=0.5)
        return boxes[keep], confs[keep], classes[keep]

    @staticmethod
    def _nms(
        boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5
    ) -> np.ndarray:
        order = scores.argsort()[::-1]
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            if len(order) == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_r = (boxes[rest, 2] - boxes[rest, 0]) * (
                boxes[rest, 3] - boxes[rest, 1]
            )
            iou = inter / (area_i + area_r - inter + 1e-6)
            order = rest[iou < iou_threshold]
        return np.array(keep, dtype=int)
