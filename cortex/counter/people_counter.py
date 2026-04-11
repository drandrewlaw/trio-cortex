from __future__ import annotations

import logging

import numpy as np

from cortex.counter.annotation import FrameAnnotator
from cortex.counter.calibration import CalibrationManager
from cortex.counter.tiled_detector import TiledDetector
from cortex.counter.tracker import Tracker
from cortex.counter.types import COCO_CLASSES, CountResult, CropInfo

logger = logging.getLogger("cortex.counter.people_counter")


class PeopleCounter:
    def __init__(
        self,
        line_start: tuple[int, int] | None = None,
        line_end: tuple[int, int] | None = None,
        auto_calibrate: bool = True,
        calibration_frames: int = 30,
        correction_factor: float = 1.6,
        smoothing_window: int = 7,
        tiled: bool = True,
    ):
        from cortex.inference.runtime import get_inference_runtime

        yolo_runtime = get_inference_runtime().yolo
        self.detector = TiledDetector(yolo_runtime, tiled)
        self.tracker = Tracker(line_start, line_end, smoothing_window)
        self.calibration = CalibrationManager(
            auto_calibrate, calibration_frames, line_start, line_end
        )
        self.calibration.correction_factor = correction_factor
        self.annotator = FrameAnnotator()
        self._initialized = False
        self._auto_calibrate = auto_calibrate and (line_start is None)
        self._frame_h = 0
        self._frame_w = 0

    def _lazy_init(self, frame_shape: tuple[int, ...]) -> None:
        import supervision as sv

        h, w = frame_shape[:2]
        self._frame_h = h
        self._frame_w = w

        self.tracker._tracker = sv.ByteTrack(
            track_activation_threshold=0.3,
            minimum_matching_threshold=0.8,
            frame_rate=10,
        )

        if self._auto_calibrate:
            start = sv.Point(0, h // 2)
            end = sv.Point(w, h // 2)
            self.tracker._line_zone = sv.LineZone(start=start, end=end)
            self.tracker._line_start = (0, h // 2)
            self.tracker._line_end = (w, h // 2)
            self.tracker._initialized = True
            self.calibration.start_calibration()
        else:
            if self.tracker._line_start is None or self.tracker._line_end is None:
                self.tracker._line_start = (0, h // 2)
                self.tracker._line_end = (w, h // 2)
            start = sv.Point(*self.tracker._line_start)
            end = sv.Point(*self.tracker._line_end)
            self.tracker._line_zone = sv.LineZone(start=start, end=end)
            self.tracker._initialized = True
            logger.info(
                "Counter initialized: line from %s to %s, frame %dx%d",
                self.tracker._line_start,
                self.tracker._line_end,
                w,
                h,
            )

        self._initialized = True

    def _finish_calibration(self) -> None:
        result = self.calibration.finish(
            (self._frame_h, self._frame_w), self._frame_h, self._frame_w
        )
        if result is not None:
            line_start, line_end = result
            self.tracker.set_line_position(line_start, line_end)

    def process(self, frame: np.ndarray) -> CountResult:
        if not self._initialized:
            self._lazy_init(frame.shape)

        xyxy, confidence, class_ids = self.detector.detect(frame)

        import supervision as sv

        detections = sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_ids,
        )

        tracked = self.tracker.update(detections)

        if self.calibration.calibrating:
            self.calibration.increment_frame()
            if tracked.tracker_id is not None:
                for i, tid in enumerate(tracked.tracker_id):
                    cx = float((tracked.xyxy[i][0] + tracked.xyxy[i][2]) / 2)
                    cy = float((tracked.xyxy[i][1] + tracked.xyxy[i][3]) / 2)
                    self.calibration.collect_position(int(tid), cx, cy)
            if self.calibration.check_ready():
                self._finish_calibration()

        people_mask = (
            tracked.class_id == 0 if tracked.class_id is not None else np.array([])
        )
        people_dets = (
            tracked[people_mask]
            if len(people_mask) > 0 and people_mask.any()
            else tracked
        )
        self.tracker.trigger(people_dets)

        by_class: dict[str, int] = {}
        if tracked.class_id is not None:
            for cid in tracked.class_id:
                name = COCO_CLASSES.get(int(cid), f"class_{cid}")
                by_class[name] = by_class.get(name, 0) + 1

        raw_person_detections = int((class_ids == 0).sum()) if len(class_ids) > 0 else 0

        new_ids = []
        new_crops = []
        if tracked.tracker_id is not None:
            for i, tid in enumerate(tracked.tracker_id):
                if tid not in self.tracker.seen_ids:
                    self.tracker.seen_ids.add(tid)
                    new_ids.append(int(tid))
                    x1, y1, x2, y2 = tracked.xyxy[i].astype(int)
                    h, w = frame.shape[:2]
                    pad_x = int((x2 - x1) * 0.1)
                    pad_y = int((y2 - y1) * 0.1)
                    x1 = max(0, x1 - pad_x)
                    y1 = max(0, y1 - pad_y)
                    x2 = min(w, x2 + pad_x)
                    y2 = min(h, y2 + pad_y)
                    crop = frame[y1:y2, x1:x2].copy()
                    cid = (
                        int(tracked.class_id[i]) if tracked.class_id is not None else 0
                    )
                    new_crops.append(
                        CropInfo(
                            track_id=int(tid),
                            class_name=COCO_CLASSES.get(cid, f"class_{cid}"),
                            bbox=(x1, y1, x2, y2),
                            confidence=float(tracked.confidence[i])
                            if tracked.confidence is not None
                            else 0.0,
                            crop=crop,
                        )
                    )

        smoothed_raw, velocity, kalman_confidence = self.tracker.smooth_count(
            raw_person_detections
        )

        corrected_person_count = round(
            smoothed_raw * self.calibration.correction_factor
        )
        corrected_class = dict(by_class)
        corrected_class["person"] = corrected_person_count

        return CountResult(
            people_in=self.tracker.line_zone.in_count,
            people_out=self.tracker.line_zone.out_count,
            total_in=self.tracker.line_zone.in_count,
            total_out=self.tracker.line_zone.out_count,
            current_count=len(tracked),
            detections=len(detections),
            by_class=corrected_class,
            new_track_ids=new_ids,
            new_crops=new_crops,
            velocity=velocity,
            kalman_confidence=kalman_confidence,
            raw_count=raw_person_detections,
        )

    def calibrate_with_reference(self, yolo_count: int, reference_count: int) -> None:
        self.calibration.calibrate_with_reference(yolo_count, reference_count)
        self.correction_factor = self.calibration.correction_factor

    def corrected_count(self, raw_count: int) -> int:
        return self.calibration.corrected_count(raw_count)

    @property
    def calibration_info(self) -> dict:
        return self.calibration.calibration_info

    @property
    def correction_factor(self) -> float:
        return self.calibration.correction_factor

    @correction_factor.setter
    def correction_factor(self, value: float) -> None:
        self.calibration.correction_factor = value

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        if not self._initialized:
            return frame

        xyxy, confidence, class_ids = self.detector.detect(frame)
        import supervision as sv

        detections = sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_ids,
        )
        return self.annotator.annotate(frame, detections, self.tracker.line_zone, {})

    def reset(self) -> None:
        if self.tracker.line_zone:
            self.tracker.line_zone.in_count = 0
            self.tracker.line_zone.out_count = 0
