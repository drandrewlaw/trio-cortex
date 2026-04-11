from __future__ import annotations

import logging
from collections import defaultdict


logger = logging.getLogger("cortex.counter.calibration")


class CalibrationManager:
    def __init__(
        self,
        auto_calibrate: bool,
        calibration_frames: int,
        line_start: tuple[int, int] | None,
        line_end: tuple[int, int] | None,
    ) -> None:
        self._auto_calibrate = auto_calibrate and (line_start is None)
        self._calibration_frames = calibration_frames
        self._calibrating = False
        self._cal_frame_count = 0
        self._calibration_positions: list[tuple[float, float, float, float]] = []
        self._correction_samples: list[tuple[int, int]] = []
        self.correction_factor: float = 1.6

    def start_calibration(self) -> None:
        if self._auto_calibrate:
            self._calibrating = True
            self._cal_frame_count = 0
            self._calibration_positions = []
            logger.info(
                "Auto-calibrating: observing movement for %d frames...",
                self._calibration_frames,
            )

    def collect_position(self, track_id: int, cx: float, cy: float) -> None:
        self._calibration_positions.append(
            (cx, cy, float(track_id), float(self._cal_frame_count))
        )

    def check_ready(self) -> bool:
        return self._cal_frame_count >= self._calibration_frames

    def increment_frame(self) -> None:
        self._cal_frame_count += 1

    @property
    def calibrating(self) -> bool:
        return self._calibrating

    @calibrating.setter
    def calibrating(self, value: bool) -> None:
        self._calibrating = value

    def finish(
        self, frame_shape: tuple[int, ...], frame_h: int, frame_w: int
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
        """Analyze collected positions and return optimal line endpoints."""
        self._calibrating = False
        h, w = frame_h, frame_w

        if len(self._calibration_positions) < 4:
            logger.info(
                "Auto-calibration: insufficient movement data. Using center horizontal line."
            )
            return (0, h // 2), (w, h // 2)

        tracks: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for cx, cy, tid, _ in self._calibration_positions:
            tracks[int(tid)].append((cx, cy))

        dx_total, dy_total = 0.0, 0.0
        vectors = 0
        for tid, positions in tracks.items():
            if len(positions) >= 2:
                dx = positions[-1][0] - positions[0][0]
                dy = positions[-1][1] - positions[0][1]
                dx_total += dx
                dy_total += dy
                vectors += 1

        if vectors == 0 or (abs(dx_total) < 5 and abs(dy_total) < 5):
            logger.info(
                "Auto-calibration: no dominant direction. Using center horizontal line."
            )
            return (0, h // 2), (w, h // 2)

        if abs(dx_total) > abs(dy_total):
            line_start = (w // 2, 0)
            line_end = (w // 2, h)
            direction = "left-right"
        else:
            line_start = (0, h // 2)
            line_end = (w, h // 2)
            direction = "up-down"

        logger.info(
            "Auto-calibration complete: dominant flow is %s (dx=%.0f, dy=%.0f, %d tracks). "
            "Line: %s to %s",
            direction,
            dx_total,
            dy_total,
            vectors,
            line_start,
            line_end,
        )
        return line_start, line_end

    def calibrate_with_reference(self, yolo_count: int, reference_count: int) -> None:
        if yolo_count > 0 and reference_count > 0:
            self._correction_samples.append((yolo_count, reference_count))
            if len(self._correction_samples) > 20:
                self._correction_samples = self._correction_samples[-20:]
            ratios = [ref / yolo for yolo, ref in self._correction_samples if yolo > 0]
            if ratios:
                ratios.sort()
                mid = len(ratios) // 2
                self.correction_factor = ratios[mid]
                logger.info(
                    "Correction factor updated: %.2fx (%d samples)",
                    self.correction_factor,
                    len(self._correction_samples),
                )

    def corrected_count(self, raw_count: int) -> int:
        return round(raw_count * self.correction_factor)

    @property
    def calibration_info(self) -> dict:
        return {
            "correction_factor": round(self.correction_factor, 3),
            "samples": len(self._correction_samples),
            "calibrated": self.correction_factor != 1.0,
        }
