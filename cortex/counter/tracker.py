from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger("cortex.counter.tracker")


class Tracker:
    def __init__(
        self,
        line_start: tuple[int, int] | None,
        line_end: tuple[int, int] | None,
        smoothing_window: int,
    ) -> None:
        self._line_start = line_start
        self._line_end = line_end
        self._smoothing_window = smoothing_window
        self._tracker = None
        self._line_zone = None
        self._seen_ids: set[int] = set()
        self._kalman = None
        self._use_kalman = True
        self._recent_raw_counts: list[int] = []
        self._initialized = False
        self._frame_h = 0
        self._frame_w = 0

    def lazy_init(self, frame_shape: tuple[int, ...]) -> None:
        import supervision as sv

        h, w = frame_shape[:2]
        self._frame_h = h
        self._frame_w = w

        self._tracker = sv.ByteTrack(
            track_activation_threshold=0.3,
            minimum_matching_threshold=0.8,
            frame_rate=10,
        )

        if self._line_start is None or self._line_end is None:
            self._line_start = (0, h // 2)
            self._line_end = (w, h // 2)

        start = sv.Point(*self._line_start)
        end = sv.Point(*self._line_end)
        self._line_zone = sv.LineZone(start=start, end=end)
        self._initialized = True
        logger.info(
            "Tracker initialized: line from %s to %s, frame %dx%d",
            self._line_start,
            self._line_end,
            w,
            h,
        )

    def update(self, detections):
        return self._tracker.update_with_detections(detections)

    def trigger(self, people_detections):
        self._line_zone.trigger(people_detections)

    def set_line_position(self, start, end) -> None:
        import supervision as sv

        self._line_start = start
        self._line_end = end
        self._line_zone = sv.LineZone(start=sv.Point(*start), end=sv.Point(*end))

    def smooth_count(self, raw_person_detections: int) -> tuple[float, float, float]:
        if self._use_kalman:
            if self._kalman is None:
                from filterpy.kalman import KalmanFilter as KF

                kf = KF(dim_x=2, dim_z=1)
                kf.F = np.array([[1.0, 1.0], [0.0, 1.0]])
                kf.H = np.array([[1.0, 0.0]])
                kf.R = np.array([[9.0]])
                kf.Q = np.array([[0.5, 0.0], [0.0, 0.1]])
                kf.P *= 50.0
                kf.x = np.array([[float(raw_person_detections)], [0.0]])
                self._kalman = kf
            self._kalman.predict()
            self._kalman.update(np.array([[float(raw_person_detections)]]))
            smoothed_raw = max(0.0, self._kalman.x[0, 0])

            velocity = float(self._kalman.x[1, 0])
            count_var = float(self._kalman.P[0, 0])
            if smoothed_raw > 0:
                cv = (count_var**0.5) / max(smoothed_raw, 1)
                kalman_confidence = max(0.0, min(1.0, 1.0 - cv))
            else:
                kalman_confidence = 1.0
            return smoothed_raw, velocity, kalman_confidence
        else:
            self._recent_raw_counts.append(raw_person_detections)
            if len(self._recent_raw_counts) > self._smoothing_window:
                self._recent_raw_counts = self._recent_raw_counts[
                    -self._smoothing_window :
                ]
            smoothed_raw = sum(self._recent_raw_counts) / len(self._recent_raw_counts)
            return smoothed_raw, 0.0, 1.0

    @property
    def tracker(self):
        return self._tracker

    @property
    def line_zone(self):
        return self._line_zone

    @property
    def seen_ids(self) -> set[int]:
        return self._seen_ids

    @property
    def kalman(self):
        return self._kalman

    @property
    def recent_raw_counts(self) -> list[int]:
        return self._recent_raw_counts
