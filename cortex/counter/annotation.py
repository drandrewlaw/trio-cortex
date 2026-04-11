from __future__ import annotations

import cv2
import numpy as np


class FrameAnnotator:
    def annotate(
        self,
        frame: np.ndarray,
        detections,
        line_zone,
        by_class: dict[str, int],
    ) -> np.ndarray:
        import supervision as sv

        annotated = frame.copy()
        box_annotator = sv.BoxAnnotator(thickness=2)
        sv.LabelAnnotator(text_scale=0.5, text_thickness=1)
        line_annotator = sv.LineZoneAnnotator(thickness=2)

        annotated = box_annotator.annotate(annotated, detections)
        annotated = line_annotator.annotate(annotated, line_zone)

        cv2.putText(
            annotated,
            f"IN: {line_zone.in_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            annotated,
            f"OUT: {line_zone.out_count}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
        )

        return annotated
