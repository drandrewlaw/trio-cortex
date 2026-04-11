"""Adaptive motion detection — self-calibrating threshold using VLM feedback.

Instead of hardcoded pixel diff threshold, the system learns from
VLM's judgments to calibrate what "real motion" looks like for this camera.

Calibration loop:
  1. First N frames: always run VLM (calibration mode)
  2. Record pixel_diff values paired with VLM judgment (changed/unchanged)
  3. Compute optimal threshold = midpoint between no-change and real-change diffs
  4. Periodically re-calibrate (every M cycles, force VLM to check accuracy)
  5. If VLM disagrees with threshold decision → adjust threshold

This is Procedural Memory in action — the system learns its own parameters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger("cortex.adaptive_motion")


@dataclass
class CalibrationSample:
    pixel_diff: float
    vlm_says_changed: bool


class AdaptiveMotionDetector:
    """Self-calibrating motion detector that learns from VLM feedback."""

    def __init__(
        self,
        initial_threshold: float = 0.01,
        calibration_cycles: int = 10,
        recalibrate_every: int = 50,
    ):
        self.threshold = initial_threshold
        self.calibration_cycles = calibration_cycles
        self.recalibrate_every = recalibrate_every

        self._prev_frame: np.ndarray | None = None
        self._samples: list[CalibrationSample] = []
        self._cycle_count: int = 0
        self._calibrated: bool = False
        self._last_diff: float = 0.0

        # Stats
        self._false_positives = 0  # threshold said motion, VLM said no change
        self._false_negatives = 0  # threshold said no motion, but should have checked
        self._true_positives = 0
        self._true_negatives = 0

    @property
    def is_calibrating(self) -> bool:
        """True if still in initial calibration phase."""
        return self._cycle_count < self.calibration_cycles

    @property
    def needs_recalibration(self) -> bool:
        """True if it's time for a periodic recalibration check."""
        if not self._calibrated:
            return False
        return self._cycle_count % self.recalibrate_every == 0

    def compute_diff(self, frame: np.ndarray) -> float:
        """Compute pixel difference between current and previous frame."""
        if self._prev_frame is None:
            self._prev_frame = frame
            return 1.0  # first frame = max diff

        # Downsample for speed
        small_curr = frame[:, ::4, ::4]
        small_prev = self._prev_frame[:, ::4, ::4]
        diff = float(
            np.abs(small_curr.astype(np.float32) - small_prev.astype(np.float32)).mean()
        )

        self._prev_frame = frame
        self._last_diff = diff
        self._cycle_count += 1
        return diff

    def should_run_vlm(self, frame: np.ndarray) -> tuple[bool, str]:
        """Decide whether to run VLM based on adaptive threshold.

        Returns: (should_run, reason)
        """
        diff = self.compute_diff(frame)

        # During calibration: always run VLM
        if self.is_calibrating:
            return (
                True,
                f"calibrating ({self._cycle_count}/{self.calibration_cycles}), diff={diff:.4f}",
            )

        # Periodic recalibration check: force VLM
        if self.needs_recalibration:
            return (
                True,
                f"recalibration check (cycle {self._cycle_count}), diff={diff:.4f}",
            )

        # Normal operation: use learned threshold
        if diff > self.threshold:
            return (
                True,
                f"motion detected (diff={diff:.4f} > threshold={self.threshold:.4f})",
            )
        else:
            return (
                False,
                f"no motion (diff={diff:.4f} < threshold={self.threshold:.4f})",
            )

    def record_vlm_feedback(self, vlm_says_changed: bool):
        """Record VLM's judgment to improve threshold.

        Call this AFTER running VLM with the result of whether
        the scene actually changed.
        """
        sample = CalibrationSample(
            pixel_diff=self._last_diff,
            vlm_says_changed=vlm_says_changed,
        )
        self._samples.append(sample)

        # Track accuracy
        predicted_motion = self._last_diff > self.threshold
        if predicted_motion and not vlm_says_changed:
            self._false_positives += 1
        elif not predicted_motion and vlm_says_changed:
            self._false_negatives += 1
        elif predicted_motion and vlm_says_changed:
            self._true_positives += 1
        else:
            self._true_negatives += 1

        # Recalibrate after enough samples
        if len(self._samples) >= self.calibration_cycles and not self._calibrated:
            self._calibrate()
        elif self.needs_recalibration and len(self._samples) > self.calibration_cycles:
            self._calibrate()

    def _calibrate(self):
        """Compute optimal threshold from collected samples."""
        changed_diffs = [s.pixel_diff for s in self._samples if s.vlm_says_changed]
        unchanged_diffs = [
            s.pixel_diff for s in self._samples if not s.vlm_says_changed
        ]

        old_threshold = self.threshold

        if unchanged_diffs:
            # Set threshold ABOVE the noise floor (95th percentile of unchanged diffs)
            # This ensures normal scene variation (sun, shadows) doesn't trigger VLM
            sorted_unchanged = sorted(unchanged_diffs)
            p95_idx = min(len(sorted_unchanged) - 1, int(len(sorted_unchanged) * 0.95))
            noise_ceiling = sorted_unchanged[p95_idx]

            if changed_diffs:
                # If we have real change examples, set threshold between noise and real change
                min_real_change = min(changed_diffs)
                if min_real_change > noise_ceiling:
                    self.threshold = (
                        noise_ceiling + (min_real_change - noise_ceiling) * 0.3
                    )
                else:
                    # Changed and unchanged overlap — use 1.5x noise ceiling
                    self.threshold = noise_ceiling * 1.5
            else:
                # No real changes seen yet — set 1.5x above noise
                self.threshold = noise_ceiling * 1.5

        elif changed_diffs:
            # Only have changed samples: set threshold below min changed
            self.threshold = min(changed_diffs) * 0.5
        else:
            pass  # keep initial threshold

        # Clamp to reasonable range
        self.threshold = max(0.001, min(0.1, self.threshold))

        self._calibrated = True

        # Log calibration result
        total = (
            self._true_positives
            + self._true_negatives
            + self._false_positives
            + self._false_negatives
        )
        accuracy = (self._true_positives + self._true_negatives) / max(total, 1) * 100

        logger.info(
            "ADAPTIVE THRESHOLD CALIBRATED: %.4f → %.4f | "
            "samples=%d (changed=%d, unchanged=%d) | "
            "accuracy=%.0f%% (TP=%d, TN=%d, FP=%d, FN=%d)",
            old_threshold,
            self.threshold,
            len(self._samples),
            len([s for s in self._samples if s.vlm_says_changed]),
            len([s for s in self._samples if not s.vlm_says_changed]),
            accuracy,
            self._true_positives,
            self._true_negatives,
            self._false_positives,
            self._false_negatives,
        )

    @property
    def stats(self) -> dict:
        total = (
            self._true_positives
            + self._true_negatives
            + self._false_positives
            + self._false_negatives
        )
        return {
            "threshold": round(self.threshold, 5),
            "calibrated": self._calibrated,
            "samples": len(self._samples),
            "accuracy_pct": round(
                (self._true_positives + self._true_negatives) / max(total, 1) * 100
            ),
            "false_positive_rate": round(self._false_positives / max(total, 1) * 100),
            "cycle_count": self._cycle_count,
        }

    def force_threshold(self, value: float):
        """Override threshold (for testing or manual tuning)."""
        old = self.threshold
        self.threshold = value
        self._calibrated = True
        logger.info("Threshold forced: %.4f → %.4f", old, value)
