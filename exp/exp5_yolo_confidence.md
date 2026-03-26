# Exp5: Autoresearch — YOLO Confidence Sweep (Dimension 2)

**Date:** 2026-03-25
**Best so far:** 77.7/100 (Exp3-H1, max_crops=2)
**Goal:** Improve vehicle accuracy from 76.6% to >85%
**Dimension:** YOLO confidence threshold

## Analysis
- Current confidence=0.25, low threshold → possible false positives (detecting shadows as cars)
- Tiled mode may double-detect same vehicle at tile boundaries despite NMS
- Vehicle accuracy 76.6% suggests ~1 in 4 frames has wrong count

## Experiments
Test confidence values: 0.15, 0.20, 0.30, 0.35, 0.40

## Results

| Trial | Confidence | Score | People | Vehicle | Detail | Speed | Time |
|-------|-----------|-------|--------|---------|--------|-------|------|
| baseline | 0.25 | 77.7 | 97.6 | 76.6 | 50.4 | 55.5 | 53.5s |
