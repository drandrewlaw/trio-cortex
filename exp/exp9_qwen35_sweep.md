# Exp9: Qwen3.5-VL-4B Autoresearch Sweep

**Date:** 2026-03-26
**Model:** dealignai/Qwen3.5-VL-4B-4bit-MLX-CRACK
**Baseline (single run):** 76.3/100 (max_crops=2, 37.6s/frame)
**Goal:** Find optimal config for Qwen3.5, potentially beat Qwen3's 77.7

## Why Qwen3.5 Deserves Its Own Sweep

- 30% faster than Qwen3 (37s vs 53s) — can afford more crops
- Different architecture may respond differently to prompt/config changes
- Only had 1 run vs Qwen3's 6 runs — not a fair comparison

## Experiments

| Trial | Config | Score | People | Vehicle | Detail | Speed | Time | Keep? |
|-------|--------|-------|--------|---------|--------|-------|------|-------|
| baseline | mc=2 | 76.3 | 98.2 | 70.1 | 45.6 | 68.7 | 37.6s | — |
| 9a | mc=3 | TBD | | | | | | |
| 9b | mc=2, pad=25% | TBD | | | | | | |
| 9c | mc=4 | TBD | | | | | | |
| 9d | mc=3, conf=0.30 | TBD | | | | | | |
