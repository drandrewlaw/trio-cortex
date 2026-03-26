# Exp6: Larger VLM Model (Dimension 3 — Detail Accuracy)

**Date:** 2026-03-25
**Best so far:** 77.7/100 (max_crops=2, Qwen3-VL-4B, detail=50.4%)
**Goal:** Break detail accuracy ceiling with larger model
**Machine:** M2 Pro 32GB, 4-bit quantized models

## Experiments

### Exp6a: Qwen3-VL-8B (already downloaded)
- 2x parameters → expect better brand/type identification
- ~5GB model vs 2.5GB current

### Exp6b: Qwen3.5-VL-9B (need to download)
- Latest generation + larger → best detail expected
- ~5.5GB model

## Results

| Trial | Model | Score | People | Vehicle | Detail | Speed | Time |
|-------|-------|-------|--------|---------|--------|-------|------|
| best-4B | Qwen3-VL-4B | 77.7 | 97.6 | 76.6 | 50.4 | 55.5 | 53s |
| Exp6a | Qwen3-VL-8B | TBD | | | | | |
| Exp6b | Qwen3.5-VL-9B | TBD | | | | | |

# Exp7: Aggressive Compression with Large Model

If Exp6 shows detail improvement but speed regression, combine:
- Larger model + 70% compression + max_crops=1
- Goal: keep detail gains while controlling speed

# Exp8: Combined Best

Stack all improvements that worked:
- Best model (from Exp6)
- max_crops=2 (from Exp3)
- Best compression ratio (from Exp7)
- Final production config
