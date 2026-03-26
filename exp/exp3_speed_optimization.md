# Exp3: Autoresearch — Speed Optimization (Dimension 4)

**Date:** 2026-03-25
**Baseline:** 74.9/100 (speed=10.8%, avg 107s/frame)
**Goal:** Reduce avg time to <45s without losing >5% on other metrics
**Dimension:** VLM speed — compression, crop count, skip strategy

## Hypotheses to Test

### H1: Reduce max crops from 5 to 2
- Rationale: 5 crops × ~10s each = 50s overhead. Most frames have 2-3 vehicles.
- Risk: Might miss a vehicle in a crowded scene
- Expected: -30s avg time, minimal accuracy loss

### H2: Increase compression ratio from 50% to 70%
- Rationale: 50% token compression already works. 70% saves more VLM tokens.
- Risk: Might lose fine detail for brand identification
- Expected: -15s avg time, possible -5% detail accuracy

### H3: Skip crop-describe for vehicles, only describe people/animals
- Rationale: Vehicles are mostly parked, VLM full scene can name them
- Risk: Lose vehicle brand ID from crops
- Expected: -40s avg time, -10% detail accuracy

### H4: Reduce scene image resolution (token count)
- Rationale: 4500 visual tokens is expensive. Try 3000 or 2000.
- Risk: Less detail in scene description
- Expected: -10s avg time

## Results

| Trial | Change | Score | People | Vehicle | Detail | Speed | Time | Keep? |
|-------|--------|-------|--------|---------|--------|-------|------|-------|
| baseline | — | 74.9 | 99.2 | 80.0 | 50.9 | 10.8 | 107s | — |
| H1 | max_crops=2 | TBD | | | | | | |
| H2 | compress=70% | TBD | | | | | | |
| H3 | skip vehicle crops | TBD | | | | | | |
| H1+H2 | combined | TBD | | | | | | |
