# Exp4: Autoresearch — Detail Accuracy (Dimension 3)

**Date:** 2026-03-25
**Baseline after H1:** 77.7/100 (detail=50.4%, max_crops=2, avg 53.5s)
**Goal:** Improve detail accuracy from 50% to >70% without losing speed gains
**Dimension:** VLM prompt + crop strategy

## Analysis of Detail Failures

From baseline data, VLM frequently:
1. Hallucinates brands — says "Mercedes" when it's not, "BMW" when unsure
2. Misidentifies types — calls sedans "trucks", SUVs "cars"
3. Ignores color nuance — "black" for dark gray, "blue" for dark blue

## Hypotheses

### H1: Anti-hallucination prompt
- Add "If you cannot clearly identify the make/model, say 'unknown'. Do NOT guess."
- Expected: fewer wrong brands, more "unknown" (safer)

### H2: Larger crop padding (15% → 25%)
- More context around the vehicle helps identify it
- Expected: better brand/type identification

### H3: Two-pass crop — first identify type, then brand
- Pass 1: "Is this a sedan, SUV, truck, van, or pickup?"
- Pass 2: "What make/model is this [type]?"
- Expected: better accuracy but slower

## Results

| Trial | Change | Score | People | Vehicle | Detail | Speed | Time | Keep? |
|-------|--------|-------|--------|---------|--------|-------|------|-------|
| H1 baseline | max_crops=2 | 77.7 | 97.6 | 76.6 | 50.4 | 55.5 | 53.5s | — |
