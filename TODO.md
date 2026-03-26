# Trio Enterprise — TODO

## ~~P0-1: Pipeline Unification~~ ✅ DONE (2026-03-26)

All 5 accounts migrated to unified pipeline architecture:
- home/xyzz → RTSP (real Reolink camera)
- foottraffic/1234 → EarthCam Times Square Street
- security/1234 → EarthCam Marco Island Bike Shop
- fund/1234 → EarthCam Dublin Temple Bar
- airport/1234 → EarthCam Chicago Midway Airport

Old code deleted: pipeline.py, pipeline_stream.py, pipeline_earthcam.py
Only pipeline_unified.py remains (6-layer architecture, shared inference via trio-core API).

## P0-2: trio-core Open Source

Strip enterprise-specific code, keep pure inference engine:
- [ ] Remove hardcoded demo users/tenants from auth.py
- [ ] Remove tenant isolation logic (enterprise layer, not inference)
- [ ] Keep core: /api/inference/detect, /api/inference/crop-describe, TrioCore engine
- [ ] Keep CLI: trio serve, trio analyze, trio webcam
- [ ] Move console routers (events, cameras, chat, alerts, insights, intelligence, reports) to trio-cortex or a separate trio-api package
- [ ] Update README: "fastest local VLM inference engine for Apple Silicon"
- [ ] Ensure pip install trio-core works standalone
- [ ] PyPI publish new version
- [ ] License: MIT (already)

## P0-3: Intelligence Synthesis Layer

Now have 5 pipelines producing data. Build the "wow" layer:
- [ ] Temporal Analyzer: hourly/daily/weekly trends, period-over-period comparison
- [ ] Pattern Miner: recurring entities (e.g. "delivery at 3:30pm daily")
- [ ] Duration Tracker: entity dwell time (e.g. "van parked for 2 hours")
- [ ] Intelligence Synthesizer: natural language briefs
- [ ] Proactive Alerts: push notifications, daily summaries
- [ ] Airport cross-correlation: VLM aircraft detection + FlightAware API → flight identification
- [ ] Goal: transform from "event logger" to "intelligence platform"

## P1: This Week

### Frontend Polish
- [ ] Scene-specific analytics views for fund/security/airport tenants
- [ ] Airport dashboard: aircraft count, movements/hour, airline distribution
- [ ] Fund dashboard: foot traffic trend, demographic analysis
- [ ] Security dashboard: incident timeline, vehicle dwell time

### Code Hygiene
- [ ] Commit + push all latest changes (trio-core, trio-cortex, trio-console)
- [ ] Update README.md and ARCHITECTURE.md with 5-pipeline setup
- [ ] Clean up memory files (old feedback/project memos)

## P2: Next Week

### Autoresearch Productization
- [ ] Grounding DINO + SAM for auto-labeling ($0/camera)
- [ ] Optuna Bayesian optimization
- [ ] Drift detection (KL divergence)
- [ ] Auto-tune API: POST /api/cameras/{id}/auto-tune

### Data Sources
- [ ] UCF-Crime dataset for security scenario testing
- [ ] More EarthCam sources (retail, parking lot)
- [ ] FlightAware API integration for airport cross-correlation

## P3: Monthly

### Multi-Agent Camera Intelligence
- [ ] Cross-camera entity linking
- [ ] Temporal reasoning across cameras
- [ ] Unified knowledge graph
- [ ] Mirofish-inspired multi-agent discussion

### VLM Upgrade
- [ ] Wait for mlx-community Qwen3.5-VL official 4bit
- [ ] Per-scene model selection (home=4B, retail=8B)
- [ ] Re-run autoresearch with new models
