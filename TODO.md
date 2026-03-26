# Trio Enterprise — TODO

## ~~P0-1: Pipeline Unification~~ ✅ DONE (2026-03-26)

5 cameras on unified pipeline architecture:
- home/xyzz → RTSP (real Reolink)
- foottraffic/1234 → EarthCam Times Square Street (NYC)
- security/1234 → EarthCam Marco Island Bike Shop (FL)
- fund/1234 → EarthCam Dublin Temple Bar (Ireland)
- airport/1234 → EarthCam Chicago Midway Airport (IL)

Old pipelines deleted. Only pipeline_unified.py remains.
Shared inference via trio-core API (~80MB per pipeline).

## ~~P0-2: trio-core Open Source~~ ✅ DONE (2026-03-26)

- Stripped to pure inference engine (-5163 lines of application code)
- 4-round multi-persona review (Security Expert, ML Engineer, Tech Beginner, OSS Contributor)
- BFG cleaned git history (IPs, passwords, DB blobs removed)
- README 8/10 score: quickstart, glossary, troubleshooting, examples
- Security fixes: code injection, body limits, timing attack, tracker bug
- GitHub: public, issue templates, good-first-issues, SECURITY.md
- https://github.com/machinefi/trio-core — PUBLIC

## P0-3: Intelligence Synthesis Layer — NEXT

5 pipelines producing data. Build the "wow" layer:
- [ ] Temporal Analyzer: hourly/daily/weekly trends, period-over-period comparison
- [ ] Pattern Miner: recurring entities (e.g. "delivery at 3:30pm daily")
- [ ] Duration Tracker: entity dwell time (e.g. "van parked for 2 hours")
- [ ] Intelligence Synthesizer: natural language briefs combining all signals
- [ ] Proactive Alerts: push notifications, daily summaries, weekly reports
- [ ] Airport cross-correlation: VLM aircraft detection + FlightAware API → flight ID
- [ ] Goal: "event logger" → "intelligence platform"

## P1: This Week

### Frontend
- [ ] Scene-specific analytics views for fund/security/airport
- [ ] Airport dashboard: aircraft count, movements/hour
- [ ] Fund dashboard: foot traffic trend, demographics
- [ ] Security dashboard: incident timeline, vehicle dwell time
- [ ] Start Cloudflare tunnel for public demo

### trio-core OSS Growth
- [ ] GitHub Actions CI (pytest + ruff on push)
- [ ] Respond to first issues/PRs
- [ ] HackerNews / Reddit launch post
- [ ] PyPI publish v0.9.0 with inference_server

### Code Hygiene
- [ ] Commit + push trio-cortex latest (api/ moved here)
- [ ] Commit + push trio-console latest
- [ ] Update ARCHITECTURE.md with 5-pipeline setup

## P2: Next Week

### Autoresearch Productization
- [ ] Grounding DINO + SAM for auto-labeling ($0/camera)
- [ ] Optuna Bayesian optimization
- [ ] Drift detection (KL divergence)
- [ ] Auto-tune API: POST /api/cameras/{id}/auto-tune
- [ ] "Plug camera, magic happens"

### Data Sources
- [ ] UCF-Crime dataset for diverse security scenarios
- [ ] FlightAware API for airport cross-correlation
- [ ] More EarthCam sources

## P3: Monthly

### Multi-Agent Camera Intelligence
- [ ] Cross-camera entity linking
- [ ] Temporal reasoning across cameras
- [ ] Unified knowledge graph
- [ ] Mirofish-inspired multi-agent discussion

### VLM
- [ ] Wait for mlx-community Qwen3.5-VL official quantization
- [ ] Per-scene model selection
- [ ] Re-run autoresearch with new models

### Enterprise
- [ ] SSO / RBAC (LiteLLM enterprise model)
- [ ] Audit logging
- [ ] Multi-GPU inference scaling
