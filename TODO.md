# Trio Enterprise — TODO

## Done ✅

- Pipeline Unification — 5 cameras, unified 6-layer architecture
- trio-core Open Source — public on GitHub, 4-round review, BFG cleaned
- Shared Inference — VLM+YOLO loaded once, pipelines ~80MB each
- Synthesis Engine v1 — baseline + dwell + pattern mining + anomaly scoring
- Entity Identity — spatial anchoring + appearance key + user labeling
- System Metrics — /status page with 4-layer dashboard + hardware gauges
- GLOSSARY.md — standardized metric definitions
- Autoresearch — 8 experiments, best config found (78.9/100)
- EarthCam continuous stream — MOG2 motion detection (was polling)
- SOTA pipeline — hash + MOG2 + YOLO gate + temporal context

## P0: Scene Understanding (next)

### Research: World Model vs Specific Modules
- Investigating: is "Routine Detector → Event Classifier → Procedural Learning" the right abstraction?
- Or should we build a more general "Scene World Model" that subsumes all three?
- Key question: what approach works for ANY scene type (home/retail/security/airport)?
- Agent researching SOTA: CoALA, world models, scene graphs, Palantir ontology

### Pending Implementation (after research)
- [ ] Per-entity routine learning ("Tesla leaves 8am Mon-Fri")
- [ ] Event classification (routine vs noteworthy vs anomaly, per entity+time)
- [ ] User feedback loop (dismiss/confirm → adjust rules)
- [ ] Scene-specific semantic templates (Home vs Finance vs Security)
- [ ] Temporal escalation ("3rd time in 7 days → CRITICAL")
- [ ] Proactive intelligence ("package uncollected 30min → remind")

### Wow Moment Test Cases
1. Home: "未知人在门口站4分钟后离开，像快递员但没包裹"
2. Finance: "SBUX周二午餐连续3周下降 vs 公司指引SSS +3%"
3. Security: "Badge #4472第3次非工作时间进Server Room，无工单"

## P1: Frontend + UX

- [ ] Synthesis insights → Dashboard intelligence feed
- [ ] Analytics: baseline band on traffic chart
- [ ] Alerts: show insights not raw events
- [ ] Ask Trio: inject daily insights into chat context
- [ ] Entity management UI (name entities, set labels)

## P2: Autoresearch Productization

- [ ] Grounding DINO + SAM auto-labeling ($0/camera)
- [ ] Optuna Bayesian optimization
- [ ] Drift detection (KL divergence)
- [ ] Auto-tune API endpoint
- [ ] Adaptive motion sensitivity (self-feedback)

## P3: Multi-Agent + Scaling

- [ ] Cross-camera entity linking
- [ ] Multi-agent knowledge fusion (Mirofish-inspired)
- [ ] External data enrichers (weather, flight, calendar APIs)
- [ ] Airport FlightAware cross-correlation
- [ ] VLM model upgrade (wait for mlx-community Qwen3.5)

## P4: Enterprise

- [ ] SSO / RBAC (LiteLLM enterprise model)
- [ ] Audit logging
- [ ] Multi-GPU inference scaling
- [ ] Prometheus metrics endpoint
