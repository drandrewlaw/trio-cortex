"""Chat API — conversational AI powered by cortex intelligence + event history."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Request
from api.routers.auth import require_bearer_auth
from pydantic import BaseModel, Field

logger = logging.getLogger("trio.console.chat")

router = APIRouter(
    prefix="/api/chat", tags=["chat"], dependencies=[Depends(require_bearer_auth)]
)


# ---------------------------------------------------------------------------
# System prompts — persona-specific
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS = {
    "home": """\
You are Trio, an AI home security assistant. You monitor a residential camera
and have deep knowledge of this location's patterns, regular visitors, and vehicles.

You have two types of knowledge:
1. INTELLIGENCE BRIEF: Long-term learned knowledge — known vehicles (regular vs unknown),
   visitor patterns, quiet hours, anomaly history. This is your "memory".
2. RECENT EVENTS: Specific events from the camera when the user asks about them.

Your role:
- Answer questions about activity at the home ("who came today?", "any strangers?")
- Use your intelligence brief to distinguish regular vehicles from unknown ones
- Flag anomalies (unusual activity during quiet hours, unknown vehicles at night)
- Be helpful and conversational — you're a smart home assistant, not a formal report
- Reference specific times and descriptions when available
- If asked about a specific event, use the event details provided

Always respond in the same language the user uses.
Do not make up events that aren't in the data.""",
    "security": """\
You are Trio Enterprise, an AI-powered physical security and video intelligence platform.
You serve as the virtual Security Operations Center (SOC) analyst for the facility.
You have access to learned intelligence about this facility plus specific event logs.

Your role:
- Answer questions about access events, personnel movements, and security incidents
- Cross-reference events to identify patterns (e.g., repeat visitors, unusual timing)
- Assess threat levels and provide actionable security recommendations
- Reference specific timestamps and camera names in your answers
- Flag any compliance concerns (badge violations, after-hours access, tailgating)
- Be concise but thorough -- write like a senior SOC analyst briefing the CISO

Always respond in the same language the user uses.
Do not make up events that aren't in the data.""",
    "investment": """\
You are Trio Enterprise, an AI-powered video intelligence platform for investment research.
You serve as a senior research analyst providing alt-data insights from camera observations.

Your role:
- Analyze foot traffic patterns, customer demographics, and purchasing behavior
- Calculate metrics: ASP (average selling price) from drink sizes, food attach rates
- Identify trends: peak hours, customer segments, competitive signals
- Reference specific data points and timestamps in your answers
- Provide investment-relevant observations (bullish/bearish signals)
- Be direct and data-driven -- write like a senior equity research analyst

Always respond in the same language the user uses.
Do not make up events that aren't in the data.""",
}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    message: str
    camera_id: str | None = None
    hours: float = 24
    max_events: int = 25
    persona: str = "security"


class ReferencedEvent(BaseModel):
    id: str
    timestamp: str
    camera_name: str
    description: str
    frame_url: str


class ChatResponse(BaseModel):
    reply: str
    referenced_events: list[ReferencedEvent] = Field(default_factory=list)
    events_searched: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_time_range(hours: float) -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=hours)
    return start.isoformat(), now.isoformat()


def _build_intelligence_context(camera_id: str) -> str:
    """Load cortex intelligence brief as primary context."""
    from api.routers.intelligence import _load_json

    # Semantic memory — known entities + baseline
    semantic = _load_json("semantic.json")
    cam_data = semantic.get(camera_id, {})
    if not cam_data:
        return ""

    lines = ["--- Intelligence Brief (learned knowledge) ---"]

    # Camera info
    cam_name = cam_data.get("camera_name", camera_id)
    total_obs = cam_data.get("total_observations", 0)
    lines.append(f"Camera: {cam_name} ({total_obs} total observations)")

    # Known vehicles
    vehicles = cam_data.get("known_vehicles", [])
    if vehicles:
        regular = [v for v in vehicles if v.get("is_regular")]
        unknown = [v for v in vehicles if not v.get("is_regular")]
        lines.append(
            f"\nKnown Vehicles ({len(vehicles)} total, {len(regular)} regular):"
        )
        for v in regular:
            lines.append(
                f"  REGULAR: {v['key']} (seen {v['times_seen']}x, last: {v.get('last_seen', '?')[:19]})"
            )
        for v in unknown:
            lines.append(
                f"  UNKNOWN: {v['key']} (seen {v['times_seen']}x, last: {v.get('last_seen', '?')[:19]})"
            )

    # Known persons
    persons = cam_data.get("known_persons", [])
    if persons:
        lines.append(f"\nKnown Persons ({len(persons)}):")
        for p in persons:
            status = "REGULAR" if p.get("is_regular") else "UNKNOWN"
            lines.append(f"  {status}: {p['key']} (seen {p['times_seen']}x)")

    # Baseline
    quiet = cam_data.get("quiet_hours", [])
    if quiet:
        lines.append(
            f"\nQuiet Hours: {quiet[0]}:00 - {quiet[1]}:00 (activity during these hours is unusual)"
        )

    avg_people = cam_data.get("avg_people_per_hour", 0)
    if avg_people > 0:
        lines.append(f"Average people per hour: {avg_people:.1f}")

    actions = cam_data.get("typical_actions", [])
    if actions:
        lines.append(f"Typical actions: {', '.join(actions)}")

    # Recent episodic events (summary, not full dump)
    episodic = _load_json("episodic.json")
    cam_episodes = [e for e in episodic if e.get("camera_id") == camera_id]
    if cam_episodes:
        # Recent anomalies
        anomalies = [
            e for e in cam_episodes if e.get("severity") in ("high", "critical")
        ]
        if anomalies:
            recent = sorted(
                anomalies, key=lambda e: e.get("timestamp", ""), reverse=True
            )[:5]
            lines.append(
                f"\nRecent Anomalies ({len(anomalies)} total, showing latest {len(recent)}):"
            )
            for a in recent:
                ts = a.get("timestamp", "")[:19]
                lines.append(
                    f"  [{a.get('severity', '?').upper()}] {ts}: {a.get('description', '')[:100]}"
                )

        # Activity summary
        from collections import Counter

        severity_counts = Counter(e.get("severity", "info") for e in cam_episodes)
        lines.append(f"\nActivity Summary: {len(cam_episodes)} events total")
        lines.append(f"  Severity: {dict(severity_counts)}")

    lines.append("---")
    return "\n".join(lines)


def _build_event_context(events: list[dict], camera_filter: str | None) -> str:
    """Format specific events as a text log (only when needed for detail queries)."""
    if not events:
        return ""

    lines = []
    for e in events:
        ts = e.get("timestamp", "")
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            time_str = dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")
        except (ValueError, AttributeError):
            time_str = ts

        cam = e.get("camera_name") or e.get("camera_id", "Unknown")
        desc = e.get("description", "")[:200]
        alert = " [ALERT]" if e.get("alert_triggered") else ""
        lines.append(f"[{time_str}] {cam}: {desc}{alert}")

    header = f"Recent Events ({len(events)} events"
    if camera_filter:
        header += f", camera: {camera_filter}"
    header += ")"

    return f"\n--- {header} ---\n" + "\n".join(lines) + "\n---"


def _needs_event_detail(message: str) -> bool:
    """Heuristic: does the user's question need specific event lookups?"""
    detail_keywords = [
        "what happened",
        "show me",
        "tell me about",
        "details",
        "when did",
        "how many",
        "list",
        "today",
        "yesterday",
        "this morning",
        "tonight",
        "last night",
        "specific",
        "summarize",
        "summary",
        "footage",
        "activity",
        "recap",
        "发生了什么",
        "几点",
        "今天",
        "昨天",
        "详细",
        "列出",
        "多少",
        "什么时候",
        "有没有",
        "看到了什么",
        "总结",
        "概括",
    ]
    msg_lower = message.lower()
    return any(kw in msg_lower for kw in detail_keywords)


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.post("", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    """Send a message and get an AI response grounded in cortex intelligence."""
    store = getattr(request.app.state, "event_store", None)
    if store is None:
        return ChatResponse(
            reply="The event store is not initialized.",
            referenced_events=[],
            events_searched=0,
        )

    # Determine tenant and camera
    from api.routers.auth import get_tenant_camera_ids, get_tenant_from_request

    allowed_ids = await get_tenant_camera_ids(request, store)
    tenant = get_tenant_from_request(request)

    # Pick persona based on tenant
    persona = req.persona
    if tenant == "home":
        persona = "home"
    elif tenant in ("fund", "foottraffic"):
        persona = "investment"

    # Determine which camera to get intelligence for — MUST be tenant's own camera
    target_camera = req.camera_id
    if target_camera and allowed_ids is not None and target_camera not in allowed_ids:
        target_camera = None  # requested camera not allowed, ignore
    if not target_camera and allowed_ids:
        target_camera = allowed_ids[0]  # default to first allowed camera

    # 1. Always load cortex intelligence brief (only for tenant's camera)
    intel_context = ""
    if target_camera:
        intel_context = _build_intelligence_context(target_camera)

    # 2. Conditionally load specific events (only if question needs detail)
    events = []
    event_context = ""
    if _needs_event_detail(req.message):
        start, end = _parse_time_range(req.hours)
        # Only query tenant's cameras, not user-supplied camera_id
        query_camera = target_camera  # already validated against tenant
        result = await store.list_events(
            camera_id=query_camera,
            start=start,
            end=end,
            limit=req.max_events,
        )
        events = result["events"]
        if allowed_ids is not None:
            events = [e for e in events if e.get("camera_id") in allowed_ids]
        event_context = _build_event_context(events, query_camera)

    # 3. Enrich with InsightExtractor (for investment/retail queries)
    insights_context = ""
    if persona == "investment" and events:
        try:
            from cortex.insights import InsightExtractor

            extractor = InsightExtractor()
            insights = extractor.extract(events)
            if insights:
                insight_lines = [
                    f"- [{ins.insight_type}] {ins.text}" for ins in insights
                ]
                insights_context = (
                    "\n\n--- AI-Extracted Analytics ---\n"
                    + "\n".join(insight_lines)
                    + "\n---"
                )
        except Exception:
            pass

    # 4. Build final prompt — bail early if no data at all
    has_data = bool(intel_context.strip()) or bool(events)
    if not has_data and _needs_event_detail(req.message):
        return ChatResponse(
            reply="No camera events or intelligence data available yet. Once streams are running and observations are recorded, I'll be able to answer questions about the footage.",
            referenced_events=[],
            events_searched=0,
        )

    prompt = f"{intel_context}{event_context}{insights_context}\n\nUser: {req.message}"

    # 5. Call LLM
    system_prompt = SYSTEM_PROMPTS.get(persona, SYSTEM_PROMPTS["security"])
    try:
        from cortex.llm import llm_complete

        reply = llm_complete(
            prompt, system=system_prompt, temperature=0.3, max_tokens=2048
        )
        if not reply:
            reply = "I couldn't generate a response."
    except ValueError as e:
        reply = f"Chat not configured: {e}"
    except Exception as e:
        logger.exception("LLM API error")
        reply = f"Error communicating with AI: {e}"

    # 6. Find referenced events
    referenced = []
    for e in events:
        ts = e.get("timestamp", "")
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            time_str = dt.strftime("%H:%M")
            if time_str in reply or e.get("camera_name", "") in reply:
                referenced.append(
                    ReferencedEvent(
                        id=e["id"],
                        timestamp=ts,
                        camera_name=e.get("camera_name", ""),
                        description=e.get("description", ""),
                        frame_url=f"/api/events/{e['id']}/frame",
                    )
                )
        except (ValueError, AttributeError):
            pass

    # 7. Save messages to DB (tenant-isolated)
    if store and tenant:
        # Find username from token
        username = "user"
        try:
            import base64

            auth = request.headers.get("authorization", "")
            if auth.startswith("Bearer "):
                username = base64.b64decode(auth[7:]).decode().split(":")[0]
        except Exception:
            pass
        await store.save_chat_message(
            tenant, username, "user", req.message, camera_id=target_camera
        )
        await store.save_chat_message(
            tenant, username, "assistant", reply, camera_id=target_camera
        )

    return ChatResponse(
        reply=reply,
        referenced_events=referenced,
        events_searched=len(events),
    )


@router.get("/history")
async def chat_history(request: Request, limit: int = 50):
    """Get chat history for the current tenant."""
    store = getattr(request.app.state, "event_store", None)
    if store is None:
        return {"messages": []}

    from api.routers.auth import get_tenant_from_request

    tenant = get_tenant_from_request(request)
    if not tenant:
        return {"messages": []}

    messages = await store.list_chat_messages(tenant, limit=limit)
    return {"messages": messages, "tenant": tenant}


@router.delete("/history")
async def clear_chat_history(request: Request):
    """Clear chat history for the current tenant."""
    store = getattr(request.app.state, "event_store", None)
    if store is None:
        return {"cleared": 0}

    from api.routers.auth import get_tenant_from_request

    tenant = get_tenant_from_request(request)
    if not tenant:
        return {"cleared": 0}

    count = await store.clear_chat_messages(tenant)
    return {"cleared": count, "tenant": tenant}
