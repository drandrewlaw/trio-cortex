"""Trio Cortex API server — standalone on port 8001.

Reads events from trio-core's SQLite DB (read-only).
Serves knowledge graph queries independently.
Does NOT import any trio-core code.
"""

from __future__ import annotations

import os
import json
from contextlib import asynccontextmanager

import aiosqlite
import uvicorn
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from pathlib import Path
from fastapi.responses import HTMLResponse

from cortex.graph import KnowledgeGraph

# Path to trio-core's demo database (READ ONLY)
DB_PATH = os.environ.get(
    "TRIO_DB_PATH",
    os.path.join(
        os.path.dirname(__file__), "..", "trio-core", "data", "trio_console.db"
    ),
)

_kg: KnowledgeGraph | None = None


LLM_ENTITIES_PATH = os.path.join(
    os.path.dirname(__file__), "results", "extracted_entities.json"
)
LIVE_ENTITIES_PATH = os.path.join(
    os.path.dirname(__file__), "results", "live_entities.json"
)


async def _load_events() -> list[dict]:
    """Read events from trio-core's SQLite DB (read-only)."""
    async with aiosqlite.connect(f"file:{DB_PATH}?mode=ro", uri=True) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT id, timestamp, camera_id, camera_name, description, alert_triggered FROM events ORDER BY timestamp DESC LIMIT 10000"
        )
        rows = await cursor.fetchall()
        return [
            {
                "id": r["id"],
                "timestamp": r["timestamp"],
                "camera_id": r["camera_id"],
                "camera_name": r["camera_name"],
                "description": r["description"],
                "alert_triggered": bool(r["alert_triggered"]),
            }
            for r in rows
        ]


def _load_llm_entities() -> list[dict] | None:
    """Load pre-extracted LLM entities if available."""
    return _load_llm_entities_from(LLM_ENTITIES_PATH)


def _load_llm_entities_from(path: str) -> list[dict] | None:
    """Load entities from a JSON file."""
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            return data if data else None
        except Exception:
            return None
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _kg
    events = await _load_events()
    _kg = KnowledgeGraph()

    # Load demo entities + live entities
    llm_entities = _load_llm_entities()
    if llm_entities:
        count = _kg.ingest_llm_entities(llm_entities)
        print(f"KG: {count} demo entities loaded")

    live_entities = _load_llm_entities_from(LIVE_ENTITIES_PATH)
    if live_entities:
        live_count = _kg.ingest_llm_entities(live_entities)
        print(f"KG: {live_count} LIVE entities loaded")
    else:
        print("KG: no live entities yet (pipeline running?)")

    print(f"KG total: {len(_kg.entities)} entities → {len(_kg.cameras)} cameras")
    yield


app = FastAPI(title="Trio Knowledge Graph", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def get_kg() -> KnowledgeGraph:
    assert _kg is not None
    return _kg


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    html = Path(__file__).parent / "dashboard.html"
    return html.read_text()


@app.post("/cortex/reload")
async def reload_kg():
    """Reload knowledge graph with latest data (including live pipeline data)."""
    global _kg
    events = await _load_events()
    _kg = KnowledgeGraph()

    llm_entities = _load_llm_entities()
    demo_count = (
        _kg.ingest_llm_entities(llm_entities)
        if llm_entities
        else _kg.ingest_events(events)
    )

    live_entities = _load_llm_entities_from(LIVE_ENTITIES_PATH)
    live_count = _kg.ingest_llm_entities(live_entities) if live_entities else 0

    return {
        "status": "reloaded",
        "demo_entities": demo_count,
        "live_entities": live_count,
        "total": len(_kg.entities),
        "cameras": _kg.cameras,
    }


@app.get("/cortex/health")
async def health():
    kg = get_kg()
    return {"status": "ok", "entities": len(kg.entities), "cameras": kg.cameras}


@app.get("/cortex/cameras")
async def cameras():
    return {"cameras": get_kg().cameras}


@app.get("/cortex/affluence")
async def affluence(camera: str = Query("", description="Camera name filter")):
    return get_kg().affluence(camera)


@app.get("/cortex/security")
async def security(camera: str = Query("", description="Camera name filter")):
    return get_kg().security(camera)


@app.get("/cortex/traffic")
async def traffic(camera: str = Query("", description="Camera name filter")):
    return get_kg().traffic(camera)


@app.get("/cortex/demographics")
async def demographics(camera: str = Query("", description="Camera name filter")):
    return get_kg().demographics(camera)


@app.get("/cortex/intelligence")
async def intelligence(camera: str = Query("", description="Camera name filter")):
    """Emergent intelligence — cross-entity patterns."""
    return {"insights": get_kg().intelligence(camera)}


@app.get("/cortex/query")
async def natural_query(
    q: str = Query(..., description="Natural language question"),
    camera: str = Query("", description="Camera filter"),
):
    """Answer a natural language question using structured graph data."""
    kg = get_kg()
    question = q.lower()

    # Route to appropriate graph query based on question intent
    if any(
        w in question
        for w in ["affluent", "high-end", "wealthy", "premium", "高端", "消费"]
    ):
        data = kg.affluence(camera)
        answer = (
            f"Affluence score: {data['affluence_score']}/100 ({data['affluence_label']}). "
            f"Business attire: {data['attire'].get('business', {}).get('pct', 0)}%, "
            f"Laptop users: {data['laptop_pct']}%, "
            f"Average drink spend: ${data['asp']:.2f}."
        )
    elif any(
        w in question
        for w in ["security", "safe", "threat", "badge", "unauthorized", "安全"]
    ):
        data = kg.security(camera)
        answer = (
            f"Badge compliance: {data['badge_compliance_pct']}%. "
            f"Tailgating: {data['tailgating']}, Propped doors: {data['propped_doors']}, "
            f"After-hours: {data['after_hours']}, Unauthorized: {data['unauthorized']}."
        )
    elif any(
        w in question for w in ["busy", "peak", "traffic", "flow", "客流", "高峰"]
    ):
        data = kg.traffic(camera)
        answer = (
            f"Peak hour: {data['peak_hour']} ({data['peak_count']} events). "
            f"Average: {data['avg_hourly']} events/hour."
        )
    elif any(
        w in question for w in ["who", "demographic", "gender", "age", "人群", "画像"]
    ):
        data = kg.demographics(camera)
        answer = f"Demographics: Gender={data['gender']}, Age={data['age']}, Attire={data['attire']}."
    elif any(
        w in question for w in ["asp", "price", "spend", "ticket", "价格", "消费额"]
    ):
        data = kg.affluence(camera)
        answer = (
            f"ASP (average selling price): ${data['asp']:.2f}. "
            f"Drink mix: {data['drinks']}. "
            f"vs Starbucks reported ~$5.50 → {'bearish' if data['asp'] < 5.50 else 'bullish'} signal."
        )
    else:
        # Default: return all intelligence
        intel = kg.intelligence(camera)
        answer = (
            " | ".join(i["text"] for i in intel)
            if intel
            else "No specific pattern found for this query."
        )
        data = {"intelligence": intel}

    return {"question": q, "answer": answer, "data": data, "source": "knowledge_graph"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
