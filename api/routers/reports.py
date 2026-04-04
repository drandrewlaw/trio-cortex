"""Reports API router for Trio Console."""

from __future__ import annotations

import logging
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from api.routers.auth import require_bearer_auth

logger = logging.getLogger("trio.console.reports")

router = APIRouter(
    prefix="/api/reports",
    tags=["console-reports"],
    dependencies=[Depends(require_bearer_auth)],
)

GEMINI_MODEL = "gemini-2.0-flash"


class HourlyStat(BaseModel):
    hour: int
    events: int
    alerts: int


class CameraStat(BaseModel):
    camera_id: str
    camera_name: str
    events: int
    alerts: int


class AnomalyEvent(BaseModel):
    id: str
    timestamp: str
    camera_id: str
    camera_name: str
    description: str


class DailyReport(BaseModel):
    date: str
    total_events: int
    total_alerts: int
    hourly: list[HourlyStat] = Field(default_factory=list)
    cameras: list[CameraStat] = Field(default_factory=list)
    anomalies: list[AnomalyEvent] = Field(default_factory=list)
    summary: str = ""


class DayCount(BaseModel):
    date: str
    events: int
    alerts: int


class TrendReport(BaseModel):
    from_date: str
    to_date: str
    days: list[DayCount] = Field(default_factory=list)
    total_events: int = 0
    total_alerts: int = 0


def _get_store(request: Request):
    from fastapi import HTTPException

    store = getattr(request.app.state, "event_store", None)
    if store is None:
        raise HTTPException(503, "Event store not initialized")
    return store


def _generate_summary_with_llm(report: dict) -> str:
    """Call LLM to generate a daily summary. Returns empty string on failure."""
    try:
        from cortex.llm import llm_complete

        prompt = (
            f"Summarize this security camera daily report in 2-3 sentences.\n"
            f"Date: {report['date']}\n"
            f"Total events: {report['total_events']}, Total alerts: {report['total_alerts']}\n"
            f"Cameras: {len(report['cameras'])}\n"
            f"Alert events: {len(report['anomalies'])}\n"
        )
        if report["anomalies"]:
            descs = [a["description"] for a in report["anomalies"][:10]]
            prompt += (
                "Alert descriptions:\n" + "\n".join(f"- {d}" for d in descs) + "\n"
            )

        return llm_complete(prompt, temperature=0.3, max_tokens=256)
    except Exception as e:
        logger.warning("LLM summary generation failed: %s", e)
        return ""


def _stats_summary(report: dict) -> str:
    """Simple stats-based summary when Gemini is not available."""
    total = report["total_events"]
    alerts = report["total_alerts"]
    cams = len(report["cameras"])
    if total == 0:
        return f"No events recorded on {report['date']}."
    return (
        f"{total} events detected across {cams} camera(s) on {report['date']}, "
        f"with {alerts} alert(s) triggered."
    )


def _empty_daily_report(date_str: str) -> dict:
    report = {
        "date": date_str,
        "total_events": 0,
        "total_alerts": 0,
        "hourly": [],
        "cameras": [],
        "anomalies": [],
    }
    report["summary"] = _stats_summary(report)
    return report


def _empty_trend_report(from_date: str, to_date: str) -> dict:
    return {
        "from_date": from_date,
        "to_date": to_date,
        "days": [],
        "total_events": 0,
        "total_alerts": 0,
    }


@router.get("/daily", response_model=DailyReport)
async def daily_report(
    request: Request,
    date_str: str = Query(None, alias="date", description="YYYY-MM-DD, default today"),
    camera_id: str | None = Query(None),
):
    """Generate a daily report with hourly breakdown and per-camera stats."""
    store = _get_store(request)
    if date_str is None:
        date_str = date.today().isoformat()

    # Tenant isolation: only show this tenant's cameras
    from api.routers.auth import get_tenant_camera_ids

    allowed = await get_tenant_camera_ids(request, store)
    if camera_id and allowed is not None and camera_id not in allowed:
        raise HTTPException(403, "Access denied")
    if allowed is not None and not allowed:
        return DailyReport(**_empty_daily_report(date_str))
    # If no specific camera requested, use first allowed camera for tenant isolation
    if not camera_id and allowed is not None:
        camera_id = allowed[0]

    report = await store.daily_report(date_str, camera_id)

    # Generate summary
    gemini_summary = _generate_summary_with_llm(report)
    report["summary"] = gemini_summary if gemini_summary else _stats_summary(report)

    return DailyReport(**report)


@router.get("/export")
async def export_report(
    request: Request,
    date_str: str = Query(None, alias="date", description="YYYY-MM-DD"),
    camera_id: str | None = Query(None),
):
    """Export daily report as downloadable text file."""
    from fastapi.responses import Response

    store = _get_store(request)
    if date_str is None:
        date_str = date.today().isoformat()

    from api.routers.auth import get_tenant_camera_ids

    allowed = await get_tenant_camera_ids(request, store)
    if camera_id and allowed is not None and camera_id not in allowed:
        raise HTTPException(403, "Access denied")
    if allowed is not None and not allowed:
        report = _empty_daily_report(date_str)
    else:
        if not camera_id and allowed is not None:
            camera_id = allowed[0]
        report = await store.daily_report(date_str, camera_id)
    gemini_summary = _generate_summary_with_llm(report)
    summary = gemini_summary if gemini_summary else _stats_summary(report)

    # Build text report
    lines = [
        "TRIO ENTERPRISE — DAILY INTELLIGENCE REPORT",
        f"Date: {date_str}",
        "",
        "SUMMARY",
        summary,
        "",
        "STATISTICS",
        f"  Total Events: {report['total_events']}",
        f"  Total Alerts: {report['total_alerts']}",
        f"  Cameras: {len(report['cameras'])}",
        "",
        "HOURLY BREAKDOWN",
    ]
    for h in report.get("hourly", []):
        lines.append(
            f"  {h['hour']:02d}:00  events={h['events']}  alerts={h['alerts']}"
        )

    if report.get("anomalies"):
        lines.append("")
        lines.append(f"ANOMALIES DETECTED ({len(report['anomalies'])})")
        for a in report["anomalies"]:
            lines.append(f"  [{a['timestamp']}] {a['camera_name']}: {a['description']}")

    lines.append("")
    lines.append("Generated by Trio Enterprise")

    content = "\n".join(lines)
    return Response(
        content=content,
        media_type="text/plain",
        headers={
            "Content-Disposition": f"attachment; filename=trio_report_{date_str}.txt",
        },
    )


@router.get("/trend", response_model=TrendReport)
async def trend_report(
    request: Request,
    from_date: str = Query(..., description="Start date YYYY-MM-DD"),
    to_date: str = Query(..., description="End date YYYY-MM-DD"),
    camera_id: str | None = Query(None),
):
    """Get event/alert trend over a date range."""
    store = _get_store(request)
    # Tenant isolation
    from api.routers.auth import get_tenant_camera_ids

    allowed = await get_tenant_camera_ids(request, store)
    if camera_id and allowed is not None and camera_id not in allowed:
        from fastapi import HTTPException

        raise HTTPException(403, "Access denied")
    if allowed is not None and not allowed:
        return TrendReport(**_empty_trend_report(from_date, to_date))
    if not camera_id and allowed is not None:
        camera_id = allowed[0]
    result = await store.trend_report(from_date, to_date, camera_id)
    return TrendReport(**result)
