"""Authentication router for Trio Console (demo multi-tenant auth)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path

import bcrypt
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Token signing secret — from env or random per server instance
# Note: random secret means tokens invalidate on server restart (acceptable for MVP)
_TOKEN_SECRET = os.environ.get("TRIO_TOKEN_SECRET", hashlib.sha256(os.urandom(32)).hexdigest())


def _sign_token(username: str, tenant: str) -> str:
    """Create a signed token: base64(username:tenant) + HMAC signature."""
    payload = f"{username}:{tenant}"
    payload_b64 = base64.b64encode(payload.encode()).decode()
    sig = hmac.new(_TOKEN_SECRET.encode(), payload_b64.encode(), hashlib.sha256).hexdigest()[:16]
    return f"{payload_b64}.{sig}"


def _verify_token(token: str) -> tuple[str, str]:
    """Verify and decode a signed token. Returns (username, tenant).
    Raises HTTPException if invalid."""
    parts = token.split(".", 1)

    if len(parts) != 2:
        raise HTTPException(401, "Invalid token format")

    payload_b64, sig = parts
    expected_sig = hmac.new(_TOKEN_SECRET.encode(), payload_b64.encode(), hashlib.sha256).hexdigest()[:16]
    if not hmac.compare_digest(sig, expected_sig):
        raise HTTPException(401, "Invalid token signature")

    try:
        decoded = base64.b64decode(payload_b64).decode("utf-8")
        username, tenant = decoded.split(":", 1)
        return username, tenant
    except Exception:
        raise HTTPException(401, "Invalid token")

router = APIRouter(tags=["console-auth"])

# ---------------------------------------------------------------------------
# DB-backed user storage
# ---------------------------------------------------------------------------

_DB_PATH = str(Path(__file__).resolve().parent.parent.parent.parent / "trio-core" / "data" / "trio_console.db")


def _ensure_users_table():
    """Create users table if not exists."""
    import sqlite3
    conn = sqlite3.connect(_DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            display_name TEXT NOT NULL,
            company TEXT DEFAULT '',
            tenant TEXT NOT NULL,
            role TEXT DEFAULT 'owner',
            camera_filter_json TEXT DEFAULT '[]',
            created_at TEXT DEFAULT (datetime('now')),
            enabled INTEGER DEFAULT 1
        )
    """)
    conn.commit()
    conn.close()


def _get_db_user(username: str) -> dict | None:
    """Look up a user from the DB."""
    import sqlite3
    conn = sqlite3.connect(_DB_PATH)
    row = conn.execute(
        "SELECT id, username, email, password_hash, display_name, company, tenant, role, camera_filter_json FROM users WHERE username=? AND enabled=1",
        (username,)).fetchone()
    conn.close()
    if not row:
        return None
    return {
        "id": row[0], "username": row[1], "email": row[2],
        "password_hash": row[3], "display_name": row[4],
        "company": row[5], "tenant": row[6], "role": row[7],
        "camera_filter": json.loads(row[8] or "[]"),
    }


# ---------------------------------------------------------------------------
# Demo users (hardcoded — no database needed for demo)
# ---------------------------------------------------------------------------

DEMO_USERS = {
    "fund": {
        "password": "1234",
        "tenant": "fund",
        "display_name": "Renaissance Capital",
        "role": "investment_analyst",
    },
    "security": {
        "password": "1234",
        "tenant": "security",
        "display_name": "Equinix Security",
        "role": "security_officer",
    },
    "mall": {
        "password": "abcd",
        "tenant": "benchmark",
        "display_name": "Accuracy Benchmark",
        "role": "benchmark_analyst",
    },
    "home": {
        "password": "xyzz",
        "tenant": "home",
        "display_name": "Home Security",
        "role": "home_owner",
    },
    "foottraffic": {
        "password": "1234",
        "tenant": "foottraffic",
        "display_name": "Foot Traffic Analytics",
        "role": "traffic_analyst",
    },
    "test": {
        "password": "1234",
        "tenant": "test",
        "display_name": "Pipeline Test",
        "role": "test_analyst",
    },
    "airport": {
        "password": "1234",
        "tenant": "airport",
        "display_name": "Midway Aviation Ops",
        "role": "operations_analyst",
    },
    "milan": {
        "password": "1234",
        "tenant": "milan",
        "display_name": "Milan Demo",
        "role": "operations_analyst",
    },
}

# ---------------------------------------------------------------------------
# Tenant-specific configurations
# ---------------------------------------------------------------------------

TENANT_CONFIG: dict[str, dict] = {
    "fund": {
        "dashboard_title": "Investment Intelligence",
        "report_type": "investment",
        "camera_filter": ["dublin", "temple bar", "retail district", "starbucks", "sbux", "cafe", "coffee", "bottle", "westfield"],
        "suggested_questions": [
            "What's the customer demographic profile and peak hours?",
            "Should I go long or short based on what you see?",
            "Calculate the estimated average ticket from drink sizes.",
        ],
    },
    "security": {
        "dashboard_title": "Security Operations Center",
        "report_type": "security",
        "camera_filter": ["bike shop", "marco island", "security", "data center", "entrance", "server", "warehouse", "parking", "dock", "gate"],
        "suggested_questions": [
            "Were there any unauthorized access attempts overnight?",
            "Who entered the server room in the last hour?",
            "Summarize today's security incidents.",
        ],
    },
    "benchmark": {
        "dashboard_title": "Accuracy Benchmark",
        "report_type": "investment",
        "camera_filter": ["mall", "benchmark", "test"],
        "suggested_questions": [
            "What is the counting accuracy vs ground truth?",
            "How many people were detected vs actual?",
            "Show me the error distribution over time.",
        ],
    },
    "home": {
        "dashboard_title": "Home Security",
        "report_type": "security",
        "camera_filter": ["home", "front door", "backyard", "living", "garage", "driveway"],
        "suggested_questions": [
            "Who came to my door today?",
            "Was there any activity while I was away?",
            "Summarize today's activity.",
        ],
    },
    "foottraffic": {
        "dashboard_title": "Foot Traffic Analytics",
        "report_type": "investment",
        "camera_filter": ["times square — street"],
        "suggested_questions": [
            "What's the current foot traffic volume?",
            "What are the peak hours today?",
            "How does today compare to yesterday?",
        ],
    },
    "test": {
        "dashboard_title": "Pipeline Test Lab",
        "report_type": "operations",
        "camera_filter": ["test", "avenue", "benchmark"],
        "suggested_questions": [
            "What anomalies were detected?",
            "How many people walked by?",
            "Describe the activity pattern.",
        ],
    },
    "airport": {
        "dashboard_title": "Aviation Operations",
        "report_type": "operations",
        "camera_filter": ["airport", "midway", "runway"],
        "suggested_questions": [
            "How many aircraft movements in the last hour?",
            "Which airlines are most active at Midway right now?",
            "Any unusual activity on the runway or tarmac?",
        ],
    },
    "milan": {
        "dashboard_title": "Operations Center",
        "report_type": "operations",
        "camera_filter": ["milan"],
        "suggested_questions": [
            "What's happening on camera right now?",
            "Who was at the location in the last hour?",
            "Summarize today's activity.",
        ],
    },
}

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str
    display_name: str
    company: str = ""


class LoginResponse(BaseModel):
    token: str
    tenant: str
    display_name: str
    role: str


class UserInfo(BaseModel):
    username: str
    tenant: str
    display_name: str
    role: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _decode_token(authorization: str | None) -> tuple[str, dict]:
    """Decode a Bearer token and return (username, user_record).

    Token format: base64(username:tenant) — simple demo auth.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing or invalid Authorization header")
    token = authorization[len("Bearer "):]
    username, _tenant = _verify_token(token)

    # Try DB user first
    db_user = _get_db_user(username)
    if db_user:
        return username, {
            "password": "",  # not needed after auth
            "tenant": db_user["tenant"],
            "display_name": db_user["display_name"],
            "role": db_user["role"],
        }

    # Fallback to demo users
    user = DEMO_USERS.get(username)
    if user is None:
        raise HTTPException(401, "Invalid token — user not found")
    return username, user


def get_tenant_from_request(request) -> str | None:
    """Extract tenant name from request Authorization header. Returns None if no auth."""
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        return None
    try:
        username, _tenant = _verify_token(auth[7:])

        db_user = _get_db_user(username)
        if db_user:
            return db_user["tenant"]

        user = DEMO_USERS.get(username)
        if user:
            return user["tenant"]
    except Exception:
        pass
    return None


def get_camera_filter(request) -> list[str] | None:
    """Get the camera name filter keywords for the current tenant."""
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        try:
            username, _tenant = _verify_token(auth[7:])

            # For DB users, return their camera_filter from DB
            db_user = _get_db_user(username)
            if db_user:
                if db_user["camera_filter"]:
                    return db_user["camera_filter"]
                # Check TENANT_CONFIG by tenant
                tc_filter = TENANT_CONFIG.get(db_user["tenant"], {}).get("camera_filter")
                if tc_filter:
                    return tc_filter
                # DB user with no configured cameras — return their tenant name
                # so they only see cameras named with their tenant
                return [db_user["tenant"]]
        except Exception:
            pass

    # Fallback: use tenant from request + TENANT_CONFIG
    tenant = get_tenant_from_request(request)
    if tenant:
        return TENANT_CONFIG.get(tenant, {}).get("camera_filter")
    return None


async def get_tenant_camera_ids(request, store) -> list[str] | None:
    """Get the list of camera IDs this tenant is allowed to access.

    Returns None if no auth (allow all — for internal API calls).
    Returns list of allowed camera_ids for authenticated users.
    """
    camera_filter = get_camera_filter(request)
    if camera_filter is None:
        return None  # no auth = no filtering (internal)

    all_cameras = await store.list_cameras()
    allowed = []
    for cam in all_cameras:
        name = cam.get("name", "").lower()
        if any(kw in name for kw in camera_filter):
            allowed.append(cam["id"])
    return allowed


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/api/auth/register", response_model=LoginResponse)
async def register(body: RegisterRequest):
    """Register a new user account."""
    import sqlite3
    import uuid

    _ensure_users_table()

    # Validation
    if len(body.username) < 3:
        raise HTTPException(400, "Username must be at least 3 characters")
    if len(body.password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters")
    if "@" not in body.email:
        raise HTTPException(400, "Invalid email address")

    # Block registration of demo/reserved usernames
    if body.username.lower() in DEMO_USERS or body.username.lower() in ("admin", "root", "system", "trio"):
        raise HTTPException(409, "Username is reserved")

    # Check if username or email already exists
    existing = _get_db_user(body.username)
    if existing:
        raise HTTPException(409, "Username already taken")

    # Hash password
    pw_hash = bcrypt.hashpw(body.password.encode(), bcrypt.gensalt()).decode()

    # Create user — tenant = username (each user gets their own tenant)
    user_id = f"user_{uuid.uuid4().hex[:12]}"
    tenant = body.username.lower().replace(" ", "_")

    conn = sqlite3.connect(_DB_PATH)
    try:
        conn.execute(
            """INSERT INTO users (id, username, email, password_hash, display_name, company, tenant, role)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, body.username, body.email, pw_hash,
             body.display_name or body.username, body.company, tenant, "owner"))
        conn.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Username or email already taken")
    finally:
        conn.close()

    token = _sign_token(body.username, tenant)
    return LoginResponse(
        token=token,
        tenant=tenant,
        display_name=body.display_name or body.username,
        role="owner",
    )


@router.post("/api/auth/login", response_model=LoginResponse)
async def login(body: LoginRequest):
    """Authenticate user. Checks DB first, then demo users."""
    _ensure_users_table()

    # Try DB user first
    db_user = _get_db_user(body.username)
    if db_user:
        if not bcrypt.checkpw(body.password.encode(), db_user["password_hash"].encode()):
            raise HTTPException(401, "Invalid username or password")
        token = _sign_token(body.username, db_user['tenant'])
        return LoginResponse(
            token=token,
            tenant=db_user["tenant"],
            display_name=db_user["display_name"],
            role=db_user["role"],
        )

    # Fallback to demo users
    user = DEMO_USERS.get(body.username)
    if user is None or user["password"] != body.password:
        raise HTTPException(401, "Invalid username or password")

    token = _sign_token(body.username, user['tenant'])
    return LoginResponse(
        token=token,
        tenant=user["tenant"],
        display_name=user["display_name"],
        role=user["role"],
    )


@router.get("/api/auth/me", response_model=UserInfo)
async def get_me(authorization: str | None = Header(None)):
    """Return current user info from token."""
    username, user = _decode_token(authorization)
    return UserInfo(
        username=username,
        tenant=user["tenant"],
        display_name=user["display_name"],
        role=user["role"],
    )


@router.post("/api/auth/logout")
async def logout():
    """Logout (no-op for demo — client clears token)."""
    return {"status": "ok"}


@router.get("/api/auth/config")
async def get_tenant_config(authorization: str | None = Header(None)):
    """Return tenant-specific configuration for the current user."""
    _username, user = _decode_token(authorization)
    config = TENANT_CONFIG.get(user["tenant"], TENANT_CONFIG["fund"])
    return config
