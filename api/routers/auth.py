"""Authentication router for Trio Console.

Validates better-auth session tokens from the shared PostgreSQL database.
Supports X-API-Key header for programmatic / camera relay access.

When DATABASE_URL is not configured (local development / testing), all
auth checks are bypassed — every request is treated as an unauthenticated
local request with no tenant scoping.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time

import bcrypt
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)

_AUTH_DB_URL = os.environ.get("AUTH_DATABASE_URL") or os.environ.get("DATABASE_URL", "")

_LOCAL_DEV_USER = {
    "id": "local-dev",
    "password": "",
    "tenant": "general",
    "display_name": "Local Dev",
    "role": "admin",
    "company": "",
}

_pg_pool = None


def _get_pg_pool():
    """Lazy-init a psycopg connection pool for session validation."""
    global _pg_pool
    if _pg_pool is not None:
        return _pg_pool
    if not _AUTH_DB_URL:
        return None
    try:
        import psycopg_pool

        _pg_pool = psycopg_pool.ConnectionPool(
            _AUTH_DB_URL,
            min_size=1,
            max_size=3,
            open=True,
        )
        logger.info("Auth: PostgreSQL session pool opened")
        return _pg_pool
    except ImportError:
        try:
            import psycopg

            # Fallback: single connection (no pool)
            _pg_pool = psycopg.connect(_AUTH_DB_URL, autocommit=True)
            logger.info("Auth: PostgreSQL session connection opened (no pool)")
            return _pg_pool
        except Exception as exc:
            logger.warning("Auth: failed to connect to PostgreSQL: %s", exc)
            return None
    except Exception as exc:
        logger.warning("Auth: failed to create PostgreSQL pool: %s", exc)
        return None


# Simple in-memory cache: token -> (user_dict, expire_ts)
_session_cache: dict[str, tuple[dict, float]] = {}
_CACHE_TTL = 60  # seconds


def _lookup_session(token: str) -> dict | None:
    """Look up a better-auth session token in the PG session table.

    Returns user dict with id, name, email, role, tenant, company or None.
    """
    # Check cache first
    cached = _session_cache.get(token)
    if cached and cached[1] > time.time():
        return cached[0]

    pool = _get_pg_pool()
    if pool is None:
        return None

    try:
        import psycopg_pool as _  # noqa: F401

        # Using connection pool
        with pool.connection() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.name, u.email, u.role, u.tenant, u.company
                FROM session s
                JOIN "user" u ON s."userId" = u.id
                WHERE s.token = %s AND s."expiresAt" > NOW()
                """,
                (token,),
            ).fetchone()
    except ImportError:
        try:
            # Using single connection fallback
            row = pool.execute(
                """
                SELECT u.id, u.name, u.email, u.role, u.tenant, u.company
                FROM session s
                JOIN "user" u ON s."userId" = u.id
                WHERE s.token = %s AND s."expiresAt" > NOW()
                """,
                (token,),
            ).fetchone()
        except Exception as exc:
            logger.warning("Auth: session lookup failed: %s", exc)
            return None
    except Exception as exc:
        logger.warning("Auth: session lookup failed: %s", exc)
        return None

    if not row:
        # Evict stale cache entry
        _session_cache.pop(token, None)
        return None

    user = {
        "id": row[0],
        "name": row[1],
        "email": row[2],
        "role": row[3] or "member",
        "tenant": row[4] or "general",
        "company": row[5] or "",
    }

    _session_cache[token] = (user, time.time() + _CACHE_TTL)
    return user


# ---------------------------------------------------------------------------
# Tenant-specific configurations
# ---------------------------------------------------------------------------

TENANT_CONFIG: dict[str, dict] = {
    "fund": {
        "dashboard_title": "Investment Intelligence",
        "report_type": "investment",
        "camera_filter": [
            "dublin",
            "temple bar",
            "retail district",
            "starbucks",
            "sbux",
            "cafe",
            "coffee",
            "bottle",
            "westfield",
        ],
        "suggested_questions": [
            "What's the customer demographic profile and peak hours?",
            "Should I go long or short based on what you see?",
            "Calculate the estimated average ticket from drink sizes.",
        ],
    },
    "security": {
        "dashboard_title": "Security Operations Center",
        "report_type": "security",
        "camera_filter": [
            "bike shop",
            "marco island",
            "security",
            "data center",
            "entrance",
            "server",
            "warehouse",
            "parking",
            "dock",
            "gate",
        ],
        "suggested_questions": [
            "Were there any unauthorized access attempts overnight?",
            "Who entered the server room in the last hour?",
            "Summarize today's security incidents.",
        ],
    },
    "home": {
        "dashboard_title": "Home Security",
        "report_type": "security",
        "camera_filter": [
            "home",
            "front door",
            "backyard",
            "living",
            "garage",
            "driveway",
        ],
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
    "general": {
        "dashboard_title": "Operations Center",
        "report_type": "operations",
        "camera_filter": [],
        "suggested_questions": [
            "What's happening on camera right now?",
            "Who was at the location in the last hour?",
            "Summarize today's activity.",
        ],
    },
}

router = APIRouter(tags=["console-auth"])


# ---------------------------------------------------------------------------
# API Key validation (X-API-Key header)
# ---------------------------------------------------------------------------

# Cache: raw_key -> (record, expire_ts)
_api_key_cache: dict[str, tuple[dict, float]] = {}
_API_KEY_CACHE_TTL = 120  # seconds


def _hash_api_key_sha256(raw_key: str) -> str:
    """Legacy SHA-256 hash for backwards compatibility."""
    return hashlib.sha256(raw_key.encode()).hexdigest()


def _hash_api_key_bcrypt(raw_key: str) -> str:
    """Bcrypt hash an API key for secure storage."""
    return bcrypt.hashpw(raw_key.encode(), bcrypt.gensalt()).decode()


def _verify_api_key_bcrypt(raw_key: str, hashed: str) -> bool:
    """Verify a raw API key against a bcrypt hash."""
    try:
        return bcrypt.checkpw(raw_key.encode(), hashed.encode())
    except Exception:
        return False


def _key_prefix(raw_key: str) -> str:
    """First 8 characters of the API key, used as a lookup prefix."""
    return raw_key[:8]


def _is_bcrypt_hash(h: str) -> bool:
    """Check whether a stored hash is bcrypt (starts with $2b$)."""
    return h.startswith("$2b$")


def _lookup_api_key(raw_key: str) -> dict | None:
    """Validate an API key against the api_keys table in PG.

    Supports two hash formats during transition:
    - **Legacy (SHA-256):** exact match on key_hash column.
    - **Bcrypt:** lookup by key_prefix column, then verify with bcrypt.

    Returns dict with id, user_id, tenant, enabled or None.
    """
    # --- cache check (keyed on the raw key itself) ---
    cache_key = raw_key
    cached = _api_key_cache.get(cache_key)
    if cached and cached[1] > time.time():
        return cached[0]

    pool = _get_pg_pool()
    if pool is None:
        return None

    prefix = _key_prefix(raw_key)
    sha256_hash = _hash_api_key_sha256(raw_key)

    # Query: find rows matching either the legacy SHA-256 hash OR the new
    # key_prefix.  This keeps the migration window seamless.
    query = """
        SELECT id, user_id, tenant, enabled, key_hash
        FROM api_keys
        WHERE key_hash = %s
           OR key_prefix = %s
    """

    matched_row = None

    try:
        import psycopg_pool as _  # noqa: F401

        with pool.connection() as conn:
            rows = conn.execute(query, (sha256_hash, prefix)).fetchall()
            matched_row = _match_api_key_row(rows, raw_key, sha256_hash)
            if matched_row:
                conn.execute(
                    "UPDATE api_keys SET last_used_at = NOW() WHERE id = %s",
                    (matched_row[0],),
                )
    except ImportError:
        rows = pool.execute(query, (sha256_hash, prefix)).fetchall()
        matched_row = _match_api_key_row(rows, raw_key, sha256_hash)
        if matched_row:
            pool.execute(
                "UPDATE api_keys SET last_used_at = NOW() WHERE id = %s",
                (matched_row[0],),
            )

    if not matched_row:
        _api_key_cache.pop(cache_key, None)
        return None

    record = {
        "id": matched_row[0],
        "user_id": matched_row[1],
        "tenant": matched_row[2],
        "enabled": matched_row[3],
    }

    _api_key_cache[cache_key] = (record, time.time() + _API_KEY_CACHE_TTL)
    return record


def _match_api_key_row(
    rows: list[tuple], raw_key: str, sha256_hash: str
) -> tuple | None:
    """From candidate rows, return the one whose hash matches the raw key."""
    for row in rows:
        stored_hash = row[4]
        if _is_bcrypt_hash(stored_hash):
            if _verify_api_key_bcrypt(raw_key, stored_hash):
                return row
        else:
            # Legacy SHA-256 comparison
            if stored_hash == sha256_hash:
                return row
    return None


# ---------------------------------------------------------------------------
# Token verification (unified)
# ---------------------------------------------------------------------------


def _verify_token(token: str) -> tuple[str, str, dict]:
    """Verify a Bearer token via better-auth PG session lookup.

    Returns (username, tenant, user_dict).
    """
    pg_user = _lookup_session(token)
    if pg_user:
        username = (
            pg_user["email"].split("@")[0] if pg_user["email"] else pg_user["name"]
        )
        return (
            username,
            pg_user["tenant"],
            {
                "id": pg_user["id"],
                "password": "",
                "tenant": pg_user["tenant"],
                "display_name": pg_user["name"],
                "role": pg_user["role"],
                "company": pg_user["company"],
            },
        )

    raise HTTPException(401, "Invalid or expired session token")


def _decode_token(
    authorization: str | None, api_key: str | None = None
) -> tuple[str, dict]:
    """Decode auth credentials and return (username, user_record).

    When no DATABASE_URL is configured, returns the local-dev user without
    checking any credentials. Otherwise checks X-API-Key then Bearer token.
    """
    if not _AUTH_DB_URL:
        return "local-dev", _LOCAL_DEV_USER

    if api_key:
        record = _lookup_api_key(api_key)
        if record and record["enabled"]:
            return f"apikey:{record['id']}", {
                "id": record["user_id"],
                "password": "",
                "tenant": record["tenant"],
                "display_name": f"API Key ({record['id']})",
                "role": "api_key",
                "company": "",
            }
        if record and not record["enabled"]:
            raise HTTPException(403, "API key is disabled")

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing or invalid Authorization header")
    token = authorization[len("Bearer ") :]
    username, _tenant, user = _verify_token(token)
    return username, user


def require_auth(
    authorization: str | None = Header(None),
    x_api_key: str | None = Header(None),
) -> dict:
    """FastAPI dependency — authenticate or bypass for local dev."""
    _, user = _decode_token(authorization, x_api_key)
    return user


def require_bearer_auth(
    authorization: str | None = Header(None),
    x_api_key: str | None = Header(None),
) -> dict:
    """Require a Bearer token (or bypass for local dev)."""
    if not _AUTH_DB_URL:
        return _LOCAL_DEV_USER
    if x_api_key and not authorization:
        raise HTTPException(401, "This endpoint requires Authorization: Bearer")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing or invalid Authorization header")
    _, user = _decode_token(authorization, None)
    return user


def require_api_key_auth(
    authorization: str | None = Header(None),
    x_api_key: str | None = Header(None),
) -> dict:
    """Require an API key (or bypass for local dev)."""
    if not _AUTH_DB_URL:
        return _LOCAL_DEV_USER
    if authorization and not x_api_key:
        raise HTTPException(401, "This endpoint requires X-API-Key")
    if not x_api_key:
        raise HTTPException(401, "Missing X-API-Key header")
    _, user = _decode_token(None, x_api_key)
    return user


def get_tenant_from_request(request) -> str | None:
    """Extract tenant name from request headers. Checks X-API-Key first, then Bearer."""
    # Try API key
    api_key = request.headers.get("x-api-key", "")
    if api_key:
        record = _lookup_api_key(api_key)
        if record and record["enabled"]:
            return record["tenant"]

    # Try Bearer token
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        return None
    try:
        _username, tenant, _user = _verify_token(auth[7:])
        return tenant
    except Exception:
        return None


def get_camera_filter(request) -> list[str] | None:
    """Get the camera name filter keywords for the current tenant."""
    tenant = get_tenant_from_request(request)
    if tenant:
        return TENANT_CONFIG.get(tenant, {}).get("camera_filter")
    return None


async def get_tenant_camera_ids(request, store) -> list[str] | None:
    """Resolve allowed camera IDs for the current tenant.

    Returns None if no auth (local dev — allow all).
    Returns a concrete list for authenticated users (DB tenant column match).
    """
    tenant = get_tenant_from_request(request)
    if not tenant:
        return None

    all_cameras = await store.list_cameras()
    tenant_cameras = [c["id"] for c in all_cameras if c.get("tenant") == tenant]
    return tenant_cameras


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class UserInfo(BaseModel):
    username: str
    tenant: str
    display_name: str
    role: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/api/auth/me", response_model=UserInfo)
async def get_me(
    authorization: str | None = Header(None),
    x_api_key: str | None = Header(None),
):
    _, user = _decode_token(authorization, x_api_key)
    return UserInfo(
        username=user.get("display_name", "unknown"),
        tenant=user["tenant"],
        display_name=user["display_name"],
        role=user["role"],
    )


@router.post("/api/auth/logout")
async def logout():
    return {"status": "ok"}


@router.get("/api/auth/config")
async def get_tenant_config(
    user: dict = Depends(require_bearer_auth),
):
    config = TENANT_CONFIG.get(user["tenant"], TENANT_CONFIG["general"])
    return config
