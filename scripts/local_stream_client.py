#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


try:
    from earthcam_proxy import CAMERAS, fetch_stream_url
except Exception:
    CAMERAS = {}
    fetch_stream_url = None


@dataclass(slots=True)
class ClientConfig:
    base_url: str
    api_key: str | None
    bearer_token: str | None
    timeout_seconds: float = 60.0

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        return headers


def _print_json(title: str, payload: Any) -> None:
    print(f"\n=== {title} ===")
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _request(
    config: ClientConfig, method: str, path: str, payload: dict[str, Any]
) -> dict[str, Any]:
    url = f"{config.base_url.rstrip('/')}{path}"
    with httpx.Client(timeout=config.timeout_seconds) as client:
        response = client.request(
            method,
            url,
            headers=config.headers(),
            json=payload,
        )
    body: dict[str, Any]
    try:
        body = response.json()
    except Exception:
        body = {"raw": response.text}
    if response.is_error:
        raise RuntimeError(
            f"{method} {path} failed with {response.status_code}: {json.dumps(body)}"
        )
    return body


def create_youtube_session(config: ClientConfig, args: argparse.Namespace) -> None:
    payload: dict[str, Any] = {
        "source_url": args.youtube_url,
        "auto_analyze": args.auto_analyze,
    }
    if args.camera_id:
        payload["camera_id"] = args.camera_id
    body = _request(config, "POST", "/api/stream/sessions", payload)
    _print_json("youtube session created", body)

    if args.attach_analysis and not body.get("analysis_attached", False):
        session_id = body["session_id"]
        attach_body = _request(
            config,
            "POST",
            f"/api/stream/sessions/{session_id}/analyze",
            {"camera_id": args.camera_id} if args.camera_id else {},
        )
        _print_json("analysis attached", attach_body)


def register_earthcam_camera(config: ClientConfig, args: argparse.Namespace) -> None:
    source_url = f"earthcam://{args.earthcam_key}"
    payload = {
        "name": args.name or args.earthcam_key,
        "source_url": source_url,
        "enabled": args.enabled,
        "metadata": {"client": "scripts/local_stream_client.py"},
    }
    body = _request(config, "POST", "/api/cameras", payload)
    _print_json("earthcam camera registered", body)

    print(
        "\nNote: the current public stream-session API does not directly create an EarthCam "
        "session. Registering the camera stores earthcam://<key> for orchestrator/boot paths."
    )

    if fetch_stream_url is None:
        print(
            "Could not import earthcam_proxy.fetch_stream_url, so real EarthCam HLS resolution was skipped."
        )
        return

    if args.earthcam_key not in CAMERAS:
        print(
            f"EarthCam key '{args.earthcam_key}' is not in earthcam_proxy.CAMERAS. "
            f"Known keys: {', '.join(sorted(CAMERAS))}"
        )
        return

    try:
        real_url = fetch_stream_url(args.earthcam_key)
    except Exception as exc:
        print(f"Failed to resolve real EarthCam link for {args.earthcam_key}: {exc}")
        return

    if real_url:
        print("\nResolved real EarthCam HLS URL:")
        print(real_url)
    else:
        print(
            f"\nCould not find a real EarthCam HLS link for {args.earthcam_key}. "
            "The symbolic earthcam:// key was still registered successfully."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simple local client for Trio Cortex YouTube and EarthCam requests"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key")
    parser.add_argument("--bearer-token")
    parser.add_argument("--timeout", type=float, default=60.0)

    subparsers = parser.add_subparsers(dest="command", required=True)

    youtube = subparsers.add_parser("youtube", help="Create a YouTube stream session")
    youtube.add_argument(
        "youtube_url",
        nargs="?",
        default="https://www.youtube.com/watch?v=5uZa3-RMFos",
        help="YouTube live/watch URL (default: Times Square live cam)",
    )
    youtube.add_argument("--camera-id")
    youtube.add_argument("--auto-analyze", action="store_true")
    youtube.add_argument("--attach-analysis", action="store_true")
    youtube.set_defaults(handler=create_youtube_session)

    earthcam = subparsers.add_parser(
        "earthcam",
        help="Register an EarthCam camera and try to resolve its real HLS URL",
    )
    earthcam.add_argument("earthcam_key", help="EarthCam key, e.g. timessquare")
    earthcam.add_argument("--name")
    earthcam.add_argument("--enabled", action="store_true", default=True)
    earthcam.set_defaults(handler=register_earthcam_camera)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config = ClientConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        bearer_token=args.bearer_token,
        timeout_seconds=args.timeout,
    )
    try:
        args.handler(config, args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
