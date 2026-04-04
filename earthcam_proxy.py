#!/usr/bin/env python3
"""EarthCam HLS → local RTSP proxy.

Fetches fresh HLS tokens from EarthCam pages and serves them
as a persistent stream that ffmpeg can consume.

Usage:
    python earthcam_proxy.py --cam timessquare --port 8554
"""

import argparse
import logging
import re
import subprocess
import time
import urllib.request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("earthcam")

# Camera configs: page URL → extract m3u8 from page
CAMERAS = {
    "timessquare": {
        "page": "https://www.earthcam.com/usa/newyork/timessquare/?cam=tsstreet",
        "pattern": r'(https://videos-\d+\.earthcam\.com/fecnetwork/9974\.flv/playlist\.m3u8\?[^"\']+)',
        "name": "Times Square Street",
    },
    "timessquare_cross": {
        "page": "https://www.earthcam.com/usa/newyork/timessquare/?cam=tsrobo3",
        "pattern": r'(https://videos-\d+\.earthcam\.com/fecnetwork/15559\.flv/playlist\.m3u8\?[^"\']+)',
        "name": "Times Square Crossroads",
    },
    "timessquare_4k": {
        "page": "https://www.earthcam.com/usa/newyork/timessquare/?cam=tstwo_hd2",
        "pattern": r'(https://videos-\d+\.earthcam\.com/fecnetwork/1415\.flv/playlist\.m3u8\?[^"\']+)',
        "name": "Times Square South 4K",
    },
    "dublin_templebar": {
        "page": "https://www.earthcam.com/world/ireland/dublin/?cam=templebar",
        "pattern": r'(https://videos-\d+\.earthcam\.com/fecnetwork/24322\.flv/playlist\.m3u8\?[^"\']+)',
        "name": "Dublin Temple Bar",
    },
    "marcoisland_bikeshop": {
        "page": "https://www.earthcam.com/usa/florida/marcoisland/bikeshop/?cam=marcoisland_bikeshop",
        "pattern": r'(https://videos-\d+\.earthcam\.com/fecnetwork/24983\.flv/playlist\.m3u8\?[^"\']+)',
        "name": "Marco Island Bike Shop",
    },
    "midway_airport": {
        "page": "https://www.earthcam.com/usa/illinois/chicago/midwayairport/?cam=midwayairport",
        "pattern": r'(https://videos-\d+\.earthcam\.com/fecnetwork/22172\.flv/playlist\.m3u8\?[^"\']+)',
        "name": "Chicago Midway Airport",
    },
    "taipei_linkou": {
        "page": "https://www.earthcam.com/world/taiwan/newtaipeicity/linkoudistrict/?cam=linkoudistrict",
        "pattern": r'(https://videos-\d+\.earthcam\.com/fecnetwork/29321\.flv/playlist\.m3u8\?[^"\']+)',
        "name": "Taipei Linkou District",
    },
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
}


def fetch_stream_url(cam_id: str) -> str | None:
    """Fetch a fresh HLS stream URL from EarthCam page."""
    cam = CAMERAS.get(cam_id)
    if not cam:
        logger.error("Unknown camera: %s (available: %s)", cam_id, list(CAMERAS.keys()))
        return None

    req = urllib.request.Request(cam["page"], headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        logger.error("Failed to fetch page: %s", e)
        return None

    # URLs in page have escaped slashes: videos-3.earthcam.com\/fecnetwork\/...
    match = re.search(cam["pattern"], html)
    if not match:
        # Try with escaped slashes
        match = re.search(
            r'(videos-\d+\.earthcam\.com\\/fecnetwork\\/[^"\']+\.m3u8\?[^"\'\\]+)', html
        )

    if match:
        url = match.group(1).replace("\\/", "/").replace("\\u0026", "&")
        if not url.startswith("http"):
            url = "https://" + url
        logger.info("Got stream URL for %s (%d chars)", cam["name"], len(url))
        return url

    logger.error("No m3u8 URL found in page for %s", cam_id)
    return None


def stream_to_file(cam_id: str, output_dir: str = "/tmp", duration: int = 3600):
    """Download HLS stream to a local file for pipeline consumption.

    Refreshes token every 30 minutes (EarthCam tokens expire).
    """
    import os

    output = os.path.join(output_dir, f"earthcam_{cam_id}.ts")
    refresh_interval = 1800  # 30 min

    while True:
        url = fetch_stream_url(cam_id)
        if not url:
            logger.warning("Retrying in 30s...")
            time.sleep(30)
            continue

        logger.info("Streaming %s → %s", CAMERAS[cam_id]["name"], output)

        cmd = [
            "ffmpeg",
            "-y",
            "-headers",
            "User-Agent: Mozilla/5.0\r\nReferer: https://www.earthcam.com/\r\n",
            "-i",
            url,
            "-t",
            str(refresh_interval),
            "-c",
            "copy",
            output,
        ]

        proc = subprocess.run(cmd, capture_output=True, timeout=refresh_interval + 60)
        if proc.returncode != 0:
            logger.warning("ffmpeg exited %d, refreshing token...", proc.returncode)

        time.sleep(5)


def capture_snapshot(cam_id: str, output_path: str) -> bool:
    """Capture a single frame from EarthCam."""
    url = fetch_stream_url(cam_id)
    if not url:
        return False

    cmd = [
        "ffmpeg",
        "-y",
        "-headers",
        "User-Agent: Mozilla/5.0\r\nReferer: https://www.earthcam.com/\r\n",
        "-i",
        url,
        "-frames:v",
        "1",
        "-q:v",
        "2",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    return result.returncode == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EarthCam stream proxy")
    parser.add_argument("--cam", default="timessquare", choices=list(CAMERAS.keys()))
    parser.add_argument("--snapshot", type=str, help="Capture single frame to path")
    parser.add_argument("--list", action="store_true", help="List available cameras")
    args = parser.parse_args()

    if args.list:
        for k, v in CAMERAS.items():
            print(f"  {k:25s} {v['name']}")
    elif args.snapshot:
        ok = capture_snapshot(args.cam, args.snapshot)
        print("OK" if ok else "FAIL")
    else:
        stream_to_file(args.cam)
