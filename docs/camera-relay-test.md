# Camera Relay via Cloudflare Tunnel — Test Results

## Date: 2026-04-02

## Problem

Users have cameras behind NAT (no public IP). Need to stream video to our GPU server (vast.ai) which also has no inbound ports (container networking).

## Solution Tested

**HTTP POST of MPEGTS video through free Cloudflare tunnel.**

```
User's LAN                          Our infra
┌──────────┐    ┌──────────────┐    ┌──────────────┐
│ Camera   │    │ User's CLI   │    │ GPU Server   │
│ (RTSP)   │───►│ ffmpeg       │───►│ (behind NAT) │
│          │    │ → HTTP POST  │    │ nginx/python │
└──────────┘    └──────┬───────┘    └──────▲───────┘
                       │                    │
                       │   Cloudflare       │
                       │   Tunnel (free)    │
                       └────────────────────┘
```

## Test Setup

- **Receiver**: Hetzner VPS (178.104.142.78, Nuremberg) — simulating vast.ai
- **Sender**: Local Mac — simulating user's machine
- **Camera**: Truckee public HLS camera (Caltrans)
- **Tunnel**: Cloudflare quick tunnel (`cloudflared tunnel --url http://localhost:8080`)

## What Worked

### 1. Cloudflare HTTP tunnel (free, no account needed)

```bash
# Server side — start receiver + tunnel
python3 receive.py  # simple HTTP server on port 8080
cloudflared tunnel --url http://localhost:8080
# Output: https://dairy-comm-sugar-motors.trycloudflare.com
```

### 2. Push MPEGTS via HTTP POST

```bash
# Client side — capture camera and push
ffmpeg -i "https://wzmedia.dot.ca.gov/D3/89_West_River_St_PLA89_NB.stream/playlist.m3u8" \
  -c copy -f mpegts -t 15 - | \
  curl -X POST "https://dairy-comm-sugar-motors.trycloudflare.com/ingest/truckee" \
    -H "Content-Type: video/mp2t" --data-binary @-
```

### 3. Results

- **538KB received** (15 seconds of video)
- **Valid H.264**: 640x480, 15fps, 293kbps
- **Transfer speed**: ~717KB/s through tunnel
- **Format**: Raw binary MPEGTS (no base64, no per-frame overhead)

```
$ ffprobe truckee_1775164903.ts
Duration: 00:00:15.00, bitrate: 293 kb/s
Stream #0:0: Video: h264 (High), yuvj420p, 640x480, 15 fps
```

## What Didn't Work

### Cloudflare TCP tunnel for RTMP

- CF TCP tunnels wrap traffic in WebSocket
- Requires `cloudflared access` on client side
- ffmpeg/RTMP can't speak WebSocket
- **Abandoned** — HTTP approach is simpler and works

## Payload Comparison

| Method | Size/sec | Overhead | Latency |
|--------|----------|----------|---------|
| **MPEGTS binary POST** (tested) | ~36KB/s | Lowest | Chunk duration (~10s) |
| Base64 MPEGTS | ~48KB/s | +33% | Same |
| JPEG frame-by-frame | ~150-300KB/s | 5-8x larger | Per-frame (~100ms) |
| Chunked transfer (continuous) | ~36KB/s | Lowest | ~1-2s (real-time) |

## Cost

- **Cloudflare tunnel**: Free (no bandwidth limit, no account needed for quick tunnels)
- **No relay server needed**: Camera → CF tunnel → GPU server directly
- **Named tunnel** (stable URL): Free Cloudflare account required

## For Production

### User CLI

```bash
# Continuous push in 10-second chunks
while true; do
  ffmpeg -rtsp_transport tcp -i rtsp://local-camera/stream \
    -c copy -f mpegts -t 10 - | \
    curl -X POST "https://relay.trioai.com/ingest/$API_KEY" \
      -H "Content-Type: video/mp2t" --data-binary @-
done
```

### Better: Chunked transfer (real-time)

```bash
# Single continuous HTTP POST with chunked encoding
ffmpeg -rtsp_transport tcp -i rtsp://local-camera/stream \
  -c copy -f mpegts - | \
  curl -X POST "https://relay.trioai.com/ingest/$API_KEY" \
    -H "Content-Type: video/mp2t" \
    -H "Transfer-Encoding: chunked" \
    --data-binary @-
```

### Server Side

- Simple HTTP receiver that pipes incoming bytes to ffmpeg/pipeline
- Or: save to disk, pipeline reads from disk
- Auth via API key in URL path

## Next Steps

1. Build proper receiver that feeds into cortex pipeline
2. Add API key authentication
3. Named Cloudflare tunnel with stable domain (relay.trioai.com)
4. Build user CLI tool (wraps ffmpeg + curl)
5. Handle reconnection / error recovery
6. Test with chunked transfer for real-time streaming
