from pydantic_settings import BaseSettings, SettingsConfigDict


class StreamSettings(BaseSettings):
    # --- Stream limits ---
    stream_max_streams: int = 20
    stream_autostart_max_concurrency: int = 3

    # --- Media buffer ---
    stream_buffer_max_seconds: float = 15.0
    stream_buffer_max_bytes: int = 8_000_000

    # --- Analysis dimensions ---
    stream_analysis_width: int = 854
    stream_analysis_height: int = 480
    stream_analysis_fps: float = 1.0

    # --- Timeouts ---
    stream_ingest_idle_timeout_seconds: float = 300.0
    stream_ingest_camera_idle_seconds: float = 150.0
    stream_provider_start_timeout_seconds: float = 15.0
    stream_frame_read_timeout_seconds: float = 10.0
    stream_shutdown_timeout_seconds: float = 10.0
    stream_closed_session_ttl_seconds: float = 300.0
    stream_retry_max_attempts: int = 3
    stream_orphan_grace_seconds: int = 30

    # --- YouTube ---
    youtube_cookies_1: str | None = None
    youtube_cookies_2: str | None = None
    youtube_cookies_3: str | None = None
    youtube_cookies_4: str | None = None
    youtube_cookies_5: str | None = None
    youtube_cookie_cooldown_seconds: int = 3600

    # --- Proxy ---
    wireproxy_http_url: str | None = None

    # --- URL cache ---
    stream_url_ttl_seconds: int = 7200

    # --- HLS resolver ---
    stream_hls_resolve_refresh_interval_seconds: int = 1200

    model_config = SettingsConfigDict(env_prefix="")
