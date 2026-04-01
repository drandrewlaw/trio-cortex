from __future__ import annotations

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import MaxSessionsReached, SessionNotFound
from cortex.stream.manager import StreamManager
from cortex.stream.types import ProviderType, SessionState


def make_manager(max_sessions: int = 10) -> StreamManager:
    return StreamManager(
        StreamSettings(
            stream_max_sessions=max_sessions,
            stream_buffer_max_seconds=15.0,
            stream_buffer_max_bytes=8_000_000,
        )
    )


def test_create_session_returns_created_session() -> None:
    manager = make_manager()

    session = manager.create_session("rtsp://camera", ProviderType.RTSP)

    assert session.state == SessionState.CREATED
    assert session.session_id
    assert session.media_buffer is not None


def test_get_session_returns_existing_session() -> None:
    manager = make_manager()
    session = manager.create_session("rtsp://camera", ProviderType.RTSP)

    fetched = manager.get_session(session.session_id)
    assert fetched is session


def test_get_session_raises_for_unknown_session() -> None:
    manager = make_manager()

    try:
        manager.get_session("missing")
    except SessionNotFound:
        pass
    else:
        raise AssertionError("Expected SessionNotFound")


def test_close_session_marks_session_closed_and_retains_it_for_status_queries() -> None:
    manager = make_manager()
    session = manager.create_session("rtsp://camera", ProviderType.RTSP)

    manager.close_session(session.session_id)

    assert session.state == SessionState.CLOSED
    assert session.closed_at is not None
    assert manager.get_session(session.session_id) is session
    assert manager.session_count() == 0


def test_list_sessions_returns_all_active_sessions() -> None:
    manager = make_manager()
    first = manager.create_session("rtsp://one", ProviderType.RTSP)
    second = manager.create_session("https://youtube", ProviderType.YOUTUBE)

    sessions = manager.list_sessions()
    assert {session.session_id for session in sessions} == {
        first.session_id,
        second.session_id,
    }


def test_create_session_enforces_max_sessions() -> None:
    manager = make_manager(max_sessions=1)
    manager.create_session("rtsp://one", ProviderType.RTSP)

    try:
        manager.create_session("rtsp://two", ProviderType.RTSP)
    except MaxSessionsReached:
        pass
    else:
        raise AssertionError("Expected MaxSessionsReached")


def test_session_count_tracks_create_and_close() -> None:
    manager = make_manager()
    first = manager.create_session("rtsp://one", ProviderType.RTSP)
    second = manager.create_session("rtsp://two", ProviderType.RTSP)

    assert manager.session_count() == 2

    manager.close_session(first.session_id)
    assert manager.session_count() == 1

    manager.close_session(second.session_id)
    assert manager.session_count() == 0


def test_closed_sessions_are_pruned_after_ttl() -> None:
    manager = StreamManager(
        StreamSettings(
            stream_max_sessions=10,
            stream_closed_session_ttl_seconds=0,
        )
    )
    session = manager.create_session("rtsp://camera", ProviderType.RTSP)

    manager.close_session(session.session_id)

    try:
        manager.get_session(session.session_id)
    except SessionNotFound:
        pass
    else:
        raise AssertionError("Expected SessionNotFound")
