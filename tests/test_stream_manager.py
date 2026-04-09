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


def test_find_sessions_by_camera_returns_active_sessions_only() -> None:
    manager = make_manager()

    first = manager.create_session("rtsp://camera1", ProviderType.RTSP)
    manager.set_session_camera_id(first.session_id, "cam-1")

    second = manager.create_session("rtsp://camera2", ProviderType.RTSP)
    manager.set_session_camera_id(second.session_id, "cam-2")

    third = manager.create_session("rtsp://camera1-alt", ProviderType.RTSP)
    manager.set_session_camera_id(third.session_id, "cam-1")

    sessions_cam1 = manager.find_sessions_by_camera("cam-1")
    assert {s.session_id for s in sessions_cam1} == {first.session_id, third.session_id}

    sessions_cam2 = manager.find_sessions_by_camera("cam-2")
    assert [s.session_id for s in sessions_cam2] == [second.session_id]

    manager.close_session(first.session_id)

    sessions_cam1_after_close = manager.find_sessions_by_camera("cam-1")
    assert [s.session_id for s in sessions_cam1_after_close] == [third.session_id]

    sessions_unknown = manager.find_sessions_by_camera("unknown")
    assert sessions_unknown == []


def test_camera_id_index_cleans_up_on_prune() -> None:
    manager = StreamManager(
        StreamSettings(
            stream_max_sessions=10,
            stream_closed_session_ttl_seconds=0,
        )
    )

    session = manager.create_session("rtsp://camera", ProviderType.RTSP)
    manager.set_session_camera_id(session.session_id, "cam-1")

    assert manager.find_sessions_by_camera("cam-1") == [session]

    manager.close_session(session.session_id)

    assert manager.find_sessions_by_camera("cam-1") == []


def test_set_session_camera_id_updates_index() -> None:
    manager = make_manager()

    session = manager.create_session("rtsp://camera", ProviderType.RTSP)

    assert manager.find_sessions_by_camera("cam-1") == []

    manager.set_session_camera_id(session.session_id, "cam-1")

    assert [s.session_id for s in manager.find_sessions_by_camera("cam-1")] == [
        session.session_id
    ]

    manager.set_session_camera_id(session.session_id, "cam-2")

    assert manager.find_sessions_by_camera("cam-1") == []
    assert [s.session_id for s in manager.find_sessions_by_camera("cam-2")] == [
        session.session_id
    ]


def test_set_session_camera_id_noop_for_same_camera_id() -> None:
    manager = make_manager()

    session = manager.create_session("rtsp://camera", ProviderType.RTSP)
    manager.set_session_camera_id(session.session_id, "cam-1")

    manager.set_session_camera_id(session.session_id, "cam-1")

    assert [s.session_id for s in manager.find_sessions_by_camera("cam-1")] == [
        session.session_id
    ]


def test_set_session_camera_id_handles_unknown_session() -> None:
    manager = make_manager()

    manager.set_session_camera_id("unknown-session-id", "cam-1")

    assert manager.find_sessions_by_camera("cam-1") == []
