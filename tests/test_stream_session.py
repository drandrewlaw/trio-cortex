from __future__ import annotations

from cortex.stream.exceptions import InvalidStateTransition
from cortex.stream.session import StreamSession
from cortex.stream.types import ProviderType, SessionState


def make_session() -> StreamSession:
    return StreamSession(
        session_id="test-session",
        provider_type=ProviderType.RTSP,
        source_url="rtsp://camera",
    )


def test_valid_transition_happy_path() -> None:
    session = make_session()

    session.transition_to(SessionState.CONNECTING)
    session.transition_to(SessionState.ACTIVE)
    session.transition_to(SessionState.DRAINING)
    session.transition_to(SessionState.CLOSED)

    assert session.state == SessionState.CLOSED
    assert session.activated_at is not None
    assert session.closed_at is not None


def test_retry_transition_from_failed_to_connecting() -> None:
    session = make_session()

    session.transition_to(SessionState.CONNECTING)
    session.transition_to(SessionState.FAILED)
    assert session.retry_count == 1
    assert session.can_retry() is True

    session.transition_to(SessionState.CONNECTING)
    session.transition_to(SessionState.ACTIVE)
    assert session.state == SessionState.ACTIVE


def test_invalid_transition_raises() -> None:
    session = make_session()

    try:
        session.transition_to(SessionState.ACTIVE)
    except InvalidStateTransition:
        pass
    else:
        raise AssertionError("Expected InvalidStateTransition")


def test_failed_to_closed_after_max_retries() -> None:
    session = make_session()

    session.transition_to(SessionState.CONNECTING)
    for attempt in range(3):
        session.transition_to(SessionState.FAILED)
        if attempt < 2:
            assert session.can_retry() is True
            session.transition_to(SessionState.CONNECTING)

    assert session.retry_count == 3
    assert session.can_retry() is False
    session.transition_to(SessionState.CLOSED)
    assert session.is_terminal() is True


def test_is_terminal_only_for_closed() -> None:
    session = make_session()
    assert session.is_terminal() is False

    session.transition_to(SessionState.CONNECTING)
    assert session.is_terminal() is False

    session.transition_to(SessionState.FAILED)
    session.transition_to(SessionState.CLOSED)
    assert session.is_terminal() is True


def test_created_and_connecting_can_transition_directly_to_closed() -> None:
    created = make_session()
    created.transition_to(SessionState.CLOSED)
    assert created.state == SessionState.CLOSED

    connecting = make_session()
    connecting.transition_to(SessionState.CONNECTING)
    connecting.transition_to(SessionState.CLOSED)
    assert connecting.state == SessionState.CLOSED
