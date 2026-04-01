from __future__ import annotations

import time

from cortex.stream.providers.cookies import CookieRotator


def test_round_robin_returns_cookies_in_order(tmp_path) -> None:
    for idx in range(1, 4):
        (tmp_path / f"cookie_{idx}.txt").write_text(f"cookie-{idx}")

    rotator = CookieRotator(str(tmp_path), cooldown_seconds=1)

    assert rotator.get_next_cookie().endswith("cookie_1.txt")
    assert rotator.get_next_cookie().endswith("cookie_2.txt")
    assert rotator.get_next_cookie().endswith("cookie_3.txt")
    assert rotator.get_next_cookie().endswith("cookie_1.txt")


def test_mark_blocked_skips_cookie_until_cooldown_expires(tmp_path) -> None:
    for idx in range(1, 3):
        (tmp_path / f"cookie_{idx}.txt").write_text(f"cookie-{idx}")

    rotator = CookieRotator(str(tmp_path), cooldown_seconds=1)
    first = rotator.get_next_cookie()
    rotator.mark_blocked(first)
    assert rotator.get_next_cookie() != first
    time.sleep(1.05)
    assert rotator.get_next_cookie() == first


def test_all_cookies_blocked_returns_none(tmp_path) -> None:
    for idx in range(1, 3):
        (tmp_path / f"cookie_{idx}.txt").write_text(f"cookie-{idx}")

    rotator = CookieRotator(str(tmp_path), cooldown_seconds=60)
    for cookie in list(rotator.cookies):
        rotator.mark_blocked(cookie)

    assert rotator.get_next_cookie() is None


def test_empty_cookie_list_returns_none(tmp_path) -> None:
    rotator = CookieRotator(str(tmp_path), cooldown_seconds=1)
    assert rotator.get_next_cookie() is None
