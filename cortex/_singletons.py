"""Lightweight thread-safe singleton holder for module-level state."""

from threading import Lock
from typing import TypeVar, Callable

T = TypeVar("T")


class Singleton:
    """Thread-safe lazy singleton holder.

    Replaces the common pattern of:
        _instance = None

        def get_instance() -> Foo:
            global _instance
            if _instance is None:
                _instance = Foo()
            return _instance

        def reset_instance():
            global _instance
            _instance = None
    """

    def __init__(self, factory: Callable[[], T]) -> None:
        self._factory = factory
        self._instance: T | None = None
        self._lock = Lock()

    def get(self) -> T:
        if self._instance is None:
            with self._lock:
                if self._instance is None:
                    self._instance = self._factory()
        return self._instance

    def reset(self) -> None:
        with self._lock:
            self._instance = None
