from pathlib import Path


def test_whip_modules_are_marked_legacy() -> None:
    root = Path(__file__).resolve().parent.parent
    targets = [
        root / "cortex/stream/whip/__init__.py",
        root / "cortex/stream/whip/ingest.py",
        root / "cortex/stream/whip/lifecycle.py",
        root / "cortex/stream/whip/session.py",
    ]
    for path in targets:
        text = path.read_text()
        assert "Legacy note:" in text
        assert "HTTP MPEG-TS ingest" in text
        assert "not part of the active public ingest path" in text
