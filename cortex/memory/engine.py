"""AgentMemory facade — composes semantic, episodic, procedural, and anomaly modules."""

from __future__ import annotations

from pathlib import Path

from cortex.memory.anomaly import assess_anomaly as _assess_anomaly
from cortex.memory.episodic import record_episode as _record_episode
from cortex.memory.helpers import _load_json
from cortex.memory.procedural import DEFAULT_RULES, save_rules
from cortex.memory.semantic import (
    get_baseline as _get_baseline,
    load_semantic,
    update_baseline as _update_baseline,
)
from cortex.memory.types import SceneBaseline


class AgentMemory:
    """Persistent memory system for camera scene understanding."""

    def __init__(self, memory_dir: str | Path):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)

        self.episodic_path = self.memory_dir / "episodic.json"
        self.episodic: list[dict] = _load_json(self.episodic_path, [])

        self.semantic_path = self.memory_dir / "semantic.json"
        self._baselines: dict[str, SceneBaseline] = {}
        load_semantic(self._baselines, self.semantic_path)

        self.procedural_path = self.memory_dir / "procedural.json"
        self.rules: list[dict] = _load_json(
            self.procedural_path, [r.copy() for r in DEFAULT_RULES]
        )

        self.hourly_path = self.memory_dir / "hourly_patterns.json"
        self.hourly_activity: dict[str, dict[int, list[int]]] = _load_json(
            self.hourly_path, {}
        )

    def save(self):
        save_rules(self.rules, self.procedural_path)

    def get_baseline(self, camera_id: str, camera_name: str = "") -> SceneBaseline:
        return _get_baseline(self._baselines, camera_id, camera_name)

    def update_baseline(self, camera_id: str, camera_name: str, entities: dict):
        _update_baseline(
            self._baselines, self.hourly_activity, camera_id, camera_name, entities
        )

    def record_episode(
        self,
        camera_id: str,
        description: str,
        entities: dict,
        change_type: str,
        change_detail: str,
        severity: str = "info",
    ):
        return _record_episode(
            self.episodic,
            camera_id,
            description,
            entities,
            change_type,
            change_detail,
            severity,
        )

    def assess_anomaly(self, camera_id: str, entities: dict) -> dict:
        return _assess_anomaly(
            self._baselines,
            self.episodic,
            self.rules,
            self.hourly_activity,
            camera_id,
            entities,
        )
