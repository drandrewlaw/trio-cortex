"""EntityMerger — entity consolidation via Jaccard similarity."""

from __future__ import annotations

import logging

from cortex.tracking.types import TrackedEntity

logger = logging.getLogger("cortex.tracking.merger")

REGULAR_THRESHOLD = 5


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split("_")), set(b.split("_"))
    inter = sa & sb
    union = sa | sb
    return len(inter) / len(union) if union else 0


class EntityMerger:
    """Merge entities with similar appearance keys."""

    def merge_similar_entities(
        self,
        entities: dict[str, TrackedEntity],
        camera_id: str,
        threshold: float = 0.6,
    ) -> int:
        """Merge entities with similar appearance keys using token Jaccard similarity.

        Returns number of merges performed.
        """
        cam_entities = [e for e in entities.values() if e.camera_id == camera_id]
        if len(cam_entities) < 2:
            return 0

        merged_ids: set[str] = set()
        merge_count = 0

        for i, ea in enumerate(cam_entities):
            if ea.entity_id in merged_ids:
                continue
            for eb in cam_entities[i + 1 :]:
                if eb.entity_id in merged_ids:
                    continue
                if ea.entity_type != eb.entity_type:
                    continue
                sim = _jaccard(ea.appearance_key, eb.appearance_key)
                if sim >= threshold:
                    keep, remove = (
                        (ea, eb) if ea.times_seen >= eb.times_seen else (eb, ea)
                    )
                    keep.times_seen += remove.times_seen
                    keep.visit_timestamps = sorted(
                        set(keep.visit_timestamps + remove.visit_timestamps)
                    )[-50:]
                    if remove.first_seen < keep.first_seen:
                        keep.first_seen = remove.first_seen
                    if remove.last_seen > keep.last_seen:
                        keep.last_seen = remove.last_seen
                    keep.is_regular = keep.times_seen >= REGULAR_THRESHOLD
                    merged_ids.add(remove.entity_id)
                    merge_count += 1
                    logger.info(
                        "Merged entity %s into %s (sim=%.2f, total=%d)",
                        remove.display_name,
                        keep.display_name,
                        sim,
                        keep.times_seen,
                    )

        for eid in merged_ids:
            entities.pop(eid, None)

        return merge_count
