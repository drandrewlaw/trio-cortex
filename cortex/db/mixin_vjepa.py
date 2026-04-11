from __future__ import annotations

import numpy as np

from cortex.db.base import TrioDBBase


class VjepaMixin(TrioDBBase):
    # ── V-JEPA Vectors ──

    def save_vjepa_vector(
        self,
        camera_id: str,
        timestamp: str,
        vector: np.ndarray,
        anomaly_score: float = 0,
        change_score: float = 0,
        prediction_error: float = 0,
    ):
        """Store a V-JEPA scene vector."""
        conn = self._get_conn()
        if self._is_pg:
            # pgvector needs '[0.1,0.2,...]' format — no spaces
            vec_str = (
                "[" + ",".join(str(v) for v in vector.astype(np.float32).tolist()) + "]"
            )
            cur = conn.cursor()
            cur.execute(
                """INSERT INTO cortex.vjepa_vectors (camera_id, timestamp, vector, anomaly_score, change_score, prediction_error)
                   VALUES (%s, %s, %s::vector, %s, %s, %s)""",
                (
                    camera_id,
                    timestamp,
                    vec_str,
                    anomaly_score,
                    change_score,
                    prediction_error,
                ),
            )
        else:
            blob = vector.astype(np.float32).tobytes()
            conn.execute(
                f"""INSERT INTO {self._tbl("vjepa_vectors")} (camera_id, timestamp, vector, anomaly_score, change_score, prediction_error)
                   VALUES (?,?,?,?,?,?)""",
                (
                    camera_id,
                    timestamp,
                    blob,
                    anomaly_score,
                    change_score,
                    prediction_error,
                ),
            )
        self.commit()

    def get_vjepa_vectors(
        self, camera_id: str, limit: int = 100
    ) -> list[tuple[str, np.ndarray]]:
        """Get recent V-JEPA vectors for a camera. Returns [(timestamp, vector), ...]."""
        conn = self._get_conn()
        if self._is_pg:
            cur = conn.cursor()
            cur.execute(
                "SELECT timestamp, vector FROM cortex.vjepa_vectors WHERE camera_id=%s ORDER BY timestamp DESC LIMIT %s",
                (camera_id, limit),
            )
            rows = self._fetchall(cur)
            result = []
            for ts, vec_str in rows:
                ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                # pgvector returns string like '[0.1,0.2,...]' or list
                if isinstance(vec_str, str):
                    vec_str = vec_str.strip("[]")
                    vec = np.fromstring(vec_str, sep=",", dtype=np.float32)
                elif isinstance(vec_str, (list, tuple)):
                    vec = np.array(vec_str, dtype=np.float32)
                else:
                    vec = np.frombuffer(vec_str, dtype=np.float32).copy()
                result.append((ts_str, vec))
        else:
            rows = conn.execute(
                f"SELECT timestamp, vector FROM {self._tbl('vjepa_vectors')} WHERE camera_id=? ORDER BY timestamp DESC LIMIT ?",
                (camera_id, limit),
            ).fetchall()
            result = []
            for ts, blob in rows:
                vec = np.frombuffer(blob, dtype=np.float32).copy()
                result.append((ts, vec))
        return list(reversed(result))  # chronological order

    def find_similar_vectors(
        self,
        camera_id: str,
        target: np.ndarray,
        top_k: int = 3,
        exclude_recent: int = 10,
    ) -> list[dict]:
        """Find historical V-JEPA vectors most similar to target.

        PostgreSQL: uses pgvector <=> (cosine distance) operator for fast search.
        SQLite: brute-force cosine similarity in Python.
        """
        if self._is_pg:
            return self._find_similar_vectors_pg(
                camera_id, target, top_k, exclude_recent
            )

        # SQLite fallback: brute-force
        history = self.get_vjepa_vectors(camera_id, limit=500)
        if len(history) < exclude_recent + 5:
            return []

        candidates = history[:-exclude_recent] if exclude_recent > 0 else history
        target_norm = np.linalg.norm(target)
        if target_norm < 1e-8:
            return []

        results = []
        for ts, vec in candidates:
            cos_sim = np.dot(target, vec) / (target_norm * np.linalg.norm(vec) + 1e-8)
            results.append({"timestamp": ts, "similarity": round(float(cos_sim), 4)})

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

    def _find_similar_vectors_pg(
        self, camera_id: str, target: np.ndarray, top_k: int, exclude_recent: int
    ) -> list[dict]:
        """pgvector cosine similarity search — single SQL query, uses HNSW index."""
        conn = self._get_conn()
        # pgvector needs '[0.1,0.2,...]' format — no spaces after commas
        vec_str = (
            "[" + ",".join(str(v) for v in target.astype(np.float32).tolist()) + "]"
        )
        cur = conn.cursor()
        # Exclude most recent N vectors, find top_k by cosine similarity
        # cosine distance = 1 - cosine_similarity, so lower <=> = more similar
        cur.execute(
            """
            SELECT timestamp, 1 - (vector <=> %s::vector) as similarity
            FROM cortex.vjepa_vectors
            WHERE camera_id = %s
              AND id NOT IN (
                  SELECT id FROM cortex.vjepa_vectors WHERE camera_id = %s
                  ORDER BY timestamp DESC LIMIT %s
              )
            ORDER BY vector <=> %s::vector
            LIMIT %s
        """,
            (vec_str, camera_id, camera_id, exclude_recent, vec_str, top_k),
        )
        rows = self._fetchall(cur)
        return [
            {
                "timestamp": r[0].isoformat()
                if hasattr(r[0], "isoformat")
                else str(r[0]),
                "similarity": round(float(r[1]), 4),
            }
            for r in rows
        ]
