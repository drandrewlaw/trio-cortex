"""Face detection and recognition for person observations.

Detects faces in person crops, generates embeddings for re-identification,
and matches against known faces database.

Uses InsightFace (MIT license) for detection + embedding.
Falls back to basic face detection via OpenCV Haar cascades if unavailable.
"""

from __future__ import annotations

import logging
import numpy as np
from pathlib import Path

logger = logging.getLogger("cortex.face")

# Lazy-loaded models
_face_app = None
_haar_cascade = None

DB_PATH = str(
    Path(__file__).resolve().parent.parent.parent
    / "trio-core"
    / "data"
    / "trio_console.db"
)

_faces_table_ready = False


def _ensure_faces_table() -> None:
    """Create known_faces table if it does not exist (called once per process)."""
    global _faces_table_ready
    if _faces_table_ready:
        return
    from cortex.pg import db_conn

    with db_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS known_faces (
                face_id TEXT PRIMARY KEY,
                camera_id TEXT DEFAULT '',
                name TEXT NOT NULL,
                embedding BYTEA NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)
    _faces_table_ready = True


def _get_face_app():
    """Load InsightFace app (lazy, ~3s first call). Returns None if unavailable."""
    global _face_app
    if _face_app is not None:
        return _face_app if _face_app is not False else None

    try:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name="buffalo_s",
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1, det_size=(320, 320))
        _face_app = app
        logger.info("InsightFace loaded (buffalo_s)")
        return app
    except Exception as e:
        logger.warning("InsightFace not available: %s. Using OpenCV fallback.", e)
        _face_app = False  # sentinel: don't retry
        return None


def _get_haar():
    """Load OpenCV Haar cascade for basic face detection (fallback)."""
    global _haar_cascade
    if _haar_cascade is not None:
        return _haar_cascade

    import cv2

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    _haar_cascade = cv2.CascadeClassifier(cascade_path)
    return _haar_cascade


def detect_faces(frame_bgr: np.ndarray) -> list[dict]:
    """Detect faces in a frame.

    Returns list of dicts with:
        - bbox: [x1, y1, x2, y2]
        - confidence: float
        - embedding: np.ndarray (512-dim) if InsightFace available
        - age: int (estimated)
        - gender: str ("M" or "F")
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    h, w = frame_bgr.shape[:2]
    if h < 50 or w < 50:
        return []

    app = _get_face_app()

    if app is not None:
        # InsightFace — full detection + embedding + attributes
        try:
            faces = app.get(frame_bgr)
            results = []
            for face in faces:
                bbox = face.bbox.astype(int).tolist()
                result = {
                    "bbox": bbox,
                    "confidence": float(face.det_score),
                    "age": int(face.age) if hasattr(face, "age") else None,
                    "gender": "M"
                    if (hasattr(face, "gender") and face.gender == 1)
                    else "F"
                    if (hasattr(face, "gender") and face.gender == 0)
                    else None,
                }
                if hasattr(face, "embedding") and face.embedding is not None:
                    result["embedding"] = face.embedding.astype(np.float32)
                results.append(result)
            return results
        except Exception as e:
            logger.warning("InsightFace detection failed: %s", e)
            return []
    else:
        # OpenCV Haar fallback — detection only, no embedding
        import cv2

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cascade = _get_haar()
        rects = cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        results = []
        for x, y, w_face, h_face in rects:
            results.append(
                {
                    "bbox": [int(x), int(y), int(x + w_face), int(y + h_face)],
                    "confidence": 0.7,  # Haar doesn't give confidence
                    "age": None,
                    "gender": None,
                }
            )
        return results


def detect_faces_from_person_crops(
    frame_bgr: np.ndarray, detections: list[dict]
) -> list[dict]:
    """Run face detection on person crops from YOLO detections.

    Args:
        frame_bgr: Full camera frame (BGR)
        detections: YOLO results with bbox and class info

    Returns:
        List of face dicts with bbox (in full frame coords), embedding, age, gender
    """
    all_faces = []
    h, w = frame_bgr.shape[:2]

    for det in detections:
        cls = det.get("class", det.get("label", ""))
        if cls != "person":
            continue

        bbox = det.get("bbox", det.get("xyxy", []))
        if len(bbox) != 4:
            continue

        x1, y1, x2, y2 = [int(v) for v in bbox]
        # Focus on upper portion (head/face area)
        face_y2 = y1 + (y2 - y1) // 2  # top half of person
        x1, y1 = max(0, x1), max(0, y1)
        x2, face_y2 = min(w, x2), min(h, face_y2)

        crop = frame_bgr[y1:face_y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 30 or crop.shape[1] < 30:
            continue

        faces = detect_faces(crop)
        for face in faces:
            # Translate bbox back to full frame coordinates
            fb = face["bbox"]
            face["bbox"] = [fb[0] + x1, fb[1] + y1, fb[2] + x1, fb[3] + y1]
            all_faces.append(face)

    return all_faces


def match_face(
    embedding: np.ndarray,
    camera_id: str = "",
    db_path: str = DB_PATH,
    threshold: float = 0.6,
) -> dict | None:
    """Match a face embedding against known faces database.

    Returns {face_id, name, similarity} or None if no match above threshold.
    """
    if embedding is None:
        return None
    _ensure_faces_table()
    from cortex.pg import db_conn

    with db_conn() as conn:
        rows = conn.execute(
            "SELECT face_id, name, embedding FROM known_faces WHERE camera_id IN (?, '')",
            (camera_id,),
        ).fetchall()
        if not rows:
            return None

        best_match = None
        best_sim = threshold
        emb_norm = embedding / (np.linalg.norm(embedding) + 1e-8)

        for face_id, name, blob in rows:
            known_emb = np.frombuffer(blob, dtype=np.float32)
            known_norm = known_emb / (np.linalg.norm(known_emb) + 1e-8)
            sim = float(np.dot(emb_norm, known_norm))
            if sim > best_sim:
                best_sim = sim
                best_match = {
                    "face_id": face_id,
                    "name": name,
                    "similarity": round(sim, 3),
                }

        return best_match


def register_face(
    name: str,
    embedding: np.ndarray,
    camera_id: str = "",
    db_path: str = DB_PATH,
) -> str:
    """Register a new known face (scoped to camera/tenant).

    Returns the face_id.
    """
    import uuid

    if not name or not name.strip():
        raise ValueError("Face name is required")

    face_id = f"face_{uuid.uuid4().hex[:8]}"
    _ensure_faces_table()
    from cortex.pg import db_conn

    with db_conn() as conn:
        blob = embedding.astype(np.float32).tobytes()
        conn.execute(
            "INSERT INTO known_faces (face_id, camera_id, name, embedding) VALUES (?, ?, ?, ?)",
            (face_id, camera_id, name.strip(), blob),
        )
        logger.info("Registered face for %s: %s", camera_id or "global", face_id)
        return face_id
