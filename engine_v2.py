import os
import pickle
import time
import cv2
import numpy as np

from config import (
    COSINE_MARGIN_THRESHOLD,
    COSINE_SIM_THRESHOLD,
    FACE_BACKEND,
    INSIGHTFACE_CTX_ID,
    INSIGHTFACE_DET_SIZE,
    INSIGHTFACE_MODEL,
    KNOWN_FACES_DIR,
    MAX_FACE_DISTANCE,
    MIN_MATCH_MARGIN,
    PROFILE_CACHE_FILE,
)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")

_CACHE_MEM = {
    "sig": None,
    "profiles": {},
    "backend": None,
}
_INSIGHT_APP = None
_INSIGHT_FAILED = False


def parse_slug_and_pose(filename: str):
    stem = os.path.splitext(filename)[0]
    lower = stem.lower()
    for pose in ("front", "left", "right", "down", "back", "up"):
        suffix = "_" + pose
        if lower.endswith(suffix):
            slug = lower[: -len(suffix)].strip("_")
            return slug or lower, pose
    return lower, "front"


def display_name_from_slug(slug: str) -> str:
    parts = [p for p in slug.replace("-", "_").split("_") if p]
    return " ".join(p.capitalize() for p in parts) if parts else slug


def get_insightface_app():
    global _INSIGHT_APP, _INSIGHT_FAILED
    if _INSIGHT_APP is not None:
        return _INSIGHT_APP
    if _INSIGHT_FAILED:
        return None
    try:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name=INSIGHTFACE_MODEL)
        app.prepare(ctx_id=INSIGHTFACE_CTX_ID, det_size=(INSIGHTFACE_DET_SIZE, INSIGHTFACE_DET_SIZE))
        _INSIGHT_APP = app
        print(f"[INFO] InsightFace ({INSIGHTFACE_MODEL}, ctx_id={INSIGHTFACE_CTX_ID}) initialized.")
        return _INSIGHT_APP
    except Exception as e:
        _INSIGHT_FAILED = True
        print(f"[INFO] InsightFace unavailable ({e}); using face_recognition fallback.")
        return None


def active_backend_name() -> str:
    if FACE_BACKEND == "dlib":
        return "dlib"
    if FACE_BACKEND == "insightface":
        return "insightface" if get_insightface_app() is not None else "dlib"
    return "insightface" if get_insightface_app() is not None else "dlib"


def _compute_dir_signature(faces_dir: str, backend: str):
    entries = []
    if os.path.isdir(faces_dir):
        for fname in sorted(os.listdir(faces_dir)):
            if not fname.lower().endswith(IMAGE_EXTS):
                continue
            fpath = os.path.join(faces_dir, fname)
            if not os.path.isfile(fpath):
                continue
            st = os.stat(fpath)
            entries.append((fname, st.st_size, round(st.st_mtime, 3)))
    return (backend, tuple(entries))


def _load_disk_cache(cache_path: str):
    if not cache_path or not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def _save_disk_cache(cache_path: str, entries: dict):
    if not cache_path:
        return
    try:
        tmp_path = cache_path + ".tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(entries, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
    except Exception:
        pass


def _extract_embedding_insightface(img_bgr):
    app = get_insightface_app()
    if app is None or img_bgr is None:
        return None
    faces = app.get(img_bgr)
    if not faces:
        return None
    # Pick largest face
    faces.sort(key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]), reverse=True)
    emb = getattr(faces[0], "normed_embedding", None)
    if emb is None:
        raw = getattr(faces[0], "embedding", None)
        if raw is None:
            return None
        norm = np.linalg.norm(raw)
        if norm == 0:
            return None
        emb = raw / norm
    return np.asarray(emb, dtype=np.float32)


def _extract_embedding_dlib(img_bgr):
    import face_recognition

    if img_bgr is None:
        return None
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(rgb, model="hog")
    encs = face_recognition.face_encodings(rgb, known_face_locations=locs) if locs else []
    if not encs:
        return None
    return np.asarray(encs[0], dtype=np.float64)


def build_known_encodings_cached(faces_dir: str = KNOWN_FACES_DIR):
    """Build known face profiles with in-memory + disk caching (only re-embeds changed files)."""
    backend = active_backend_name()
    sig = _compute_dir_signature(faces_dir, backend)

    if _CACHE_MEM["sig"] == sig and _CACHE_MEM["profiles"]:
        return _CACHE_MEM["profiles"]

    disk_cache = _load_disk_cache(PROFILE_CACHE_FILE)
    disk_entries = disk_cache.get("entries", {}) if disk_cache.get("backend") == backend else {}
    new_entries = {}
    profiles = {}

    if os.path.isdir(faces_dir):
        for fname in sorted(os.listdir(faces_dir)):
            if not fname.lower().endswith(IMAGE_EXTS):
                continue
            fpath = os.path.join(faces_dir, fname)
            if not os.path.isfile(fpath):
                continue
            st = os.stat(fpath)
            file_key = (fname, st.st_size, round(st.st_mtime, 3))
            slug, pose = parse_slug_and_pose(fname)

            cached_emb = disk_entries.get(file_key)
            if cached_emb is None:
                img = cv2.imread(fpath)
                if img is None:
                    continue
                if backend == "insightface":
                    emb = _extract_embedding_insightface(img)
                else:
                    emb = _extract_embedding_dlib(img)
                if emb is None:
                    continue
                cached_emb = emb
            new_entries[file_key] = cached_emb

            prof = profiles.setdefault(
                slug,
                {
                    "slug": slug,
                    "name": display_name_from_slug(slug),
                    "encodings": [],
                    "poses": {},
                    "backend": backend,
                },
            )
            prof["encodings"].append(cached_emb)
            prof["poses"].setdefault(pose, []).append(cached_emb)

    _save_disk_cache(PROFILE_CACHE_FILE, {"backend": backend, "entries": new_entries, "updated_at": time.time()})
    _CACHE_MEM["sig"] = sig
    _CACHE_MEM["profiles"] = profiles
    _CACHE_MEM["backend"] = backend
    return profiles


def detect_and_embed_frame(frame_bgr, scale: float = 0.5):
    """Return list of dicts: {bbox: (top, right, bottom, left), embedding: np.ndarray, backend: str}."""
    backend = active_backend_name()
    results = []
    if frame_bgr is None:
        return results

    if backend == "insightface":
        app = get_insightface_app()
        if app is not None:
            faces = app.get(frame_bgr)
            for f in faces:
                x1, y1, x2, y2 = [int(v) for v in f.bbox]
                emb = getattr(f, "normed_embedding", None)
                if emb is None:
                    raw = getattr(f, "embedding", None)
                    if raw is None:
                        continue
                    n = np.linalg.norm(raw)
                    if n == 0:
                        continue
                    emb = raw / n
                results.append(
                    {
                        "bbox": (y1, x2, y2, x1),
                        "embedding": np.asarray(emb, dtype=np.float32),
                        "backend": "insightface",
                    }
                )
            return results

    import face_recognition

    small = cv2.resize(frame_bgr, (0, 0), fx=scale, fy=scale) if scale != 1.0 else frame_bgr
    inv = 1.0 / scale if scale != 1.0 else 1.0
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(rgb_small, model="hog")
    encs = face_recognition.face_encodings(rgb_small, known_face_locations=locs) if locs else []
    for (t, r, b, l), enc in zip(locs, encs):
        results.append(
            {
                "bbox": (int(t * inv), int(r * inv), int(b * inv), int(l * inv)),
                "embedding": np.asarray(enc, dtype=np.float64),
                "backend": "dlib",
            }
        )
    return results


def match_embedding_strict(emb, profiles, backend: str):
    """Return (slug, score_or_dist, margin, reason). For insightface, higher similarity is better."""
    if emb is None or not profiles:
        return None, 0.0, 0.0, "no_profiles"

    if backend == "insightface":
        q = np.asarray(emb, dtype=np.float32)
        qn = np.linalg.norm(q)
        if qn == 0:
            return None, 0.0, 0.0, "zero_emb"
        q = q / qn

        scores = []
        for slug, prof in profiles.items():
            encs = prof.get("encodings") or []
            if not encs:
                continue
            mat = np.vstack([np.asarray(e, dtype=np.float32) for e in encs])
            sims = mat @ q
            scores.append((slug, float(np.max(sims))))
        if not scores:
            return None, 0.0, 0.0, "no_encodings"
        scores.sort(key=lambda x: x[1], reverse=True)
        best_slug, best_sim = scores[0]
        second_sim = scores[1][1] if len(scores) > 1 else -1.0
        margin = best_sim - second_sim
        if best_sim < COSINE_SIM_THRESHOLD:
            return None, best_sim, margin, "below_sim_threshold"
        if len(scores) > 1 and margin < COSINE_MARGIN_THRESHOLD:
            return None, best_sim, margin, "ambiguous_margin"
        return best_slug, best_sim, margin, "ok"

    import face_recognition

    dists = []
    for slug, prof in profiles.items():
        encs = prof.get("encodings") or []
        if not encs:
            continue
        d = float(np.min(face_recognition.face_distance(encs, emb)))
        dists.append((slug, d))
    if not dists:
        return None, 999.0, 0.0, "no_encodings"
    dists.sort(key=lambda x: x[1])
    best_slug, best_d = dists[0]
    second_d = dists[1][1] if len(dists) > 1 else 999.0
    margin = second_d - best_d
    if best_d > MAX_FACE_DISTANCE:
        return None, best_d, margin, "above_dist_threshold"
    if len(dists) > 1 and margin < MIN_MATCH_MARGIN:
        return None, best_d, margin, "ambiguous_margin"
    return best_slug, best_d, margin, "ok"


def is_near_any_known_profile(emb, profiles, backend: str) -> bool:
    if emb is None or not profiles:
        return False
    if backend == "insightface":
        q = np.asarray(emb, dtype=np.float32)
        qn = np.linalg.norm(q)
        if qn == 0:
            return False
        q = q / qn
        guard_sim = max(0.25, COSINE_SIM_THRESHOLD - 0.10)
        for prof in profiles.values():
            encs = prof.get("encodings") or []
            if not encs:
                continue
            mat = np.vstack([np.asarray(e, dtype=np.float32) for e in encs])
            if float(np.max(mat @ q)) >= guard_sim:
                return True
        return False

    import face_recognition

    for prof in profiles.values():
        encs = prof.get("encodings") or []
        if not encs:
            continue
        if float(np.min(face_recognition.face_distance(encs, emb))) <= 0.52:
            return True
    return False
