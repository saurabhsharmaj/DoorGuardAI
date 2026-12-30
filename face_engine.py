import glob
import os
import re
import cv2
import face_recognition
import numpy as np

KNOWN_FACES_DIR = "known_faces"
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def safe_slug(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_ -]", "", name or "").strip().lower()
    return "_".join(cleaned.split())


def display_name_from_slug(slug: str) -> str:
    parts = [p for p in (slug or "").replace("-", "_").split("_") if p]
    return " ".join(p.capitalize() for p in parts)


def extract_frames_from_video(video_path: str, out_dir: str, prefix: str, max_frames: int = 12, target_pose: str = "front") -> list:
    """
    Sample evenly-spaced frames from a short registration video, keep frames with a clear
    single frontal/angled face (rejecting blurry or back-view frames), and save them as JPEGs.
    """
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames > 0:
        indices = sorted(set(int(i) for i in np.linspace(0, max(0, total_frames - 1), num=min(max_frames * 2, total_frames))))
    else:
        indices = list(range(max_frames * 2))

    saved_paths = []
    idx = 0
    wanted = set(indices)
    max_idx = max(wanted) if wanted else 0

    while idx <= max_idx and len(saved_paths) < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx in wanted:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            locs = face_recognition.face_locations(rgb, model="hog")
            if len(locs) == 1:
                top, right, bottom, left = locs[0]
                face_w = max(1, right - left)
                face_h = max(1, bottom - top)
                gray_face = cv2.cvtColor(frame[max(0, top):bottom, max(0, left):right], cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray_face, cv2.CV_64F).var()) if gray_face.size else 0.0
                if face_w >= 64 and face_h >= 64 and sharpness >= 35.0:
                    pose_tag = target_pose if len(saved_paths) == 0 else f"vid{len(saved_paths) + 1}"
                    out_file = os.path.join(out_dir, f"{prefix}_{pose_tag}.jpg")
                    cv2.imwrite(out_file, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    saved_paths.append(out_file)
        idx += 1

    cap.release()
    return saved_paths


def _parse_person_from_filename(filename: str):
    base = os.path.splitext(filename)[0]
    lower = base.lower()
    if lower.endswith("_back") or "_back_" in lower:
        return None, None
    pose_suffixes = ("_front", "_left", "_right", "_down", "_up")
    pose = "front"
    slug = base
    for sfx in pose_suffixes:
        if lower.endswith(sfx):
            slug = base[: -len(sfx)]
            pose = sfx[1:]
            break
    else:
        m = re.match(r"^(.+?)_vid\d+$", lower)
        if m:
            slug = base[: m.end(1)]
            pose = "video"
    return safe_slug(slug), pose


def build_known_encodings(known_dir: str = KNOWN_FACES_DIR):
    """
    Build per-person encoding lists from known_faces/ (excluding back-reference photos).
    Returns:
      profiles: dict[slug, {"name": str, "encodings": list[np.ndarray], "poses": set[str]}]
    """
    profiles = {}
    if not os.path.isdir(known_dir):
        return profiles

    files = sorted(os.listdir(known_dir))
    for fname in files:
        ext = os.path.splitext(fname)[1].lower()
        if ext not in IMAGE_EXTS:
            continue
        slug, pose = _parse_person_from_filename(fname)
        if not slug:
            continue
        fpath = os.path.join(known_dir, fname)
        img = face_recognition.load_image_file(fpath)
        if img is None or img.size == 0:
            continue
        locs = face_recognition.face_locations(img, model="hog")
        if len(locs) != 1:
            # Skip ambiguous or no-face images so bad registrations cannot poison matching
            continue
        encs = face_recognition.face_encodings(img, known_face_locations=locs)
        if not encs:
            continue

        if slug not in profiles:
            profiles[slug] = {
                "name": display_name_from_slug(slug),
                "encodings": [],
                "poses": set(),
            }
        profiles[slug]["encodings"].append(encs[0])
        profiles[slug]["poses"].add(pose)

    return profiles


def match_face_strict(
    face_encoding: np.ndarray,
    profiles: dict,
    max_distance: float = 0.48,
    min_margin: float = 0.06,
    min_supporting_angles: int = 1,
):
    """
    Strict anti-false-match matcher:
      1. Computes per-person distances across all registered angle encodings.
      2. Requires best distance <= max_distance (tighter than default 0.60).
      3. Requires a clear margin over the second-best person so lookalikes are rejected as Unknown.
      4. When a person has >= 2 angle encodings, requires at least min_supporting_angles
         within max_distance + 0.04 to confirm multi-angle consistency.
    Returns:
      (matched_slug_or_None, best_distance, runner_up_distance, reason)
    """
    if not profiles or face_encoding is None:
        return None, 999.0, 999.0, "no_profiles"

    scored = []
    for slug, prof in profiles.items():
        encs = prof.get("encodings") or []
        if not encs:
            continue
        dists = face_recognition.face_distance(encs, face_encoding)
        dists_sorted = np.sort(dists)
        best_d = float(dists_sorted[0])
        # Use median of top-2 if available to reduce single-angle noise
        agg_d = float(np.mean(dists_sorted[:2])) if len(dists_sorted) >= 2 else best_d
        support = int(np.sum(dists <= (max_distance + 0.04)))
        scored.append((agg_d, best_d, support, len(encs), slug))

    if not scored:
        return None, 999.0, 999.0, "no_encodings"

    scored.sort(key=lambda x: x[0])
    best_agg, best_min, best_support, best_count, best_slug = scored[0]
    second_agg = scored[1][0] if len(scored) > 1 else 999.0

    if best_agg > max_distance:
        return None, best_agg, second_agg, "above_threshold"

    if len(scored) > 1 and (second_agg - best_agg) < min_margin:
        return None, best_agg, second_agg, "ambiguous_margin"

    required_support = min(min_supporting_angles, best_count)
    if best_support < required_support:
        return None, best_agg, second_agg, "low_angle_support"

    return best_slug, best_agg, second_agg, "matched"
