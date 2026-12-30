import os
import sqlite3
import time
from http.client import HTTPException
from datetime import date, datetime
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen
import cv2
import face_recognition
import numpy as np

from config import (
    CAMERA_URL,
    CAPTURES_DIR,
    CONSECUTIVE_CONFIRM_FRAMES,
    DB_NAME,
    KNOWN_FACES_DIR,
    MAX_FACE_DISTANCE,
    MIN_MATCH_MARGIN,
    MIN_SUPPORTING_ANGLES,
    UNKNOWN_DEDUP_DISTANCE,
    UNKNOWN_DEDUP_DB_LOOKBACK,
    KNOWN_GUARD_DISTANCE,
    UNKNOWN_DEDUP_TTL_SECONDS,
)
from config import (
    DOOR_CHECKOUT_GRACE_SECONDS,
    DOOR_DIRECTION_MODE,
    DOOR_ENTRY_SIDE,
    DOOR_LINE_X_RATIO,
    DOOR_REQUIRE_CROSSING,
    DOOR_CROSS_MIN_PX,
    DOOR_EXIT_COOLDOWN_SEC,
    DOOR_EXIT_FAST_CHECKOUT,
    DOOR_CROSS_HISTORY_SEC,
    CAMERA_ID,
    CAMERA_LOCATION,
    DOOR_EVENT_DEDUP_SECONDS,
    FRAME_PROCESS_SCALE,
)
from engine_v2 import (
    active_backend_name,
    build_known_encodings_cached,
    detect_and_embed_frame,
    display_name_from_slug,
    is_near_any_known_profile,
    match_embedding_strict,
)
from daily_database import prepare_daily_database
from voice_announcer import announce

UNKNOWN_DIR = os.path.join(CAPTURES_DIR, "unknown")

# Strict anti-false-match settings

CHECKOUT_GRACE_SECONDS = DOOR_CHECKOUT_GRACE_SECONDS
UNKNOWN_COOLDOWN_SECONDS = 15
RELOAD_PROFILES_SECONDS = 10



def open_db_conn(timeout: float = 15.0):
    prepare_daily_database(DB_NAME)
    conn = sqlite3.connect(DB_NAME, timeout=timeout)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)};")
    except sqlite3.Error:
        pass
    return conn


def _run_db_write(fn, retries: int = 6, base_delay: float = 0.08):
    last_err = None
    for attempt in range(retries):
        try:
            return fn()
        except sqlite3.OperationalError as e:
            last_err = e
            if "locked" in str(e).lower() and attempt < retries - 1:
                time.sleep(base_delay * (attempt + 1))
                continue
            raise
    if last_err:
        raise last_err

def _ensure_column(cur, table: str, col: str, col_type: str):
    cur.execute(f"PRAGMA table_info({table})")
    cols = {r[1] for r in cur.fetchall()}
    if col not in cols:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")


def init_db():
    conn = open_db_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            att_date TEXT NOT NULL,
            name TEXT NOT NULL,
            status TEXT NOT NULL,
            first_checkin TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            last_checkout TEXT,
            photo_path TEXT,
            UNIQUE(att_date, name)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS door_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            att_date TEXT NOT NULL,
            employee_id TEXT,
            name TEXT NOT NULL,
            event_type TEXT NOT NULL,
            event_time TEXT NOT NULL,
            event_timestamp TEXT,
            door_status TEXT DEFAULT 'OPEN',
            camera_id TEXT,
            camera_location TEXT,
            photo_path TEXT
        )
        """
    )
    _ensure_column(cur, "door_events", "employee_id", "TEXT")
    _ensure_column(cur, "door_events", "event_timestamp", "TEXT")
    _ensure_column(cur, "door_events", "door_status", "TEXT DEFAULT 'OPEN'")
    _ensure_column(cur, "door_events", "camera_id", "TEXT")
    _ensure_column(cur, "door_events", "camera_location", "TEXT")
    _ensure_column(cur, "door_events", "photo_path", "TEXT")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS unknown_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            att_date TEXT NOT NULL,
            detected_at TEXT NOT NULL,
            photo_path TEXT NOT NULL,
            encoding_blob BLOB,
            camera_id TEXT,
            camera_location TEXT,
            reason TEXT
        )
        """
    )
    _ensure_column(cur, "unknown_logs", "camera_id", "TEXT")
    _ensure_column(cur, "unknown_logs", "camera_location", "TEXT")
    _ensure_column(cur, "unknown_logs", "reason", "TEXT")
    conn.commit()
    conn.close()


def _crop_face_snapshot(frame, bbox, label: str, color=(34, 197, 94)):
    h, w = frame.shape[:2]
    top, right, bottom, left = bbox
    pad_x = int((right - left) * 0.35)
    pad_y = int((bottom - top) * 0.35)
    x1 = max(0, left - pad_x)
    y1 = max(0, top - pad_y)
    x2 = min(w, right + pad_x)
    y2 = min(h, bottom + pad_y)
    crop = frame[y1:y2, x1:x2].copy() if (x2 > x1 and y2 > y1) else frame.copy()
    cv2.rectangle(crop, (max(0, left - x1), max(0, top - y1)), (min(crop.shape[1] - 1, right - x1), min(crop.shape[0] - 1, bottom - y1)), color, 2)
    cv2.putText(crop, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return crop


def save_event_photo(frame, slug: str, event_type: str, bbox=None) -> str:
    ev_dir = os.path.join(CAPTURES_DIR, "events")
    os.makedirs(ev_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    fname = f"{slug}_{event_type.lower()}_{stamp}.jpg"
    fpath = os.path.join(ev_dir, fname)
    img = frame.copy()
    if bbox is not None:
        img = _crop_face_snapshot(frame, bbox, f"{slug} | {event_type}", (34, 197, 94) if "IN" in event_type else (245, 158, 11))
    cv2.imwrite(fpath, img)
    return os.path.join(CAPTURES_DIR, "events", fname).replace(os.sep, "/")


def record_event(
    att_date: str,
    name: str,
    event_type: str,
    event_time: str,
    employee_id: str = "",
    door_status: str = "OPEN",
    photo_path: str = "",
):
    ts_iso = datetime.now().isoformat(timespec="seconds")
    emp_id = employee_id or name.strip().lower().replace(" ", "_")
    conn = open_db_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO door_events (
            att_date, employee_id, name, event_type, event_time, event_timestamp,
            door_status, camera_id, camera_location, photo_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (att_date, emp_id, name, event_type, event_time, ts_iso, door_status, CAMERA_ID, CAMERA_LOCATION, photo_path),
    )
    conn.commit()
    conn.close()
    if event_type == "CHECK_IN":
        announce(f"{name} check-in")
    elif event_type == "CHECK_OUT":
        announce(f"{name} check-out")


def upsert_checkin(att_date: str, name: str, now_str: str, photo_rel: str):
    set_door_status(att_date, name, "IN", now_str, photo_rel, slug=name.lower().replace(" ", "_"))


def process_checkouts(att_date: str, now_ts: float, now_str: str, last_seen_map: dict):
    def _do():
        conn = open_db_conn()
        cur = conn.cursor()
        cur.execute("SELECT name, photo_path FROM attendance WHERE att_date = ? AND status = 'IN'", (att_date,))
        inside_rows = cur.fetchall()
        due_rows = []
        for name, last_photo in inside_rows:
            seen_ts = last_seen_map.get(name, now_ts)
            if (now_ts - seen_ts) >= CHECKOUT_GRACE_SECONDS:
                cur.execute(
                    "UPDATE attendance SET status = 'OUT', last_checkout = ? WHERE att_date = ? AND name = ?",
                    (now_str, att_date, name),
                )
                due_rows.append((name, last_photo or ""))
        conn.commit()
        conn.close()
        for name, last_photo in due_rows:
            emp_id = name.strip().lower().replace(" ", "_")
            record_event(att_date, name, "CHECK_OUT", now_str, employee_id=emp_id, door_status="TIMEOUT", photo_path=last_photo)
            print(f"[CHECK-OUT / TIMEOUT] {name} at {now_str} ({CAMERA_ID})")
    _run_db_write(_do)


def set_door_status(att_date: str, name: str, direction: str, now_str: str, photo_rel: str, slug: str = "", event_photo_rel: str = ""):
    """Apply a camera-detected entry or exit direction to attendance status."""
    direction = "OUT" if direction == "OUT" else "IN"
    event_type = "CHECK_OUT" if direction == "OUT" else "CHECK_IN"
    door_status = "EXIT" if direction == "OUT" else "ENTRY"
    emp_id = (slug or name).strip().lower().replace(" ", "_")
    ev_photo = event_photo_rel or photo_rel

    def _do():
        conn = open_db_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT status, first_checkin FROM attendance WHERE att_date = ? AND name = ?",
            (att_date, name),
        )
        row = cur.fetchone()
        should_audit = False
        if row is None:
            last_co = now_str if direction == "OUT" else None
            cur.execute(
                """
                INSERT INTO attendance (att_date, name, status, first_checkin, last_seen, last_checkout, photo_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (att_date, name, direction, now_str, now_str, last_co, photo_rel),
            )
            should_audit = True
        else:
            prev_status = row[0]
            if direction == "OUT":
                cur.execute(
                    "UPDATE attendance SET status = 'OUT', last_seen = ?, last_checkout = ?, photo_path = ? WHERE att_date = ? AND name = ?",
                    (now_str, now_str, photo_rel, att_date, name),
                )
            else:
                cur.execute(
                    "UPDATE attendance SET status = 'IN', last_seen = ?, photo_path = ? WHERE att_date = ? AND name = ?",
                    (now_str, photo_rel, att_date, name),
                )
            should_audit = (prev_status != direction)
        conn.commit()
        conn.close()
        if should_audit:
            record_event(att_date, name, event_type, now_str, employee_id=emp_id, door_status=door_status, photo_path=ev_photo)
            print(f"[{event_type} / {door_status}] {name} at {now_str} ({CAMERA_ID})")
    _run_db_write(_do)

def _encode_to_blob(enc) -> bytes:
    if enc is None:
        return None
    return np.asarray(enc, dtype=np.float64).tobytes()


def _blob_to_encode(blob):
    if not blob:
        return None
    arr = np.frombuffer(blob, dtype=np.float64)
    return arr if arr.size == 128 else None


def load_recent_unknowns_from_db(att_date: str, now_ts: float) -> list:
    clusters = []
    try:
        conn = open_db_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT encoding_blob FROM unknown_logs WHERE att_date = ? AND encoding_blob IS NOT NULL ORDER BY id DESC LIMIT ?",
            (att_date, UNKNOWN_DEDUP_DB_LOOKBACK),
        )
        rows = cur.fetchall()
        conn.close()
        for (blob,) in rows:
            enc = _blob_to_encode(blob)
            if enc is not None:
                clusters.append({"encs": [enc], "ts": now_ts})
    except sqlite3.Error:
        pass
    return clusters


def is_known_recent_unknown(enc, recent_unknowns, now_ts: float) -> bool:
    """Return True if this unknown face matches any recent unknown cluster across angles."""
    if enc is None:
        return False
    recent_unknowns[:] = [
        item for item in recent_unknowns if (now_ts - item["ts"]) < UNKNOWN_DEDUP_TTL_SECONDS
    ]
    if not recent_unknowns:
        return False

    best_dist = 999.0
    best_cluster = None
    for cluster in recent_unknowns:
        dists = face_recognition.face_distance(cluster["encs"], enc)
        d = float(np.min(dists))
        if d < best_dist:
            best_dist = d
            best_cluster = cluster

    if best_cluster is not None and best_dist <= UNKNOWN_DEDUP_DISTANCE:
        # Refresh TTL and learn this new angle if distinct enough to improve future dedup
        best_cluster["ts"] = now_ts
        if best_dist > 0.25 and len(best_cluster["encs"]) < 6:
            best_cluster["encs"].append(enc)
        return True
    return False


def log_unknown(att_date: str, now_str: str, frame, enc=None):
    os.makedirs(UNKNOWN_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    fname = f"unknown_{stamp}.jpg"
    fpath = os.path.join(UNKNOWN_DIR, fname)
    cv2.imwrite(fpath, frame)
    rel = os.path.join(CAPTURES_DIR, "unknown", fname).replace("\\", "/")
    blob = _encode_to_blob(enc)
    conn = open_db_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO unknown_logs (att_date, detected_at, photo_path, encoding_blob, camera_id, camera_location, reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (att_date, now_str, rel, blob, CAMERA_ID, CAMERA_LOCATION, "UNIDENTIFIED_FACE"),
    )
    conn.commit()
    conn.close()
    announce("Unknown person detected")
    print(f"[UNKNOWN] Logged at {now_str} -> {rel}")



def prune_registered_from_unknowns(recent_unknowns, profiles):
    if not recent_unknowns or not profiles:
        return
    known_encs = []
    for p in profiles.values():
        known_encs.extend(p.get("encodings") or [])
    if not known_encs:
        return
    kept = []
    for cluster in recent_unknowns:
        c_encs = cluster.get("encs") or []
        matched = False
        for c_enc in c_encs:
            dists = face_recognition.face_distance(known_encs, c_enc)
            if len(dists) and float(np.min(dists)) <= 0.58:
                matched = True
                break
        if not matched:
            kept.append(cluster)
    recent_unknowns[:] = kept


def is_close_to_any_known_profile(enc, profiles, guard_distance: float = 0.62):
    """Return (True, slug, best_dist) if enc is close enough to any registered profile to suppress UNKNOWN logging."""
    if enc is None or not profiles:
        return False, None, 999.0
    best_slug = None
    best_d = 999.0
    for slug, prof in profiles.items():
        encs = prof.get("encodings") or []
        if not encs:
            continue
        dists = face_recognition.face_distance(encs, enc)
        if len(dists):
            d = float(np.min(dists))
            if d < best_d:
                best_d = d
                best_slug = slug
    if best_slug is not None and best_d <= guard_distance:
        return True, best_slug, best_d
    return False, None, best_d


import threading

class HttpJpegSnapshotCapture:
    def __init__(self, url: str, timeout: float = 5.0, interval: float = 0.1):
        self.url = url
        self.timeout = timeout
        self.interval = interval
        self.last_request = 0.0
        self.stopped = False
        self.error = None

    def isOpened(self) -> bool:
        return not self.stopped

    def read(self):
        if self.stopped:
            return False, None
        delay = self.interval - (time.monotonic() - self.last_request)
        if delay > 0:
            time.sleep(delay)
        self.last_request = time.monotonic()

        response = None
        try:
            request = Request(self.url, headers={"User-Agent": "DoorGuardAttendance/1.0"})
            response = urlopen(request, timeout=self.timeout)
            if response.headers.get_content_type() != "image/jpeg":
                raise ValueError("Camera snapshot response is not a JPEG image.")
            image_data = response.read()
            frame = cv2.imdecode(
                np.frombuffer(image_data, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if frame is None:
                raise ValueError("Camera snapshot could not be decoded.")
            self.error = None
            return True, frame
        except (HTTPException, OSError, ValueError) as exc:
            self.error = exc
            return False, None
        finally:
            if response is not None:
                response.close()

    def release(self):
        self.stopped = True


class HttpMjpegCapture:
    def __init__(self, url: str, timeout: float = 30.0):
        self.url = url
        self.response = None
        self.snapshot = None
        self.boundary = None
        self.error = None
        try:
            request = Request(url, headers={"User-Agent": "DoorGuardAttendance/1.0"})
            self.response = urlopen(request, timeout=timeout)
            content_type = self.response.headers.get_content_type()
            boundary = self.response.headers.get_param("boundary")
            if not content_type.startswith("multipart/") or not boundary:
                raise ValueError("Camera response is not a multipart MJPEG stream.")
            self.boundary = b"--" + boundary.encode("ascii")
        except (HTTPException, OSError, UnicodeEncodeError, ValueError) as exc:
            self.error = exc
            self.release()

    def isOpened(self) -> bool:
        if self.snapshot is not None:
            return self.snapshot.isOpened()
        return self.response is not None and not self.response.closed

    def read(self):
        if not self.isOpened():
            return False, None
        if self.snapshot is not None:
            ok, frame = self.snapshot.read()
            self.error = self.snapshot.error
            return ok, frame

        try:
            while self.isOpened():
                line = self.response.readline()
                if not line:
                    raise EOFError("Camera stream ended.")
                if line.strip() != self.boundary:
                    continue

                headers = {}
                while True:
                    line = self.response.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break
                    if b":" in line:
                        key, value = line.decode("latin1").split(":", 1)
                        headers[key.lower().strip()] = value.strip()

                content_length = int(headers.get("content-length", "0"))
                if content_length <= 0:
                    raise ValueError("Camera MJPEG part has no valid content length.")
                chunks = []
                remaining = content_length
                while remaining:
                    chunk = self.response.read(remaining)
                    if not chunk:
                        raise EOFError("Camera stream ended during a JPEG frame.")
                    chunks.append(chunk)
                    remaining -= len(chunk)

                try:
                    frame = cv2.imdecode(
                        np.frombuffer(b"".join(chunks), dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                except cv2.error:
                    continue
                if frame is not None:
                    return True, frame
        except (EOFError, HTTPException, OSError, ValueError) as exc:
            self.error = exc
            return self._start_snapshot_fallback()
        return False, None

    def _start_snapshot_fallback(self):
        self._close_response()
        parts = urlsplit(self.url)
        snapshot_url = urlunsplit((parts.scheme, parts.netloc, "/shot.jpg", "", ""))
        snapshot = HttpJpegSnapshotCapture(snapshot_url)
        ok, frame = snapshot.read()
        if ok:
            self.snapshot = snapshot
            self.error = None
            print("[WARN] Camera MJPEG stream interrupted; using JPEG snapshot polling.")
            return True, frame
        self.error = snapshot.error
        snapshot.release()
        return False, None

    def _close_response(self):
        response = self.response
        self.response = None
        if response is not None:
            response.close()

    def release(self):
        self._close_response()
        if self.snapshot is not None:
            self.snapshot.release()
            self.snapshot = None


class LatestFrameReader:
    """Continuously drains VideoCapture in a background thread so recognition always gets the freshest frame."""
    def __init__(self, src):
        self.src = src
        self.cap = None
        self.lock = threading.Lock()
        self.frame = None
        self.ok = False
        self.stopped = False
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _open_capture(self):
        if isinstance(self.src, str) and self.src.lower().startswith(("http://", "https://")):
            return HttpMjpegCapture(self.src, timeout=30.0)
        if isinstance(self.src, str) and self.src.lower().startswith("rtsp://"):
            params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                5000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                15000,
            ]
            cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG, params)
        else:
            cap = cv2.VideoCapture(self.src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def start(self):
        self.thread.start()
        return self

    def _loop(self):
        connected_once = False
        disconnect_reported = False
        try:
            while not self.stopped:
                if self.cap is None or not self.cap.isOpened():
                    if self.cap is not None:
                        self.cap.release()
                    self.cap = self._open_capture()
                    if not self.cap.isOpened():
                        open_error = getattr(self.cap, "error", None)
                        self.cap.release()
                        self.cap = None
                        if not disconnect_reported:
                            if open_error is None:
                                print("[WARN] Camera stream unavailable; retrying.")
                            else:
                                print(
                                    "[WARN] Camera stream unavailable "
                                    f"({type(open_error).__name__}); retrying."
                                )
                            disconnect_reported = True
                        time.sleep(2.0)
                        continue
                    if disconnect_reported:
                        print("[INFO] Camera stream reconnected.")
                    elif not connected_once:
                        print("[INFO] Camera stream connected.")
                    connected_once = True
                    disconnect_reported = False

                read_error = None
                try:
                    ok, frame = self.cap.read()
                except cv2.error as exc:
                    ok, frame = False, None
                    read_error = exc
                if read_error is None:
                    read_error = getattr(self.cap, "error", None)
                if ok and frame is not None:
                    with self.lock:
                        self.ok = True
                        self.frame = frame
                    if disconnect_reported:
                        print("[INFO] Camera stream restored.")
                        disconnect_reported = False
                    continue

                with self.lock:
                    self.ok = False
                    self.frame = None
                if isinstance(self.cap, HttpMjpegCapture) and self.cap.snapshot is not None:
                    if not disconnect_reported:
                        if read_error is None:
                            print("[WARN] Camera snapshot read failed; retrying.")
                        else:
                            print(
                                "[WARN] Camera snapshot read failed "
                                f"({type(read_error).__name__}); retrying."
                            )
                        disconnect_reported = True
                    time.sleep(1.0)
                    continue
                self.cap.release()
                self.cap = None
                if not disconnect_reported:
                    if read_error is None:
                        print("[WARN] Camera read failed; reconnecting.")
                    else:
                        print(
                            "[WARN] Camera read failed "
                            f"({type(read_error).__name__}); reconnecting."
                        )
                    disconnect_reported = True
                time.sleep(1.0)
        finally:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def read(self):
        with self.lock:
            if not self.ok or self.frame is None:
                return False, None
            return True, self.frame.copy()

    def release(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=6.0)
            if self.thread.is_alive() and self.cap is not None:
                self.cap.release()
                self.thread.join(timeout=1.0)


def classify_door_direction(cx: float, frame_w: int, track_history: dict, slug: str, now_ts: float, current_status: str = None):
    """
    Return 'IN' or 'OUT' only after a tracked face moves decisively across the door line.
    """
    hist = track_history.setdefault(slug, [])
    hist.append((now_ts, cx))
    hist[:] = [(t, x) for (t, x) in hist if (now_ts - t) <= DOOR_CROSS_HISTORY_SEC]
    if len(hist) < 2:
        return None

    line_x = frame_w * DOOR_LINE_X_RATIO
    curr_x = hist[-1][1]
    first_x = hist[0][1]
    span_dx = curr_x - first_x
    cross_margin = max(1.0, DOOR_CROSS_MIN_PX)
    left_boundary = line_x - cross_margin
    right_boundary = line_x + cross_margin

    crossed_left_to_right = (
        first_x <= left_boundary
        and curr_x >= right_boundary
        and span_dx >= cross_margin * 2
    )
    crossed_right_to_left = (
        first_x >= right_boundary
        and curr_x <= left_boundary
        and span_dx <= -cross_margin * 2
    )

    if crossed_left_to_right:
        direction = "IN" if DOOR_ENTRY_SIDE == "left" else "OUT"
        hist.clear()
        hist.append((now_ts, cx))
        return direction

    if crossed_right_to_left:
        direction = "OUT" if DOOR_ENTRY_SIDE == "left" else "IN"
        hist.clear()
        hist.append((now_ts, cx))
        return direction

    if DOOR_EXIT_FAST_CHECKOUT and current_status == "IN":
        if (
            DOOR_ENTRY_SIDE == "left"
            and first_x >= line_x
            and curr_x <= left_boundary
            and span_dx <= -(cross_margin * 1.4)
        ):
            hist.clear()
            hist.append((now_ts, cx))
            return "OUT"
        if (
            DOOR_ENTRY_SIDE == "right"
            and first_x <= line_x
            and curr_x >= right_boundary
            and span_dx >= cross_margin * 1.4
        ):
            hist.clear()
            hist.append((now_ts, cx))
            return "OUT"

    if not DOOR_REQUIRE_CROSSING:
        if DOOR_ENTRY_SIDE == "left":
            return "IN" if curr_x < line_x else "OUT"
        return "IN" if curr_x > line_x else "OUT"

    return None

def get_current_status(att_date: str, name: str):
    try:
        conn = open_db_conn()
        cur = conn.cursor()
        cur.execute("SELECT status FROM attendance WHERE att_date = ? AND name = ?", (att_date, name))
        row = cur.fetchone()
        conn.close()
        return row[0] if row else None
    except sqlite3.Error:
        return None

def main():
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
    init_db()
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    os.makedirs(UNKNOWN_DIR, exist_ok=True)

    profiles = build_known_encodings_cached(KNOWN_FACES_DIR)
    last_reload = time.time()
    last_profiles_sig = tuple(sorted(
        (f, os.path.getmtime(os.path.join(KNOWN_FACES_DIR, f)))
        for f in os.listdir(KNOWN_FACES_DIR)
        if os.path.isfile(os.path.join(KNOWN_FACES_DIR, f))
    )) if os.path.isdir(KNOWN_FACES_DIR) else ()
    print(f"[INFO] Loaded {len(profiles)} strict face profile(s).")

    src = 0 if CAMERA_URL.strip() == "0" else CAMERA_URL
    reader = LatestFrameReader(src)
    reader.start()

    last_seen_map = {}
    last_unknown_ts = 0.0
    recent_unknowns = load_recent_unknowns_from_db(date.today().isoformat(), time.time())
    streak_slug = None
    streak_count = 0
    track_history = {}
    last_action_ts = {}

    while True:
        now_ts = time.time()
        if (now_ts - last_reload) >= RELOAD_PROFILES_SECONDS:
            cur_sig = tuple(sorted(
                (f, os.path.getmtime(os.path.join(KNOWN_FACES_DIR, f)))
                for f in os.listdir(KNOWN_FACES_DIR)
                if os.path.isfile(os.path.join(KNOWN_FACES_DIR, f))
            )) if os.path.isdir(KNOWN_FACES_DIR) else ()
            if cur_sig != last_profiles_sig:
                profiles = build_known_encodings_cached(KNOWN_FACES_DIR)
                prune_registered_from_unknowns(recent_unknowns, profiles)
                last_profiles_sig = cur_sig
                print(f"[INFO] Reloaded {len(profiles)} face profile(s).")
            last_reload = now_ts

        ok, frame = reader.read()
        if not ok or frame is None:
            time.sleep(0.05)
            continue

        today_str = date.today().isoformat()
        now_str = datetime.now().strftime("%H:%M:%S")

        backend_name = active_backend_name()
        detections = detect_and_embed_frame(frame, scale=min(FRAME_PROCESS_SCALE, 0.35))
        frame_w = frame.shape[1]

        matched_this_frame = []
        unknown_boxes_this_frame = []
        has_unknown_this_frame = False

        for det in detections:
            top, right, bottom, left = det["bbox"]
            enc = det["embedding"]
            slug, score_or_dist, margin, reason = match_embedding_strict(enc, profiles, backend_name)
            if slug:
                matched_this_frame.append((slug, score_or_dist, (top, right, bottom, left)))
            else:
                if is_near_any_known_profile(enc, profiles, backend_name):
                    continue
                has_unknown_this_frame = True
                box = (top, right, bottom, left)
                unknown_boxes_this_frame.append(box)
                if not is_known_recent_unknown(enc, recent_unknowns, now_ts) and (now_ts - last_unknown_ts) >= UNKNOWN_COOLDOWN_SECONDS:
                    snap = frame.copy()
                    for (ut, ur, ub, ul) in unknown_boxes_this_frame:
                        cv2.rectangle(snap, (ul, ut), (ur, ub), (0, 0, 255), 2)
                        cv2.putText(snap, "UNKNOWN", (ul, max(20, ut - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    log_unknown(today_str, now_str, snap, enc=enc)
                    recent_unknowns.append({"encs": [enc], "ts": now_ts})
                    last_unknown_ts = now_ts

        if matched_this_frame:
            if len(matched_this_frame) == 1:
                only_slug = matched_this_frame[0][0]
                streak_count = (streak_count + 1) if only_slug == streak_slug else 1
                streak_slug = only_slug
            else:
                streak_slug = None
                streak_count = 0

            for slug, score_or_dist, (t, r, b, l) in matched_this_frame:
                if len(matched_this_frame) == 1 and streak_count < CONSECUTIVE_CONFIRM_FRAMES:
                    continue
                person_name = profiles.get(slug, {}).get("name") or display_name_from_slug(slug)
                cx = (l + r) * 0.5
                cur_status = get_current_status(today_str, person_name)
                direction = classify_door_direction(cx, frame_w, track_history, slug, now_ts, current_status=cur_status)
                safe_fname = f"{slug}_latest.jpg"
                out_path = os.path.join(CAPTURES_DIR, safe_fname)
                cv2.imwrite(out_path, frame)
                rel = os.path.join(CAPTURES_DIR, safe_fname).replace("\\", "/")

                if direction == "IN":
                    last_ev_ts = last_action_ts.get((person_name, "IN"), 0.0)
                    if (now_ts - last_ev_ts) >= DOOR_EVENT_DEDUP_SECONDS:
                        last_action_ts[(person_name, "IN")] = now_ts
                        ev_photo = save_event_photo(frame, slug, "CHECK_IN", bbox=(t, r, b, l))
                        last_seen_map[person_name] = now_ts
                        set_door_status(today_str, person_name, "IN", now_str, rel, slug=slug, event_photo_rel=ev_photo)
                elif direction == "OUT":
                    last_exit_ts = last_action_ts.get((person_name, "OUT"), 0.0)
                    if (now_ts - last_exit_ts) >= max(DOOR_EXIT_COOLDOWN_SEC, DOOR_EVENT_DEDUP_SECONDS):
                        last_action_ts[(person_name, "OUT")] = now_ts
                        ev_photo = save_event_photo(frame, slug, "CHECK_OUT", bbox=(t, r, b, l))
                        last_seen_map.pop(person_name, None)
                        set_door_status(today_str, person_name, "OUT", now_str, rel, slug=slug, event_photo_rel=ev_photo)
                elif cur_status == "IN":
                    last_seen_map[person_name] = now_ts

        try:
            process_checkouts(today_str, now_ts, now_str, last_seen_map)
        except sqlite3.OperationalError as e:
            print(f"[WARN] Checkout DB retry skipped: {e}")

        # Optional preview window if display is available
        if os.environ.get("DOORGUARD_HEADLESS", "0") != "1":
            disp = frame.copy()
            for slug, best_d, (t, r, b, l) in matched_this_frame:
                label = f"{profiles.get(slug, {}).get('name', slug)} ({best_d:.2f})"
                cv2.rectangle(disp, (l, t), (r, b), (34, 197, 94), 2)
                cv2.putText(disp, label, (l, max(20, t - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (34, 197, 94), 2)
            for idx, (ut, ur, ub, ul) in enumerate(unknown_boxes_this_frame, start=1):
                label = f"UNKNOWN #{idx}" if len(unknown_boxes_this_frame) > 1 else "UNKNOWN"
                cv2.rectangle(disp, (ul, ut), (ur, ub), (0, 0, 255), 2)
                cv2.putText(disp, label, (ul, max(20, ut - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            line_x = int(disp.shape[1] * DOOR_LINE_X_RATIO)
            cv2.line(disp, (line_x, 0), (line_x, disp.shape[0]), (56, 189, 248), 2)
            cv2.putText(disp, "DOOR LINE", (max(8, line_x - 45), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 2)
            try:
                cv2.imshow("DoorGuard Attendance", disp)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            except cv2.error:
                pass

    reader.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
