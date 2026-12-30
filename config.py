import os

def _load_dotenv(path: str = ".env"):
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        pass

_load_dotenv(".env")

CAMERA_IP = os.environ.get("DOORGUARD_CAMERA_IP", "192.168.1.100").strip()
CAMERA_PORT = os.environ.get("DOORGUARD_CAMERA_PORT", "8080").strip()
CAMERA_PATH = os.environ.get("DOORGUARD_CAMERA_PATH", "/video").strip()
if CAMERA_PATH and not CAMERA_PATH.startswith("/"):
    CAMERA_PATH = "/" + CAMERA_PATH

DEFAULT_CAMERA_URL = f"http://{CAMERA_IP}:{CAMERA_PORT}{CAMERA_PATH}"
CAMERA_URL = os.environ.get("DOORGUARD_CAMERA_URL", DEFAULT_CAMERA_URL).strip()

DASHBOARD_HOST = os.environ.get("DOORGUARD_DASHBOARD_HOST", "192.168.1.100").strip()
DASHBOARD_PORT = int(os.environ.get("DOORGUARD_DASHBOARD_PORT", "5000"))

DB_NAME = os.environ.get("DOORGUARD_DB_NAME", os.path.join("db", "attendance.db")).strip()
CAPTURES_DIR = os.environ.get("DOORGUARD_CAPTURES_DIR", "captures").strip()
KNOWN_FACES_DIR = os.environ.get("DOORGUARD_KNOWN_FACES_DIR", "known_faces").strip()

MAX_FACE_DISTANCE = float(os.environ.get("DOORGUARD_MAX_DISTANCE", "0.48"))
MIN_MATCH_MARGIN = float(os.environ.get("DOORGUARD_MIN_MARGIN", "0.08"))
MIN_SUPPORTING_ANGLES = int(os.environ.get("DOORGUARD_MIN_ANGLES", "1"))
CONSECUTIVE_CONFIRM_FRAMES = int(os.environ.get("DOORGUARD_CONFIRM_FRAMES", "2"))

# Unknown face deduplication (prevents logging the same unknown person repeatedly)
UNKNOWN_DEDUP_DISTANCE = float(os.environ.get("DOORGUARD_UNKNOWN_DEDUP_DISTANCE", "0.52"))
UNKNOWN_DEDUP_TTL_SECONDS = int(os.environ.get("DOORGUARD_UNKNOWN_DEDUP_TTL", "900"))

# Persistent + angle-tolerant unknown deduplication
UNKNOWN_DEDUP_DISTANCE = float(os.environ.get("DOORGUARD_UNKNOWN_DEDUP_DISTANCE", "0.58"))
UNKNOWN_DEDUP_TTL_SECONDS = int(os.environ.get("DOORGUARD_UNKNOWN_DEDUP_TTL", "3600"))
UNKNOWN_DEDUP_DB_LOOKBACK = int(os.environ.get("DOORGUARD_UNKNOWN_DEDUP_LOOKBACK", "25"))

# Hard guard: if a face is within this distance of ANY registered profile, never log as UNKNOWN
KNOWN_GUARD_DISTANCE = float(os.environ.get("DOORGUARD_KNOWN_GUARD_DISTANCE", "0.52"))
FRAME_PROCESS_SCALE = float(os.environ.get("DOORGUARD_PROCESS_SCALE", "0.5"))

DETECT_EVERY_N_FRAMES = int(os.environ.get("DOORGUARD_DETECT_EVERY_N", "1"))

PROFILE_RELOAD_ON_CHANGE = os.environ.get("DOORGUARD_RELOAD_ON_CHANGE", "1") == "1"
FACE_BACKEND = os.environ.get("DOORGUARD_FACE_BACKEND", "auto").strip().lower()
INSIGHTFACE_MODEL = os.environ.get("DOORGUARD_INSIGHTFACE_MODEL", "buffalo_l").strip()
INSIGHTFACE_CTX_ID = int(os.environ.get("DOORGUARD_INSIGHTFACE_CTX_ID", "-1"))
INSIGHTFACE_DET_SIZE = int(os.environ.get("DOORGUARD_INSIGHTFACE_DET_SIZE", "640"))
COSINE_SIM_THRESHOLD = float(os.environ.get("DOORGUARD_COSINE_THRESHOLD", "0.42"))
COSINE_MARGIN_THRESHOLD = float(os.environ.get("DOORGUARD_COSINE_MARGIN", "0.08"))
PROFILE_CACHE_FILE = os.environ.get("DOORGUARD_PROFILE_CACHE", "known_faces_cache.pkl").strip()
DOOR_DIRECTION_MODE = os.environ.get("DOORGUARD_DOOR_MODE", "zone_track").strip().lower()
DOOR_ENTRY_SIDE = os.environ.get("DOORGUARD_ENTRY_SIDE", "left").strip().lower()
DOOR_CHECKOUT_GRACE_SECONDS = max(
    8 * 60 * 60,
    int(os.environ.get("DOORGUARD_CHECKOUT_GRACE", "28800")),
)
DOOR_REQUIRE_CROSSING = os.environ.get("DOORGUARD_REQUIRE_CROSSING", "1") == "1"
DOOR_LINE_X_RATIO = float(os.environ.get("DOORGUARD_DOOR_LINE_X", "0.50"))
DOOR_CROSS_MIN_PX = float(os.environ.get("DOORGUARD_DOOR_CROSS_PX", "32.0"))
DOOR_EXIT_FAST_CHECKOUT = os.environ.get("DOORGUARD_EXIT_FAST_CHECKOUT", "1") == "1"
DOOR_EXIT_COOLDOWN_SEC = float(os.environ.get("DOORGUARD_EXIT_COOLDOWN", "1.5"))
DOOR_CROSS_HISTORY_SEC = float(os.environ.get("DOORGUARD_CROSS_HISTORY", "7.0"))
CAMERA_ID = os.environ.get("DOORGUARD_CAMERA_ID", "CAM_DOOR_01").strip()
CAMERA_LOCATION = os.environ.get("DOORGUARD_CAMERA_LOCATION", "Main Entry Door").strip()
DOOR_EVENT_DEDUP_SECONDS = float(os.environ.get("DOORGUARD_DOOR_DEDUP_SEC", "8.0"))
