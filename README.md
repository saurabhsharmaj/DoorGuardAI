# DoorGuard AI — Entry-Door Attendance System (v7 Final)

Client-ready bundle including:
- `register.py` — Guided multi-pose registration (`front`, `left`, `right`, `down`, `back` saved into `known_faces/`).
- `attendance_poc.py` — Face recognition and directional check-in/check-out from movement across a configurable door line, with a grace-timeout checkout fallback. It does not detect the door opening itself. For reliable exits, the camera must still see a recognizable face as the person leaves; if people face away, adjust the camera view or add an exit-facing camera.
- `dashboard.py` — Modern dark-mode executive dashboard with KPI cards, status badges, door timeline, unknown alerts, registered-user photo management, one-click `/export.csv`, and registration pose capture from a laptop webcam or the configured live camera feed.

The attendance camera reader parses HTTP MJPEG parts directly, tolerates 30 seconds without stream data, and falls back to JPEG snapshot polling if the stream stalls. RTSP streams use bounded FFmpeg timeouts (5 seconds to open, 15 seconds to read). For the IP Camera server, use its `/video` stream endpoint; the root URL serves an HTML page, not video, and `/shot.jpg` is used as the fallback.

## Door direction

The default `DOORGUARD_ENTRY_SIDE=left` treats movement from left to right in the camera image as entry, and right to left as exit. If the camera is mounted the other way, set `DOORGUARD_ENTRY_SIDE=right`. Position the door line with `DOORGUARD_DOOR_LINE_X` (a fraction of image width, default `0.50`). This is image-based direction detection, not a door contact sensor.
The dashboard live camera feed displays the configured door line and the active check-in direction.

Automatic checkout after a person stops being recognized by the camera waits at least 8 hours. A detected directional exit still checks out immediately.

## Local face recognition

Attendance recognition and registered-user management use local face profiles from `known_faces/`. InsightFace is used when available; the configured local fallback is used otherwise. Face registration and dashboard edits update local files only.

## Voice announcements

Click **Enable Voice** on the dashboard to hear new check-ins, check-outs, and unknown detections in the browser. When `attendance_poc.py` runs directly on a computer, it also announces these events through that computer's speakers. Docker containers need audio-device passthrough for host-side announcements; dashboard browser announcements work independently.

## Run
1. `pip install -r requirements.txt`
2. `python register.py` (capture poses using `SPACE`, `S` to skip, `Q` to quit)
3. `python attendance_poc.py` (`Q` to quit, `D` to toggle manual door override)
4. `python dashboard.py` → open `http://localhost:5000`

Attendance data is stored in `db/attendance.db`. When the calendar day changes, the previous database is moved to `db/archive/attendance_YYYY-MM-DD.db` before a new active database is used. An existing root-level `attendance.db` is preserved and migrated on first startup.

## Docker

With Docker Desktop running and a local `.env` containing the camera settings:

```powershell
docker compose up --build
```

This builds one image and starts the headless attendance worker and dashboard as separate services. Open `http://localhost:5000`; attendance data and dated archives persist in the local `db/` folder, while captures and registered face photos remain in their corresponding local folders. Stop with `Ctrl+C`.
