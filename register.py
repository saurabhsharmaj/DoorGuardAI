from config import CAMERA_URL, KNOWN_FACES_DIR
import os
import time
import cv2
import face_recognition

POSES = [
    ("front", "Look straight at the camera (FRONT)"),
    ("left", "Turn head slightly LEFT"),
    ("right", "Turn head slightly RIGHT"),
    ("down", "Tilt head slightly DOWN"),
    ("back", "Turn around / BACK view (saved as reference)"),
]


def main():
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    raw_name = input("Enter person's name (e.g., Rahul Sharma): ").strip()
    if not raw_name:
        print("[ERROR] Name cannot be empty.")
        return
    slug = "_".join(raw_name.lower().split())

    src = 0 if CAMERA_URL.strip() == "0" else CAMERA_URL
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera: {CAMERA_URL}")
        return

    print("[INFO] Guided Registration started.")
    print("       Press SPACE to capture the current pose, 's' to skip, 'q' to quit.")

    pose_idx = 0
    captured = {}

    while pose_idx < len(POSES):
        pose_key, instruction = POSES[pose_idx]
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        display = frame.copy()
        h, w = display.shape[:2]
        cv2.rectangle(display, (0, 0), (w, 86), (15, 23, 42), cv2.FILLED)
        cv2.putText(display, f"Registering: {raw_name} ({pose_idx + 1}/{len(POSES)})", (18, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (56, 189, 248), 2)
        cv2.putText(display, instruction, (18, 64),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(display, "[SPACE] Capture   [S] Skip   [Q] Quit", (18, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (226, 232, 240), 2)

        cv2.imshow("DoorGuard Guided Registration", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            print(f"[SKIP] Skipped {pose_key}")
            pose_idx += 1
        elif key == ord(" "):
            filename = f"{slug}_{pose_key}.jpg"
            out_path = os.path.join(KNOWN_FACES_DIR, filename)
            cv2.imwrite(out_path, frame)
            captured[pose_key] = out_path

            # Validate face encoding for front/left/right/down so attendance matching is strong
            if pose_key != "back":
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                encs = face_recognition.face_encodings(rgb)
                if not encs:
                    print(f"[WARN] Saved {filename}, but no clear face detected. You can re-capture {pose_key}.")
                else:
                    print(f"[SAVED] {out_path} (face encoding verified)")
            else:
                print(f"[SAVED] {out_path} (back reference stored)")
            pose_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"[DONE] Registered {len(captured)} pose(s) for {raw_name} in '{KNOWN_FACES_DIR}/'.")


if __name__ == "__main__":
    main()
