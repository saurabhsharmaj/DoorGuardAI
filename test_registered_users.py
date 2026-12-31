import io
import os
import sqlite3
import tempfile
import unittest
from datetime import date
from html.parser import HTMLParser
from unittest.mock import patch

import cv2
import numpy as np

import dashboard


class RegisteredUsersTests(unittest.TestCase):
    def test_list_edit_and_delete_registered_photos(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            faces_dir = os.path.join(temp_dir, "known_faces")
            os.makedirs(faces_dir)
            with open(os.path.join(faces_dir, "alice_front.jpg"), "wb") as face_file:
                face_file.write(b"existing front image")
            with open(os.path.join(faces_dir, "alice_left.png"), "wb") as face_file:
                face_file.write(b"existing left image")

            frame = np.zeros((16, 16, 3), dtype=np.uint8)
            encoded_ok, encoded = cv2.imencode(".png", frame)
            self.assertTrue(encoded_ok)

            with patch.object(dashboard, "KNOWN_FACES_DIR", faces_dir):
                client = dashboard.app.test_client()
                response = client.get("/api/registered-users")
                self.assertEqual(response.status_code, 200)
                user = response.get_json()["users"][0]
                self.assertEqual(user["name"], "Alice")
                self.assertEqual(set(user["poses"]), {"front", "left"})

                response = client.post(
                    "/register",
                    data={
                        "name": "Alice",
                        "edit_slug": "alice",
                        "photo_front": (io.BytesIO(encoded.tobytes()), "replacement.png"),
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(response.status_code, 302)
                self.assertTrue(os.path.isfile(os.path.join(faces_dir, "alice_front.png")))
                self.assertFalse(os.path.exists(os.path.join(faces_dir, "alice_front.jpg")))
                self.assertTrue(os.path.isfile(os.path.join(faces_dir, "alice_left.png")))

                response = client.delete("/api/registered-users/alice")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(os.listdir(faces_dir), [])


class FaceDashboardTests(unittest.TestCase):
    def test_face_dashboard_lists_registered_faces_and_latest_daily_activity(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            faces_dir = os.path.join(temp_dir, "known_faces")
            os.makedirs(faces_dir)
            for filename in ("alice_front.jpg", "bob_left.jpg", "carol_front.jpg"):
                with open(os.path.join(faces_dir, filename), "wb") as face_file:
                    face_file.write(b"registered face")

            db_path = os.path.join(temp_dir, "attendance.db")
            today = date.today().isoformat()
            conn = sqlite3.connect(db_path)
            try:
                conn.execute(
                    """
                    CREATE TABLE attendance (
                        att_date TEXT, name TEXT, status TEXT, first_checkin TEXT,
                        last_seen TEXT, last_checkout TEXT, photo_path TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE door_events (
                        att_date TEXT, name TEXT, event_type TEXT, event_time TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE unknown_logs (
                        att_date TEXT, detected_at TEXT, photo_path TEXT
                    )
                    """
                )
                conn.execute(
                    "INSERT INTO attendance VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (today, "Alice", "IN", "08:10:00", "13:25:00", "12:00:00", ""),
                )
                conn.execute(
                    "INSERT INTO attendance VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (today, "Bob", "OUT", "07:55:00", "08:40:00", "08:40:00", ""),
                )
                conn.executemany(
                    "INSERT INTO door_events VALUES (?, ?, ?, ?)",
                    [
                        (today, "Alice", "CHECK_IN", "08:10:00"),
                        (today, "Alice", "CHECK_OUT", "12:00:00"),
                        (today, "Alice", "CHECK_IN", "13:25:00"),
                        (today, "Bob", "CHECK_IN", "07:55:00"),
                        (today, "Bob", "CHECK_OUT", "08:40:00"),
                    ],
                )
                conn.commit()
            finally:
                conn.close()

            with patch.object(dashboard, "KNOWN_FACES_DIR", faces_dir), patch.object(
                dashboard, "DB_NAME", db_path
            ):
                client = dashboard.app.test_client()
                response = client.get("/api/face-dashboard")
                self.assertEqual(response.status_code, 200)
                users = response.get_json()["users"]

                self.assertEqual([user["name"] for user in users], ["Alice", "Bob", "Carol"])
                self.assertEqual(users[0]["status"], "IN")
                self.assertEqual(users[0]["last_checkin"], "13:25:00")
                self.assertEqual(users[0]["last_checkout"], "12:00:00")
                self.assertIn("/known_faces/alice_front.jpg", users[0]["photo_url"])
                self.assertEqual(users[1]["status"], "OUT")
                self.assertEqual(users[1]["last_checkin"], "07:55:00")
                self.assertEqual(users[1]["last_checkout"], "08:40:00")
                self.assertEqual(users[2]["status"], "NO ACTIVITY")
                self.assertIsNone(users[2]["last_checkin"])
                self.assertIsNone(users[2]["last_checkout"])

                page = client.get("/?tab=faces")
                self.assertEqual(page.status_code, 200)
                self.assertIn(b"id=\"tab-faces\" class=\"tab-panel active\"", page.data)
                self.assertNotIn(b"face-dashboard-summary", page.data)
                self.assertNotIn(b"face-status-filter", page.data)
                self.assertNotIn(b"face-search", page.data)
                self.assertIn(b"flex: 0 0 25%", page.data)
                self.assertIn(b">IN</span>", page.data)
                self.assertIn(b">OUT</span>", page.data)
                first_card = page.data.index(b'<article class="face-dashboard-card')
                check_in = page.data.index(b">Check-In<strong>", first_card)
                check_out = page.data.index(b">Check-Out<strong>", first_card)
                self.assertLess(check_in, check_out)
                self.assertIn(b"Check-Out<strong>08:40:00</strong>", page.data)

                class TabStructureParser(HTMLParser):
                    void_tags = {
                        "area", "base", "br", "col", "embed", "hr", "img",
                        "input", "link", "meta", "param", "source", "track", "wbr",
                    }

                    def __init__(self):
                        super().__init__()
                        self.stack = []
                        self.ancestors = {}

                    def handle_starttag(self, tag, attrs):
                        attrs = dict(attrs)
                        element_id = attrs.get("id")
                        if element_id in ("tab-unknowns", "tab-faces"):
                            self.ancestors[element_id] = {
                                current_id
                                for _, current_id in self.stack
                                if current_id
                            }
                        if tag not in self.void_tags:
                            self.stack.append((tag, element_id))

                    def handle_endtag(self, tag):
                        for index in range(len(self.stack) - 1, -1, -1):
                            if self.stack[index][0] == tag:
                                del self.stack[index:]
                                break

                parser = TabStructureParser()
                parser.feed(page.get_data(as_text=True))
                self.assertNotIn("tab-unknowns", parser.ancestors["tab-faces"])


class DashboardStreamTests(unittest.TestCase):
    def test_live_feed_uses_reconnecting_reader_and_releases_it(self):
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        class FakeReader:
            released = False

            def start(self):
                return self

            def read(self):
                return True, frame

            def release(self):
                self.released = True

        reader = FakeReader()
        with patch.object(dashboard, "LatestFrameReader", return_value=reader):
            generator = dashboard._mjpeg_generator()
            payload = next(generator)
            generator.close()

        self.assertIn(b"--frame\r\n", payload)
        self.assertTrue(reader.released)

    def test_door_line_overlay_uses_configured_position_without_mutating_source(self):
        frame = np.zeros((40, 80, 3), dtype=np.uint8)
        with patch.object(dashboard, "DOOR_LINE_X_RATIO", 0.5):
            preview = dashboard._draw_door_line(frame)

        self.assertEqual(tuple(preview[10, 40]), (56, 189, 248))
        self.assertTrue(np.all(frame == 0))

    def test_video_feed_enables_door_line_overlay_when_requested(self):
        with patch.object(dashboard, "_mjpeg_generator", return_value=iter([b"frame"])) as generator:
            response = dashboard.app.test_client().get("/video_feed?overlay=door-line")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"frame", response.data)
        generator.assert_called_once_with(show_door_line=True)


if __name__ == "__main__":
    unittest.main()
