import io
import os
import tempfile
import unittest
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
