import io
import os
import sqlite3
import tempfile
import unittest
from email.message import Message
from unittest.mock import Mock, patch

import attendance_poc


class DoorStatusTests(unittest.TestCase):
    def setUp(self):
        self.voice_announcements = patch.object(attendance_poc, "announce")
        self.announce = self.voice_announcements.start()
        self.addCleanup(self.voice_announcements.stop)

    def test_direction_ignores_line_jitter_and_requires_a_real_crossing(self):
        jitter_history = {}
        jitter_directions = [
            attendance_poc.classify_door_direction(
                x, 640, jitter_history, "test_person", float(index), "IN"
            )
            for index, x in enumerate((318, 322, 318, 322, 318), start=1)
        ]
        self.assertEqual(jitter_directions, [None, None, None, None, None])

        entry_history = {}
        self.assertIsNone(
            attendance_poc.classify_door_direction(250, 640, entry_history, "test_person", 1.0, "OUT")
        )
        self.assertEqual(
            attendance_poc.classify_door_direction(390, 640, entry_history, "test_person", 2.0, "OUT"),
            "IN",
        )

        exit_history = {}
        self.assertIsNone(
            attendance_poc.classify_door_direction(390, 640, exit_history, "test_person", 1.0, "IN")
        )
        self.assertEqual(
            attendance_poc.classify_door_direction(250, 640, exit_history, "test_person", 2.0, "IN"),
            "OUT",
        )

    def test_auto_checkout_waits_eight_hours_after_last_seen(self):
        self.assertGreaterEqual(attendance_poc.CHECKOUT_GRACE_SECONDS, 8 * 60 * 60)
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "attendance.db")
            with patch.object(attendance_poc, "DB_NAME", db_path):
                attendance_poc.init_db()
                attendance_poc.set_door_status(
                    "2026-12-29",
                    "Test Person",
                    "IN",
                    "09:00:00",
                    "captures/test.jpg",
                    slug="test_person",
                )
                seen_at = 100000.0
                last_seen = {"Test Person": seen_at}

                attendance_poc.process_checkouts(
                    "2026-12-29",
                    seen_at + 8 * 60 * 60 - 1,
                    "16:59:59",
                    last_seen,
                )
                conn = sqlite3.connect(db_path)
                try:
                    before_threshold = conn.execute(
                        "SELECT status FROM attendance"
                    ).fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(before_threshold, "IN")

                attendance_poc.process_checkouts(
                    "2026-12-29",
                    seen_at + 8 * 60 * 60,
                    "17:00:00",
                    last_seen,
                )
                conn = sqlite3.connect(db_path)
                try:
                    at_threshold = conn.execute(
                        "SELECT status, last_checkout FROM attendance"
                    ).fetchone()
                finally:
                    conn.close()
                self.assertEqual(at_threshold, ("OUT", "17:00:00"))

    def test_check_out_records_event_and_accepts_camera_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "attendance.db")
            with patch.object(attendance_poc, "DB_NAME", db_path):
                attendance_poc.init_db()
                attendance_poc.set_door_status(
                    "2026-12-29",
                    "Test Person",
                    "IN",
                    "09:00:00",
                    "captures/test.jpg",
                    slug="test_person",
                    event_photo_rel="captures/events/in.jpg",
                )
                attendance_poc.set_door_status(
                    "2026-12-29",
                    "Test Person",
                    "OUT",
                    "17:00:00",
                    "captures/test.jpg",
                    slug="test_person",
                    event_photo_rel="captures/events/out.jpg",
                )

                conn = sqlite3.connect(db_path)
                try:
                    attendance = conn.execute(
                        "SELECT status, last_checkout FROM attendance"
                    ).fetchone()
                    events = conn.execute(
                        "SELECT event_type, door_status, photo_path FROM door_events ORDER BY id"
                    ).fetchall()
                finally:
                    conn.close()

        self.assertEqual(attendance, ("OUT", "17:00:00"))
        self.assertEqual(
            events,
            [
                ("CHECK_IN", "ENTRY", "captures/events/in.jpg"),
                ("CHECK_OUT", "EXIT", "captures/events/out.jpg"),
            ],
        )
        self.assertEqual(
            [call.args[0] for call in self.announce.call_args_list],
            ["Test Person check-in", "Test Person check-out"],
        )


class VoiceAnnouncementTests(unittest.TestCase):
    def test_unknown_detection_is_announced_after_it_is_logged(self):
        connection = Mock()
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(attendance_poc, "UNKNOWN_DIR", temp_dir),
                patch.object(attendance_poc.cv2, "imwrite", return_value=True),
                patch.object(attendance_poc, "open_db_conn", return_value=connection),
                patch.object(attendance_poc, "announce") as announce,
            ):
                attendance_poc.log_unknown("2026-12-30", "12:00:00", object())

        connection.commit.assert_called_once()
        announce.assert_called_once_with("Unknown person detected")


class CameraReaderTests(unittest.TestCase):
    def test_http_stream_uses_multipart_capture(self):
        reader = attendance_poc.LatestFrameReader("http://camera.example/video")
        with patch.object(attendance_poc, "HttpMjpegCapture") as open_capture:
            reader._open_capture()

        open_capture.assert_called_once_with(
            "http://camera.example/video",
            timeout=30.0,
        )

    def test_rtsp_capture_keeps_bounded_ffmpeg_timeouts(self):
        reader = attendance_poc.LatestFrameReader("rtsp://camera.example/video")
        capture = Mock()
        with patch.object(attendance_poc.cv2, "VideoCapture", return_value=capture) as open_capture:
            reader._open_capture()

        open_capture.assert_called_once_with(
            "rtsp://camera.example/video",
            attendance_poc.cv2.CAP_FFMPEG,
            [
                attendance_poc.cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                5000,
                attendance_poc.cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                15000,
            ],
        )
        capture.set.assert_called_once_with(attendance_poc.cv2.CAP_PROP_BUFFERSIZE, 1)

    def test_http_mjpeg_capture_decodes_a_multipart_jpeg(self):
        frame = attendance_poc.np.zeros((2, 2, 3), dtype=attendance_poc.np.uint8)
        encoded, jpeg = attendance_poc.cv2.imencode(".jpg", frame)
        self.assertTrue(encoded)
        body = (
            b"--camera-boundary\r\n"
            b"Content-Type: image/jpeg\r\n"
            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
            + jpeg.tobytes()
            + b"\r\n"
        )

        class FakeResponse(io.BytesIO):
            def __init__(self, data):
                super().__init__(data)
                self.headers = Message()
                self.headers["Content-Type"] = (
                    "multipart/x-mixed-replace; boundary=camera-boundary"
                )

        response = FakeResponse(body)
        with patch.object(attendance_poc, "urlopen", return_value=response):
            capture = attendance_poc.HttpMjpegCapture("http://camera.example/video")

        ok, decoded = capture.read()
        capture.release()
        self.assertTrue(ok)
        self.assertEqual(decoded.shape, frame.shape)

    def test_http_mjpeg_timeout_falls_back_to_jpeg_snapshots(self):
        frame = attendance_poc.np.zeros((2, 2, 3), dtype=attendance_poc.np.uint8)
        encoded, jpeg = attendance_poc.cv2.imencode(".jpg", frame)
        self.assertTrue(encoded)

        class FakeResponse(io.BytesIO):
            def __init__(self, data, content_type):
                super().__init__(data)
                self.headers = Message()
                self.headers["Content-Type"] = content_type

        class StalledStream(FakeResponse):
            def __init__(self):
                super().__init__(
                    b"",
                    "multipart/x-mixed-replace; boundary=camera-boundary",
                )

            def readline(self, size=-1):
                raise TimeoutError("simulated stream stall")

        requests = []

        def fake_urlopen(request, timeout):
            requests.append((request.full_url, timeout))
            if len(requests) == 1:
                return StalledStream()
            return FakeResponse(jpeg.tobytes(), "image/jpeg")

        with patch.object(attendance_poc, "urlopen", side_effect=fake_urlopen):
            capture = attendance_poc.HttpMjpegCapture(
                "http://camera.example/video",
                timeout=0.1,
            )
            ok, decoded = capture.read()

        self.assertTrue(ok)
        self.assertEqual(decoded.shape, frame.shape)
        self.assertEqual(requests[1][0], "http://camera.example/shot.jpg")
        self.assertTrue(capture.isOpened())
        capture.release()

    def test_reader_reopens_capture_after_a_failed_read(self):
        frame = attendance_poc.np.zeros((2, 2, 3), dtype=attendance_poc.np.uint8)
        reader = attendance_poc.LatestFrameReader("http://camera.example/video")

        class FakeCapture:
            def __init__(self, result):
                self.result = result
                self.released = False

            def isOpened(self):
                return True

            def read(self):
                if self.result is not None:
                    reader.stopped = True
                    return True, self.result
                return False, None

            def release(self):
                self.released = True

        failed_capture = FakeCapture(None)
        recovered_capture = FakeCapture(frame)
        with patch.object(
            reader, "_open_capture", side_effect=[failed_capture, recovered_capture]
        ), patch.object(attendance_poc.time, "sleep"):
            reader.start()
            reader.thread.join(timeout=1.0)

        self.assertFalse(reader.thread.is_alive())
        self.assertTrue(failed_capture.released)
        self.assertTrue(recovered_capture.released)
        ok, latest_frame = reader.read()
        self.assertTrue(ok)
        self.assertTrue((latest_frame == frame).all())

    def test_reader_reopens_capture_after_opencv_read_error(self):
        frame = attendance_poc.np.zeros((2, 2, 3), dtype=attendance_poc.np.uint8)
        reader = attendance_poc.LatestFrameReader("http://camera.example/video")

        class FakeCapture:
            def __init__(self, fail_read):
                self.fail_read = fail_read
                self.released = False

            def isOpened(self):
                return True

            def read(self):
                if self.fail_read:
                    raise attendance_poc.cv2.error("simulated stream decode error")
                reader.stopped = True
                return True, frame

            def release(self):
                self.released = True

        failed_capture = FakeCapture(True)
        recovered_capture = FakeCapture(False)
        with patch.object(
            reader, "_open_capture", side_effect=[failed_capture, recovered_capture]
        ), patch.object(attendance_poc.time, "sleep"):
            reader.start()
            reader.thread.join(timeout=1.0)

        self.assertFalse(reader.thread.is_alive())
        self.assertTrue(failed_capture.released)
        self.assertTrue(recovered_capture.released)
        ok, latest_frame = reader.read()
        self.assertTrue(ok)
        self.assertTrue((latest_frame == frame).all())


if __name__ == "__main__":
    unittest.main()
