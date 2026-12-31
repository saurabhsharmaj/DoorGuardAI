import os
import sqlite3
import tempfile
import unittest
from datetime import date, datetime
from unittest.mock import patch

import daily_database
from daily_database import prepare_daily_database


class DailyDatabaseTests(unittest.TestCase):
    def _create_database(self, path, value):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        conn = sqlite3.connect(path)
        try:
            conn.execute("CREATE TABLE records (value TEXT NOT NULL)")
            conn.execute("INSERT INTO records (value) VALUES (?)", (value,))
            conn.commit()
        finally:
            conn.close()

    def _read_values(self, path):
        conn = sqlite3.connect(path)
        try:
            return conn.execute("SELECT value FROM records").fetchall()
        finally:
            conn.close()

    def test_existing_database_is_migrated_then_archived_on_next_day(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_path = os.path.join(temp_dir, "attendance.db")
            db_path = os.path.join(temp_dir, "db", "attendance.db")
            first_day = date(2024, 5, 6)
            self._create_database(legacy_path, "preserved")
            timestamp = datetime(2024, 5, 6, 12).timestamp()
            os.utime(legacy_path, (timestamp, timestamp))

            prepare_daily_database(db_path, today=first_day, legacy_path=legacy_path)

            self.assertEqual(self._read_values(db_path), [("preserved",)])
            self.assertTrue(os.path.exists(legacy_path))

            prepare_daily_database(
                db_path, today=date(2024, 5, 7), legacy_path=legacy_path
            )

            archive_path = os.path.join(
                temp_dir, "db", "archive", "attendance_2024-05-06.db"
            )
            self.assertEqual(self._read_values(archive_path), [("preserved",)])
            self.assertFalse(os.path.exists(db_path))

            active_path = prepare_daily_database(
                db_path, today=date(2024, 5, 7), legacy_path=legacy_path
            )
            conn = sqlite3.connect(active_path)
            conn.close()
            self.assertTrue(os.path.exists(db_path))
            self.assertEqual(
                len(os.listdir(os.path.join(temp_dir, "db", "archive"))), 1
            )

    def test_stale_legacy_database_is_archived_without_becoming_active_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_path = os.path.join(temp_dir, "attendance.db")
            db_path = os.path.join(temp_dir, "db", "attendance.db")
            self._create_database(legacy_path, "yesterday")
            timestamp = datetime(2024, 5, 6, 12).timestamp()
            os.utime(legacy_path, (timestamp, timestamp))

            prepare_daily_database(
                db_path, today=date(2024, 5, 7), legacy_path=legacy_path
            )

            archive_path = os.path.join(
                temp_dir, "db", "archive", "attendance_2024-05-06.db"
            )
            self.assertEqual(self._read_values(archive_path), [("yesterday",)])
            self.assertFalse(os.path.exists(db_path))

    def test_same_day_preparation_does_not_replace_the_active_date_marker(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "db", "attendance.db")
            today = date(2024, 5, 7)
            prepare_daily_database(db_path, today=today)

            with patch.object(
                daily_database.os,
                "replace",
                side_effect=AssertionError("same-day marker should not be replaced"),
            ):
                prepare_daily_database(db_path, today=today)

    def test_active_date_marker_retries_transient_windows_permission_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            marker_path = os.path.join(temp_dir, ".active-date")
            first_day = date(2024, 5, 6)
            next_day = date(2024, 5, 7)
            daily_database._write_active_day(marker_path, first_day)
            replace = os.replace
            replace_attempts = [0]

            def replace_with_transient_failure(source, destination):
                if replace_attempts[0] == 0:
                    replace_attempts[0] += 1
                    raise PermissionError(13, "file is temporarily locked")
                return replace(source, destination)

            with patch.object(
                daily_database.os,
                "replace",
                side_effect=replace_with_transient_failure,
            ) as replace_mock:
                daily_database._write_active_day(marker_path, next_day)

            self.assertEqual(replace_mock.call_count, 2)
            with open(marker_path, "r", encoding="ascii") as marker_file:
                self.assertEqual(marker_file.read(), next_day.isoformat())


if __name__ == "__main__":
    unittest.main()
