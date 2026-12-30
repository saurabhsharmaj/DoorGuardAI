import os
import sqlite3
import tempfile
import unittest
from datetime import date, datetime

from daily_database import prepare_daily_database


class DailyDatabaseTests(unittest.TestCase):
    def _create_database(self, path, value):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE records (value TEXT NOT NULL)")
            conn.execute("INSERT INTO records (value) VALUES (?)", (value,))

    def _read_values(self, path):
        with sqlite3.connect(path) as conn:
            return conn.execute("SELECT value FROM records").fetchall()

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

            with sqlite3.connect(prepare_daily_database(
                db_path, today=date(2024, 5, 7), legacy_path=legacy_path
            )):
                pass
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


if __name__ == "__main__":
    unittest.main()
