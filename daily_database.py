import errno
import os
import shutil
import sqlite3
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Optional


@contextmanager
def _rotation_lock(path: str):
    with open(path, "a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            deadline = time.monotonic() + 30.0
            while True:
                try:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for the database rotation lock.") from exc
                    time.sleep(0.05)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _database_day(path: str) -> date:
    candidates = [path, path + "-wal"]
    mtimes = [
        os.path.getmtime(candidate)
        for candidate in candidates
        if os.path.exists(candidate)
    ]
    if not mtimes:
        raise FileNotFoundError(path)
    return date.fromtimestamp(max(mtimes))


def _copy_database(source: str, destination: str):
    source_uri = Path(source).resolve().as_uri() + "?mode=ro"
    source_conn = sqlite3.connect(source_uri, uri=True, timeout=30.0)
    destination_conn = sqlite3.connect(destination, timeout=30.0)
    try:
        source_conn.backup(destination_conn)
    finally:
        destination_conn.close()
        source_conn.close()


def _archive_path(archive_dir: str, database_day: date) -> str:
    stem = f"attendance_{database_day.isoformat()}"
    candidate = os.path.join(archive_dir, stem + ".db")
    suffix = 1
    while os.path.exists(candidate):
        candidate = os.path.join(archive_dir, f"{stem}_{suffix}.db")
        suffix += 1
    return candidate


def _replace_with_retry(source: str, destination: str, operation: str):
    deadline = time.monotonic() + 30.0
    while True:
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                shutil.copy2(source, destination)
                return
            if exc.errno not in (errno.EACCES, errno.EBUSY, errno.EPERM):
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting to {operation}.") from exc
            time.sleep(0.1)


def _archive_active_database(db_path: str, archive_dir: str, database_day: date):
    if os.path.getsize(db_path) > 0:
        conn = sqlite3.connect(db_path, timeout=30.0)
        try:
            checkpoint = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if checkpoint and checkpoint[0]:
                raise TimeoutError("Database is busy; cannot archive it safely yet.")
        finally:
            conn.close()

    archive_path = _archive_path(archive_dir, database_day)
    _replace_with_retry(db_path, archive_path, "archive the active database")
    for suffix in ("-wal", "-shm"):
        sidecar = db_path + suffix
        if os.path.exists(sidecar):
            _replace_with_retry(sidecar, archive_path + suffix, "archive the active database")


def _write_active_day(path: str, active_day: date):
    active_day_text = active_day.isoformat()
    try:
        with open(path, "r", encoding="ascii") as marker_file:
            if marker_file.read().strip() == active_day_text:
                return
    except FileNotFoundError:
        pass

    temporary_path = f"{path}.{os.getpid()}.tmp"
    with open(temporary_path, "w", encoding="ascii", newline="\n") as marker_file:
        marker_file.write(active_day_text)
    _replace_with_retry(temporary_path, path, "write the active-day marker")


def prepare_daily_database(
    db_path: str,
    today: Optional[date] = None,
    legacy_path: Optional[str] = None,
):
    today = today or date.today()
    db_path = os.path.abspath(db_path)
    db_dir = os.path.dirname(db_path)
    archive_dir = os.path.join(db_dir, "archive")
    marker_path = os.path.join(db_dir, ".active-date")
    lock_path = os.path.join(db_dir, ".rotation.lock")
    os.makedirs(archive_dir, exist_ok=True)

    if legacy_path is None and os.path.basename(db_dir).lower() == "db":
        legacy_path = os.path.join(os.path.dirname(db_dir), os.path.basename(db_path))
    if legacy_path:
        legacy_path = os.path.abspath(legacy_path)
        if legacy_path == db_path:
            legacy_path = None

    with _rotation_lock(lock_path):
        if os.path.exists(marker_path):
            with open(marker_path, "r", encoding="ascii") as marker_file:
                active_day = date.fromisoformat(marker_file.read().strip())
        elif os.path.exists(db_path):
            active_day = _database_day(db_path)
        elif legacy_path and os.path.exists(legacy_path):
            legacy_day = _database_day(legacy_path)
            if legacy_day < today:
                _copy_database(
                    legacy_path,
                    _archive_path(archive_dir, legacy_day),
                )
                active_day = today
            else:
                _copy_database(legacy_path, db_path)
                active_day = legacy_day
        else:
            active_day = today

        if active_day < today:
            if os.path.exists(db_path):
                _archive_active_database(db_path, archive_dir, active_day)
            active_day = today
        _write_active_day(marker_path, active_day)

    return db_path
