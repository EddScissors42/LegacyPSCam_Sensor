"""
Unit tests for SessionLogger 5-session compressed log archiving (`logs/previous_sessions.zip`).

Ensures only the active session stays loose in `logs/` while up to the last 5 previous sessions
(session.log + telemetry CSVs) are atomically packed into timestamped folders inside
`previous_sessions.zip`, migrating legacy `*_previous.*` backups and recovering cleanly from
corrupt archives.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sensor.session_logger import SessionLogger  # noqa: E402


class TestSessionLogArchive(unittest.TestCase):
    def test_only_current_session_stays_loose_and_five_sessions_retained_fifo(self):
        with tempfile.TemporaryDirectory(prefix="lpscam_log_zip_") as td:
            logs_dir = Path(td)
            # Run 7 consecutive sessions (some sharing the same wall-clock second)
            for run_idx in range(1, 8):
                logger = SessionLogger(logs_dir=logs_dir)
                logger.initialize(wipe_old_logs=True, backup_previous=True)
                logger.log_event("INFO", "TEST", f"MARKER_RUN_{run_idx}")
                logger.telemetry_csv_path.write_text(f"col\nval_{run_idx}\n", encoding="utf-8")
                logger.phone_telemetry_csv_path.write_text(f"col\nphone_{run_idx}\n", encoding="utf-8")
                logger.close()

            # Loose files: only current session (#7) + previous_sessions.zip (no .tmp or *_previous.*)
            loose_names = sorted(p.name for p in logs_dir.iterdir())
            self.assertIn("session.log", loose_names)
            self.assertIn("previous_sessions.zip", loose_names)
            self.assertNotIn("session_previous.log", loose_names)
            self.assertNotIn("session_telemetry_previous.csv", loose_names)
            self.assertNotIn("session_telemetry_phone_previous.csv", loose_names)
            self.assertFalse(any(n.endswith(".tmp") for n in loose_names))

            # Active loose log must belong to run #7
            self.assertIn("MARKER_RUN_7", (logs_dir / "session.log").read_text(encoding="utf-8"))

            # Archive must keep exactly the 5 most recent previous sessions (#2..#6), dropping #1
            inspector = SessionLogger(logs_dir=logs_dir)
            folders = inspector.list_archived_sessions()
            self.assertEqual(len(folders), 5, f"Expected exactly 5 archived sessions, got {folders}")

            with zipfile.ZipFile(logs_dir / "previous_sessions.zip", "r") as zf:
                markers = []
                for folder in folders:
                    self.assertIn(f"{folder}/session.log", zf.namelist())
                    self.assertIn(f"{folder}/session_telemetry.csv", zf.namelist())
                    self.assertIn(f"{folder}/session_telemetry_phone.csv", zf.namelist())
                    log_txt = zf.read(f"{folder}/session.log").decode("utf-8")
                    for idx in range(1, 8):
                        if f"MARKER_RUN_{idx}" in log_txt:
                            markers.append(idx)
            self.assertEqual(markers, [2, 3, 4, 5, 6], f"Expected FIFO sessions 2..6, got {markers}")

    def test_migrates_legacy_loose_previous_files_into_archive(self):
        with tempfile.TemporaryDirectory(prefix="lpscam_log_mig_") as td:
            logs_dir = Path(td)
            (logs_dir / "session_previous.log").write_text("LEGACY_PREV_LOG\n", encoding="utf-8")
            (logs_dir / "session_telemetry_previous.csv").write_text("h\nlegacy_csv\n", encoding="utf-8")
            (logs_dir / "session.log").write_text("LAST_CURRENT_LOG\n", encoding="utf-8")
            # Ensure distinct mtime order (legacy older than current)
            os.utime(logs_dir / "session_previous.log", (1700000000, 1700000000))
            os.utime(logs_dir / "session.log", (1700000100, 1700000100))

            logger = SessionLogger(logs_dir=logs_dir)
            logger.initialize(wipe_old_logs=True, backup_previous=True)
            try:
                self.assertFalse((logs_dir / "session_previous.log").exists())
                self.assertFalse((logs_dir / "session_telemetry_previous.csv").exists())
                folders = logger.list_archived_sessions()
                self.assertEqual(len(folders), 2)
                with zipfile.ZipFile(logger.archive_zip_path, "r") as zf:
                    old_txt = zf.read(f"{folders[0]}/session.log").decode("utf-8")
                    new_txt = zf.read(f"{folders[1]}/session.log").decode("utf-8")
                self.assertIn("LEGACY_PREV_LOG", old_txt)
                self.assertIn("LAST_CURRENT_LOG", new_txt)
            finally:
                logger.close()

    def test_recovers_gracefully_from_corrupt_archive_zip(self):
        with tempfile.TemporaryDirectory(prefix="lpscam_log_corrupt_") as td:
            logs_dir = Path(td)
            (logs_dir / "previous_sessions.zip").write_bytes(b"NOT_A_VALID_ZIP_FILE_12345")
            (logs_dir / "session.log").write_text("IMPORTANT_CRASH_TRACE\n", encoding="utf-8")

            logger = SessionLogger(logs_dir=logs_dir)
            logger.initialize(wipe_old_logs=True, backup_previous=True)
            try:
                folders = logger.list_archived_sessions()
                self.assertEqual(len(folders), 1)
                with zipfile.ZipFile(logger.archive_zip_path, "r") as zf:
                    txt = zf.read(f"{folders[0]}/session.log").decode("utf-8")
                self.assertIn("IMPORTANT_CRASH_TRACE", txt)
            finally:
                logger.close()

    def test_empty_logs_and_backup_disabled_do_not_create_archive(self):
        with tempfile.TemporaryDirectory(prefix="lpscam_log_nobak_") as td:
            logs_dir = Path(td)
            (logs_dir / "session.log").write_text("", encoding="utf-8")  # 0-byte empty
            logger = SessionLogger(logs_dir=logs_dir)
            logger.initialize(wipe_old_logs=True, backup_previous=True)
            try:
                self.assertFalse(logger.archive_zip_path.exists())
                logger.log_event("INFO", "TEST", "NON_EMPTY_LOG")
            finally:
                logger.close()

            logger2 = SessionLogger(logs_dir=logs_dir)
            logger2.initialize(wipe_old_logs=True, backup_previous=False)
            try:
                self.assertFalse(logger2.archive_zip_path.exists())
            finally:
                logger2.close()

    def test_cli_version_never_creates_or_touches_previous_sessions_zip(self):
        with tempfile.TemporaryDirectory(prefix="lpscam_cli_ver_") as td:
            log_dir = Path(td) / "LegacyPSCam_Sensor" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "session.log").write_text("KEEP_ME\n", encoding="utf-8")

            env = os.environ.copy()
            env["APPDATA"] = td
            proc = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "main.py"), "--version"],
                cwd=str(PROJECT_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual((log_dir / "session.log").read_text(encoding="utf-8"), "KEEP_ME\n")
            self.assertFalse((log_dir / "previous_sessions.zip").exists())


if __name__ == "__main__":
    unittest.main()
