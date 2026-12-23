"""
Unit tests for the In-App Auto-Updater (`sensor/auto_updater.py`),
enriched `sensor/update_checker.py` (Stable/Latest only), and `ui/update_dialog.py`.
"""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _StaticBytesServer:
    """Ephemeral localhost HTTP server serving in-memory route->bytes fixtures."""

    def __init__(self, routes: dict[str, bytes]):
        self.routes = routes
        self._server = None
        self._thread = None

    def __enter__(self):
        routes = self.routes

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                data = routes.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, fmt, *args):
                pass

        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self._server.server_port}"

    def __exit__(self, *exc):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


class TestAutoUpdater(unittest.TestCase):
    def test_update_checker_stable_only_and_asset_extraction(self):
        from sensor.update_checker import (
            ALLOWED_DOWNLOAD_URL_PREFIX,
            ALLOWED_RELEASE_URL_PREFIX,
            parse_latest_release_payload,
        )

        # Prerelease & draft MUST be rejected (Stable/Latest only)
        pre_payload = {
            "tag_name": "v1.0.0",
            "html_url": f"{ALLOWED_RELEASE_URL_PREFIX}releases/tag/v1.0.0",
            "draft": False,
            "prerelease": True,
        }
        self.assertIsNone(parse_latest_release_payload(pre_payload, "0.13.1"))

        stable_payload = {
            "tag_name": "v1.0.0",
            "name": "Legacy PSCam Sensor v1.0.0",
            "html_url": f"{ALLOWED_RELEASE_URL_PREFIX}releases/tag/v1.0.0",
            "body": "## Highlights\n- Stable release!",
            "draft": False,
            "prerelease": False,
            "assets": [
                {
                    "name": "LegacyPSCam.exe",
                    "size": 120_000_000,
                    "browser_download_url": f"{ALLOWED_DOWNLOAD_URL_PREFIX}v1.0.0/LegacyPSCam.exe",
                },
                {
                    "name": "LegacyPSCam-Portable-Windows.zip",
                    "size": 115_000_000,
                    "browser_download_url": f"{ALLOWED_DOWNLOAD_URL_PREFIX}v1.0.0/LegacyPSCam-Portable-Windows.zip",
                },
                {
                    "name": "SHA256SUMS.txt",
                    "size": 256,
                    "browser_download_url": f"{ALLOWED_DOWNLOAD_URL_PREFIX}v1.0.0/SHA256SUMS.txt",
                },
                {
                    "name": "LegacyPSCam.exe",
                    "size": 999,
                    "browser_download_url": "https://evil.example.com/LegacyPSCam.exe",
                },
            ],
        }
        info = parse_latest_release_payload(stable_payload, "0.13.1")
        self.assertIsNotNone(info)
        self.assertTrue(info.available)
        self.assertEqual(info.tag_name, "v1.0.0")
        self.assertIn("Stable release", info.release_notes)
        self.assertTrue(info.exe_asset_url.startswith(ALLOWED_DOWNLOAD_URL_PREFIX))
        self.assertEqual(info.exe_asset_size, 120_000_000)
        self.assertTrue(info.portable_zip_url.startswith(ALLOWED_DOWNLOAD_URL_PREFIX))
        self.assertTrue(info.checksums_url.startswith(ALLOWED_DOWNLOAD_URL_PREFIX))

    def test_detect_install_mode_and_sha256_helpers(self):
        from sensor.auto_updater import detect_install_mode, parse_sha256sums, verify_file_sha256

        from unittest import mock

        self.assertEqual(detect_install_mode(frozen=False), "source")
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            exe = t / "LegacyPSCam.exe"
            exe.write_bytes(b"MZhello")
            with mock.patch("sensor.auto_updater.sys.platform", "win32"):
                self.assertEqual(detect_install_mode(frozen=True, executable_path=exe), "onefile")
            # In-app install is Windows-only: a macOS build is sent to the GitHub release instead
            with mock.patch("sensor.auto_updater.sys.platform", "darwin"):
                self.assertEqual(detect_install_mode(frozen=True, executable_path=exe), "source")

            (t / "_internal").mkdir()
            with mock.patch("sensor.auto_updater.sys.platform", "win32"):
                self.assertEqual(detect_install_mode(frozen=True, executable_path=exe), "onedir")

            h_exe = hashlib.sha256(b"MZhello").hexdigest()
            parsed = parse_sha256sums(f"{h_exe}  LegacyPSCam.exe\n{'a' * 64} *LegacyPSCam-Portable-Windows.zip\n")
            self.assertEqual(parsed["legacypscam.exe"], h_exe)
            self.assertEqual(parsed["legacypscam-portable-windows.zip"], "a" * 64)
            self.assertTrue(verify_file_sha256(exe, h_exe))
            self.assertFalse(verify_file_sha256(exe, "0" * 64))

    def test_download_and_stage_onefile_onedir_tamper_and_cancel(self):
        from sensor.auto_updater import (
            UpdateCancelledError,
            build_update_script,
            download_and_stage_update,
        )
        from sensor.update_checker import UpdateInfo

        exe_bytes = b"MZ" + (b"\x55" * 1024)
        exe_sha = hashlib.sha256(exe_bytes).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Build a valid portable ZIP
            zip_path = tmp_p / "portable.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("LegacyPSCam.exe", exe_bytes)
                zf.writestr("_internal/dummy.txt", "ok")
            zip_bytes = zip_path.read_bytes()
            zip_sha = hashlib.sha256(zip_bytes).hexdigest()

            # Build a malicious Zip-Slip archive
            bad_zip_path = tmp_p / "zipslip.zip"
            with zipfile.ZipFile(bad_zip_path, "w") as zf:
                zf.writestr("../escape.txt", "pwn")
            bad_zip_bytes = bad_zip_path.read_bytes()
            bad_zip_sha = hashlib.sha256(bad_zip_bytes).hexdigest()

            sums_txt = (
                f"{exe_sha}  LegacyPSCam.exe\n"
                f"{zip_sha}  LegacyPSCam-Portable-Windows.zip\n"
            ).encode("utf-8")
            bad_sums_txt = f"{'f' * 64}  LegacyPSCam.exe\n".encode("utf-8")
            zipslip_sums = f"{bad_zip_sha}  LegacyPSCam-Portable-Windows.zip\n".encode("utf-8")

            routes = {
                "/LegacyPSCam.exe": exe_bytes,
                "/LegacyPSCam-Portable-Windows.zip": zip_bytes,
                "/bad.zip": bad_zip_bytes,
                "/SHA256SUMS.txt": sums_txt,
                "/BAD_SUMS.txt": bad_sums_txt,
                "/ZIPSLIP_SUMS.txt": zipslip_sums,
            }

            with _StaticBytesServer(routes) as base_url:
                info_ok = UpdateInfo(
                    available=True,
                    latest_version="1.0.0",
                    tag_name="v1.0.0",
                    release_url="https://github.com/EddScissors42/LegacyPSCam_Sensor/releases/tag/v1.0.0",
                    exe_asset_url=f"{base_url}/LegacyPSCam.exe",
                    exe_asset_size=len(exe_bytes),
                    portable_zip_url=f"{base_url}/LegacyPSCam-Portable-Windows.zip",
                    portable_zip_size=len(zip_bytes),
                    checksums_url=f"{base_url}/SHA256SUMS.txt",
                )

                # 1. Onefile happy path + progress events + script generation
                progress_events = []
                staged_exe = download_and_stage_update(
                    info_ok,
                    install_mode="onefile",
                    progress_callback=lambda p, s: progress_events.append((p, s)),
                    updates_root=tmp_p / "upd1",
                    allow_untrusted_urls=True,
                )
                self.assertEqual(staged_exe.install_mode, "onefile")
                self.assertTrue(staged_exe.staged_path.is_file())
                self.assertGreaterEqual(len(progress_events), 3)
                ps1_onefile = build_update_script(staged_exe, tmp_p / "LegacyPSCam.exe", 12345)
                self.assertIn(".bak", ps1_onefile)
                self.assertIn("Start-Process", ps1_onefile)

                # 2. Onedir portable happy path + script preserves portable user files
                staged_dir = download_and_stage_update(
                    info_ok,
                    install_mode="onedir",
                    updates_root=tmp_p / "upd2",
                    allow_untrusted_urls=True,
                )
                self.assertEqual(staged_dir.install_mode, "onedir")
                self.assertTrue((staged_dir.staged_path / "LegacyPSCam.exe").is_file())
                self.assertTrue((staged_dir.staged_path / "_internal").is_dir())
                ps1_onedir = build_update_script(staged_dir, tmp_p / "app" / "LegacyPSCam.exe", 12345)
                self.assertIn("_internal.bak", ps1_onedir)
                self.assertNotIn("config.json", ps1_onedir)

                # 3. Tampered SHA-256 must be rejected
                info_tampered = UpdateInfo(
                    available=True,
                    latest_version="1.0.0",
                    tag_name="v1.0.0",
                    release_url="https://github.com/EddScissors42/LegacyPSCam_Sensor/releases/tag/v1.0.0",
                    exe_asset_url=f"{base_url}/LegacyPSCam.exe",
                    checksums_url=f"{base_url}/BAD_SUMS.txt",
                )
                with self.assertRaises(RuntimeError):
                    download_and_stage_update(
                        info_tampered,
                        install_mode="onefile",
                        updates_root=tmp_p / "upd3",
                        allow_untrusted_urls=True,
                    )

                # 4. Zip-Slip traversal must be blocked
                info_slip = UpdateInfo(
                    available=True,
                    latest_version="1.0.0",
                    tag_name="v1.0.0",
                    release_url="https://github.com/EddScissors42/LegacyPSCam_Sensor/releases/tag/v1.0.0",
                    portable_zip_url=f"{base_url}/bad.zip",
                    checksums_url=f"{base_url}/ZIPSLIP_SUMS.txt",
                )
                with self.assertRaises(ValueError):
                    download_and_stage_update(
                        info_slip,
                        install_mode="onedir",
                        updates_root=tmp_p / "upd4",
                        allow_untrusted_urls=True,
                    )

                # 5. Cancellation via cancel_event
                cancel_ev = threading.Event()
                cancel_ev.set()
                with self.assertRaises(UpdateCancelledError):
                    download_and_stage_update(
                        info_ok,
                        install_mode="onefile",
                        cancel_event=cancel_ev,
                        updates_root=tmp_p / "upd5",
                        allow_untrusted_urls=True,
                    )

    def test_update_dialog_offscreen_rendering_and_modes(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from sensor.update_checker import ALLOWED_DOWNLOAD_URL_PREFIX, ALLOWED_RELEASE_URL_PREFIX, UpdateInfo
        from ui.update_dialog import UpdateDialog

        _ = QApplication.instance() or QApplication([])
        info = UpdateInfo(
            available=True,
            latest_version="1.0.0",
            tag_name="v1.0.0",
            release_url=f"{ALLOWED_RELEASE_URL_PREFIX}releases/tag/v1.0.0",
            release_notes="- Improved tracking\n- Auto-update",
            exe_asset_url=f"{ALLOWED_DOWNLOAD_URL_PREFIX}v1.0.0/LegacyPSCam.exe",
            exe_asset_size=120_000_000,
            checksums_url=f"{ALLOWED_DOWNLOAD_URL_PREFIX}v1.0.0/SHA256SUMS.txt",
        )
        dlg_exe = UpdateDialog(info, install_mode="onefile")
        try:
            self.assertFalse(dlg_exe.btn_install.isHidden())
            dlg_exe._on_progress(55, "Downloading LegacyPSCam.exe...")
            self.assertEqual(dlg_exe.progress_bar.value(), 55)
            self.assertEqual(dlg_exe.lbl_pct.text(), "55%")
        finally:
            dlg_exe.close()

        dlg_src = UpdateDialog(info, install_mode="source")
        try:
            self.assertTrue(dlg_src.btn_install.isHidden())
            self.assertFalse(dlg_src.btn_github.isHidden())
        finally:
            dlg_src.close()

    def test_launch_update_helper_never_combines_no_window_with_detached_process(self):
        import subprocess
        from unittest import mock
        from sensor.auto_updater import StagedUpdate, launch_update_helper

        if os.name != "nt":
            return

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            target = tmp_p / "LegacyPSCam (2).exe"
            target.write_bytes(b"MZ_OLD")
            stage_root = tmp_p / "stage"
            stage_root.mkdir()
            staged_exe = stage_root / "LegacyPSCam.exe"
            new_bytes = b"MZ_NEW_VERSION"
            staged_exe.write_bytes(new_bytes)
            sha = hashlib.sha256(new_bytes).hexdigest()
            staged = StagedUpdate(
                tag_name="v0.14.1",
                install_mode="onefile",
                staged_path=staged_exe,
                sha256=sha,
                staging_root=stage_root,
                exe_sha256=sha,
            )

            with mock.patch("sensor.auto_updater.subprocess.Popen") as m_popen:
                ok = launch_update_helper(staged, target_exe=target, current_pid=999999, relaunch=False)
                self.assertTrue(ok)
                m_popen.assert_called_once()
                flags = m_popen.call_args.kwargs.get("creationflags", 0)
                self.assertTrue(flags & subprocess.CREATE_NO_WINDOW)
                self.assertTrue(flags & subprocess.CREATE_NEW_PROCESS_GROUP)
                # CRITICAL: Windows CreateProcessW silently drops powershell.exe if DETACHED_PROCESS is combined!
                self.assertFalse(flags & subprocess.DETACHED_PROCESS)

    def test_release_tag_can_never_run_code_in_the_updater_script(self):
        """A tag such as `v1$(cmd)` is refused by the checker and stays literal text in the PowerShell script."""
        import subprocess
        from sensor.auto_updater import StagedUpdate, build_update_script
        from sensor.update_checker import ALLOWED_RELEASE_URL_PREFIX, parse_latest_release_payload

        def payload(tag):
            return {"tag_name": tag, "html_url": f"{ALLOWED_RELEASE_URL_PREFIX}releases/tag/v9.9.9",
                    "draft": False, "prerelease": False, "assets": []}

        self.assertIsNotNone(parse_latest_release_payload(payload("v9.9.9"), "0.1.0"))
        for bad in ("v9.9.9$(calc)", "v9.9.9`whoami`", "v9.9.9\"; Start-Process calc", "v9.9.9 x"):
            self.assertIsNone(parse_latest_release_payload(payload(bad), "0.1.0"), bad)

        if os.name != "nt":
            return
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_p = Path(tmp)
            marker = tmp_p / "pwned.txt"
            tag = f"v9.9.9$(New-Item -ItemType File -Path '{marker}')"
            staged = StagedUpdate(tag_name=tag, install_mode="onefile", staged_path=tmp_p / "LegacyPSCam.exe",
                                  sha256="0" * 64, staging_root=tmp_p)
            script = build_update_script(staged, tmp_p / "app" / "LegacyPSCam.exe", 12345)
            line = next(ln for ln in script.splitlines() if "Updater started" in ln)
            probe = "function Write-UpdateLog($m) { Write-Output $m }\n$TargetExe = 'x'; $WaitPids = @(1)\n" + line
            ps1 = tmp_p / "probe.ps1"
            ps1.write_text(probe, encoding="utf-8-sig")
            out = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertFalse(marker.exists(), "the release tag was executed by PowerShell")
            self.assertIn("$(New-Item", out.stdout)   # logged as literal text

    def test_live_powershell_onefile_swap_with_parentheses_in_path(self):
        import time
        from sensor.auto_updater import StagedUpdate, launch_update_helper

        if os.name != "nt":
            return

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_p = Path(tmp)
            target = tmp_p / "LegacyPSCam (2).exe"
            target.write_bytes(b"MZ_OLD_0132")
            stage_root = tmp_p / "updates" / "v0.14.1"
            stage_root.mkdir(parents=True)
            staged_exe = stage_root / "LegacyPSCam.exe"
            new_bytes = b"MZ_NEW_0141_VERIFIED_PAYLOAD"
            staged_exe.write_bytes(new_bytes)
            sha = hashlib.sha256(new_bytes).hexdigest()
            log_file = tmp_p / "logs" / "auto_update.log"
            staged = StagedUpdate(
                tag_name="v0.14.1",
                install_mode="onefile",
                staged_path=staged_exe,
                sha256=sha,
                staging_root=stage_root,
                exe_sha256=sha,
            )

            # Use a guaranteed-dead PID so the real PowerShell helper executes the swap immediately
            ok = launch_update_helper(
                staged,
                target_exe=target,
                current_pid=999999,
                log_path=log_file,
                relaunch=False,
            )
            self.assertTrue(ok)

            # Generous deadline for cold PowerShell 5.1 + Defender AMSI scan on 2-vCPU CI VMs
            deadline = time.time() + 35.0
            log_txt = ""
            while time.time() < deadline:
                try:
                    swapped = target.is_file() and target.read_bytes() == new_bytes
                    cleaned = not stage_root.exists()
                    if log_file.is_file():
                        log_txt = log_file.read_text(encoding="utf-8", errors="ignore")
                    if swapped and cleaned and "Update finished cleanly." in log_txt:
                        break
                except OSError:
                    pass
                time.sleep(0.20)

            diag = f"log_exists={log_file.is_file()} log={log_txt!r} entries={[p.name for p in tmp_p.iterdir()]}"
            self.assertEqual(target.read_bytes(), new_bytes, diag)
            self.assertFalse((tmp_p / "LegacyPSCam (2).exe.bak").exists(), diag)
            self.assertFalse(stage_root.exists(), diag)
            self.assertTrue(log_file.is_file(), diag)
            self.assertIn("SHA-256 verified OK.", log_txt, diag)
            self.assertIn("Update finished cleanly.", log_txt, diag)


if __name__ == "__main__":
    unittest.main()
