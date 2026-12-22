"""
Tests for Insta-Open (Auto-Start Tracking on Launch):
  - ConfigManager persistence of `insta_open_enabled` (default False)
  - Settings -> General `chk_insta_open` toggle wiring
  - Direct tracking launch when PS4 Camera / Webcam becomes READY without showing main UI
  - Keeps waiting (window hidden) while the PS4 Camera re-enumerates after its firmware upload
  - Fallback to main UI when the device never shows up, the driver is missing, or mode is Phone/QR
  - Main UI restoration when user presses Q (`_on_tracking_finished`)
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from sensor.config_manager import ConfigManager


class TestInstaOpen(unittest.TestCase):
    def test_config_manager_persists_insta_open_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cm = ConfigManager(config_path=str(cfg_path))
            self.assertFalse(bool(cm.config.get("insta_open_enabled", False)))

            cm.config["insta_open_enabled"] = True
            cm.save()

            cm2 = ConfigManager(config_path=str(cfg_path))
            self.assertTrue(bool(cm2.config.get("insta_open_enabled", False)))

    def test_settings_toggle_and_insta_open_state_machine_offscreen(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui import LegacySensorGUI

        _ = QApplication.instance() or QApplication([])
        win = LegacySensorGUI(auto_discover=False)
        try:
            # Toggle exists on Settings -> General and updates config
            self.assertTrue(hasattr(win, "chk_insta_open"))
            self.assertTrue(hasattr(win.settings_page, "chk_insta_open"))
            orig = bool(win.cfg.get("insta_open_enabled", False))
            with mock.patch.object(win, "_save_settings"):
                win.chk_insta_open.setChecked(not orig)
                self.assertEqual(bool(win.cfg["insta_open_enabled"]), not orig)
                win.chk_insta_open.setChecked(orig)

            # 1. PS4 Camera READY triggers _start_tracking() directly while main window stays hidden
            win.hide()
            win.cfg["camera_mode"] = "pscam"
            win._insta_open_pending = True
            with mock.patch.object(win, "_start_tracking") as m_start:
                win._apply_pscam_state({"state": "READY"})
                m_start.assert_called_once()
            self.assertFalse(win.is_insta_open_pending)
            self.assertTrue(win._launched_via_insta_open)
            self.assertFalse(win.isVisible())

            # 2. Pressing Q ends tracking -> _on_tracking_finished restores and shows main GUI
            with mock.patch.object(win, "_refresh_cameras_async"), mock.patch.object(win, "_update_pscam_status"):
                win._on_tracking_finished(True, "")
            self.assertFalse(win._launched_via_insta_open)
            self.assertTrue(win.isVisible())

            # 3. Firmware upload then a brief USB drop-out while the camera re-enumerates: the menu
            #    must stay hidden and tracking must still start once the camera is READY
            win.hide()
            win.cfg["camera_mode"] = "pscam"
            win._insta_open_pending = True
            win._insta_open_seen_device = False
            win._insta_open_started_at = time.monotonic() - 10.0  # well past the absent-device grace
            with mock.patch.object(win, "_start_tracking") as m_start:
                win._apply_pscam_state({"state": "BOOTLOADER_UPLOADING"})
                win._apply_pscam_state({"state": "DISCONNECTED"})
                win._apply_pscam_state({"state": "DRIVER_STOPPED"})
                self.assertTrue(win.is_insta_open_pending)
                self.assertFalse(win.isVisible())
                win._apply_pscam_state({"state": "READY"})
                m_start.assert_called_once()
            self.assertFalse(win.isVisible())
            win._launched_via_insta_open = False

            # 4. PS4 Camera never seen during this launch -> menu after the short grace, not before
            win.hide()
            win._insta_open_pending = True
            win._insta_open_seen_device = False
            win._insta_open_started_at = time.monotonic()
            with mock.patch.object(win, "_start_tracking") as m_start:
                win._apply_pscam_state({"state": "DISCONNECTED"})
                self.assertTrue(win.is_insta_open_pending)
                self.assertFalse(win.isVisible())
                win._insta_open_started_at = time.monotonic() - 10.0
                win._apply_pscam_state({"state": "DISCONNECTED"})
                m_start.assert_not_called()
            self.assertFalse(win.is_insta_open_pending)
            self.assertTrue(win.isVisible())

            # 5. Driver not installed -> menu right away (the install button needs the user)
            win.hide()
            win._insta_open_pending = True
            win._insta_open_seen_device = False
            win._insta_open_started_at = time.monotonic()
            win._apply_pscam_state({"state": "NOT_INSTALLED"})
            self.assertFalse(win.is_insta_open_pending)
            self.assertTrue(win.isVisible())

            # 6. Webcam scan empty right after boot -> rescans while hidden; still empty past the grace -> menu
            win.hide()
            win.cfg["camera_mode"] = "webcam"
            win._insta_open_pending = True
            win._insta_open_seen_device = False
            win._insta_open_started_at = time.monotonic()
            with mock.patch.object(win, "_start_tracking") as m_start, mock.patch.object(win, "_update_pscam_status"):
                win._on_cameras_refreshed([])
                self.assertTrue(win.is_insta_open_pending)
                self.assertFalse(win.isVisible())
                win._insta_open_started_at = time.monotonic() - 10.0
                win._on_cameras_refreshed([])
                m_start.assert_not_called()
            self.assertFalse(win.is_insta_open_pending)
            self.assertTrue(win.isVisible())

            # 7. Phone mode -> never blocks waiting; immediately shows main UI with QR code
            win.hide()
            win.cfg["camera_mode"] = "phone_cam"
            win._insta_open_pending = True
            self.assertFalse(win._try_trigger_insta_open())
            self.assertFalse(win.is_insta_open_pending)
            self.assertTrue(win.isVisible())
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
