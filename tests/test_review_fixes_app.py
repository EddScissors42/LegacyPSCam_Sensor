"""Updater, settings, controllers and phone pages: defects found in the review of 2026-12-30."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from sensor.auto_updater import UPDATE_FAILURE_FILE, _relaunch_env, take_update_failure
from sensor.ds4_controller import DS4Controller
from sensor.lan_wss import WsOutbox
from sensor.phone_camera import PhoneCameraServer
from webapp.server import PhoneWebAppSlot

ROOT = Path(__file__).resolve().parents[1]


class TestUpdater(unittest.TestCase):
    def test_updated_app_starts_without_the_old_unpack_folder(self):
        with mock.patch.dict(os.environ, {"_PYI_APPLICATION_HOME_DIR": "x", "_PYI_PARENT_PROCESS_LEVEL": "1", "KEEP": "1"}):
            env = _relaunch_env()
        self.assertFalse([k for k in env if k.upper().startswith("_PYI_")])
        self.assertEqual((env["PYINSTALLER_RESET_ENVIRONMENT"], env["KEEP"]), ("1", "1"))

    def test_failure_is_told_once(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(take_update_failure(Path(d)), "")
            (Path(d) / UPDATE_FAILURE_FILE).write_bytes(b"\xef\xbb\xbffile in use\r\n")
            self.assertEqual(take_update_failure(Path(d)), "file in use")
            self.assertEqual(take_update_failure(Path(d)), "")


class TestSettings(unittest.TestCase):
    def test_new_install_gets_eco_mode_by_cpu(self):
        from sensor import config_manager as cm
        for cpus, eco in ((4, True), (12, False)):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(cm.os, "cpu_count", return_value=cpus), \
                    mock.patch.dict(os.environ, {"LEGACYPSCAM_DATA_DIR": d}):
                path = Path(cm.get_config_path())
                self.assertEqual(path.parent.resolve(), Path(d).resolve())
                self.assertIs(json.loads(path.read_text(encoding="utf-8"))["low_end_mode"], eco)


class TestDS4Scale(unittest.TestCase):
    def _feed(self, samples, **kw):
        scale, locked, rest, prev = 8192.0, False, [], None
        for mag, gyro in samples:
            scale, locked, prev = DS4Controller.update_imu_scale_calibration(
                mag, scale, locked, rest, prev, lock_sample_count=40, gyro_mag=gyro, **kw)
        return scale, locked

    def test_a_swing_does_not_lock_the_scale(self):
        self.assertFalse(self._feed([(15800.0, 9000.0)] * 400)[1])
        self.assertEqual(self._feed([(15800.0, 9000.0)] * 400 + [(8200.0, 20.0)] * 80), (8192.0, True))

    def test_a_steady_pull_far_from_every_scale_waits(self):
        self.assertFalse(self._feed([(11600.0, 20.0)] * 100)[1])
        self.assertTrue(self._feed([(11600.0, 20.0)] * 300)[1])


class TestFirewall(unittest.TestCase):
    def test_only_a_block_of_this_packaged_app_counts(self):
        exe = r"C:\Apps\LegacyPSCam.exe"
        rule = "v2.31|Action=Block|Active=TRUE|Dir=In|Protocol=6|App=" + exe + "|Name=LegacyPSCam|"
        with mock.patch("sensor.phone_camera.sys") as fake:
            fake.executable, fake.frozen = exe, True
            self.assertTrue(PhoneCameraServer._blocks_this_app(rule))
            self.assertFalse(PhoneCameraServer._blocks_this_app(rule.replace("Block", "Allow")))
            self.assertFalse(PhoneCameraServer._blocks_this_app(rule.replace("TRUE", "FALSE")))
            self.assertFalse(PhoneCameraServer._blocks_this_app(rule.replace("LegacyPSCam.exe", "Other.exe")))
            fake.frozen = False
            self.assertFalse(PhoneCameraServer._blocks_this_app(rule))


class TestPhones(unittest.TestCase):
    def test_a_phone_that_left_frees_the_game_and_then_the_slot(self):
        slot = PhoneWebAppSlot(0)
        slot.reserved, slot.client_id, slot.away_since = True, "a", 100.0
        slot.ll_client = link = mock.Mock()
        slot.expire(130.0)
        self.assertIs(slot.ll_client, link)
        slot.expire(161.0)
        link.stop.assert_called_once()
        self.assertTrue(slot.reserved)
        slot.expire(701.0)
        self.assertFalse(slot.reserved)

    def test_a_connected_phone_never_expires(self):
        slot = PhoneWebAppSlot(0)
        slot.reserved, slot.is_client_connected, slot.away_since = True, True, 0.0
        slot.expire(1e6)
        self.assertTrue(slot.reserved)

    def test_the_old_session_ends_when_the_outbox_changes_hands(self):
        box, old, new = WsOutbox(8), mock.Mock(), mock.Mock()
        box.claim(old)
        self.assertTrue(box.drain(old))
        box.claim(new)
        self.assertFalse(box.drain(old))

    def test_pages_know_every_final_close_code(self):
        for page in ("assets/webapp/phone_controller.html", "assets/webapp/mobile_webapp.html", "webapp/static/phone_webapp.html"):
            self.assertIn("4410", (ROOT / page).read_text(encoding="utf-8"), page)


if __name__ == "__main__":
    unittest.main()
