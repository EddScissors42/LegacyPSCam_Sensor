"""`energy_scale`: shrinks the swing of shoulders, elbows, hips and knees (the eight articulations Legacy Lab's
energy reads), keeping bone lengths and the dancer's place. 1.0 leaves the skeleton untouched."""
import math
import unittest

import numpy as np

from skalitz.kinematics.energy_scale import LimbEnergyScaler
from tests.test_skeleton_estimator import _body, _joints, _wave


def _elbow(p, sh, el, wr):
    u, v = p[sh] - p[el], p[wr] - p[el]
    return math.acos(max(-1.0, min(1.0, float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))))


def _run(scale, motion, seconds=6.0, fps=30):
    sc = LimbEnergyScaler()
    out = []
    for i in range(int(seconds * fps)):
        res = sc.apply(_joints(motion(i / fps)), 1 / fps, scale)
        out.append(np.array([q[:3] for q in res]))
    return np.array(out)[fps:]


def _bent_wave(t):
    a = math.radians(70) * math.sin(2 * math.pi * 1.0 * t)
    fore = (math.sin(a), -math.cos(a) * .3 + .6, -.3)
    return _body(left=((-.3, -.9, -.1), fore))


class TestEnergyScale(unittest.TestCase):
    def test_one_leaves_the_skeleton_untouched(self):
        sc = LimbEnergyScaler()
        for i in range(10):
            j = _joints(_wave(i / 30))
            self.assertEqual(sc.apply(j, 1 / 30, 1.0), j)

    def test_articulation_speed_shrinks_with_the_scale(self):
        full, half = _run(1.0, _bent_wave), _run(0.7, _bent_wave)
        def speed(tr):
            return float(np.abs(np.diff([_elbow(p, 4, 5, 6) for p in tr])).mean())
        ratio = speed(half) / speed(full)
        self.assertGreater(ratio, .55)
        self.assertLess(ratio, .82)

    def test_bones_and_place_are_kept(self):
        full, scaled = _run(1.0, _bent_wave), _run(0.7, _bent_wave)
        for a, b in ((4, 5), (5, 6), (12, 13), (13, 14)):
            self.assertAlmostEqual(float(np.linalg.norm(scaled[-1, b] - scaled[-1, a])),
                                   float(np.linalg.norm(full[-1, b] - full[-1, a])), places=5)
        np.testing.assert_allclose(scaled[:, [0, 1, 2, 3, 4, 8, 12, 16, 20]], full[:, [0, 1, 2, 3, 4, 8, 12, 16, 20]])
        self.assertLess(float(np.abs(scaled[:, 6].mean(0) - full[:, 6].mean(0)).max()), .06, "average pose stays")

    def test_config_key_and_range(self):
        from sensor.config_manager import DEFAULT_CONFIG
        self.assertEqual(DEFAULT_CONFIG["energy_scale"], 1.0)



_G = 9.80665


def _hand(t):
    return np.array([0.2 * math.sin(2 * math.pi * .7 * t), 1.2 + .15 * math.sin(2 * math.pi * 1.5 * t),
                     2.5 + .1 * math.sin(2 * math.pi * 1.1 * t)])


def _hand_acc(t):
    return np.array([-.2 * (2 * math.pi * .7) ** 2 * math.sin(2 * math.pi * .7 * t),
                     -.15 * (2 * math.pi * 1.5) ** 2 * math.sin(2 * math.pi * 1.5 * t),
                     -.1 * (2 * math.pi * 1.1) ** 2 * math.sin(2 * math.pi * 1.1 * t)])


def _calibrate(gain, hand_idx=11, noise=.004, still=False, scale=1.0, seconds=30):
    """Phone in the hand (turning, 100 Hz, with gravity); camera at 30 Hz, 120 ms late, motion × gain."""
    from skalitz.kinematics.energy_scale import PhoneEnergyCalibrator
    rng = np.random.default_rng(3)
    cal, status = PhoneEnergyCalibrator(), None
    for k in range(seconds * 100):
        t = k / 100
        turn = .8 * math.sin(2 * math.pi * .9 * t)
        c, s_ = math.cos(turn), math.sin(turn)
        rot = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        a = (np.zeros(3) if still else _hand_acc(t)) + np.array([0, _G, 0])
        cal.feed_phone(t, rot.T @ a / _G + rng.normal(0, .01, 3))
        if k % 3 == 0:
            base = np.array([0.0, 1.2, 2.5])
            h = base if still else base + (_hand(t - .12) - base) * gain
            joints = [[.3, 1.0, 2.5, 1.0] for _ in range(25)]
            joints[hand_idx] = list(h + rng.normal(0, noise, 3)) + [1.0]
            cal.feed_body(t, joints)
        status = cal.update(t, scale) or status
    return status


class TestPhoneEnergyCalibrator(unittest.TestCase):
    def test_suggests_the_inverse_of_the_cameras_extra_motion(self):
        st = _calibrate(1.3)
        self.assertTrue(st["ready"])
        self.assertEqual(st["hand"], "right")
        self.assertAlmostEqual(st["suggested"], 1 / 1.3, delta=.05)

    def test_matching_motion_suggests_about_one_and_finds_the_left_hand(self):
        st = _calibrate(1.0, hand_idx=7)
        self.assertEqual(st["hand"], "left")
        self.assertGreater(st["suggested"], .93)

    def test_the_current_scale_is_taken_into_account(self):
        st = _calibrate(1.3 * .9, scale=.9)
        self.assertAlmostEqual(st["suggested"], 1 / 1.3, delta=.05)

    def test_standing_still_gives_no_suggestion(self):
        st = _calibrate(1.0, still=True)
        self.assertFalse(st["ready"])
        self.assertEqual(st["windows"], 0)


class TestEnergyScaleLive(unittest.TestCase):
    def test_slider_change_reaches_the_running_slots(self):
        from types import SimpleNamespace

        from sensor.tracking_session import _sync_energy_scale
        tracker = SimpleNamespace(slots=[SimpleNamespace(cfg={}), SimpleNamespace(cfg={})])
        cfg = {"energy_scale": .8}
        applied = _sync_energy_scale(cfg, tracker, None)
        self.assertEqual(applied, .8)
        self.assertEqual([s.cfg["energy_scale"] for s in tracker.slots], [.8, .8])
        cfg["energy_scale"] = .1
        self.assertEqual(_sync_energy_scale(cfg, tracker, applied), .3)
        self.assertEqual(tracker.slots[1].cfg["energy_scale"], .3)

    def test_experimental_slider_warns_below_040_and_applies_the_suggestion(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from ui.pages.experimental_page import ExperimentalPage
        seen = []
        page = ExperimentalPage(energy_scale=.8, on_energy_scale_changed=seen.append)
        self.assertEqual(page.slider_energy_scale.value(), 80)
        self.assertTrue(page.lbl_energy_warn.isHidden())
        page.slider_energy_scale.setValue(35)
        self.assertFalse(page.lbl_energy_warn.isHidden())
        self.assertEqual(seen[-1], .35)
        page.set_energy_calibration("Suggested Energy Scale: 0.72.", .72, "ok")
        self.assertFalse(page.btn_apply_energy.isHidden())
        page.btn_apply_energy.click()
        self.assertEqual(seen[-1], .72)
        self.assertTrue(page.lbl_energy_warn.isHidden())
        page.set_energy_scale(.5)
        self.assertEqual(seen[-1], .72, "programmatic set does not call back")
        page.deleteLater()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
