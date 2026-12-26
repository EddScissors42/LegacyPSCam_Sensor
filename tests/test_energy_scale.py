"""`energy_scale`: shrinks the swing of shoulders, elbows, hips and knees (the eight articulations Legacy Lab's
energy reads), keeping bone lengths and the dancer's place. 1.0 leaves the skeleton untouched."""
import math
import unittest

import numpy as np

from skalitz.kinematics.energy_scale import FAST_KEEP, LimbEnergyScaler, adaptive_energy_scale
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


def _bent_wave(t, hz=1.0, deg=70):
    a = math.radians(deg) * math.sin(2 * math.pi * hz * t)
    fore = (math.sin(a), -math.cos(a) * .3 + .6, -.3)
    return _body(left=((-.3, -.9, -.1), fore))


def _slow_wave(t):
    return _bent_wave(t, hz=0.8, deg=25)      # hand ~0.3 m/s: a light move


def _fast_wave(t):
    return _bent_wave(t, hz=2.0, deg=80)      # hand well above 2 m/s: a strong move


class TestEnergyScale(unittest.TestCase):
    def test_one_leaves_the_skeleton_untouched(self):
        sc = LimbEnergyScaler()
        for i in range(10):
            j = _joints(_wave(i / 30))
            self.assertEqual(sc.apply(j, 1 / 30, 1.0), j)

    @staticmethod
    def _elbow_speed_ratio(scale, motion):
        def speed(tr):
            return float(np.abs(np.diff([_elbow(p, 4, 5, 6) for p in tr])).mean())
        return speed(_run(scale, motion)) / speed(_run(1.0, motion))

    def test_light_moves_shrink_by_the_scale(self):
        ratio = self._elbow_speed_ratio(0.5, _slow_wave)
        self.assertGreater(ratio, .38)
        self.assertLess(ratio, .62)

    def test_strong_moves_keep_most_of_their_swing(self):
        slow, fast = self._elbow_speed_ratio(0.5, _slow_wave), self._elbow_speed_ratio(0.5, _fast_wave)
        self.assertGreater(fast, slow + .15)
        self.assertGreater(fast, .7)

    def test_the_speed_curve(self):
        self.assertAlmostEqual(adaptive_energy_scale(0.3, .5), .5)
        self.assertAlmostEqual(adaptive_energy_scale(3.0, .5), 1 - .5 * FAST_KEEP)
        self.assertAlmostEqual(adaptive_energy_scale(2.5, 1.0), 1.0)
        mids = [adaptive_energy_scale(v, .5) for v in (0.6, 1.0, 1.4, 1.8, 2.0)]
        self.assertEqual(mids, sorted(mids))

    def test_bones_and_place_are_kept(self):
        full, scaled = _run(1.0, _bent_wave), _run(0.7, _bent_wave)
        for a, b in ((4, 5), (5, 6), (12, 13), (13, 14)):
            self.assertAlmostEqual(float(np.linalg.norm(scaled[-1, b] - scaled[-1, a])),
                                   float(np.linalg.norm(full[-1, b] - full[-1, a])), places=5)
        np.testing.assert_allclose(scaled[:, [0, 1, 2, 3, 4, 8, 12, 16, 20]], full[:, [0, 1, 2, 3, 4, 8, 12, 16, 20]])
        self.assertLess(float(np.abs(scaled[:, 6].mean(0) - full[:, 6].mean(0)).max()), .06, "average pose stays")

    def test_config_key_and_range(self):
        from sensor.config_manager import DEFAULT_CONFIG, ConfigManager
        self.assertEqual(DEFAULT_CONFIG["energy_scale"], 1.0)
        self.assertEqual(DEFAULT_CONFIG["energy_z_scale"], 1.0)
        self.assertEqual(DEFAULT_CONFIG["energy_deadzone_deg"], 0.0)
        sanitized = ConfigManager._sanitize_loaded_config({
            "energy_z_scale": 0.1,
            "energy_deadzone_deg": 25.0,
        })
        self.assertAlmostEqual(sanitized["energy_z_scale"], 0.30)
        self.assertAlmostEqual(sanitized["energy_deadzone_deg"], 12.0)

    def test_z_scale_trims_depth_swing_while_preserving_xy_amplitude_and_bones(self):
        def _depth_and_xy_wave(t):
            a = math.radians(45) * math.sin(2 * math.pi * 1.0 * t)
            fore = (0.35 * math.sin(a), -0.65, -0.25 + 0.65 * math.cos(2 * math.pi * 1.2 * t))
            return _body(left=((-.25, -.90, -.15), fore))

        sc_full, sc_z, sc_global = LimbEnergyScaler(), LimbEnergyScaler(), LimbEnergyScaler()
        tr_full, tr_z, tr_global = [], [], []
        for i in range(180):
            j = _joints(_depth_and_xy_wave(i / 30))
            tr_full.append(np.array([q[:3] for q in sc_full.apply(j, 1 / 30, 1.0)]))
            tr_z.append(np.array([q[:3] for q in sc_z.apply(j, 1 / 30, 1.0, z_scale=0.55)]))
            tr_global.append(np.array([q[:3] for q in sc_global.apply(j, 1 / 30, 0.55)]))
        tr_full = np.array(tr_full)[30:]
        tr_z = np.array(tr_z)[30:]
        tr_global = np.array(tr_global)[30:]

        z_spd_full = float(np.abs(np.diff(tr_full[:, 6, 2])).mean())
        z_spd_z = float(np.abs(np.diff(tr_z[:, 6, 2])).mean())
        xy_spd_full = float(np.linalg.norm(np.diff(tr_full[:, 6, :2], axis=0), axis=1).mean())
        xy_spd_z = float(np.linalg.norm(np.diff(tr_z[:, 6, :2], axis=0), axis=1).mean())
        xy_spd_global = float(np.linalg.norm(np.diff(tr_global[:, 6, :2], axis=0), axis=1).mean())

        self.assertLess(z_spd_z, 0.72 * z_spd_full, "z_scale must trim depth swing")
        self.assertGreater(xy_spd_z, 0.80 * xy_spd_full, "XY swing stays largely preserved")
        self.assertGreater(xy_spd_z, 1.25 * xy_spd_global, "z_scale preserves much more XY motion than global scale")
        # Exact bone lengths preserved
        self.assertAlmostEqual(
            float(np.linalg.norm(tr_z[-1, 6] - tr_z[-1, 5])),
            float(np.linalg.norm(tr_full[-1, 6] - tr_full[-1, 5])),
            places=5,
        )

    def test_angular_deadzone_suppresses_tremor_without_shrinking_real_waves(self):
        rng = np.random.default_rng(11)
        sc_raw, sc_dz = LimbEnergyScaler(), LimbEnergyScaler()
        dz_rad = math.radians(4.0)

        # 1) Small +/-1.5 deg frame-to-frame tremor while resting
        trem_raw, trem_dz = [], []
        for _ in range(150):
            ang = math.radians(1.5) * rng.normal()
            fore = (-0.2 + math.sin(ang), -0.95 * math.cos(ang), -0.1)
            j = _joints(_body(left=((-.2, -.95, -.1), fore)))
            trem_raw.append(np.array([q[:3] for q in sc_raw.apply(j, 1 / 30, 1.0)]))
            trem_dz.append(np.array([q[:3] for q in sc_dz.apply(j, 1 / 30, 1.0, deadzone_rad=dz_rad)]))
        trem_raw, trem_dz = np.array(trem_raw)[30:], np.array(trem_dz)[30:]
        spd_raw = float(np.abs(np.diff([_elbow(p, 4, 5, 6) for p in trem_raw])).mean())
        spd_dz = float(np.abs(np.diff([_elbow(p, 4, 5, 6) for p in trem_dz])).mean())
        self.assertLess(spd_dz, 0.55 * spd_raw, "Angular deadzone must suppress resting tremor")

        # 2) Real wide arm wave keeps >= 90% of its angular speed
        sc_w_raw, sc_w_dz = LimbEnergyScaler(), LimbEnergyScaler()
        w_raw, w_dz = [], []
        for i in range(180):
            j = _joints(_bent_wave(i / 30))
            w_raw.append(np.array([q[:3] for q in sc_w_raw.apply(j, 1 / 30, 1.0)]))
            w_dz.append(np.array([q[:3] for q in sc_w_dz.apply(j, 1 / 30, 1.0, deadzone_rad=dz_rad)]))
        w_raw, w_dz = np.array(w_raw)[30:], np.array(w_dz)[30:]
        w_spd_raw = float(np.abs(np.diff([_elbow(p, 4, 5, 6) for p in w_raw])).mean())
        w_spd_dz = float(np.abs(np.diff([_elbow(p, 4, 5, 6) for p in w_dz])).mean())
        self.assertGreater(w_spd_dz, 0.90 * w_spd_raw, "Real wide waves must keep full speed")
        self.assertAlmostEqual(
            float(np.linalg.norm(w_dz[-1, 6] - w_dz[-1, 5])),
            float(np.linalg.norm(w_raw[-1, 6] - w_raw[-1, 5])),
            places=5,
        )



_G = 9.80665


def _hand(t):
    return np.array([0.2 * math.sin(2 * math.pi * .7 * t), 1.2 + .15 * math.sin(2 * math.pi * 1.5 * t),
                     2.5 + .1 * math.sin(2 * math.pi * 1.1 * t)])


def _hand_acc(t):
    return np.array([-.2 * (2 * math.pi * .7) ** 2 * math.sin(2 * math.pi * .7 * t),
                     -.15 * (2 * math.pi * 1.5) ** 2 * math.sin(2 * math.pi * 1.5 * t),
                     -.1 * (2 * math.pi * 1.1) ** 2 * math.sin(2 * math.pi * 1.1 * t)])


_LAST_CAL = []


def _calibrate(gain, hand_idx=11, noise=.004, still=False, scale=1.0, seconds=30):
    """Phone in the hand (turning, 100 Hz, with gravity); camera at 30 Hz, 120 ms late, motion × gain."""
    from skalitz.kinematics.energy_scale import PhoneEnergyCalibrator
    rng = np.random.default_rng(3)
    cal, status = PhoneEnergyCalibrator(), None
    _LAST_CAL[:] = [cal]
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
    def test_suggests_the_scale_whose_curve_undoes_the_cameras_extra_motion(self):
        st = _calibrate(1.3)
        self.assertTrue(st["ready"])
        self.assertEqual(st["hand"], "right")
        v_in = float(np.median([v for v, _ in _LAST_CAL[0]._targets]))
        self.assertAlmostEqual(adaptive_energy_scale(v_in, st["suggested"]), 1 / 1.3, delta=.05)
        self.assertLess(st["suggested"], 1 / 1.3 + .01, "light-move scale at or below the matching scale")

    def test_matching_motion_suggests_about_one_and_finds_the_left_hand(self):
        st = _calibrate(1.0, hand_idx=7)
        self.assertEqual(st["hand"], "left")
        self.assertGreater(st["suggested"], .93)

    def test_the_fit_recovers_the_curve_from_mixed_light_and_strong_windows(self):
        from skalitz.kinematics.energy_scale import PhoneEnergyCalibrator
        cal = PhoneEnergyCalibrator()
        for v in (0.4, 0.5, 0.9, 1.3, 1.7, 2.1, 2.4, 3.0):
            cal._targets.append((v, adaptive_energy_scale(v, .52)))
        self.assertAlmostEqual(cal._fit_slow_scale(1.0), .52, delta=.011)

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


class TestLimbAngleTremorFilter(unittest.TestCase):
    """The angle filter steadies wobbling limb angles on calm moves and keeps fast swings and bone lengths."""

    @staticmethod
    def _elbow_path(motion, noise_deg, filt, seconds=8.0, fps=30, seed=5):
        from skalitz.kinematics.energy_scale import LimbAngleTremorFilter
        rng = np.random.default_rng(seed)
        f = LimbAngleTremorFilter()
        raw_path = 0.0
        prev_raw = None
        bones = []
        for i in range(int(seconds * fps)):
            j = [list(q) for q in _joints(motion(i / fps))]
            # wobble the left wrist around the elbow, mostly along depth (what the session showed)
            off = np.radians(noise_deg) * rng.normal(0, 1, 3) * np.array([0.5, 0.5, 1.0])
            el, wr = np.array(j[5][:3]), np.array(j[6][:3])
            fore = wr - el
            fore2 = fore + np.linalg.norm(fore) * off
            j[6][:3] = list(el + fore2 / np.linalg.norm(fore2) * np.linalg.norm(fore))
            o = f.apply([tuple(q) for q in j], 1 / fps) if filt else [tuple(q) for q in j]
            p = np.array([q[:3] for q in o])
            a = _elbow(p, 4, 5, 6)
            if i >= fps:
                raw_path += abs(a - prev_raw) if prev_raw is not None else 0.0
                bones.append(float(np.linalg.norm(p[6] - p[5])))
            prev_raw = a
        return raw_path, bones

    def test_calm_wobble_is_steadied(self):
        still = lambda t: _bent_wave(t, hz=0.3, deg=10)
        raw, _ = self._elbow_path(still, 4.0, False)
        filt, _ = self._elbow_path(still, 4.0, True)
        self.assertLess(filt, 0.7 * raw)

    def test_fast_swing_keeps_most_of_its_path(self):
        fast = lambda t: _bent_wave(t, hz=2.0, deg=80)
        raw, _ = self._elbow_path(fast, 0.0, False)
        filt, _ = self._elbow_path(fast, 0.0, True)
        self.assertGreater(filt, 0.8 * raw)

    def test_bone_lengths_and_torso_stay(self):
        from skalitz.kinematics.energy_scale import LimbAngleTremorFilter
        f = LimbAngleTremorFilter()
        for i in range(60):
            j = _joints(_bent_wave(i / 30))
            o = f.apply(j, 1 / 30)
            p, q = np.array([x[:3] for x in j]), np.array([x[:3] for x in o])
            for a, b in ((4, 5), (5, 6), (12, 13), (13, 14), (16, 17)):
                self.assertAlmostEqual(float(np.linalg.norm(q[b] - q[a])), float(np.linalg.norm(p[b] - p[a])), places=6)
            np.testing.assert_allclose(q[[0, 1, 2, 3, 4, 8, 12, 16, 20]], p[[0, 1, 2, 3, 4, 8, 12, 16, 20]])

    def test_config_key_defaults_off_and_slot_uses_it(self):
        from sensor.config_manager import DEFAULT_CONFIG
        self.assertIs(DEFAULT_CONFIG["limb_angle_filter_enabled"], False)
        import inspect
        from skalitz.engine import player_slot
        src = inspect.getsource(player_slot)
        self.assertIn("limb_angle_filter_enabled", src)
        self.assertLess(src.index("self.angle_filter.apply"), src.index("smoothed_kinect = self.energy_scaler.apply("))


class TestRootSwayFilter(unittest.TestCase):
    @staticmethod
    def _body(root):
        return [(root[0] + 0.05 * j, root[1] + 0.03 * j, root[2] - 0.01 * j, 1.0) for j in range(25)]

    def test_slow_sway_is_steadied_and_pose_kept(self):
        import random
        from skalitz.kinematics.energy_scale import RootSwayFilter

        f = RootSwayFilter()
        rnd = random.Random(1)
        raw_path = out_path = 0.0
        prev_raw = prev_out = None
        for k in range(300):
            root = (0.02 * math.sin(k * 0.9) + rnd.gauss(0, 0.004), 0.9, 2.5 + rnd.gauss(0, 0.006))
            body = self._body(root)
            out = f.apply(body, 1.0 / 30.0)
            for a, b in zip(body, out, strict=True):
                self.assertAlmostEqual(a[0] - body[0][0], b[0] - out[0][0], places=9)
                self.assertAlmostEqual(a[2] - body[0][2], b[2] - out[0][2], places=9)
            if prev_raw is not None:
                raw_path += math.dist(body[0][:3], prev_raw)
                out_path += math.dist(out[0][:3], prev_out)
            prev_raw, prev_out = body[0][:3], out[0][:3]
        self.assertLess(out_path, 0.6 * raw_path)

    def test_fast_step_follows(self):
        from skalitz.kinematics.energy_scale import RootSwayFilter

        f = RootSwayFilter()
        for _ in range(30):
            f.apply(self._body((0.0, 0.9, 2.5)), 1.0 / 30.0)
        out = None
        for k in range(1, 16):
            out = f.apply(self._body((min(0.5, 1.5 * k / 30.0), 0.9, 2.5)), 1.0 / 30.0)
        self.assertGreater(out[0][0], 0.42)

    def test_gap_restarts_and_config_defaults_on(self):
        from skalitz.kinematics.energy_scale import RootSwayFilter
        from sensor.config_manager import DEFAULT_CONFIG
        import inspect
        from skalitz.engine import player_slot

        f = RootSwayFilter()
        f.apply(self._body((0.0, 0.9, 2.5)), 1.0 / 30.0)
        out = f.apply(self._body((1.0, 0.9, 2.5)), 0.5)
        self.assertAlmostEqual(out[0][0], 1.0, places=9)
        self.assertIs(DEFAULT_CONFIG["root_sway_filter_enabled"], True)
        src = inspect.getsource(player_slot)
        self.assertLess(src.index("snapped = apply_camera_space_y_translation("), src.index("snapped = self.root_sway.apply("))
        self.assertLess(src.index("snapped = self.root_sway.apply("), src.rindex("body25 = build_durango_body25("))
