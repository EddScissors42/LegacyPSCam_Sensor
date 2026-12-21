"""
Skalitz Studio (tools/skalitz_studio.py), the local dev viewer: its depth map must be aligned to the primary
eye whatever its place in the stereo pair, use the app's stereo calibration, and never ship in the app build.
"""
from __future__ import annotations

import argparse
import importlib.util
import types
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _load_studio():
    spec = importlib.util.spec_from_file_location("skalitz_studio", ROOT / "tools" / "skalitz_studio.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


studio = _load_studio()


def _textured_scene(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((400, 720), np.uint8)
    for _ in range(900):
        center = (int(rng.integers(0, 720)), int(rng.integers(0, 400)))
        cv2.circle(img, center, int(rng.integers(6, 30)), int(rng.integers(0, 256)), -1)
    return img


class TestSkalitzStudioDepth(unittest.TestCase):
    def setUp(self):
        self.engine = studio.StereoDepthEngine()
        scene = _textured_scene()
        # The left camera of a pair sees the scene further right: x_left = x_right + 16 px (640 px frames)
        self.left_cam = scene[:, 0:640].copy()
        self.right_cam = scene[:, 16:656].copy()

    def test_disparity_is_right_with_the_primary_eye_on_either_side(self):
        for hq in (False, True):
            for primary, secondary, place in ((self.left_cam, self.right_cam, "left"),
                                              (self.right_cam, self.left_cam, "right")):
                with self.subTest(hq=hq, primary=place):
                    disp, _ms = studio.compute_disparity(primary, secondary, place, hq, self.engine)
                    valid = disp[disp > 0]
                    self.assertGreater(valid.size / disp.size, 0.9)
                    self.assertAlmostEqual(float(np.median(valid)), 32.0, delta=1.0)   # 16 px at 640 -> 32 at 1280

    def test_depth_map_lines_up_with_the_primary_image(self):
        rng = np.random.default_rng(7)
        patch = cv2.resize((rng.random((40, 30)) * 255).astype(np.uint8), (140, 180), interpolation=cv2.INTER_CUBIC)
        scene = _textured_scene()

        def view(bg_shift: int, box_shift: int) -> np.ndarray:
            img = np.roll(scene, -bg_shift, axis=1)[:, :640].copy()
            img[120:300, 380 - box_shift:520 - box_shift] = patch
            return img

        left, right = view(0, 0), view(16, 40)          # background 16 px, near box 40 px of disparity
        disp, _ms = studio.compute_disparity(right, left, "right", True, self.engine)   # primary = right camera
        box_center = ((380 - 40 + 70) / 640.0, 210 / 400.0)   # where the box is in the PRIMARY image
        self.assertAlmostEqual(studio.probe_patch(disp, *box_center)[0], 80.0, delta=2.0)
        self.assertAlmostEqual(studio.probe_patch(disp, 0.15, 0.5)[0], 32.0, delta=2.0)

    def test_uses_the_app_stereo_calibration(self):
        from skalitz.vision import stereo_matcher as sm

        self.assertAlmostEqual(studio.STEREO_FB, sm.NOMINAL_FOCAL_AT_1280 * sm.PS4_STEREO_BASELINE_M)
        d, z = studio.probe_patch(np.full((100, 160), 40.0, np.float32), 0.5, 0.5)
        self.assertEqual(d, 40.0)
        self.assertAlmostEqual(z, studio.STEREO_FB / (40.0 - studio.STEREO_D0_PX))
        self.assertIsNone(studio.probe_patch(np.zeros((100, 160), np.float32), 0.5, 0.5)[1])
        z_map = studio.disparity_to_z(np.array([[0.0, 40.0]], np.float32))
        self.assertEqual(float(z_map[0, 0]), 0.0)


class TestSkalitzStudioSetup(unittest.TestCase):
    def test_camera_comes_from_the_app_settings_unless_given(self):
        none = argparse.Namespace(mode=None, camera=None, eye=None, orientation=None)
        self.assertEqual(studio.resolve_source(none, {"camera_mode": "pscam", "camera_index": 1, "ps4_eye": "left",
                                                      "camera_orientation": 180}), ("pscam", 1, "left", 180))
        self.assertEqual(studio.resolve_source(none, {"camera_mode": "phone_cam", "webcam_index": 2}),
                         ("webcam", 2, "right", 0))
        given = argparse.Namespace(mode="webcam", camera=0, eye="right", orientation=0)
        self.assertEqual(studio.resolve_source(given, {"camera_mode": "pscam", "camera_index": 1}),
                         ("webcam", 0, "right", 0))

    def test_never_part_of_the_app_build(self):
        spec_text = (ROOT / "packaging" / "legacy_pscam_sensor.spec").read_text(encoding="utf-8")
        self.assertNotIn("skalitz_studio", spec_text)
        self.assertNotIn("Skalitz Studio", spec_text)
        for pkg in ("skalitz", "sensor", "ui", "pose_backends"):
            for py in (ROOT / pkg).rglob("*.py"):
                self.assertNotIn("skalitz_studio", py.read_text(encoding="utf-8", errors="ignore"), str(py))
        launcher = (ROOT / "Skalitz Studio.cmd").read_bytes()
        self.assertIn(b"tools\\skalitz_studio.py", launcher)
        self.assertIn(b"\r\n", launcher)   # cmd.exe needs CRLF

    def test_all_panels_render_with_a_stereo_pair(self):
        scene = _textured_scene()
        # The PS4 Camera's "right" eye is the LEFT camera of the pair (geometric_stereo_eye)
        primary_bgr = cv2.cvtColor(scene[:, 0:640].copy(), cv2.COLOR_GRAY2BGR)
        secondary_mono = scene[:, 16:656].copy()
        kj = [(0.01 * i, 0.0, 2.0, 0.9) for i in range(20)]
        pj = [(300 + 5 * i, 100 + 10 * i, 0.8) for i in range(20)]
        player = types.SimpleNamespace(slot_index=0, tracked=True, kinect_joints=kj, pixel_joints=pj,
                                       body_mask=np.full((240, 320), 255, np.uint8), calibration_tier="stereo")
        slot = types.SimpleNamespace(
            calibrator=types.SimpleNamespace(stereo_baseline_z=2.1, camera_pitch_deg=2.0),
            body_cache=types.SimpleNamespace(floor_y_norm=0.9, _bones={}),
        )

        class Tracker:
            slots = [slot]
            stereo_engine = types.SimpleNamespace(vertical_offset_px=0.0)
            cfg: dict = {}

            def process_frame_multi(self, frame, **_kw):
                return types.SimpleNamespace(primary_player=player)

            def recalibrate(self):
                pass

            def close(self):
                pass

        class Camera:
            measured_fps = 60.0

            def read_synced(self, only_new=False):
                return True, primary_bgr, secondary_mono, 60.0

            def set_orientation(self, _o):
                pass

            def release(self):
                pass

        app = studio.StudioApp("pscam", 1, eye="right", camera=Camera(), tracker=Tracker())
        canvas = app.step()
        self.assertEqual(canvas.shape, (800, 1280, 3))
        app.on_click(studio.PANEL_W + 290, 200)              # probe in the depth panel
        reading = app.probe_reading()
        self.assertAlmostEqual(reading["disp_1280"], 32.0, delta=1.0)
        self.assertAlmostEqual(reading["z_m"], studio.STEREO_FB / 32.0, delta=0.1)
        for key in "mrpo":
            self.assertTrue(app.on_key(ord(key)))
            app.render()
        self.assertFalse(app.on_key(ord("q")))
        app.close()


if __name__ == "__main__":
    unittest.main()
