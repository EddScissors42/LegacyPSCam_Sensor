"""
Skalitz Studio (tools/skalitz_studio.py), the local dev viewer: its depth map must be aligned to the primary
eye whatever its place in the stereo pair, use the app's stereo calibration, and never ship in the app build.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import threading
import time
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
        scene = _textured_scene()
        # The left camera of a pair sees the scene further right: x_left = x_right + 16 px (640 px frames)
        self.left_cam = scene[:, 0:640].copy()
        self.right_cam = scene[:, 16:656].copy()

    def test_disparity_is_right_with_the_primary_eye_on_either_side(self):
        for hq in (False, True):
            for primary, secondary, place in ((self.left_cam, self.right_cam, "left"),
                                              (self.right_cam, self.left_cam, "right")):
                with self.subTest(hq=hq, primary=place):
                    disp, _ms = studio.compute_disparity(primary, secondary, place, hq)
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
        disp, _ms = studio.compute_disparity(right, left, "right", True)   # primary = right camera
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
        none = argparse.Namespace(camera=None, eye=None, orientation=None)
        self.assertEqual(studio.resolve_source(none, {"camera_mode": "pscam", "camera_index": 1, "ps4_eye": "left",
                                                      "camera_orientation": 180}), ("pscam", 1, "left", 180))
        # Always resolves to PS4 Camera even if the main app is currently set to webcam or phone_cam
        self.assertEqual(studio.resolve_source(none, {"camera_mode": "phone_cam", "webcam_index": 2, "camera_index": 1}),
                         ("pscam", 1, "right", 0))
        self.assertEqual(studio.resolve_source(none, {"camera_mode": "webcam", "webcam_index": 0}),
                         ("pscam", 0, "right", 0))
        given = argparse.Namespace(camera=1, eye="left", orientation=90)
        self.assertEqual(studio.resolve_source(given, {"camera_mode": "pscam", "camera_index": 0}),
                         ("pscam", 1, "left", 90))
        with self.assertRaises(ValueError):
            studio.StudioApp("webcam", 0)

    def test_never_part_of_the_app_build(self):
        spec_text = (ROOT / "packaging" / "legacy_pscam_sensor.spec").read_text(encoding="utf-8")
        self.assertNotIn("skalitz_studio", spec_text)
        self.assertNotIn("Skalitz Studio", spec_text)
        for pkg in ("skalitz", "sensor", "ui", "pose_backends"):
            for py in (ROOT / pkg).rglob("*.py"):
                self.assertNotIn("skalitz_studio", py.read_text(encoding="utf-8", errors="ignore"), str(py))
        self.assertNotIn("SkalitzStudio", spec_text)

    def test_launcher_exe_opens_the_studio_without_a_console(self):
        exe = (ROOT / "SkalitzStudio.exe").read_bytes()
        self.assertEqual(exe[:2], b"MZ")                       # a Windows executable
        pe = int.from_bytes(exe[0x3C:0x40], "little")
        self.assertEqual(exe[pe:pe + 4], b"PE\0\0")
        optional = pe + 24
        self.assertEqual(int.from_bytes(exe[optional + 68:optional + 70], "little"), 2)   # GUI subsystem
        source = (ROOT / "tools" / "skalitz_studio_launcher.cs").read_text(encoding="utf-8")
        self.assertIn('Path.Combine(baseDir, "tools", "skalitz_studio.py")', source)
        self.assertIn("WindowsApps", source)                   # skips the Microsoft Store python alias
        self.assertTrue((ROOT / "tools" / "build_studio_launcher.py").exists())
        self.assertFalse((ROOT / "Skalitz Studio.cmd").exists())
        from sensor.kinect_emulator import KinectEmulatorDaemon
        self.assertFalse(KinectEmulatorDaemon.is_target_process_name("SkalitzStudio.exe"))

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
        self.assertEqual(canvas.shape, (studio.TAB_H + 800, 1280, 3))
        app.on_click(studio.PANEL_W + 290, studio.TAB_H + 200)   # probe in the depth panel of the overview
        reading = app.probe_reading()
        self.assertAlmostEqual(reading["disp_1280"], 32.0, delta=1.0)
        self.assertAlmostEqual(reading["z_m"], studio.STEREO_FB / 32.0, delta=0.1)
        for tab_key in "123456":                               # every tab renders full size
            app.on_key(ord(tab_key))
            self.assertEqual(app.render().shape, (studio.TAB_H + 800, 1280, 3))
        for key in "mrpotaTw":
            self.assertTrue(app.on_key(ord(key)))
            app.render()
        self.assertFalse(app.on_key(ord("q")))
        app.close()

    def _app_with_pair(self):
        scene = _textured_scene()

        class Camera:
            measured_fps = 60.0

            def read_synced(self, only_new=False):
                return True, cv2.cvtColor(scene[:, 0:640].copy(), cv2.COLOR_GRAY2BGR), scene[:, 16:656].copy(), 60.0

            def set_orientation(self, _o):
                pass

            def release(self):
                pass

        slot = types.SimpleNamespace(calibrator=types.SimpleNamespace(stereo_baseline_z=None, camera_pitch_deg=0.0),
                                     body_cache=types.SimpleNamespace(floor_y_norm=None, _bones={}))
        tracker = types.SimpleNamespace(
            slots=[slot], stereo_engine=types.SimpleNamespace(vertical_offset_px=0.0), cfg={},
            process_frame_multi=lambda frame, **_kw: types.SimpleNamespace(primary_player=None),
            recalibrate=lambda: None, close=lambda: None,
        )
        return studio.StudioApp("pscam", 1, eye="right", camera=Camera(), tracker=tracker)

    def test_tabs_switch_by_click_and_keys(self):
        app = self._app_with_pair()
        app.step()
        tab_w = studio.CANVAS_W // len(studio.TABS)
        app.on_mouse(cv2.EVENT_LBUTTONDOWN, 3 * tab_w + 10, 10)
        self.assertEqual(app.tab, "3d")
        app.on_key(9)                                          # Tab cycles
        self.assertEqual(app.tab, "radar")
        app.on_key(ord("1"))
        self.assertEqual(app.tab, "overview")
        app.close()

    def test_3d_view_turns_and_zooms_with_the_mouse(self):
        app = self._app_with_pair()
        app.on_key(ord("4"))
        app.step()
        yaw0, pitch0, dist0 = app.view3d.yaw, app.view3d.pitch, app.view3d.dist
        y = studio.TAB_H + 300
        app.on_mouse(cv2.EVENT_LBUTTONDOWN, 600, y)
        app.on_mouse(cv2.EVENT_MOUSEMOVE, 700, y + 40, cv2.EVENT_FLAG_LBUTTON)
        app.on_mouse(cv2.EVENT_LBUTTONUP, 700, y + 40)
        self.assertNotAlmostEqual(app.view3d.yaw, yaw0)
        self.assertGreater(app.view3d.pitch, pitch0)
        self.assertIsNone(app.probe)                          # dragging in 3D never places a probe
        target0 = app.view3d.target.copy()
        app.on_mouse(cv2.EVENT_RBUTTONDOWN, 600, y)
        app.on_mouse(cv2.EVENT_MOUSEMOVE, 650, y, cv2.EVENT_FLAG_RBUTTON)
        app.on_mouse(cv2.EVENT_RBUTTONUP, 650, y)
        self.assertGreater(float(np.linalg.norm(app.view3d.target - target0)), 0.0)
        app.view3d.zoom(2)
        self.assertLess(app.view3d.dist, dist0)
        app.on_mouse(cv2.EVENT_LBUTTONDBLCLK, 600, y)
        self.assertEqual((app.view3d.yaw, app.view3d.pitch, app.view3d.dist), studio.OrbitView.HOME[:3])
        app.close()

    def test_point_cloud_sits_where_the_depth_says_and_memory_fills_holes(self):
        app = self._app_with_pair()
        app.step()
        self.assertEqual(app.point_cloud()[0].shape[0], 0)     # one frame is not enough to trust the room
        for _ in range(studio.DepthStabilizer.MIN_HITS):
            app.step()
        pts, cols, is_person = app.point_cloud()
        self.assertGreater(pts.shape[0], 0.85 * app.z_live.size)
        self.assertLessEqual(int(cols.max()), studio.ROOM_MAX_GRAY)   # the room stays mid-grey
        self.assertEqual(cols.shape, (pts.shape[0], 3))
        self.assertFalse(is_person.any())                      # nobody tracked: no highlighted points
        self.assertTrue(np.all(cols[:, 0] == cols[:, 1]) and np.all(cols[:, 1] == cols[:, 2]))   # black and white
        np.testing.assert_allclose(np.median(pts[:, 2]), studio.STEREO_FB / 32.0, rtol=0.03)
        # Unprojection matches the probe: the frame centre is straight ahead
        x, y, z = studio.unproject(0.5, 0.5, 2.0, 0.625, studio.NOMINAL_FOCAL_AT_1280)
        self.assertEqual((x, y, z), (0.0, 0.0, 2.0))
        x, _y, _z = studio.unproject(0.0, 0.5, 2.0, 0.625, studio.NOMINAL_FOCAL_AT_1280)
        self.assertGreater(x, 0.0)                             # left of the raw image = +X (Kinect)
        # A frame with no depth keeps showing what was seen before (memory), dimmed
        app.valid_live = np.zeros_like(app.valid_live)
        mem_pts, mem_cols, _ = app.point_cloud()
        self.assertEqual(mem_pts.shape[0], pts.shape[0])
        self.assertLess(int(mem_cols.max()), int(cols.max()))
        app.on_key(ord("a"))                                   # memory off -> nothing
        self.assertEqual(app.point_cloud()[0].shape[0], 0)
        app.close()

    def test_person_is_bright_white_and_never_learned_into_the_room(self):
        scene = _textured_scene()
        rng = np.random.default_rng(11)
        body_tex = cv2.resize((rng.random((45, 20)) * 255).astype(np.uint8), (120, 260), interpolation=cv2.INTER_CUBIC)

        def eye(bg_shift: int, body_shift: int) -> np.ndarray:
            img = np.roll(scene, -bg_shift, axis=1)[:, :640].copy()
            img[80:340, 260 - body_shift:380 - body_shift] = body_tex
            return img

        # Primary ("right" eye) = left camera of the pair. Wall 16 px of disparity (640 scale), person 40 px.
        primary, secondary = eye(0, 0), eye(16, 40)
        # Tracker silhouette deliberately too wide: it also covers wall on both sides of the body
        mask = np.zeros((240, 320), np.uint8)
        mask[int(80 * 0.6):int(340 * 0.6), 100:220] = 255
        player = types.SimpleNamespace(slot_index=0, tracked=True, kinect_joints=[(0, 0, 1.6, 0.9)] * 20,
                                       pixel_joints=[(320, 200, 0.9)] * 20, body_mask=mask, calibration_tier="stereo")
        app = self._app_with_pair()
        app.tracker.process_frame_multi = lambda frame, **_kw: types.SimpleNamespace(primary_player=player)
        app.camera.read_synced = lambda only_new=False: (True, cv2.cvtColor(primary, cv2.COLOR_GRAY2BGR), secondary,
                                                         60.0)
        self.assertTrue(app.hq)                                # HQ depth by default
        for _ in range(studio.DepthStabilizer.MIN_HITS + 1):
            app.step()
        pts, cols, is_person = app.point_cloud()
        self.assertGreater(int(is_person.sum()), 300)
        person_z = np.median(pts[is_person, 2])
        self.assertAlmostEqual(person_z, studio.STEREO_FB / 80.0, delta=0.05)            # 40 px at 640 = 80 at 1280
        self.assertTrue(np.all(np.abs(pts[is_person, 2] - person_z) < studio.PERSON_DEPTH_BAND_M))  # no wall in it
        person_cols = cols[is_person]
        self.assertTrue(np.all(person_cols >= 215))                                         # near pure white
        self.assertTrue(np.all(person_cols[:, 0] == person_cols[:, 2]))                     # and no colour
        room = ~is_person
        self.assertGreater(int(room.sum()), 1000)
        self.assertTrue(np.all(cols[room, 0] == cols[room, 2]))                             # room stays grey
        self.assertLessEqual(int(cols[room].max()), studio.ROOM_MAX_GRAY)                   # darker than the person
        # The room learns the room only: where the person stood stays unknown
        self.assertTrue(np.all(app.room.hits[app.person_mask(app.z_live, app.valid_live)] == 0))
        app.close()

    def test_person_mask_from_the_skeleton_when_there_is_no_silhouette(self):
        app = self._app_with_pair()
        app.step()
        pj = [(320, 120 + 10 * i, 0.9) for i in range(20)]
        app.player = types.SimpleNamespace(slot_index=0, tracked=True, kinect_joints=[(0, 0, 2.0, 0.9)] * 20,
                                           pixel_joints=pj, body_mask=None, calibration_tier="none")
        z = app.z_live
        self.assertEqual(z.shape[1], studio.CLOUD_GRID_W)
        m = app.person_mask(z, z > 0)
        self.assertGreater(int(m.sum()), 100)
        cols = np.nonzero(m.any(axis=0))[0]
        self.assertTrue(140 <= cols.min() and cols.max() <= 180)   # around x = 320 / 640 * 320 = 160
        app.close()

    def test_stabilizer_hides_flicker_and_follows_real_changes(self):
        stab = studio.DepthStabilizer()
        z = np.full((10, 10), 2.0, np.float32)
        lum = np.full((10, 10), 100, np.uint8)
        valid = np.ones((10, 10), bool)
        none = np.zeros((10, 10), bool)
        rng = np.random.default_rng(0)
        for _ in range(stab.MIN_HITS):
            stab.update(z, valid, lum, none)
        self.assertTrue(stab.stable().all())
        # A pixel that jumps around every frame (SGBM noise) never becomes stable
        for _ in range(12):
            noisy = z.copy()
            noisy[0, 0] = rng.uniform(0.5, 5.0)
            stab.update(noisy, valid, lum, none)
        self.assertFalse(stab.stable()[0, 0])
        self.assertTrue(stab.stable()[5, 5])
        np.testing.assert_allclose(stab.z[5, 5], 2.0, atol=1e-5)
        # The room really changes (a chair moved closer): after a few frames the new depth wins
        moved = z.copy()
        moved[5, 5] = 1.2
        for _ in range(30):
            stab.update(moved, valid, lum, none)
        self.assertTrue(stab.stable()[5, 5])
        np.testing.assert_allclose(stab.z[5, 5], 1.2, atol=1e-5)
        # Excluded pixels (the person) are never learned
        stab.reset()
        stab.update(z, valid, lum, valid)
        self.assertFalse((stab.hits > 0).any())

    def test_flying_pixels_between_body_and_wall_are_dropped(self):
        z = np.full((40, 40), 3.0, np.float32)
        z[:, :20] = 1.5                                         # a body edge in front of the wall
        z[10, 20] = 2.2                                         # an edge pixel blending the two depths
        valid = np.ones_like(z, bool)
        kept = studio.clean_depth(z, valid)
        self.assertFalse(kept[10, 20])
        self.assertTrue(kept[10, 5] and kept[10, 35])           # flat parts stay
        self.assertGreater(kept.mean(), 0.85)

    def test_threaded_flow_and_queued_actions(self):
        app = self._app_with_pair()
        got = app.read_camera()
        self.assertIsNotNone(got)
        res = app.compute(*got)
        self.assertIsNone(app.frame)                            # nothing shown changes until commit
        app.commit(got[0], got[1], res)
        self.assertIsNotNone(app.disp)
        img = app.render_panel("3d", 800, 500)
        self.assertEqual(img.shape, (500, 800, 3))
        hq0 = app.hq
        app.queue(lambda: app.set_hq(not hq0))
        self.assertEqual(app.hq, hq0)                           # queued, runs on the worker between frames
        app.run_actions()
        self.assertEqual(app.hq, not hq0)
        labels = [k for k, _v in app.telemetry_items()]
        self.assertIn("Flat surfaces", labels)
        self.assertIn("Stereo depth", labels)
        self.assertIn("Stable room", labels)
        app.close()

    def test_qt_window_runs_the_studio_on_a_worker_thread(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import skalitz_studio_qt as sq
        finally:
            sys.path.remove(str(ROOT / "tools"))
        from PySide6.QtWidgets import QApplication

        qapp = QApplication.instance() or QApplication([])
        built = []

        def factory():
            app = self._app_with_pair()
            built.append(threading.current_thread().name)
            return app

        self.assertEqual([m for _label, m, _idx in sq.SOURCES], ["pscam"])
        win = sq.StudioWindow(sq.LogBuffer(), ("pscam", 1, "right", 0), app_factory=factory)
        win.resize(1200, 760)
        win.show()
        deadline = time.time() + 10
        while time.time() < deadline and (win.app is None or win.app.frame is None):
            qapp.processEvents()
            time.sleep(0.01)
        self.assertIsNotNone(win.app)
        self.assertEqual(built, ["SkalitzStudioWorker"])        # camera and tracker never on the Qt thread
        for mode in ("2d", "3d", "radar"):
            win.set_mode(mode)
            win._render_tick()
            w, h = win.view.image_size()
            self.assertGreater(w * h, 0, mode)
        win.set_mode("2d")
        win.stream_combo.setCurrentIndex(1)
        win.zoom_combo.setCurrentIndex(1 + sq.ZOOM_STEPS.index(2.0))
        win._render_tick()
        self.assertGreaterEqual(win.view.image_size()[0], 1280)
        win._info_tick()
        self.assertIn("Connected", win.status_label.text())
        worker = win.worker
        win.close()
        self.assertFalse(worker.thread.is_alive())
        self.assertEqual(worker.state, "stopped")

    def test_depth_is_averaged_down_for_the_scene(self):
        disp = np.zeros((4, 8), np.float32)
        disp[:2, :2] = [[10.0, 12.0], [0.0, 14.0]]            # 3 of 4 valid -> mean of the valid ones
        disp[:2, 2:4] = [[10.0, 0.0], [0.0, 0.0]]             # 1 of 4 valid -> no depth
        out = studio.reduce_disparity(disp, max_w=4)
        self.assertEqual(out.shape, (2, 4))
        self.assertAlmostEqual(float(out[0, 0]), 12.0)
        self.assertEqual(float(out[0, 1]), 0.0)
        self.assertIs(studio.reduce_disparity(out, max_w=4), out)

    @staticmethod
    def _plane_points(n, d, count, rng, noise=0.03, z_range=(1.5, 3.5)):
        n = np.asarray(n, float) / np.linalg.norm(n)
        z = rng.uniform(*z_range, count)
        x = rng.uniform(-1.2, 1.2, count) * z / 2.5
        y = (-d - n[0] * x - n[2] * z) / n[1] if abs(n[1]) > 0.5 else rng.uniform(-1.0, 1.0, count) * z / 2.5
        if abs(n[1]) <= 0.5:
            z = (-d - n[0] * x - n[1] * y) / n[2]
        pts = np.stack([x, y, z], axis=1)
        return pts + rng.normal(0.0, noise, pts.shape) * np.array([0.3, 0.3, 1.0])   # stereo error is mostly depth

    def test_room_planes_find_walls_and_floor_and_hold_still(self):
        rng = np.random.default_rng(5)
        wall = self._plane_points([0.0, 0.0, -1.0], 3.0, 4000, rng)          # wall 3 m ahead
        floor = self._plane_points([0.0, 1.0, 0.0], 0.8, 3000, rng)          # floor 0.8 m below the camera
        clutter = rng.uniform([-1, -0.7, 1.0], [1, 0.7, 2.8], (800, 3))
        planes = studio.RoomPlanes()
        planes.update(np.concatenate([wall, floor, clutter]))
        found = sorted(((round(abs(p.n[2]), 1), round(abs(p.n[1]), 1), round(p.d, 1)) for p in planes.planes))
        self.assertIn((1.0, 0.0, 3.0), found)
        self.assertIn((0.0, 1.0, 0.8), found)
        # Refits on fresh noise: a settled wall moves millimetres, not centimetres
        wall_pl = next(p for p in planes.planes if abs(p.n[2]) > 0.9)
        ds = []
        for _ in range(6 * studio.RoomPlanes.REFIT_EVERY):
            pts = np.concatenate([self._plane_points([0.0, 0.0, -1.0], 3.0, 4000, rng),
                                  self._plane_points([0.0, 1.0, 0.0], 0.8, 3000, rng), clutter])
            planes.update(pts)
            ds.append(wall_pl.d)
        self.assertIn(wall_pl, planes.planes)
        self.assertLess(max(ds) - min(ds), 0.01)
        # A "plane" through the camera is never a wall
        self.assertTrue(all(p.d >= studio.RoomPlanes.MIN_DISTANCE for p in planes.planes))

    def test_flat_wall_points_sit_exactly_on_the_plane(self):
        planes = studio.RoomPlanes()
        planes.planes = [studio._Plane(np.array([0.0, 0.0, -1.0]), 3.0, 1000)]
        hh, ww = 50, 80
        nx = (np.arange(ww) + 0.5) / ww
        ny = (np.arange(hh) + 0.5) / hh
        rays = np.stack(np.broadcast_arrays((0.5 - nx)[None, :] * 1.57, (0.5 - ny)[:, None] * 0.98,
                                            np.ones((hh, ww))), axis=2).astype(np.float32)
        rng = np.random.default_rng(1)
        z = (3.0 + rng.normal(0, 0.03, (hh, ww))).astype(np.float32)
        z[:, 60:] = 1.4                                               # a box in front of the wall: stays as it is
        known = np.ones((hh, ww), bool)
        known[20:24, 20:24] = False                                   # a small hole in the paint
        z[~known] = 0.0
        out, plane_id, filled = planes.snap(rays, z, known, ~known)
        self.assertTrue(np.allclose(out[:, :60], 3.0))                # the wall is exactly flat, hole filled
        self.assertTrue(filled[21, 21] and (plane_id[:, :60] == 0).all())
        self.assertTrue(np.all(out[:, 60:] == 1.4) and (plane_id[:, 60:] == -1).all())
        # Hysteresis: a point that drifts a little past the tolerance stays on its plane
        z2 = z.copy()
        z2[5, 5] = 3.0 + 1.5 * float(studio.RoomPlanes.tolerance(np.array([3.0]))[0])
        self.assertEqual(planes.snap(rays, z2, known, ~known)[1][5, 5], -1)
        self.assertEqual(planes.snap(rays, z2, known, ~known, prev=plane_id)[1][5, 5], 0)

    def test_studio_shows_a_steady_flat_wall(self):
        app = self._app_with_pair()                                   # textured wall at a fixed depth
        for _ in range(studio.DepthStabilizer.MIN_HITS + 2):
            app.step()
        self.assertGreaterEqual(len(app.planes.planes), 1)
        pts, _cols, _person = app.point_cloud()
        pl = app.planes.planes[0]
        self.assertLess(float(np.median(np.abs(pts @ pl.n + pl.d))), 1e-4)   # on the plane
        app.on_key(ord("w"))                                          # flat surfaces off: the raw stable depth
        self.assertFalse(app.flatten_planes)
        self.assertEqual(app.point_cloud()[0].shape[1], 3)
        app.close()

    def test_view_from_above_shows_far_floor_higher_and_ply_export(self):
        view = studio.OrbitView()
        view.yaw, view.pitch = 0.0, 0.5
        near_far = np.array([[0.0, -1.0, view.target[2] - 1.0], [0.0, -1.0, view.target[2] + 1.0]])
        _sx, sy, zc = view.project(near_far, 1280, 800)
        self.assertTrue(np.all(zc > 0))
        self.assertLess(sy[1], sy[0])                          # looking down: the far floor is higher on screen
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud.ply"
            studio.write_ply(path, np.array([[0.1, 0.2, 2.0]]), np.array([[10, 20, 30]], np.uint8))
            text = path.read_text(encoding="ascii")
        self.assertIn("element vertex 1", text)
        self.assertTrue(text.strip().endswith("0.1000 0.2000 2.0000 30 20 10"))   # BGR stored as RGB


if __name__ == "__main__":
    unittest.main()
