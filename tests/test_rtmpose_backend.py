"""
Experimental RTMPose backend (pose_backends/rtmpose/): layout mapping, graph cut, model download
safety, backend selection and the Experimental toggle. Runs without the model files; the one test
that runs the real networks is skipped when they are not downloaded.
"""
from __future__ import annotations

import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from pose_backends.rtmpose import model_manager as rm
from pose_backends.rtmpose import onnx_graph
from pose_backends.rtmpose.backend import halpe26_to_mediapipe33


def _halpe_t_pose() -> np.ndarray:
    """26 keypoints of a standing person facing the camera (pixels, score 0.9)."""
    pts = {
        0: (320, 100), 1: (330, 92), 2: (310, 92), 3: (342, 98), 4: (298, 98), 5: (370, 160), 6: (270, 160),
        7: (430, 160), 8: (210, 160), 9: (490, 160), 10: (150, 160), 11: (350, 300), 12: (290, 300),
        13: (352, 400), 14: (288, 400), 15: (354, 500), 16: (286, 500), 17: (320, 70), 18: (320, 150),
        19: (320, 300), 20: (366, 520), 21: (274, 520), 22: (372, 516), 23: (268, 516), 24: (350, 510), 25: (290, 510),
    }
    kp = np.zeros((26, 3), np.float32)
    for i, (x, y) in pts.items():
        kp[i] = (x, y, 0.9)
    return kp


class TestHalpeToMediaPipeLayout(unittest.TestCase):
    def test_direct_points_and_derived_points(self):
        kp = _halpe_t_pose()
        mp = halpe26_to_mediapipe33(kp)
        self.assertEqual(mp.shape, (33, 3))
        for mp_i, h_i in ((0, 0), (11, 5), (12, 6), (15, 9), (16, 10), (23, 11), (24, 12), (27, 15), (28, 16), (29, 24), (30, 25)):
            np.testing.assert_allclose(mp[mp_i], kp[h_i])
        # hand points continue the forearm, past the wrist
        self.assertGreater(mp[19, 0], kp[9, 0])   # left index beyond left wrist (arm points +x)
        self.assertLess(mp[20, 0], kp[10, 0])     # right index beyond right wrist (arm points -x)
        # foot index between the toes
        np.testing.assert_allclose(mp[31, :2], (kp[20, :2] + kp[22, :2]) / 2)
        self.assertTrue(np.all(mp[:, 2] > 0), "every point has a score")


class TestOnnxGraphCut(unittest.TestCase):
    @staticmethod
    def _node(name, ins, outs):
        ld = onnx_graph._ld
        return ld(1, b"".join(ld(1, i.encode()) for i in ins) + b"".join(ld(2, o.encode()) for o in outs)
                  + ld(3, name.encode()) + ld(4, b"Relu"))

    def test_keeps_only_what_the_new_outputs_need(self):
        ld = onnx_graph._ld
        graph = (self._node("A", ["x"], ["a"]) + self._node("B", ["a"], ["b"]) + self._node("C", ["b"], ["c"])
                 + ld(12, ld(1, b"c")))
        model = onnx_graph._enc_varint(1 << 3) + onnx_graph._enc_varint(8) + ld(7, graph)
        out, kept, total = onnx_graph.cut_graph(model, [("b", [1, "N", 4])])
        self.assertEqual((kept, total), (2, 3))
        g = next(v for f, _wt, v, _raw in onnx_graph._fields(out) if f == 7)
        names = [nv for f, _wt, v, _raw in onnx_graph._fields(g) if f == 1 for nf, _w, nv, _r in onnx_graph._fields(v) if nf == 3]
        outs = [v for f, _wt, v, _raw in onnx_graph._fields(g) if f == 12]
        self.assertEqual(names, [b"A", b"B"])
        self.assertEqual(len(outs), 1)
        self.assertIn(b"b", outs[0])
        self.assertEqual(out[:2], model[:2], "fields outside the graph are kept")


class TestModelDownloadSafety(unittest.TestCase):
    def test_only_the_openmmlab_host_is_used(self):
        with self.assertRaises(ValueError):
            rm._fetch("https://example.com/x.zip", None, 1.0)
        for spec in rm.MODELS.values():
            self.assertTrue(spec.url.startswith("https://download.openmmlab.com/"))

    def test_bad_archive_leaves_no_file(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("x/end2end.onnx", b"not a model")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(rm, "_fetch", return_value=buf.getvalue()):
            with self.assertRaises(ValueError):
                rm.download_models(models_dir=Path(d))
            self.assertEqual(list(Path(d).iterdir()), [])
            self.assertFalse(rm.models_ready(Path(d)))


class TestBackendSelection(unittest.TestCase):
    def test_config_accepts_only_known_backends(self):
        from sensor.config_manager import DEFAULT_CONFIG, ConfigManager

        self.assertEqual(DEFAULT_CONFIG["pose_backend"], "mediapipe")
        self.assertEqual(ConfigManager._sanitize_loaded_config({"pose_backend": "RTMPose"})["pose_backend"], "rtmpose")
        self.assertEqual(ConfigManager._sanitize_loaded_config({"pose_backend": "yolo"})["pose_backend"], "mediapipe")

    def test_falls_back_to_mediapipe_without_models(self):
        from pose_backends import create_pose_backend

        with mock.patch.object(rm, "models_ready", return_value=False):
            be = create_pose_backend({"pose_backend": "rtmpose"})
        try:
            self.assertEqual(type(be).__name__, "MediaPipePoseBackend")
        finally:
            be.close()

    def test_opencv_gets_the_pose_thread_share_only_for_rtmpose(self):
        from skalitz.engine.async_pipeline import compute_optimal_opencv_threads as f

        self.assertEqual([f(4), f(6), f(12)], [2, 3, 4])
        self.assertEqual([f(4, pose_on_opencv=True), f(6, pose_on_opencv=True), f(12, pose_on_opencv=True), f(32, pose_on_opencv=True)], [3, 4, 8, 8])

    @unittest.skipUnless(rm.models_ready(), "RTMPose models not downloaded")
    def test_real_networks_follow_a_person(self):
        import cv2

        from pose_backends.rtmpose.backend import RTMPosePoseBackend

        be = RTMPosePoseBackend()
        try:
            blank = np.zeros((360, 480, 3), np.uint8)
            for i in range(3):
                self.assertEqual(be.detect_video(blank, i + 1), [])
            be._det_future and be._det_future.result(timeout=30)
            self.assertTrue(cv2.getNumThreads() > 0)
        finally:
            be.close()


class TestExperimentalToggle(unittest.TestCase):
    def test_switch_saves_the_backend_and_starts_the_model_check(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        import ui

        app = QApplication.instance() or QApplication([])
        win = ui.LegacySensorQtGUI(auto_discover=False)
        try:
            exp = win.experimental_page
            self.assertTrue(hasattr(exp, "chk_rtmpose"))
            self.assertIs(exp.chk_rtmpose.isChecked(), win.cfg.get("pose_backend") == "rtmpose")
            with mock.patch.object(win, "_refresh_rtmpose_status_async") as refresh:
                exp.chk_rtmpose.setChecked(True)
                self.assertEqual(win.cfg["pose_backend"], "rtmpose")
                refresh.assert_called_with(download=True)
                exp.chk_rtmpose.setChecked(False)
                self.assertEqual(win.cfg["pose_backend"], "mediapipe")
            exp.set_rtmpose_status("ok", "RTMPose ready")
            self.assertEqual(exp.lbl_rtmpose_status.text(), "RTMPose ready")
        finally:
            win.controller.cleanup()
            win.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
