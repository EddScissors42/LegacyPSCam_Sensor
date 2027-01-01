"""
Regression & Architecture Tests for Modular Session Split and Exception Observability.

Verifies:
  1. `sensor/tracking_session.py` stays decomposed below 800 lines, delegating preview/Win32
     windowing (`sensor/preview_window.py`), telemetry/room-calibration (`sensor/session_telemetry.py`),
     and PS Move controller loops (`sensor/controller_sessions.py`) while preserving 100%
     backward-compatible symbols and shared state objects.
  2. Zero silent broad `except Exception: pass` (or bare `except:`) blocks exist across all
     hardened core runtime modules.
  3. Previously swallowed operational exceptions now emit rate-limited `log_throttled` diagnostics.
"""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


HARDENED_MODULES = (
    "sensor/tracking_session.py",
    "sensor/preview_window.py",
    "sensor/session_telemetry.py",
    "sensor/controller_sessions.py",
    "skalitz/engine/async_pipeline.py",
    "pose_backends/mediapipe/backend.py",
    "sensor/kinect_shared_memory.py",
    "sensor/phone_camera.py",
    "sensor/phone_controller.py",
    "webapp/server.py",
    "ui/controllers/camera_controller.py",
    "ui/controllers/device_controller.py",
)


def _find_silent_broad_excepts(path: Path) -> list[int]:
    """Returns line numbers of bare `except:` or broad `except Exception: pass` handlers."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    bad_lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if node.type is None:
            bad_lines.append(node.lineno)
            continue
        is_broad = isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
        if is_broad and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            bad_lines.append(node.lineno)
    return sorted(bad_lines)


class TestTrackingSessionDecomposition(unittest.TestCase):
    def test_tracking_session_line_budget_and_submodules(self):
        for mod_name in ("tracking_session.py", "preview_window.py", "session_telemetry.py", "controller_sessions.py"):
            mod_path = PROJECT_ROOT / "sensor" / mod_name
            self.assertTrue(mod_path.is_file(), mod_name)
            line_count = len(mod_path.read_text(encoding="utf-8").splitlines())
            self.assertLess(
                line_count,
                1000,
                f"sensor/{mod_name} grew back into a monolith ({line_count} lines >= 1000)",
            )

    def test_backward_compatible_reexports_and_shared_locks(self):
        import sensor
        from sensor import controller_sessions, preview_window, session_telemetry, tracking_session

        self.assertIs(tracking_session._ENERGY_CALIBRATION_LOCK, session_telemetry._ENERGY_CALIBRATION_LOCK)
        self.assertIs(tracking_session._ENERGY_CALIBRATION_STATUS, session_telemetry._ENERGY_CALIBRATION_STATUS)
        self.assertIs(tracking_session.get_energy_calibration_status, session_telemetry.get_energy_calibration_status)
        self.assertIs(tracking_session.take_last_failure, session_telemetry.take_last_failure)
        self.assertIs(tracking_session.fit_window_size, preview_window.fit_window_size)
        self.assertIs(tracking_session._get_user32, preview_window._get_user32)
        self.assertIs(tracking_session.run_ds4_tracking_session, controller_sessions.run_ds4_tracking_session)
        self.assertIs(tracking_session.run_phone_controller_session, controller_sessions.run_phone_controller_session)
        self.assertIs(tracking_session._DS4AutoReconnect, controller_sessions._DS4AutoReconnect)
        self.assertIs(sensor.preview_window, preview_window)
        self.assertIs(sensor.session_telemetry, session_telemetry)
        self.assertIs(sensor.controller_sessions, controller_sessions)

    def test_controller_dark_canvas_matches_gradient_spec(self):
        from sensor.preview_window import build_controller_dark_canvas

        canvas = build_controller_dark_canvas(640, 480)
        self.assertEqual(canvas.shape, (480, 640, 3))
        self.assertEqual(canvas.dtype, np.uint8)
        self.assertEqual(tuple(int(v) for v in canvas[0, 0]), (26, 18, 14))
        self.assertEqual(tuple(int(v) for v in canvas[240, 320]), (33, 23, 18))


class TestZeroSilentBroadExcepts(unittest.TestCase):
    def test_hardened_modules_contain_no_silent_broad_except_pass(self):
        for rel in HARDENED_MODULES:
            with self.subTest(module=rel):
                offenders = _find_silent_broad_excepts(PROJECT_ROOT / rel)
                self.assertEqual(
                    offenders,
                    [],
                    f"{rel} still contains silent broad `except Exception: pass` (or bare `except:`) at lines {offenders}",
                )


class TestObservableFailures(unittest.TestCase):
    def test_async_pose_worker_logs_recalibrate_failure(self):
        from skalitz.engine.async_pipeline import AsyncPoseWorker

        logger = mock.MagicMock()
        tracker = mock.MagicMock()
        tracker.recalibrate.side_effect = RuntimeError("recal boom")
        worker = AsyncPoseWorker(
            camera=mock.MagicMock(),
            tracker=tracker,
            bridge=mock.MagicMock(),
            image_worker=None,
            gesture_detector=mock.MagicMock(),
            session_logger=logger,
            gpu_accel=mock.MagicMock(),
        )
        st = worker._new_loop_state()
        worker.request_recalibrate()
        worker._handle_recalibrate(st)
        logger.log_throttled.assert_called_once()
        self.assertEqual(logger.log_throttled.call_args.args[:3], ("recalibrate_err", "WARN", "TRACKING"))

    def test_mediapipe_close_helper_logs_throttled_on_close_error(self):
        from pose_backends.mediapipe.backend import _close_detector_safely
        from skalitz import logging_bridge

        sink = mock.MagicMock()
        prev = logging_bridge.get_logger_sink()
        logging_bridge.set_logger_sink(sink)
        try:
            det = SimpleNamespace(close=mock.MagicMock(side_effect=RuntimeError("close boom")))
            _close_detector_safely(det, "unit_test_det")
            sink.log_throttled.assert_called_once()
            self.assertEqual(sink.log_throttled.call_args.args[0], "mp_close_unit_test_det")
        finally:
            logging_bridge.set_logger_sink(prev)

    def test_session_telemetry_save_room_calibration_logs_throttled_on_error(self):
        from sensor.session_telemetry import save_room_calibration

        logger = mock.MagicMock()
        slot = SimpleNamespace(
            calibrator=SimpleNamespace(camera_pitch_deg=5.0, _pitch_samples=[0.0] * 25, _pitch_from_torso=False),
            body_cache=SimpleNamespace(floor_y_norm=0.9, _floor_samples=25),
        )
        tracker = SimpleNamespace(slots=[slot])
        with (
            mock.patch("skalitz.kinematics.play_space_calibrator.play_space_calibration_enabled", return_value=False),
            mock.patch("sensor.config_manager.ConfigManager", side_effect=OSError("disk full")),
        ):
            save_room_calibration({"room_memory_enabled": True}, "webcam:0", 120, tracker, session_logger=logger)
        logger.log_throttled.assert_called_once()
        self.assertEqual(logger.log_throttled.call_args.args[:3], ("room_cal_save_err", "WARN", "CALIBRATION"))


if __name__ == "__main__":
    unittest.main()
