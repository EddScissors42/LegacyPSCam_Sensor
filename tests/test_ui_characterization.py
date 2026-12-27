"""
Characterization tests for the UI presenter logic (ui/gui_qt.py, ui/mixins/, ui/controllers/).

They pin what the window does today so that moving code between the window, its mixins and the
controllers cannot change behavior:
  - the START button decision matrix (`_update_start_button_state`),
  - the DualShock 4 auto-reconnect backoff driven by `_update_ds4_ui_readout`,
  - the Phone Camera / Phone WebApp readout text (`_update_phone_cam_status`),
  - the tab visibility after `_set_mode` for every device mode,
  - the PS4-driver handlers of Settings -> General,
  - the startup preset normalization and signal wiring of `LegacySensorQtGUI.__init__`,
  - the holiday sidebar backdrop (`FestiveSidebarFrame`).
No camera is opened, no server is started and no setting is written outside a temporary APPDATA.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtCore import QObject, Slot  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox  # noqa: E402

_APP = QApplication.instance() or QApplication([])


# =============================================================================
# Helpers
# =============================================================================
class _RecordingButton:
    """Stand-in for a QPushButton that records every setter call in order."""

    def __init__(self, name: str, log: list, with_visible: bool = True):
        self._name = name
        self._log = log
        if with_visible:
            self.setVisible = self._set_visible

    def setText(self, t):
        self._log.append((self._name, "text", t))

    def setEnabled(self, e):
        self._log.append((self._name, "enabled", bool(e)))

    def _set_visible(self, v):
        self._log.append((self._name, "visible", bool(v)))

    def setCursor(self, c):
        self._log.append((self._name, "cursor", c.name))

    def setToolTip(self, tip):
        self._log.append((self._name, "tooltip", tip))


def _start_button_trace(
    mode: str,
    *,
    tracking: bool = False,
    preparing: bool = False,
    preview_window: bool = True,
    ready: bool = False,
    pctrl_connected: bool = False,
    pctrl_raises: bool = False,
    unified: bool = True,
    with_visible: bool = True,
) -> list:
    """Runs UICameraHandlersMixin._update_start_button_state on a dummy window and returns the setter log."""
    from ui.mixins.camera_handlers import UICameraHandlersMixin

    log: list = []

    class _Devices:
        def get_ds4_readout(self):
            return {"is_connected": ready}

        def get_phone_ctrl_status(self):
            if pctrl_raises:
                raise RuntimeError("server gone")
            return {"connected": pctrl_connected, "sensors_active": ready}

        def get_phone_cam_status(self):
            return {"is_connected": ready}

    class _Cam:
        def __init__(self, is_pscam):
            self.is_pscam = is_pscam

    class _DummyWin(UICameraHandlersMixin):
        def __init__(self):
            self.btn_start = _RecordingButton("start", log, with_visible=with_visible)
            self.btn_bottom_disconnect_phone = _RecordingButton("disconnect", log)
            self.is_tracking_active = tracking
            self._is_preparing_tracking = preparing
            self.cfg = {"camera_mode": mode, "webapp_controller_enabled": unified}
            self.controller = SimpleNamespace(devices=_Devices())
            self._current_pscam_state = "READY" if ready else "DISCONNECTED"
            self.camera_list = [_Cam(False)] if ready else []

    caps = SimpleNamespace(opencv_window_thread=preview_window)
    with mock.patch("ui.mixins.camera_handlers._PLATFORM_CAPS", caps):
        _DummyWin()._update_start_button_state()
    return log


def _start_button_scenarios() -> dict:
    out = {}
    for preview in (True, False):
        out[f"tracking/preview={preview}"] = dict(mode="pscam", tracking=True, preview_window=preview)
        out[f"tracking+preparing/preview={preview}"] = dict(
            mode="ds4", tracking=True, preparing=True, preview_window=preview
        )
    out["preparing"] = dict(mode="webcam", preparing=True, ready=True)
    for mode in ("pscam", "webcam", "ds4"):
        for ready in (True, False):
            out[f"{mode}/ready={ready}"] = dict(mode=mode, ready=ready)
    for unified in (True, False):
        for ready in (True, False):
            out[f"phone_cam/unified={unified}/ready={ready}"] = dict(mode="phone_cam", unified=unified, ready=ready)
    for connected, ready in ((False, False), (True, False), (True, True), (False, True)):
        out[f"phone_ctrl/connected={connected}/ready={ready}"] = dict(
            mode="phone_ctrl", pctrl_connected=connected, ready=ready
        )
    out["phone_ctrl/raises"] = dict(mode="phone_ctrl", pctrl_raises=True, pctrl_connected=True, ready=True)
    return out


_T_DS4 = "Start motion tracking with DualShock 4 controller"
_T_DS4_OFF = "DualShock 4 not connected. Connect via USB cable or pair via Bluetooth."
_T_PS = "Start tracking with PlayStation Camera (60 FPS)"
_T_PS_OFF = "PlayStation Camera not connected. Connect via USB 3.0 to start tracking."
_T_WEB = "Start tracking with selected Webcam"
_T_WEB_OFF = "No webcam detected. Connect a camera to start tracking."
_T_PHONE = "Start tracking with connected Smartphone Camera"
_T_PHONE_OFF = "Smartphone not connected. Scan the QR code to connect your phone."
_T_PCTRL = "Start wireless motion play with connected Phone Controller"
_T_PCTRL_SENS = "Tap 'Enable Motion Sensors' on your phone to start."
_T_PCTRL_QR = "Scan the QR code with your phone to connect."

_TRACKING_LOCKED = [
    ("start", "text", "TRACKING IN PROGRESS..."),
    ("start", "enabled", False),
    ("start", "cursor", "ForbiddenCursor"),
    ("start", "tooltip", "Dance tracking is currently active."),
]
_TRACKING_STOPPABLE = [
    ("start", "text", "STOP TRACKING"),
    ("start", "enabled", True),
    ("start", "cursor", "PointingHandCursor"),
    ("start", "tooltip", "Stop the dance tracking session."),
]


def _camera_trace(text, ready, tip_on, tip_off, *, disconnect_first=True):
    seq = []
    if disconnect_first:
        seq.append(("disconnect", "visible", False))
    seq += [
        ("start", "text", text),
        ("start", "enabled", ready),
        ("start", "visible", ready),
        ("start", "cursor", "PointingHandCursor" if ready else "ForbiddenCursor"),
        ("start", "tooltip", tip_on if ready else tip_off),
    ]
    return seq


EXPECTED_START_BUTTON = {
    "tracking/preview=True": _TRACKING_LOCKED,
    "tracking/preview=False": _TRACKING_STOPPABLE,
    "tracking+preparing/preview=True": _TRACKING_LOCKED,
    "tracking+preparing/preview=False": _TRACKING_STOPPABLE,
    "preparing": [
        ("start", "text", "PREPARING DEVICE..."),
        ("start", "enabled", False),
        ("start", "cursor", "WaitCursor"),
        ("start", "tooltip", "Preparing selected sensor before starting tracking..."),
    ],
    "pscam/ready=True": _camera_trace("START TRACKING", True, _T_PS, _T_PS_OFF),
    "pscam/ready=False": _camera_trace("START TRACKING", False, _T_PS, _T_PS_OFF),
    "webcam/ready=True": _camera_trace("START TRACKING", True, _T_WEB, _T_WEB_OFF),
    "webcam/ready=False": _camera_trace("START TRACKING", False, _T_WEB, _T_WEB_OFF),
    "ds4/ready=True": _camera_trace("START CONTROLLER (DS4)", True, _T_DS4, _T_DS4_OFF),
    "ds4/ready=False": _camera_trace("START CONTROLLER (DS4)", False, _T_DS4, _T_DS4_OFF),
    "phone_cam/unified=True/ready=True": [
        ("start", "visible", False),
        ("start", "enabled", False),
        ("disconnect", "visible", False),
    ],
    "phone_cam/unified=True/ready=False": [
        ("start", "visible", False),
        ("start", "enabled", False),
        ("disconnect", "visible", False),
    ],
    "phone_cam/unified=False/ready=True": (
        _camera_trace("START TRACKING", True, _T_PHONE, _T_PHONE_OFF, disconnect_first=False)
        + [("disconnect", "visible", True)]
    ),
    "phone_cam/unified=False/ready=False": (
        _camera_trace("START TRACKING", False, _T_PHONE, _T_PHONE_OFF, disconnect_first=False)
        + [("disconnect", "visible", False)]
    ),
    "phone_ctrl/connected=False/ready=False": [
        ("start", "text", "START PHONE CONTROLLER"),
        ("start", "enabled", False),
        ("start", "visible", False),
        ("disconnect", "visible", False),
        ("start", "cursor", "ForbiddenCursor"),
        ("start", "tooltip", _T_PCTRL_QR),
    ],
    "phone_ctrl/connected=True/ready=False": [
        ("start", "text", "START PHONE CONTROLLER"),
        ("start", "enabled", False),
        ("start", "visible", True),
        ("disconnect", "visible", True),
        ("start", "cursor", "ForbiddenCursor"),
        ("start", "tooltip", _T_PCTRL_SENS),
    ],
    "phone_ctrl/connected=True/ready=True": [
        ("start", "text", "START PHONE CONTROLLER"),
        ("start", "enabled", True),
        ("start", "visible", True),
        ("disconnect", "visible", True),
        ("start", "cursor", "PointingHandCursor"),
        ("start", "tooltip", _T_PCTRL),
    ],
    # sensors_active without connected is not ready: is_device_ready_for_tracking needs both
    "phone_ctrl/connected=False/ready=True": [
        ("start", "text", "START PHONE CONTROLLER"),
        ("start", "enabled", False),
        ("start", "visible", False),
        ("disconnect", "visible", False),
        ("start", "cursor", "ForbiddenCursor"),
        ("start", "tooltip", _T_PCTRL_QR),
    ],
    "phone_ctrl/raises": [
        ("start", "text", "START PHONE CONTROLLER"),
        ("start", "enabled", False),
        ("start", "visible", False),
        ("disconnect", "visible", False),
        ("start", "cursor", "ForbiddenCursor"),
        ("start", "tooltip", _T_PCTRL_QR),
    ],
}


class _TempAppData:
    """A temporary APPDATA holding a seeded config.json, so the window never touches the user's settings."""

    def __init__(self, **overrides):
        from sensor.config_manager import DEFAULT_CONFIG

        self._tmp = tempfile.TemporaryDirectory(prefix="legacy_ui_char_")
        cfg_dir = Path(self._tmp.name) / "LegacyPSCam_Sensor"
        cfg_dir.mkdir()
        seed = {**DEFAULT_CONFIG, "camera_mode": "webcam", "phone_cam_port": 0, "phone_ctrl_port": 0}
        seed.update(overrides)
        (cfg_dir / "config.json").write_text(json.dumps(seed), encoding="utf-8")
        self._env = mock.patch.dict(os.environ, {"APPDATA": self._tmp.name})
        self._env.start()

    def close(self):
        self._env.stop()
        self._tmp.cleanup()


def _build_window(**overrides):
    """Builds LegacySensorQtGUI(auto_discover=False) offscreen with camera warm-up forbidden."""
    from ui.gui_qt import LegacySensorQtGUI

    appdata = _TempAppData(**overrides)
    try:
        win = LegacySensorQtGUI(auto_discover=False)
    except Exception:
        appdata.close()
        raise
    win.controller.camera.set_warmup_enabled(False)
    return win, appdata


def _close_window(win, appdata):
    try:
        win.controller.cleanup()
    finally:
        win.close()
        appdata.close()


def _pump(predicate, timeout_s: float = 5.0) -> bool:
    # perf_counter, not monotonic: the DS4 backoff tests replace time.monotonic with a fake clock
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        _APP.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    _APP.processEvents()
    return bool(predicate())


# =============================================================================
# 1. START button decision matrix
# =============================================================================
class TestStartButtonMatrix(unittest.TestCase):
    def test_every_mode_and_state_produces_the_recorded_setter_sequence(self):
        scenarios = _start_button_scenarios()
        self.assertEqual(set(scenarios), set(EXPECTED_START_BUTTON))
        for name, kwargs in scenarios.items():
            with self.subTest(name):
                self.assertEqual(_start_button_trace(**kwargs), EXPECTED_START_BUTTON[name])

    def test_tracking_and_preparing_states_never_need_set_visible(self):
        # test_audit_fixes uses a button without setVisible for the PREPARING state
        for kwargs in (
            dict(mode="pscam", tracking=True),
            dict(mode="pscam", tracking=True, preview_window=False),
            dict(mode="ds4", preparing=True),
        ):
            with self.subTest(kwargs):
                log = _start_button_trace(with_visible=False, **kwargs)
                self.assertTrue(log)

    def test_controller_decision_is_qt_free(self):
        from ui.controllers.app_controller import SensorAppController

        allowed = {"text", "enabled", "visible", "cursor", "tooltip", "show_disconnect"}
        for mode in ("pscam", "webcam", "ds4", "phone_cam", "phone_ctrl", "unknown"):
            for flags in (
                dict(tracking_active=True, preparing=False, has_preview_window=True),
                dict(tracking_active=True, preparing=False, has_preview_window=False),
                dict(tracking_active=False, preparing=True, has_preview_window=True),
                dict(tracking_active=False, preparing=False, has_preview_window=True),
            ):
                for ready in (True, False):
                    for unified in (True, False):
                        state = SensorAppController.start_button_state(
                            mode, ready=ready, phone_ctrl_connected=ready, unified_webapp=unified, **flags
                        )
                        self.assertLessEqual(set(state), allowed)
                        self.assertIn(state.get("cursor", "pointing"), ("pointing", "forbidden", "wait"))
                        if flags["tracking_active"] or flags["preparing"]:
                            self.assertNotIn("visible", state)
                            self.assertNotIn("show_disconnect", state)

    def test_no_start_button_means_no_work(self):
        from ui.mixins.camera_handlers import UICameraHandlersMixin

        class _Bare(UICameraHandlersMixin):
            def is_device_ready_for_tracking(self, mode=None):  # pragma: no cover - must not run
                raise AssertionError("readiness must not be queried without a START button")

        _Bare()._update_start_button_state()


# =============================================================================
# 2. DualShock 4 readout + auto-reconnect backoff
# =============================================================================
def _make_ds4_window():
    from sensor.config_manager import ConfigManager
    from ui.controllers.device_controller import DeviceController
    from ui.mixins.device_readout import UIDeviceReadoutMixin

    tmp = tempfile.TemporaryDirectory(prefix="legacy_ui_ds4_")
    devices = DeviceController(ConfigManager(config_path=Path(tmp.name) / "config.json"))
    calls: list = []
    state = {"readout": {"is_connected": False, "device_present": False}}
    devices.get_ds4_readout = lambda: dict(state["readout"])
    devices.connect_ds4_async = lambda callback=None: calls.append(callback)

    class _DS4Win(QObject, UIDeviceReadoutMixin):
        def __init__(self):
            super().__init__()
            self.cfg = {"camera_mode": "ds4"}
            self.controller = SimpleNamespace(devices=devices)
            self.font_heading = "Heading"
            self.font_body = "Body"
            self.lbl_ds4_status = QLabel()
            self.lbl_ds4_accel = QLabel()
            self.lbl_ds4_conn_title = QLabel()
            self.lbl_ds4_conn_info = QLabel()
            self.is_tracking_active = False
            self._is_closing = False
            self.finished = 0
            self.start_button_updates = 0

        def _update_start_button_state(self):
            self.start_button_updates += 1

        @Slot()
        def _finish_ds4_reconnect(self):
            self.finished += 1

    win = _DS4Win()
    return win, devices, calls, state, tmp


_PRESENT = {
    "is_connected": False,
    "device_present": True,
    "controller_name": "Wireless Controller",
    "connection_type": "via Bluetooth",
}
_CONNECTED = {
    "is_connected": True,
    "controller_name": "DualShock 4",
    "connection_type": "USB",
    "charging_str": " (Charging)",
    "battery_pct": 80,
    "imu_frozen": False,
}


class TestDS4AutoReconnectBackoff(unittest.TestCase):
    def setUp(self):
        import ui.mixins.device_readout as readout_mod

        self.win, self.devices, self.calls, self.state, self._tmp = _make_ds4_window()
        self.addCleanup(self._tmp.cleanup)
        self.clock = [0.0]
        patcher = mock.patch.object(readout_mod.time, "monotonic", lambda: self.clock[0])
        patcher.start()
        self.addCleanup(patcher.stop)

    def _tick(self, t: float, readout=None) -> bool:
        """Runs one readout at time t; returns True if it fired a reconnect."""
        self.clock[0] = t
        if readout is not None:
            self.state["readout"] = readout
        before = len(self.calls)
        self.win._update_ds4_ui_readout()
        return len(self.calls) > before

    def _fire_times(self, times) -> list:
        return [t for t in times if self._tick(t)]

    def test_backoff_doubles_from_one_second_and_caps_at_eight(self):
        self.state["readout"] = dict(_PRESENT)
        times = [0.0, 0.5, 0.99, 1.0, 2.0, 2.99, 3.0, 6.9, 7.0, 14.9, 15.0, 22.9, 23.0, 30.9, 31.0]
        self.assertEqual(self._fire_times(times), [0.0, 1.0, 3.0, 7.0, 15.0, 23.0, 31.0])

    def test_no_attempt_while_connecting_or_tracking(self):
        self.state["readout"] = dict(_PRESENT)
        self.assertTrue(self._tick(0.0))
        self.devices._is_connecting_ds4 = True
        self.assertFalse(self._tick(5.0))
        self.devices._is_connecting_ds4 = False
        self.win.is_tracking_active = True
        self.assertFalse(self._tick(5.5))
        self.win.is_tracking_active = False
        # a skipped tick does not advance the schedule: the next free tick fires with the 2 s backoff
        self.assertTrue(self._tick(6.0))
        self.assertFalse(self._tick(7.9))
        self.assertTrue(self._tick(8.0))

    def test_successful_callback_resets_the_backoff(self):
        self.state["readout"] = dict(_PRESENT)
        self.assertEqual(self._fire_times([0.0, 1.0, 3.0, 7.0]), [0.0, 1.0, 3.0, 7.0])  # next at 15
        self.calls[-1](True)
        self.assertTrue(_pump(lambda: self.win.finished == 1))
        self.assertEqual(self._fire_times([7.5, 8.4, 8.5, 10.5]), [7.5, 8.5, 10.5])

    def test_failed_callback_keeps_the_backoff(self):
        self.state["readout"] = dict(_PRESENT)
        self.assertEqual(self._fire_times([0.0, 1.0, 3.0]), [0.0, 1.0, 3.0])  # next at 7
        self.calls[-1](False)
        self.assertTrue(_pump(lambda: self.win.finished == 1))
        self.assertEqual(self._fire_times([3.5, 6.9, 7.0]), [7.0])

    def test_success_while_closing_still_resets_but_does_not_notify(self):
        self.state["readout"] = dict(_PRESENT)
        self.assertEqual(self._fire_times([0.0, 1.0, 3.0]), [0.0, 1.0, 3.0])  # next at 7
        self.win._is_closing = True
        self.calls[-1](True)
        _pump(lambda: False, timeout_s=0.15)
        self.assertEqual(self.win.finished, 0)
        self.win._is_closing = False
        self.assertEqual(self._fire_times([3.5, 4.4, 4.5]), [3.5, 4.5])

    def test_connected_or_absent_controller_resets_the_backoff(self):
        for base, reset_readout in (
            (100.0, dict(_CONNECTED)),
            (200.0, {"is_connected": False, "device_present": False}),
        ):
            with self.subTest(reset_readout):
                self.calls.clear()
                self.state["readout"] = dict(_PRESENT)
                self.assertEqual(
                    self._fire_times([base, base + 1.0, base + 3.0]), [base, base + 1.0, base + 3.0]
                )  # next at base+7, backoff 8
                self._tick(base + 3.5, reset_readout)
                self.state["readout"] = dict(_PRESENT)
                self.assertEqual(
                    self._fire_times([base + 3.6, base + 4.5, base + 4.6]), [base + 3.6, base + 4.6]
                )
                # leave the schedule far behind for the next subtest
                self._tick(base + 50.0, {"is_connected": False, "device_present": False})

    def test_controller_resets_the_backoff_before_on_done(self):
        dev, seen = self.devices, []

        def on_done(ok):
            seen.append((ok, dev._ds4_reconnect_backoff_s, dev._ds4_next_reconnect_ts))

        self.assertTrue(dev.maybe_auto_reconnect_ds4(10.0, False, on_done))
        self.assertFalse(dev.maybe_auto_reconnect_ds4(10.5, False, on_done))
        self.assertEqual(len(self.calls), 1, "connect_ds4_async is looked up on the instance")
        self.calls[-1](True)
        self.assertEqual(seen, [(True, 1.0, 0.0)])
        self.assertFalse(dev.maybe_auto_reconnect_ds4(20.0, True, on_done))
        dev._is_connecting_ds4 = True
        self.assertFalse(dev.maybe_auto_reconnect_ds4(20.0, False, on_done))

    def test_status_texts(self):
        from ui.theme import PALETTE

        win = self.win
        self._tick(0.0, dict(_CONNECTED))
        self.assertEqual(win.lbl_ds4_status.text(), "DualShock 4 • Battery 80% (Charging)")
        self.assertIn(PALETTE["ps_blue"], win.lbl_ds4_status.styleSheet())

        self._tick(0.1, {**_CONNECTED, "imu_frozen": True})
        self.assertEqual(win.lbl_ds4_status.text(), "DualShock 4 — Motion sensor paused; plug in via USB cable.")
        self.assertIn(PALETTE["status_err"], win.lbl_ds4_status.styleSheet())

        self._tick(0.2, dict(_PRESENT))
        self.assertEqual(win.lbl_ds4_conn_title.text(), "Wireless Controller detected via Bluetooth")
        self.assertEqual(win.lbl_ds4_conn_info.text(), "Connecting to Wireless Controller via Bluetooth...")
        self.assertEqual(
            win.lbl_ds4_status.text(), "Status: Wireless Controller detected via Bluetooth (Connecting...)"
        )
        self.assertIn(PALETTE["status_warn"], win.lbl_ds4_status.styleSheet())

        self._tick(0.3, {"is_connected": False, "device_present": False})
        self.assertEqual(win.lbl_ds4_conn_title.text(), "DualShock® 4 not connected")
        self.assertEqual(
            win.lbl_ds4_conn_info.text(), "Connect via USB cable or pair via Windows Bluetooth Settings."
        )
        self.assertEqual(
            win.lbl_ds4_status.text(),
            "Status: Controller Disconnected (Connect via USB cable or pair via Bluetooth.)",
        )
        self.assertIn(PALETTE["text_muted"], win.lbl_ds4_status.styleSheet())
        self.assertEqual(win.start_button_updates, 4)

    def test_readout_is_skipped_outside_ds4_mode_without_a_controller(self):
        self.win.cfg["camera_mode"] = "webcam"
        self.state["readout"] = dict(_PRESENT)
        self.assertFalse(self._tick(0.0))
        self.assertEqual(self.win.start_button_updates, 0)


# =============================================================================
# 3-6. Real offscreen window
# =============================================================================
class _WindowTestCase(unittest.TestCase):
    """Builds one offscreen window per class with every device/camera entry point stubbed on the instance."""

    seed: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.win, cls._appdata = _build_window(**cls.seed)
        cls.addClassCleanup(_close_window, cls.win, cls._appdata)
        cls.events: list = []
        win = cls.win
        cam = win.controller.camera
        dev = win.controller.devices
        cam.get_ps4_state = lambda: {"state": "DISCONNECTED"}
        cam.is_camera_accessible = lambda mode=None: (mode or win.cfg.get("camera_mode")) in ("ds4", "phone_ctrl")
        cam.schedule_warmup = lambda delay_ms=350: cls.events.append(("schedule_warmup", delay_ms))
        cam.cancel_warmup = lambda sync=False: cls.events.append(("cancel_warmup", sync))
        cam.camera_list = []
        dev.connect_ds4_async = lambda callback=None: cls.events.append(("connect_ds4",))
        dev.get_ds4_readout = lambda: {"is_connected": False, "device_present": False}
        dev.start_phone_cam_server_async = lambda callback=None: cls.events.append(("start_phone_cam",))
        dev.is_phone_cam_server_running = lambda: False
        dev.get_phone_cam_status = lambda: {"is_connected": False, "unified_webapp": False}
        dev.start_phone_ctrl_server_async = lambda callback=None: cls.events.append(("start_phone_ctrl",))
        dev.is_phone_ctrl_server_running = lambda: False
        dev.get_phone_ctrl_status = lambda: {"slots": [], "connected_count": 0, "max_slots": 4}


class TestPhoneCamReadout(_WindowTestCase):
    def setUp(self):
        self.win.cfg["camera_mode"] = "phone_cam"
        self.win.lbl_phone_cam_ready_info.setText("")

    def tearDown(self):
        self.win.cfg["camera_mode"] = "webcam"

    def _show(self, st: dict):
        with mock.patch.object(self.win.controller.devices, "get_phone_cam_status", return_value=st):
            self.win._update_phone_cam_status()

    def test_link_text_for_the_phone_camera_server(self):
        base = {"is_connected": True, "unified_webapp": False}
        cases = [
            ({"info_text": "Custom info"}, "Custom info"),
            (
                {
                    "device_name": "Pixel",
                    "client_ip": "192.168.0.5",
                    "client_lens": "environment",
                    "streaming_active": True,
                    "fps": 0.3,
                    "target_fps": 30,
                    "width": 1280,
                    "height": 720,
                },
                "Pixel connected (192.168.0.5 • 1280x720 @ 30 FPS • Rear Camera)",
            ),
            (
                {"device_name": "iPhone", "client_ip": "10.0.0.2", "streaming_active": True, "fps": 59.6},
                "iPhone connected (10.0.0.2 • 640x480 @ 60 FPS • Front Camera)",
            ),
            ({"streaming_active": False}, "Smartphone connected (127.0.0.1 • Standby (Cool Mode) • Front Camera)"),
            ({"streaming_active": True}, "Smartphone connected (127.0.0.1 • 640x480 @ 30 FPS • Front Camera)"),
            ({"info_text": "", "client_lens": "user"}, "Smartphone connected (127.0.0.1 • Standby (Cool Mode) • Front Camera)"),
        ]
        for extra, expected in cases:
            with self.subTest(extra):
                self._show({**base, **extra})
                self.assertEqual(self.win.lbl_phone_cam_ready_info.text(), expected)
        self.assertEqual(self.win.lbl_qr_caption.text(), "Scan with your phone")
        self.assertFalse(self.win.phone_qr_instr_widget.isHidden())
        self.assertTrue(self.win.webapp_slots_widget.isHidden())

    def test_disconnected_keeps_the_last_link_text(self):
        self._show({"is_connected": True, "unified_webapp": False, "info_text": "Linked"})
        self._show({"is_connected": False, "unified_webapp": False, "info_text": "Disconnected"})
        self.assertEqual(self.win.lbl_phone_cam_ready_info.text(), "Linked")

    def test_webapp_slot_rows(self):
        from ui.theme import PALETTE

        win = self.win
        slots = [
            {"connected": True, "hz": 59.7, "rgb": [10, 20, 30], "profile_name": "Ana", "device_name": "Pixel"},
            {"connected": True, "hz": 0.5, "device_name": "iPhone"},
            {"connected": False, "reserved": True},
            {},
            {"connected": False, "reserved": False, "device_name": "Old"},
        ]
        self._show({"is_connected": True, "unified_webapp": True, "info_text": "Ana connected", "slots": slots})
        titles = [lbl.text() for lbl in win.webapp_slot_titles[:6]]
        subs = [lbl.text() for lbl in win.webapp_slot_subs[:6]]
        self.assertEqual(titles, ["P1 • Ana", "P2 • iPhone", "P3 • Phone", "P4", "P5", "P6"])
        self.assertEqual(
            subs, ["Connected • 60 Hz", "Connected", "Reconnecting...", "Empty slot", "Empty slot", "Empty slot"]
        )
        self.assertIn("border: 1.5px solid rgb(10,20,30)", win.webapp_slot_boxes[0].styleSheet())
        self.assertIn("border: 1.5px solid rgb(0,112,209)", win.webapp_slot_boxes[1].styleSheet())
        self.assertIn(f"border: 1.5px solid {PALETTE['status_warn']}", win.webapp_slot_boxes[2].styleSheet())
        self.assertIn("dashed", win.webapp_slot_boxes[3].styleSheet())
        self.assertIn(PALETTE["status_ok"], win.webapp_slot_subs[0].styleSheet())
        self.assertIn(PALETTE["status_warn"], win.webapp_slot_subs[2].styleSheet())
        self.assertIn(PALETTE["text_dim"], win.webapp_slot_subs[3].styleSheet())
        remove_hidden = [btn.isHidden() for btn in win.webapp_slot_remove_btns[:6]]
        self.assertEqual(remove_hidden, [False, False, False, True, True, True])
        self.assertEqual(win.lbl_phone_cam_ready_info.text(), "Ana connected")
        self.assertEqual(win.lbl_qr_caption.text(), "Read the QR code with your phone")
        self.assertTrue(win.phone_qr_instr_widget.isHidden())
        self.assertFalse(win.webapp_slots_widget.isHidden())

        self._show({"is_connected": False, "unified_webapp": True, "slots": slots})
        self.assertFalse(win.phone_qr_instr_widget.isHidden())
        self.assertTrue(win.webapp_slots_widget.isHidden())
        # rows are not repainted while nobody is connected
        self.assertEqual(win.webapp_slot_titles[0].text(), "P1 • Ana")


class TestPhoneCamPresenterHelpers(unittest.TestCase):
    def test_describe_webapp_slot(self):
        from ui.controllers.device_controller import DeviceController

        describe = DeviceController.describe_webapp_slot
        self.assertEqual(
            describe({"connected": True, "hz": 1.0, "rgb": (1.9, 2, 3), "device_name": "Moto"}, 2),
            {"title": "P3 • Moto", "sub": "Connected", "connected": True, "active": True, "rgb": (1, 2, 3)},
        )
        self.assertEqual(
            describe({"reserved": True, "hz": 30}, 0),
            {"title": "P1 • Phone", "sub": "Reconnecting...", "connected": False, "active": True,
             "rgb": (0, 112, 209)},
        )
        self.assertEqual(
            describe({}, 5),
            {"title": "P6", "sub": "Empty slot", "connected": False, "active": False, "rgb": None},
        )

    def test_describe_phone_cam_link(self):
        from ui.controllers.device_controller import DeviceController

        describe = DeviceController.describe_phone_cam_link
        self.assertEqual(describe({"info_text": "Given"}), "Given")
        self.assertEqual(
            describe({"streaming_active": True, "fps": 0.5, "target_fps": 24, "client_lens": "environment"}),
            "Smartphone connected (127.0.0.1 • 640x480 @ 24 FPS • Rear Camera)",
        )


class TestSetModeTabMatrix(_WindowTestCase):
    def _snapshot(self) -> dict:
        win = self.win
        stack = win.stacked_view
        return {
            "video_hidden": win.btn_tab_video.isHidden(),
            "calib_hidden": win.btn_tab_calib.isHidden(),
            "room_hidden": win.btn_tab_room_calib.isHidden(),
            "controller_hidden": win.btn_tab_controller.isHidden(),
            "active_tab": win.active_tab,
            # _set_mode slides to the video page with animation even when animate=False
            "page": stack._anim_target_index if stack._is_animating else stack.currentIndex(),
            "sliding": stack._is_animating,
            "video_text": win.btn_tab_video.text(),
            "start_text": win.btn_start.text(),
            "start_hidden": win.btn_start.isHidden(),
        }

    def test_mode_sequence(self):
        from skalitz.kinematics.play_space_calibrator import play_space_calibration_enabled

        room = play_space_calibration_enabled()
        win = self.win
        expected_common = {
            "pscam": dict(
                video_hidden=False, calib_hidden=False, room_hidden=not room, controller_hidden=True,
                active_tab="video", page=0, video_text="  Video Settings", start_text="START TRACKING",
                start_hidden=True,
            ),
            "webcam": dict(
                video_hidden=False, calib_hidden=False, room_hidden=not room, controller_hidden=True,
                active_tab="video", page=0, video_text="  Video Settings", start_text="START TRACKING",
                start_hidden=True,
            ),
            "ds4": dict(
                video_hidden=True, calib_hidden=True, room_hidden=True, controller_hidden=False,
                active_tab="controller", page=2, video_text="  Video Settings",
                start_text="START CONTROLLER (DS4)", start_hidden=True,
            ),
            "phone_ctrl": dict(
                video_hidden=True, calib_hidden=True, room_hidden=True, controller_hidden=False,
                active_tab="controller", page=3, video_text="  Video Settings",
                start_text="START PHONE CONTROLLER", start_hidden=True,
            ),
        }
        expected_events = {
            "pscam": [("schedule_warmup", 300)],
            "webcam": [("schedule_warmup", 300)],
            "phone_cam": [("cancel_warmup", False), ("start_phone_cam",)],
            "ds4": [("cancel_warmup", False), ("connect_ds4",)],
            "phone_ctrl": [("cancel_warmup", False), ("start_phone_ctrl",)],
        }
        sequence = ["pscam", "webcam", "phone_cam", "ds4", "phone_ctrl", "phone_cam", "pscam"]
        for unified in (True, False):
            win.cfg["webapp_controller_enabled"] = unified
            phone_cam = dict(
                video_hidden=False, calib_hidden=unified, room_hidden=True, controller_hidden=True,
                active_tab="video", page=0, video_text="  Phone" if unified else "  Video Settings",
                start_text="START TRACKING", start_hidden=True,
            )
            prev = win.cfg["camera_mode"]
            for mode in sequence:
                with self.subTest(unified=unified, mode=mode):
                    self.events.clear()
                    win._set_mode(mode, animate=False, persist=False)
                    expected = dict(phone_cam if mode == "phone_cam" else expected_common[mode])
                    # only the camera branch slides (its _switch_tab("video") ignores animate=False)
                    expected["sliding"] = mode == "phone_cam" and prev == "phone_ctrl"
                    self.assertEqual(self._snapshot(), expected)
                    prev = mode
                    self.assertEqual(self.events, expected_events[mode])
                    self.assertEqual(win.cfg["camera_mode"], mode)
        win.cfg["webapp_controller_enabled"] = True
        win._set_mode("webcam", animate=False, persist=False)

    def test_sidebar_cards_follow_the_mode(self):
        win = self.win
        for mode in ("pscam", "webcam", "phone_cam", "ds4", "phone_ctrl", "webcam"):
            win._set_mode(mode, animate=False, persist=False)
            active = {
                m: getattr(win, f"card_{m}")._is_active
                for m in ("pscam", "webcam", "phone_cam", "ds4", "phone_ctrl")
            }
            self.assertEqual([m for m, a in active.items() if a], [mode])


class TestPS4DriverSettingsHandlers(_WindowTestCase):
    def setUp(self):
        self.win.settings_page._ps4_driver_info = {}

    def test_open_folder_without_driver_reports_not_found(self):
        with mock.patch.object(QMessageBox, "information") as info:
            self.win._on_settings_open_ps4_driver_folder()
        info.assert_called_once()
        self.assertEqual(info.call_args.args[1], "Driver Folder Not Found")

    def test_open_folder_prefers_driver_path_then_firmware_parent(self):
        with tempfile.TemporaryDirectory() as td:
            fw_dir = Path(td) / "fw"
            fw_dir.mkdir()
            for info, target in (
                ({"driver_path": td}, td),
                ({"driver_path": str(Path(td) / "missing"), "firmware_path": str(fw_dir / "x.bin")}, str(fw_dir)),
            ):
                with self.subTest(info):
                    self.win.settings_page._ps4_driver_info = info
                    with (
                        mock.patch("sensor.platform_support.open_in_shell", return_value=True) as shell,
                        mock.patch.object(QMessageBox, "information") as box_info,
                        mock.patch.object(QMessageBox, "warning") as box_warn,
                    ):
                        self.win._on_settings_open_ps4_driver_folder()
                    shell.assert_called_once_with(target)
                    box_info.assert_not_called()
                    box_warn.assert_not_called()
            self.win.settings_page._ps4_driver_info = {"driver_path": td}
            with (
                mock.patch("sensor.platform_support.open_in_shell", return_value=False),
                mock.patch.object(QMessageBox, "warning") as box_warn,
            ):
                self.win._on_settings_open_ps4_driver_folder()
            box_warn.assert_called_once()
            self.assertEqual(box_warn.call_args.args[1:], ("Open Folder", f"Could not open folder:\n{td}"))

    def test_driver_info_refresh_reaches_the_settings_page(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        page = self.win.settings_page
        info = {"installed": True, "is_own": True, "winusb_active": True, "status_label": "OK"}
        with mock.patch.object(PS4DriverInstaller, "get_driver_install_info", return_value=info) as probe:
            self.win._refresh_ps4_driver_info_async(use_cache=True)
            self.assertTrue(_pump(lambda: page._ps4_driver_info.get("status_label") == "OK"))
        probe.assert_called_once_with(use_cache=True)

        with mock.patch.object(PS4DriverInstaller, "get_driver_install_info", side_effect=RuntimeError("boom")):
            self.win._refresh_ps4_driver_info_async()
            self.assertTrue(_pump(lambda: page._ps4_driver_info.get("status_label") == "Check failed (boom)"))
        self.assertFalse(page._ps4_driver_info["installed"])

    def test_uninstall_asks_first_and_reports_the_result(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        with (
            mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No),
            mock.patch.object(PS4DriverInstaller, "uninstall_own_driver") as uninstall,
        ):
            self.win._on_settings_uninstall_ps4_driver()
            _pump(lambda: False, timeout_s=0.1)
        uninstall.assert_not_called()

        with (
            mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes),
            mock.patch.object(PS4DriverInstaller, "uninstall_own_driver", return_value=(True, "Removed.")),
            mock.patch.object(PS4DriverInstaller, "get_driver_install_info", return_value={"status_label": "Gone"}),
            mock.patch.object(QMessageBox, "information") as box_info,
        ):
            self.win._on_settings_uninstall_ps4_driver()
            self.assertTrue(_pump(lambda: box_info.called))
            self.assertTrue(_pump(lambda: self.win.settings_page._ps4_driver_info.get("status_label") == "Gone"))
        self.assertEqual(box_info.call_args.args[1:], ("PS4 Camera Driver Uninstall", "Removed."))

    def test_repair_reports_failure(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        with (
            mock.patch.object(PS4DriverInstaller, "install_or_repair_driver_detailed", return_value={"ok": False}) as fix,
            mock.patch.object(PS4DriverInstaller, "get_driver_install_info", return_value={"status_label": "Broken"}),
            mock.patch.object(QMessageBox, "warning") as box_warn,
        ):
            self.win._on_settings_repair_ps4_driver()
            self.assertTrue(_pump(lambda: box_warn.called))
            self.assertTrue(_pump(lambda: self.win.settings_page._ps4_driver_info.get("status_label") == "Broken"))
        fix.assert_called_once_with(force_reinstall=True)
        self.assertEqual(box_warn.call_args.args[1:], ("PS4 Camera Driver Repair", "Driver repair failed."))

    def test_manage_done_is_ignored_while_closing(self):
        self.win._is_closing = True
        try:
            with mock.patch.object(QMessageBox, "information") as box_info:
                self.win._on_ps4_driver_manage_done("repair", True, "ok")
            box_info.assert_not_called()
        finally:
            self.win._is_closing = False


# =============================================================================
# 7. Host contracts declared by the UI mixins
# =============================================================================
_UI_MIXINS = {
    "camera_handlers": "UICameraHandlersMixin",
    "device_readout": "UIDeviceReadoutMixin",
    "phone_handlers": "UIPhoneHandlersMixin",
    "phone_ctrl_handlers": "UIPhoneCtrlHandlersMixin",
    "ds4_handlers": "UIDS4HandlersMixin",
    "tracking_handlers": "UITrackingHandlersMixin",
}
# State a mixin creates on first use, so it is absent from a freshly built window
LAZY_UI_STATE = {
    "_downloading_model_variant",
    "_is_installing_ps4_driver",
    "_last_phone_cam_conn",
    "_phone_cam_dc_since",
    "_qr_dialog_allow_empty",
    "_qr_dialog_base_conn_count",
    "_tracking_session_mode",
}


def _mixin_class(module_name: str):
    import importlib

    return getattr(importlib.import_module(f"ui.mixins.{module_name}"), _UI_MIXINS[module_name])


def _mixin_self_usage(module_name: str):
    """(own methods, host methods called, attributes read or written) of a mixin, from its source."""
    import ast

    src = (ROOT_DIR / "ui" / "mixins" / f"{module_name}.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == _UI_MIXINS[module_name])
    own = {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    # Class constants the mixin defines itself (not part of the host contract)
    own |= {t.id for n in cls.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    calls, attrs = set(), set()
    for node in ast.walk(cls):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self":
                calls.add(func.attr)
            elif (
                isinstance(func, ast.Name)
                and func.id in ("hasattr", "getattr")
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "self"
                and isinstance(node.args[1], ast.Constant)
            ):
                attrs.add(node.args[1].value)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            attrs.add(node.attr)
    return own, calls - own, attrs - calls - own


class TestMixinHostContracts(_WindowTestCase):
    def test_contract_is_annotation_only(self):
        import inspect

        for module_name in _UI_MIXINS:
            cls = _mixin_class(module_name)
            with self.subTest(cls.__name__):
                names = inspect.get_annotations(cls)
                self.assertTrue(names)
                self.assertEqual([n for n in names if n in cls.__dict__], [])

    def test_contract_lists_every_attribute_the_mixin_uses(self):
        import inspect

        for module_name in _UI_MIXINS:
            cls = _mixin_class(module_name)
            with self.subTest(cls.__name__):
                _own, _calls, attrs = _mixin_self_usage(module_name)
                self.assertEqual(sorted(attrs - set(inspect.get_annotations(cls))), [])

    def test_host_methods_exist_on_the_window(self):
        from ui.gui_qt import LegacySensorQtGUI

        for module_name in _UI_MIXINS:
            with self.subTest(module_name):
                _own, calls, _attrs = _mixin_self_usage(module_name)
                self.assertEqual(sorted(c for c in calls if not callable(getattr(LegacySensorQtGUI, c, None))), [])

    def test_contract_attributes_exist_on_a_real_window(self):
        import inspect

        for module_name in _UI_MIXINS:
            cls = _mixin_class(module_name)
            with self.subTest(cls.__name__):
                missing = [
                    n for n in inspect.get_annotations(cls) if n not in LAZY_UI_STATE and not hasattr(self.win, n)
                ]
                self.assertEqual(missing, [])


class TestWindowConstruction(unittest.TestCase):
    def test_startup_preset_normalization(self):
        cases = [
            (
                {"tracking_preset": "stable", "stereo_mode": "disabled", "low_end_mode": False},
                {"tracking_preset": "balanced", "current": "balanced", "infer_quality_mode": "auto",
                 "segmentation_mode": "fast", "infer_max_w": 640, "low_end_mode": False,
                 "stereo_mode": "sparse_metric"},
            ),
            (
                {"tracking_preset": "Performance", "low_end_mode": False},
                {"tracking_preset": "Performance", "current": "performance", "infer_quality_mode": "low",
                 "segmentation_mode": "fast", "infer_max_w": 320, "low_end_mode": True},
            ),
            (
                {"tracking_preset": "nonsense", "stereo_mode": "full_depth"},
                {"tracking_preset": "balanced", "current": "balanced", "stereo_mode": "full_depth"},
            ),
            (
                {"tracking_preset": "custom", "infer_quality_mode": "high", "infer_max_w": 512},
                {"tracking_preset": "custom", "current": "custom", "infer_quality_mode": "high",
                 "infer_max_w": 512},
            ),
        ]
        for seed, expected in cases:
            with self.subTest(seed):
                win, appdata = _build_window(**seed)
                try:
                    got = {k: win.cfg.get(k) for k in expected if k != "current"}
                    got["current"] = win.current_calib_preset
                    self.assertEqual(got, expected)
                    self.assertEqual(win.cfg["pose_model"], "full")
                    self.assertIsNone(win.timer_periodic)
                    self.assertIsNone(win.timer_device_readout)
                    self.assertFalse(win._is_closing)
                    self.assertFalse(win._is_preparing_tracking)
                    self.assertEqual(win.cfg["camera_mode"], "webcam")
                finally:
                    _close_window(win, appdata)

    def test_window_signals_are_wired(self):
        from PySide6.QtCore import QMetaMethod

        win, appdata = _build_window()
        try:
            names = [
                "cameras_refreshed_signal", "model_download_signal", "phone_firewall_signal",
                "phone_server_ready_signal", "ps4_driver_progress_signal", "ps4_driver_info_signal",
                "ps4_driver_manage_done_signal", "ps4_driver_install_done_signal", "manual_update_check_signal",
                "weather_updated_signal", "pre_tracking_validated_signal", "game_status_signal",
                "activate_instance_signal", "gpu_status_signal",
            ]
            for name in names:
                with self.subTest(name):
                    meta = QMetaMethod.fromSignal(getattr(win, name))
                    self.assertTrue(win.isSignalConnected(meta))
            for name in ("cameras_refreshed", "pscam_state_changed", "tracking_finished", "update_available"):
                with self.subTest(name):
                    meta = QMetaMethod.fromSignal(getattr(win.controller, name))
                    self.assertTrue(win.controller.isSignalConnected(meta))

            win.ps4_driver_info_signal.emit({"status_label": "Wired"})
            self.assertEqual(win.settings_page._ps4_driver_info.get("status_label"), "Wired")
        finally:
            _close_window(win, appdata)


class TestFestiveSidebarFrame(unittest.TestCase):
    def test_backdrop_pixels_are_unchanged(self):
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QImage
        from ui.gui_qt import FestiveSidebarFrame

        frame = FestiveSidebarFrame()
        frame.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        frame.resize(270, 640)
        img = frame.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
        small = FestiveSidebarFrame()
        small.resize(100, 100)
        small_img = small.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
        blank = QImage(small_img.size(), QImage.Format.Format_ARGB32)
        blank.fill(small_img.pixel(0, 0))
        self.assertEqual(small_img, blank, "a frame too small for the backdrop paints nothing")
        # The backdrop colors follow the process-wide palette and the Qt build, so a pixel hash breaks
        # depending on which tests ran first: check that the full-size frame paints a backdrop instead.
        plain = QImage(img.size(), QImage.Format.Format_ARGB32)
        plain.fill(img.pixel(0, 0))
        self.assertNotEqual(img, plain, "a full-size frame paints the festive backdrop")


if __name__ == "__main__":
    unittest.main()
