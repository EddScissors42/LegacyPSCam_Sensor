"""
DualShock 4 & Logs Handlers Mixin for Legacy PSCam Sensor Qt 6 GUI.
Encapsulates DualShock 4 rumble test, reconnect, permissive discovery, sensitivity
settings, PlayStation Move Light Bar sync, and opening the diagnostic logs folder.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6 import QtCore
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import QMessageBox

if TYPE_CHECKING:
    from PySide6.QtWidgets import QLabel

    from ui.controllers import SensorAppController


class UIDS4HandlersMixin:
    """Mixin handling DualShock 4 / PlayStation Move Emulator settings and Logs actions.

    Host methods it calls: `_update_ds4_ui_readout` (UIDeviceReadoutMixin), `_try_background_wake`
    (UITrackingHandlersMixin).
    """

    # Host contract. Annotations only: no class attribute is created, so every hasattr() guard
    # below behaves the same on the full window and on the partial windows the tests build.
    # Always present after LegacySensorQtGUI.__init__ / _build_ui (read directly):
    cfg: dict
    controller: SensorAppController
    # Optional (only read behind hasattr/getattr guards):
    _is_closing: bool
    _bg_wake_pending: bool
    lbl_ds4_conn_info: QLabel

    def _open_logs_folder(self):
        from sensor.config_manager import get_logs_dir
        logs_dir = get_logs_dir()
        try:
            from sensor.session_logger import get_session_logger
            get_session_logger().log_event("INFO", "GUI", f"User opened logs directory: {logs_dir}")
        except Exception:
            pass
        from sensor.platform_support import open_in_shell

        open_in_shell(logs_dir)

    # =========================================================================
    # DUALSHOCK 4 HANDLERS
    # =========================================================================
    def _test_ds4_rumble(self):
        import threading

        def _worker():
            try:
                ok = self.controller.devices.trigger_test_rumble()
            except Exception:
                ok = False
            if getattr(self, "_is_closing", False):
                return
            try:
                QtCore.QMetaObject.invokeMethod(
                    self,
                    "_finish_ds4_rumble_test",
                    Qt.ConnectionType.QueuedConnection,
                    QtCore.Q_ARG(bool, bool(ok)),
                )
            except (RuntimeError, Exception):
                pass

        threading.Thread(target=_worker, daemon=True, name="DS4RumbleTestThread").start()

    @Slot(bool)
    def _finish_ds4_rumble_test(self, ok: bool):
        if getattr(self, "_is_closing", False):
            return
        if not ok:
            QMessageBox.information(
                self,
                "DualShock 4",
                "DualShock 4 is not connected. Please connect it via USB or pair via Windows Bluetooth settings.",
            )

    def _reconnect_ds4(self):
        if hasattr(self, "lbl_ds4_conn_info"):
            self.lbl_ds4_conn_info.setText("Connecting to controller (USB / Bluetooth HID)...")

        def _done(_ok):
            if getattr(self, "_is_closing", False):
                return
            try:
                QtCore.QMetaObject.invokeMethod(self, "_finish_ds4_reconnect", Qt.ConnectionType.QueuedConnection)
            except (RuntimeError, Exception):
                pass

        self.controller.devices.connect_ds4_async(callback=_done)

    @Slot()
    def _finish_ds4_reconnect(self):
        if getattr(self, "_is_closing", False):
            return
        self._update_ds4_ui_readout()
        if getattr(self, "_bg_wake_pending", False) and self.cfg.get("camera_mode") == "ds4":
            self._try_background_wake()

    def _on_ds4_permissive_changed(self, state: int):
        val = (state == Qt.CheckState.Checked.value or state == 2)
        self.controller.devices.set_ds4_permissive(val)
        self._update_ds4_ui_readout()

    def _on_ds4_sens_changed(self, idx: int):
        sens_map = {0: 1.0, 1: 1.25, 2: 0.85}
        sens = sens_map.get(idx, 1.0)
        self.controller.devices.set_ds4_sensitivity(sens)

    def _on_ds4_sync_lightbar_changed(self, state: int):
        val = (state == Qt.CheckState.Checked.value or state == 2)
        self.controller.devices.set_ds4_sync_lightbar(val)


__all__ = ["UIDS4HandlersMixin"]
