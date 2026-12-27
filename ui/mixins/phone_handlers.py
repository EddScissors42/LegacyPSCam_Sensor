"""
Phone Camera (Wi-Fi WebApp & QR Code) Handlers Mixin for Legacy PSCam Sensor Qt 6 GUI.
Encapsulates LAN IP selection, Windows Firewall rule button, QR Code rendering,
URL copying, wireless stream settings, and client disconnection.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Slot
from PySide6.QtWidgets import QMessageBox

from ui.theme import PALETTE
from ui.widgets import pil_to_qpixmap

if TYPE_CHECKING:
    from PySide6.QtCore import SignalInstance
    from PySide6.QtWidgets import QComboBox, QLabel, QPushButton

    from ui.controllers import SensorAppController


class UIPhoneHandlersMixin:
    """Mixin handling Phone Camera WebApp pairing, firewall, and stream controls.

    Host methods it calls: `_update_phone_cam_status` (UIDeviceReadoutMixin),
    `_update_start_button_state` (UICameraHandlersMixin), `_active_session_mode`
    (UITrackingHandlersMixin).
    """

    # Host contract. Annotations only: no class attribute is created, so every hasattr() guard
    # below behaves the same on the full window and on the partial windows the tests build.
    # Always present after LegacySensorQtGUI.__init__ / _build_ui (read directly):
    cfg: dict
    controller: SensorAppController
    font_heading: str
    phone_server_ready_signal: SignalInstance
    phone_firewall_signal: SignalInstance
    # Optional (only read behind hasattr/getattr guards):
    _is_closing: bool
    lbl_phone_cam_conn_title: QLabel
    lbl_phone_cam_info: QLabel
    lbl_phone_qr_img: QLabel
    cb_phone_cam_ip: QComboBox
    btn_phone_firewall: QPushButton
    cb_phone_res: QComboBox
    cb_phone_fps: QComboBox

    def _ensure_phone_cam_server_started(self):
        return self.controller.devices.ensure_phone_cam_server_started()

    def _start_phone_cam_server_async(self):
        """Starts the Phone Camera HTTPS/WSS server off the Qt main thread."""
        if hasattr(self, "lbl_phone_cam_info"):
            self.lbl_phone_cam_info.setText("Starting secure Wi-Fi server...")
        if hasattr(self, "lbl_phone_qr_img"):
            self.lbl_phone_qr_img.clear()
            self.lbl_phone_qr_img.setText("Generating TLS\n& QR Code...")

        def _done(ok: bool):
            if getattr(self, "_is_closing", False):
                return
            try:
                self.phone_server_ready_signal.emit(bool(ok))
            except RuntimeError:
                pass

        self.controller.devices.start_phone_cam_server_async(callback=_done)

    @Slot(bool)
    def _on_phone_server_ready(self, ok: bool):
        if getattr(self, "_is_closing", False):
            return
        if self.cfg.get("camera_mode") != "phone_cam":
            return
        is_unified = bool(self.cfg.get("webapp_controller_enabled", True))
        if ok:
            if hasattr(self, "lbl_phone_cam_conn_title"):
                self.lbl_phone_cam_conn_title.setText("WebApp" if is_unified else "Phone Camera")
            if hasattr(self, "lbl_phone_cam_info"):
                self.lbl_phone_cam_info.setText(
                    "Use your phone as a Hand Controller or Camera Sensor in Legacy Lab"
                    if is_unified
                    else "Connect your iPhone or Android on the same Wi-Fi — no app install needed."
                )
            self._refresh_phone_cam_qr()
            self._update_phone_cam_status()
            self._update_start_button_state()
        elif hasattr(self, "lbl_phone_cam_info"):
            self.lbl_phone_cam_info.setText(
                "Failed to start WebApp server." if is_unified else "Failed to start Phone Camera server."
            )
            if hasattr(self, "lbl_phone_qr_img"):
                self.lbl_phone_qr_img.clear()
                self.lbl_phone_qr_img.setText("Server Error")

    def _refresh_phone_cam_ip_selector(self):
        if not hasattr(self, "cb_phone_cam_ip"):
            return
        try:
            items, active_ip = self.controller.devices.list_phone_cam_ips()
            self.cb_phone_cam_ip.blockSignals(True)
            self.cb_phone_cam_ip.clear()
            sel_idx = 0
            for idx, item in enumerate(items):
                ip_val = item.get("ip", "")
                label = item.get("label", ip_val)
                self.cb_phone_cam_ip.addItem(label, ip_val)
                if ip_val == active_ip:
                    sel_idx = idx
            if self.cb_phone_cam_ip.count() > 0:
                self.cb_phone_cam_ip.setCurrentIndex(sel_idx)
            self.cb_phone_cam_ip.blockSignals(False)
        except Exception:
            try:
                self.cb_phone_cam_ip.blockSignals(False)
            except Exception:
                pass

    def _refresh_phone_cam_firewall_button(self):
        if not hasattr(self, "btn_phone_firewall"):
            return
        try:
            fw = self.controller.devices.get_phone_cam_firewall_status()
            port = fw.get("port", 8443)
            if fw.get("port_rule_allowed"):
                self.btn_phone_firewall.setText("Firewall OK")
                self.btn_phone_firewall.setStyleSheet(
                    f"background-color: {PALETTE['status_ok_bg']}; color: {PALETTE['status_ok']}; "
                    f"border: 1px solid {PALETTE['status_ok_border']}; "
                    f"border-radius: 6px; padding: 0 10px; font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold;"
                )
                self.btn_phone_firewall.setToolTip(
                    f"Windows Firewall allows inbound TCP port {port} from your local network. Click to re-apply rule."
                )
            else:
                self.btn_phone_firewall.setText("Allow Firewall")
                self.btn_phone_firewall.setStyleSheet(
                    f"background-color: {PALETTE['status_warn_bg']}; color: {PALETTE['status_warn']}; "
                    f"border: 1px solid {PALETTE['status_warn_border']}; "
                    f"border-radius: 6px; padding: 0 10px; font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold;"
                )
                self.btn_phone_firewall.setToolTip(
                    (f"The firewall rule for TCP port {port} is open to any network. Click to limit it to your local network." if fw.get("needs_lan_scope") else f"Windows Firewall rule for TCP port {port} not found. Click to allow your local network and prevent ERR_CONNECTION_TIMED_OUT.")
                )
        except Exception:
            pass

    def _on_phone_cam_ip_changed(self, _index: int = 0):
        if not hasattr(self, "cb_phone_cam_ip"):
            return
        selected_ip = self.cb_phone_cam_ip.currentData()
        if selected_ip:
            self.controller.devices.set_phone_cam_ip(str(selected_ip))
            self._refresh_phone_cam_qr(rotate_token=False, refresh_adapters=False)

    def _on_allow_phone_cam_firewall(self):
        if hasattr(self, "btn_phone_firewall"):
            self.btn_phone_firewall.setEnabled(False)
            self.btn_phone_firewall.setText("Allowing...")

        def _fw_done(ok: bool, msg: str):
            if getattr(self, "_is_closing", False):
                return
            try:
                self.phone_firewall_signal.emit(bool(ok), str(msg))
            except RuntimeError:
                pass

        self.controller.devices.allow_phone_cam_firewall_async(callback=_fw_done)

    @Slot(bool, str)
    def _on_phone_firewall_finished(self, ok: bool, msg: str):
        if getattr(self, "_is_closing", False):
            return
        if hasattr(self, "btn_phone_firewall"):
            self.btn_phone_firewall.setEnabled(True)
        self._refresh_phone_cam_firewall_button()
        if ok:
            QMessageBox.information(self, "Windows Firewall Updated", msg)
        else:
            QMessageBox.warning(self, "Windows Firewall", msg)

    def _refresh_phone_cam_qr(self, _checked: bool = False, rotate_token: bool = False, refresh_adapters: bool = True):
        if refresh_adapters:
            self._refresh_phone_cam_ip_selector()
        self._refresh_phone_cam_firewall_button()
        pil_qr, _url = self.controller.devices.render_pairing_qr_image(rotate_token=rotate_token)
        if hasattr(self, "lbl_phone_qr_img") and pil_qr is not None:
            try:
                pix_qr = pil_to_qpixmap(pil_qr, dpr=2.0)
                self.lbl_phone_qr_img.setPixmap(pix_qr)
            except Exception as e:
                print(f"[WARN] Failed to render Phone Camera QR Code: {e}")

    def _on_phone_cam_settings_changed(self):
        if not hasattr(self, "cb_phone_res") or not hasattr(self, "cb_phone_fps"):
            return
        res = self.cb_phone_res.currentText().split()[0]
        fps_val = self.cb_phone_fps.currentText().split()[0]
        preset = f"{res} @ {fps_val} FPS"
        self.controller.devices.update_phone_cam_preset(preset)

    def _on_disconnect_webapp_slot(self, slot_idx: int):
        """Disconnects a single smartphone player slot in Unified Phone WebApp mode."""
        self.controller.devices.disconnect_phone_webapp_slot(int(slot_idx))
        self._update_phone_cam_status()

    def _on_disconnect_phone_cam(self):
        if self._active_session_mode() == "phone_cam":
            self.controller.session.stop_tracking()
        self.controller.devices.disconnect_phone_cam(rotate_token=True)
        self._refresh_phone_cam_qr(rotate_token=False)
        self._update_phone_cam_status()


__all__ = ["UIPhoneHandlersMixin"]
