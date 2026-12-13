"""
Phone Controller Handlers Mixin for Legacy PSCam Sensor Qt 6 GUI.
Mirrors Phone Camera UX through `self.controller.devices`:
  - Disconnected: shows ONLY status balloon + QR Code pairing card + Firewall/IP helper.
  - Connected: hides QR Code, shows connected settings card + live 3D accel + DISCONNECT button.
"""
from __future__ import annotations

from PySide6 import QtCore
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import QMessageBox

from ui.theme import PALETTE
from ui.widgets import pil_to_qpixmap


class UIPhoneCtrlHandlersMixin:
    """Mixin handling Phone Controller (iPhone / Android Motion) server, QR, visibility, and UI readout."""

    def _start_phone_ctrl_server_async(self):
        if getattr(self, "_is_closing", False):
            return

        def _done(_ok: bool):
            if getattr(self, "_is_closing", False):
                return
            try:
                QtCore.QMetaObject.invokeMethod(
                    self, "_finish_phone_ctrl_server_start", Qt.ConnectionType.QueuedConnection
                )
            except (RuntimeError, Exception):
                pass

        self.controller.devices.start_phone_ctrl_server_async(callback=_done)

    @Slot()
    def _finish_phone_ctrl_server_start(self):
        if getattr(self, "_is_closing", False):
            return
        self._populate_phone_ctrl_ip_combo()
        self._refresh_phone_ctrl_qr()
        self._refresh_phone_ctrl_firewall_button()
        self._update_phone_ctrl_status()

    def _populate_phone_ctrl_ip_combo(self):
        if not hasattr(self, "cb_pctrl_ip"):
            return
        try:
            ranked, active_ip = self.controller.devices.list_phone_ctrl_ips()
        except Exception:
            return
        self.cb_pctrl_ip.blockSignals(True)
        self.cb_pctrl_ip.clear()
        sel_idx = 0
        for idx, item in enumerate(ranked):
            ip = item.get("ip", "")
            label = item.get("label") or ip
            self.cb_pctrl_ip.addItem(label, ip)
            if ip == active_ip:
                sel_idx = idx
        if self.cb_pctrl_ip.count() == 0:
            self.cb_pctrl_ip.addItem("127.0.0.1 (Local)", "127.0.0.1")
        self.cb_pctrl_ip.setCurrentIndex(sel_idx)
        self.cb_pctrl_ip.blockSignals(False)

    def _refresh_phone_ctrl_qr(self):
        if not hasattr(self, "lbl_pctrl_qr"):
            return
        try:
            pil_qr, url = self.controller.devices.render_phone_ctrl_qr_image(rotate_token=False)
            if pil_qr is not None:
                pix = pil_to_qpixmap(pil_qr, dpr=2.0)
                if not pix.isNull():
                    self.lbl_pctrl_qr.setPixmap(pix)
            if url and hasattr(self, "lbl_pctrl_url"):
                self._set_text_if_changed(self.lbl_pctrl_url, url)
        except Exception:
            pass

    def _refresh_phone_ctrl_firewall_button(self):
        if not hasattr(self, "btn_pctrl_firewall"):
            return
        try:
            fw = self.controller.devices.get_phone_ctrl_firewall_status()
            port = fw.get("port", int(self.cfg.get("phone_ctrl_port", 8444)))
            if fw.get("port_rule_allowed"):
                self._set_text_if_changed(self.btn_pctrl_firewall, "Firewall OK")
                self._set_style_if_changed(
                    self.btn_pctrl_firewall,
                    f"background-color: {PALETTE['status_ok_bg']}; color: {PALETTE['status_ok']}; "
                    f"border: 1px solid {PALETTE['status_ok_border']}; "
                    f"border-radius: 6px; padding: 0 10px; font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold;",
                )
                self.btn_pctrl_firewall.setToolTip(
                    f"Windows Firewall allows inbound TCP port {port} on Private & Public Wi-Fi. Click to re-apply rule."
                )
            else:
                self._set_text_if_changed(self.btn_pctrl_firewall, "Allow Firewall")
                self._set_style_if_changed(
                    self.btn_pctrl_firewall,
                    f"background-color: {PALETTE['status_warn_bg']}; color: {PALETTE['status_warn']}; "
                    f"border: 1px solid {PALETTE['status_warn_border']}; "
                    f"border-radius: 6px; padding: 0 10px; font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold;",
                )
                self.btn_pctrl_firewall.setToolTip(
                    f"Windows Firewall rule for TCP port {port} not found. Click to allow Private & Public Wi-Fi."
                )
        except Exception:
            pass

    def _regenerate_phone_ctrl_qr(self):
        try:
            if not self.controller.devices.regenerate_phone_ctrl_token():
                self._start_phone_ctrl_server_async()
                return
            self._populate_phone_ctrl_ip_combo()
            self._refresh_phone_ctrl_qr()
            self._refresh_phone_ctrl_firewall_button()
            self._update_phone_ctrl_status()
        except Exception:
            pass

    def _on_phone_ctrl_ip_changed(self, idx: int):
        if not hasattr(self, "cb_pctrl_ip") or idx < 0:
            return
        ip = self.cb_pctrl_ip.itemData(idx)
        if not ip:
            return
        try:
            self.controller.devices.set_phone_ctrl_ip(str(ip))
            self._refresh_phone_ctrl_qr()
        except Exception:
            pass

    def _allow_phone_ctrl_firewall(self):
        if hasattr(self, "btn_pctrl_firewall"):
            self.btn_pctrl_firewall.setEnabled(False)
            self.btn_pctrl_firewall.setText("Allowing...")

        def _done(ok: bool, msg: str):
            if getattr(self, "_is_closing", False):
                return
            try:
                QtCore.QMetaObject.invokeMethod(
                    self,
                    "_finish_phone_ctrl_firewall",
                    Qt.ConnectionType.QueuedConnection,
                    QtCore.Q_ARG(bool, bool(ok)),
                    QtCore.Q_ARG(str, str(msg)),
                )
            except (RuntimeError, Exception):
                pass

        self.controller.devices.allow_phone_ctrl_firewall_async(callback=_done)

    @Slot(bool, str)
    def _finish_phone_ctrl_firewall(self, ok: bool, msg: str):
        if getattr(self, "_is_closing", False):
            return
        if hasattr(self, "btn_pctrl_firewall"):
            self.btn_pctrl_firewall.setEnabled(True)
        self._refresh_phone_ctrl_firewall_button()
        if ok:
            QMessageBox.information(self, "Phone Controller Firewall", msg)
        else:
            QMessageBox.warning(self, "Phone Controller Firewall", msg)

    def _on_disconnect_active_phone(self):
        """Routes the shared bottom DISCONNECT button to Phone Controller or Phone Camera."""
        if self.cfg.get("camera_mode") == "phone_ctrl":
            self._on_disconnect_phone_ctrl()
        else:
            self._on_disconnect_phone_cam()

    def _on_disconnect_phone_ctrl(self):
        """Disconnects the active phone controller, rotates pairing token, and restores the QR view."""
        if getattr(self, "is_tracking_active", False) and self.cfg.get("camera_mode") == "phone_ctrl":
            self.controller.session.stop_tracking()
        try:
            self.controller.devices.disconnect_phone_ctrl(rotate_token=True)
            self._populate_phone_ctrl_ip_combo()
            self._refresh_phone_ctrl_qr()
        except Exception:
            pass
        self._last_phone_ctrl_conn = None
        self._update_phone_ctrl_status()

    def _on_phone_ctrl_sens_changed(self, idx: int):
        sens_map = {0: 1.0, 1: 1.25, 2: 0.85}
        self.controller.devices.set_phone_ctrl_sensitivity(sens_map.get(idx, 1.0))

    def _on_phone_ctrl_sync_fb_changed(self, state: int):
        val = (state == Qt.CheckState.Checked.value or state == 2)
        self.controller.devices.set_phone_ctrl_sync_feedback(val)

    def _update_phone_ctrl_view_visibility(self, is_connected: bool):
        """Toggles Disconnected QR-only view vs Connected settings view (mirrors Phone Camera)."""
        if hasattr(self, "phone_ctrl_disconnected_box"):
            self.phone_ctrl_disconnected_box.setVisible(not is_connected)
        if hasattr(self, "phone_ctrl_connected_card"):
            self.phone_ctrl_connected_card.setVisible(is_connected)

    def _update_phone_ctrl_status(self):
        if self.cfg.get("camera_mode") != "phone_ctrl":
            return
        try:
            st = self.controller.devices.get_phone_ctrl_status()
        except Exception:
            return

        is_conn = bool(st.get("connected", False))
        prev_conn = getattr(self, "_last_phone_ctrl_conn", None)
        if prev_conn != is_conn:
            self._last_phone_ctrl_conn = is_conn
            self._update_phone_ctrl_view_visibility(is_conn)

        if is_conn:
            batt = int(st.get("battery", 100))
            chg_str = " (Charging)" if st.get("is_charging") else ""
            ip_str = st.get("client_ip") or "Wi-Fi"
            if hasattr(self, "lbl_pctrl_sensor_badge"):
                if st.get("sensors_active"):
                    self._set_text_if_changed(
                        self.lbl_pctrl_sensor_badge,
                        f"{st['device_name']} connected ({ip_str} • {st['hz']:.0f} Hz • Battery {batt}%{chg_str})",
                    )
                    self._set_style_if_changed(
                        self.lbl_pctrl_sensor_badge,
                        f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; color: {PALETTE['status_ok']}; background: transparent; border: none;",
                    )
                else:
                    self._set_text_if_changed(
                        self.lbl_pctrl_sensor_badge,
                        f"{st['device_name']} paired ({ip_str}) — Tap 'Enable Motion Sensors' on your phone",
                    )
                    self._set_style_if_changed(
                        self.lbl_pctrl_sensor_badge,
                        f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; color: {PALETTE['status_warn']}; background: transparent; border: none;",
                    )

            if hasattr(self, "lbl_pctrl_accel"):
                if st.get("sensors_active"):
                    ax, ay, az = st.get("accel_g", (0.0, 1.0, 0.0))
                    tot = float(st.get("total_g", 1.0))
                    btns = st.get("buttons", [])
                    b_str = f"  |  Buttons: {', '.join(btns)}" if btns else ""
                    self._set_text_if_changed(
                        self.lbl_pctrl_accel,
                        f"3D Accelerometer: X: {ax:+.2f}G  |  Y: {ay:+.2f}G  |  Z: {az:+.2f}G  |  |G|: {tot:.2f}G{b_str}",
                    )
                    self._set_style_if_changed(
                        self.lbl_pctrl_accel,
                        f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;",
                    )
                else:
                    self._set_text_if_changed(
                        self.lbl_pctrl_accel,
                        "3D Accelerometer: Waiting for 'Enable Motion Sensors'...",
                    )
                    self._set_style_if_changed(
                        self.lbl_pctrl_accel,
                        f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; color: {PALETTE['text_muted']}; background: transparent; border: none;",
                    )

            if hasattr(self, "lbl_pctrl_swatch"):
                r, g, b = st.get("rgb", (0, 67, 156))
                self._set_style_if_changed(
                    self.lbl_pctrl_swatch,
                    f"background-color: rgb({r},{g},{b}); border: 1px solid #CBD5E1; border-radius: 6px;",
                )

            if hasattr(self, "lbl_pctrl_pm_status"):
                emu = getattr(self, "kinect_emulator", None)
                emu_st = emu.get_status() if emu is not None else {}
                if st.get("streaming") and emu_st.get("psmove_hooked"):
                    gname = emu_st.get("game_name") or "Just Dance"
                    self._set_text_if_changed(self.lbl_pctrl_pm_status, f"Status: Linked to {gname} ({st['hz']:.0f} Hz)")
                elif st.get("sensors_active"):
                    self._set_text_if_changed(
                        self.lbl_pctrl_pm_status, "Status: Phone Ready — Click 'START PHONE CONTROLLER'"
                    )
                else:
                    self._set_text_if_changed(
                        self.lbl_pctrl_pm_status, "Status: Paired — Tap 'Enable Motion Sensors' on phone"
                    )

        self._update_start_button_state()


__all__ = ["UIPhoneCtrlHandlersMixin"]
