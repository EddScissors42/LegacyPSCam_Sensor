"""
Phone Controller Handlers Mixin for Legacy PSCam Sensor Qt 6 GUI.
Encapsulates local HTTPS/WSS server startup, QR code rendering, IP selector,
Windows Firewall rule helper, sensitivity/feedback toggles, and live status readout.
"""
from __future__ import annotations

import threading

from PySide6 import QtCore
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QMessageBox

from ui.theme import PALETTE


class UIPhoneCtrlHandlersMixin:
    """Mixin handling Phone Controller (iPhone / Android Motion) server, QR, and UI readout."""

    def _get_phone_ctrl_server(self):
        from sensor.phone_controller import get_phone_controller_server
        port = int(self.cfg.get("phone_ctrl_port", 8444))
        return get_phone_controller_server(port=port)

    def _start_phone_ctrl_server_async(self):
        if getattr(self, "_is_closing", False):
            return
        if getattr(self, "_phone_ctrl_starting", False):
            return
        self._phone_ctrl_starting = True

        def _worker():
            try:
                srv = self._get_phone_ctrl_server()
                srv.sensitivity = float(self.cfg.get("phone_ctrl_sensitivity", 1.0))
                srv.sync_feedback = bool(self.cfg.get("phone_ctrl_sync_feedback", True))
                if not srv.running:
                    srv.start()
            except Exception:
                pass
            finally:
                self._phone_ctrl_starting = False
            if getattr(self, "_is_closing", False):
                return
            try:
                QtCore.QMetaObject.invokeMethod(
                    self, "_finish_phone_ctrl_server_start", Qt.ConnectionType.QueuedConnection
                )
            except (RuntimeError, Exception):
                pass

        threading.Thread(target=_worker, daemon=True, name="PhoneCtrlStartThread").start()

    @Slot()
    def _finish_phone_ctrl_server_start(self):
        if getattr(self, "_is_closing", False):
            return
        self._populate_phone_ctrl_ip_combo()
        self._refresh_phone_ctrl_qr()
        self._update_phone_ctrl_status()

    def _populate_phone_ctrl_ip_combo(self):
        if not hasattr(self, "cb_pctrl_ip"):
            return
        try:
            srv = self._get_phone_ctrl_server()
            ranked = srv.list_local_lan_ips()
            active_ip = srv.get_active_ip()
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

    def _render_qr_matrix_to_pixmap(self, matrix, size_px: int = 156) -> QPixmap:
        if not matrix:
            return QPixmap()
        n = len(matrix)
        border = 2
        total = n + border * 2
        img = QImage(total, total, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.white)
        black = 0xFF0F172A
        for r in range(n):
            row = matrix[r]
            for c in range(n):
                if row[c]:
                    img.setPixel(c + border, r + border, black)
        return QPixmap.fromImage(
            img.scaled(size_px, size_px, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation)
        )

    def _refresh_phone_ctrl_qr(self):
        if not hasattr(self, "lbl_pctrl_qr"):
            return
        try:
            srv = self._get_phone_ctrl_server()
            if not srv.running:
                return
            url = srv.get_url()
            matrix = srv.generate_qr_matrix()
            pix = self._render_qr_matrix_to_pixmap(matrix, size_px=154)
            if not pix.isNull():
                self.lbl_pctrl_qr.setPixmap(pix)
            if hasattr(self, "lbl_pctrl_url"):
                self.lbl_pctrl_url.setText(f"URL: {url}")
        except Exception:
            pass

    def _regenerate_phone_ctrl_qr(self):
        try:
            srv = self._get_phone_ctrl_server()
            if not srv.running:
                self._start_phone_ctrl_server_async()
                return
            srv.regenerate_token()
            self._populate_phone_ctrl_ip_combo()
            self._refresh_phone_ctrl_qr()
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
            srv = self._get_phone_ctrl_server()
            srv.set_preferred_ip(str(ip))
            self._refresh_phone_ctrl_qr()
        except Exception:
            pass

    def _allow_phone_ctrl_firewall(self):
        try:
            srv = self._get_phone_ctrl_server()
            port = srv.actual_port if srv.running else int(self.cfg.get("phone_ctrl_port", 8444))
        except Exception:
            port = 8444

        def _worker():
            try:
                from sensor.phone_controller import PhoneControllerServer
                ok, msg = PhoneControllerServer.add_windows_firewall_rule(port)
            except Exception as e:
                ok, msg = False, str(e)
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

        threading.Thread(target=_worker, daemon=True, name="PhoneCtrlFirewallThread").start()

    @Slot(bool, str)
    def _finish_phone_ctrl_firewall(self, ok: bool, msg: str):
        if getattr(self, "_is_closing", False):
            return
        if ok:
            QMessageBox.information(self, "Phone Controller Firewall", msg)
        else:
            QMessageBox.warning(self, "Phone Controller Firewall", msg)

    def _on_phone_ctrl_sens_changed(self, idx: int):
        sens_map = {0: 1.0, 1: 1.25, 2: 0.85}
        sens = sens_map.get(idx, 1.0)
        self.cfg["phone_ctrl_sensitivity"] = sens
        try:
            self._get_phone_ctrl_server().sensitivity = sens
        except Exception:
            pass
        self._save_settings()

    def _on_phone_ctrl_sync_fb_changed(self, state: int):
        val = (state == Qt.CheckState.Checked.value or state == 2)
        self.cfg["phone_ctrl_sync_feedback"] = val
        try:
            self._get_phone_ctrl_server().sync_feedback = val
        except Exception:
            pass
        self._save_settings()

    def _update_phone_ctrl_status(self):
        if self.cfg.get("camera_mode") != "phone_ctrl":
            return
        try:
            srv = self._get_phone_ctrl_server()
            st = srv.get_status()
        except Exception:
            return

        if hasattr(self, "lbl_pctrl_sensor_badge"):
            if st["connected"] and st["sensors_active"]:
                self.lbl_pctrl_sensor_badge.setText(
                    f"Connected: {st['device_name']} ({st['hz']:.0f} Hz)"
                )
                self.lbl_pctrl_sensor_badge.setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; color: {PALETTE['status_ok']}; background: transparent; border: none;"
                )
            elif st["connected"]:
                self.lbl_pctrl_sensor_badge.setText(
                    f"{st['device_name']} paired — Tap 'Enable Motion Sensors'"
                )
                self.lbl_pctrl_sensor_badge.setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; color: {PALETTE['status_warn']}; background: transparent; border: none;"
                )
            else:
                self.lbl_pctrl_sensor_badge.setText("Waiting for phone...")
                self.lbl_pctrl_sensor_badge.setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; color: {PALETTE['ps_blue']}; background: transparent; border: none;"
                )

        if hasattr(self, "lbl_pctrl_swatch"):
            r, g, b = st.get("rgb", (0, 67, 156))
            self.lbl_pctrl_swatch.setStyleSheet(
                f"background-color: rgb({r},{g},{b}); border: 1px solid #CBD5E1; border-radius: 6px;"
            )

        if hasattr(self, "lbl_pctrl_pm_status"):
            emu = getattr(self, "kinect_emulator", None)
            emu_st = emu.get_status() if emu is not None else {}
            if st["streaming"] and emu_st.get("psmove_hooked"):
                gname = emu_st.get("game_name") or "Just Dance"
                self.lbl_pctrl_pm_status.setText(f"Status: Linked to {gname} ({st['hz']:.0f} Hz)")
            elif st["connected"] and st["sensors_active"]:
                self.lbl_pctrl_pm_status.setText("Status: Phone Ready — Click 'START PHONE CONTROLLER'")
            elif st["connected"]:
                self.lbl_pctrl_pm_status.setText("Status: Paired — Tap 'Enable Motion Sensors' on phone")
            else:
                self.lbl_pctrl_pm_status.setText("Status: Ready (Scan QR Code to pair)")


__all__ = ["UIPhoneCtrlHandlersMixin"]
