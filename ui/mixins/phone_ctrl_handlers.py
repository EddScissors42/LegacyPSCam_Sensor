"""
Phone Controller Handlers Mixin for Legacy PSCam Sensor Qt 6 GUI (1P-4P Multi-Slot).
Manages the 4 player slot pills (P1..P4), the centered modal QR Code pairing dialog,
individual slot removal (`×`), and live Just Dance Motion Link status.
"""
from __future__ import annotations

from PySide6 import QtCore
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import QMessageBox

from ui.theme import PALETTE
from ui.widgets import pil_to_qpixmap


class UIPhoneCtrlHandlersMixin:
    """Mixin handling 1P-4P Phone Controller server, modal QR dialog, slot pills, and readout."""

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

    def _open_phone_ctrl_qr_dialog(self):
        """Opens the centered QR Code modal dialog in front of settings to add the next player."""
        if not hasattr(self, "pctrl_qr_dialog"):
            return
        try:
            if not self.controller.devices.is_phone_ctrl_server_running():
                self._start_phone_ctrl_server_async()
            else:
                self._populate_phone_ctrl_ip_combo()
                self._refresh_phone_ctrl_qr()
                self._refresh_phone_ctrl_firewall_button()
            st = self.controller.devices.get_phone_ctrl_status()
            self._qr_dialog_base_conn_count = int(st.get("connected_count", 0))
        except Exception:
            self._qr_dialog_base_conn_count = 0
        self.pctrl_qr_dialog.show()
        self.pctrl_qr_dialog.raise_()
        self.pctrl_qr_dialog.activateWindow()

    def _on_remove_phone_ctrl_slot(self, slot_idx: int):
        """Explicitly removes a player from slot `slot_idx` (0..3) and frees its reservation."""
        try:
            self.controller.devices.remove_phone_ctrl_slot(slot_idx)
        except Exception:
            pass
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
        """Disconnects all connected phone controllers and rotates the pairing token."""
        if getattr(self, "is_tracking_active", False) and self.cfg.get("camera_mode") == "phone_ctrl":
            self.controller.session.stop_tracking()
        try:
            self.controller.devices.disconnect_phone_ctrl(rotate_token=True)
            self._populate_phone_ctrl_ip_combo()
            self._refresh_phone_ctrl_qr()
        except Exception:
            pass
        self._update_phone_ctrl_status()

    def _on_phone_ctrl_sens_changed(self, idx: int):
        sens_map = {0: 1.0, 1: 1.25, 2: 0.85}
        self.controller.devices.set_phone_ctrl_sensitivity(sens_map.get(idx, 1.0))

    def _on_phone_ctrl_sync_fb_changed(self, state: int):
        val = (state == Qt.CheckState.Checked.value or state == 2)
        self.controller.devices.set_phone_ctrl_sync_feedback(val)

    def _update_phone_ctrl_status(self):
        if self.cfg.get("camera_mode") != "phone_ctrl":
            return
        try:
            st = self.controller.devices.get_phone_ctrl_status()
        except Exception:
            return

        slots = st.get("slots") or []
        conn_cnt = int(st.get("connected_count", 0))
        max_slots = int(st.get("max_slots", 4))

        # Auto-close modal QR dialog as soon as a newly scanned phone connects
        if hasattr(self, "pctrl_qr_dialog") and self.pctrl_qr_dialog.isVisible():
            base_cnt = getattr(self, "_qr_dialog_base_conn_count", conn_cnt)
            if conn_cnt > base_cnt:
                self.pctrl_qr_dialog.close()

        if hasattr(self, "lbl_pctrl_count_badge"):
            self._set_text_if_changed(self.lbl_pctrl_count_badge, f"{conn_cnt} / {max_slots} Players")

        # Update each of the 4 player slot pills (P1..P4)
        if hasattr(self, "pctrl_slot_cards"):
            for idx in range(min(4, len(self.pctrl_slot_cards))):
                sst = slots[idx] if idx < len(slots) else {}
                reserved = bool(sst.get("reserved", False))
                connected = bool(sst.get("connected", False))
                reconnecting = bool(sst.get("reconnecting", False))
                sensors_on = bool(sst.get("sensors_active", False))
                in_song = bool(sst.get("in_song", False))

                btn_add = self.pctrl_slot_add_btns[idx]
                filled_box = self.pctrl_slot_filled_boxes[idx]
                dot = self.pctrl_slot_dots[idx]
                lbl_title = self.pctrl_slot_titles[idx]
                lbl_sub = self.pctrl_slot_subs[idx]

                if not reserved:
                    if not btn_add.isVisible():
                        btn_add.setVisible(True)
                    if filled_box.isVisible():
                        filled_box.setVisible(False)
                    continue

                if btn_add.isVisible():
                    btn_add.setVisible(False)
                if not filled_box.isVisible():
                    filled_box.setVisible(True)

                r, g, b = sst.get("rgb", (0, 112, 209))
                dev_name = sst.get("device_name") or "Smartphone"
                batt = sst.get("battery")
                chg_str = "⚡" if sst.get("is_charging") else ""
                batt_str = f" • {int(batt)}%{chg_str}" if batt is not None else ""

                self._set_text_if_changed(lbl_title, f"P{idx + 1} • {dev_name}")
                if connected:
                    if in_song:
                        sub_txt = f"Dancing • {sst.get('hz', 0):.0f} Hz{batt_str}"
                    elif sensors_on:
                        sub_txt = f"Ready • {sst.get('hz', 0):.0f} Hz{batt_str}"
                    else:
                        sub_txt = "Tap phone to allow motion"
                    border_css = f"rgb({r},{g},{b})"
                    dot_css = f"rgb({r},{g},{b})"
                    sub_color = PALETTE["status_ok"] if sensors_on else PALETTE["status_warn"]
                elif reconnecting:
                    sub_txt = "Reconnecting... (slot reserved)"
                    border_css = PALETTE["status_warn"]
                    dot_css = PALETTE["status_warn"]
                    sub_color = PALETTE["status_warn"]
                else:
                    sub_txt = "Reserved"
                    border_css = PALETTE["input_border"]
                    dot_css = PALETTE["text_dim"]
                    sub_color = PALETTE["text_muted"]

                self._set_text_if_changed(lbl_sub, sub_txt)
                self._set_style_if_changed(
                    filled_box,
                    f"QFrame#pctrlSlotFilled{idx} {{ background-color: {PALETTE['bg_card_subtle']}; "
                    f"border: 1.5px solid {border_css}; border-radius: 14px; }}",
                )
                self._set_style_if_changed(
                    dot,
                    f"background-color: {dot_css}; border: none; border-radius: 5px;",
                )
                self._set_style_if_changed(
                    lbl_title,
                    f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 700; "
                    f"color: {PALETTE['text_main']}; background: transparent; border: none;",
                )
                self._set_style_if_changed(
                    lbl_sub,
                    f"font-family: '{self.font_body}'; font-size: 10.5px; font-weight: 600; "
                    f"color: {sub_color}; background: transparent; border: none;",
                )

        if hasattr(self, "lbl_pctrl_swatch"):
            r, g, b = st.get("rgb", (0, 112, 209))
            self._set_style_if_changed(
                self.lbl_pctrl_swatch,
                f"background-color: rgb({r},{g},{b}); border: 1px solid #CBD5E1; border-radius: 6px;",
            )

        if hasattr(self, "lbl_pctrl_pm_status"):
            emu = getattr(self, "kinect_emulator", None)
            emu_st = emu.get_status() if emu is not None else {}
            if st.get("streaming") and emu_st.get("psmove_hooked"):
                gname = emu_st.get("game_name") or "Just Dance"
                self._set_text_if_changed(
                    self.lbl_pctrl_pm_status,
                    f"Status: Linked to {gname} ({conn_cnt}/{max_slots} Players)",
                )
            elif conn_cnt > 0 and st.get("sensors_active"):
                self._set_text_if_changed(
                    self.lbl_pctrl_pm_status,
                    f"Status: {conn_cnt} Player{'s' if conn_cnt > 1 else ''} Ready — Click 'START PHONE CONTROLLER'",
                )
            elif conn_cnt > 0:
                self._set_text_if_changed(
                    self.lbl_pctrl_pm_status,
                    "Status: Paired — Tap your phone screen to allow Motion Sensors",
                )
            else:
                self._set_text_if_changed(
                    self.lbl_pctrl_pm_status,
                    "Status: Click '+ Add Player' to pair a phone",
                )

        self._update_start_button_state()


__all__ = ["UIPhoneCtrlHandlersMixin"]
