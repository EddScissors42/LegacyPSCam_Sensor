"""
Phone Controller Handlers Mixin for Legacy PSCam Sensor Qt 6 GUI (1P-4P Multi-Slot).
Manages the 4 player slot pills (P1..P4), the centered modal QR Code pairing dialog,
individual slot removal (`×`), and live Just Dance Motion Link status.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6 import QtCore
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import QMessageBox

from ui.theme import PALETTE
from ui.widgets import pil_to_qpixmap

if TYPE_CHECKING:
    from PySide6.QtWidgets import QComboBox, QDialog, QFrame, QLabel, QPushButton

    from ui.controllers import SensorAppController


class UIPhoneCtrlHandlersMixin:
    """Mixin handling 1P-4P Phone Controller server, modal QR dialog, slot pills, and readout.

    Host methods it calls: `_set_text_if_changed`, `_set_style_if_changed` (UIDeviceReadoutMixin),
    `_update_start_button_state` (UICameraHandlersMixin), `_on_disconnect_phone_cam`
    (UIPhoneHandlersMixin), `_active_session_mode` (UITrackingHandlersMixin).
    """

    # Host contract. Annotations only: no class attribute is created, so every hasattr() guard
    # below behaves the same on the full window and on the partial windows the tests build.
    # Always present after LegacySensorQtGUI.__init__ / _build_ui (read directly):
    cfg: dict
    controller: SensorAppController
    font_heading: str
    font_body: str
    pctrl_slot_add_btns: list
    pctrl_slot_filled_boxes: list
    pctrl_slot_dots: list
    pctrl_slot_titles: list
    pctrl_slot_subs: list
    # Optional (only read behind hasattr/getattr guards, some through name tuples):
    _is_closing: bool
    experimental_page: Any
    pctrl_qr_dialog: QDialog
    pctrl_slot_cards: list
    lbl_pctrl_count_badge: QLabel
    phone_ctrl_disconnected_box: QFrame
    phone_ctrl_connected_card: QFrame
    lbl_pctrl_qr: QLabel
    lbl_pctrl_inline_qr: QLabel
    cb_pctrl_ip: QComboBox
    cb_pctrl_inline_ip: QComboBox
    btn_pctrl_firewall: QPushButton
    btn_pctrl_inline_firewall: QPushButton
    # Owned state:
    _qr_dialog_allow_empty: bool  # lazy: first set by _open_phone_ctrl_qr_dialog
    _qr_dialog_base_conn_count: int  # lazy: first set by _open_phone_ctrl_qr_dialog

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
        if not self.controller.devices.is_phone_ctrl_server_running():
            for name in ("lbl_pctrl_inline_qr", "lbl_pctrl_qr"):
                lbl = getattr(self, name, None)
                if lbl is not None:
                    lbl.setWordWrap(True)
                    lbl.setText("Could not start the phone server. Click New QR Code to try again.")
            return
        self._populate_phone_ctrl_ip_combo()
        self._refresh_phone_ctrl_qr()
        self._refresh_phone_ctrl_firewall_button()
        self._update_phone_ctrl_status()
        self._update_exp_phone_telemetry_status()

    def _open_phone_ctrl_qr_dialog(self, _checked: bool = False, *, allow_empty: bool = False):
        """Opens the centered QR Code modal dialog in front of settings to add the next player."""
        if not hasattr(self, "pctrl_qr_dialog"):
            return
        self._qr_dialog_allow_empty = bool(allow_empty)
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
        combos = [getattr(self, name) for name in ("cb_pctrl_ip", "cb_pctrl_inline_ip") if hasattr(self, name)]
        if not combos:
            return
        try:
            ranked, active_ip = self.controller.devices.list_phone_ctrl_ips()
        except Exception:
            return
        for cb in combos:
            cb.blockSignals(True)
            cb.clear()
            sel_idx = 0
            for idx, item in enumerate(ranked):
                ip = item.get("ip", "")
                label = item.get("label") or ip
                cb.addItem(label, ip)
                if ip == active_ip:
                    sel_idx = idx
            if cb.count() == 0:
                cb.addItem("127.0.0.1 (Local)", "127.0.0.1")
            cb.setCurrentIndex(sel_idx)
            cb.blockSignals(False)

    def _refresh_phone_ctrl_qr(self):
        qr_labels = [getattr(self, name) for name in ("lbl_pctrl_qr", "lbl_pctrl_inline_qr") if hasattr(self, name)]
        if not qr_labels:
            return
        try:
            pil_qr, _url = self.controller.devices.render_phone_ctrl_qr_image(rotate_token=False)
            if pil_qr is not None:
                pix = pil_to_qpixmap(pil_qr, dpr=2.0)
                if not pix.isNull():
                    for lbl in qr_labels:
                        lbl.setPixmap(pix)
        except Exception:
            pass

    def _refresh_phone_ctrl_firewall_button(self):
        fw_btns = [
            getattr(self, name)
            for name in ("btn_pctrl_firewall", "btn_pctrl_inline_firewall")
            if hasattr(self, name)
        ]
        if not fw_btns:
            return
        try:
            fw = self.controller.devices.get_phone_ctrl_firewall_status()
            port = fw.get("port", int(self.cfg.get("phone_ctrl_port", 8444)))
            if fw.get("port_rule_allowed"):
                txt = "Firewall OK"
                css = (
                    f"background-color: {PALETTE['status_ok_bg']}; color: {PALETTE['status_ok']}; "
                    f"border: 1px solid {PALETTE['status_ok_border']}; "
                    f"border-radius: 6px; padding: 0 10px; font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold;"
                )
                tip = f"Windows Firewall allows inbound TCP port {port} from your local network. Click to re-apply rule."
            else:
                txt = "Allow Firewall"
                css = (
                    f"background-color: {PALETTE['status_warn_bg']}; color: {PALETTE['status_warn']}; "
                    f"border: 1px solid {PALETTE['status_warn_border']}; "
                    f"border-radius: 6px; padding: 0 10px; font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold;"
                )
                tip = (
                    f"The firewall rule for TCP port {port} is open to any network. Click to limit it to your local network."
                    if fw.get("needs_lan_scope")
                    else f"Windows Firewall rule for TCP port {port} not found. Click to allow your local network."
                )
            for btn in fw_btns:
                self._set_text_if_changed(btn, txt)
                self._set_style_if_changed(btn, css)
                btn.setToolTip(tip)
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

    def _on_phone_ctrl_ip_changed(self, idx: int, source_combo=None):
        cb = source_combo if source_combo is not None else getattr(self, "cb_pctrl_ip", None)
        if cb is None or idx < 0:
            return
        ip = cb.itemData(idx)
        if not ip:
            return
        try:
            self.controller.devices.set_phone_ctrl_ip(str(ip))
            for other_name in ("cb_pctrl_ip", "cb_pctrl_inline_ip"):
                other = getattr(self, other_name, None)
                if other is not None and other is not cb and 0 <= idx < other.count():
                    other.blockSignals(True)
                    other.setCurrentIndex(idx)
                    other.blockSignals(False)
            self._refresh_phone_ctrl_qr()
        except Exception:
            pass

    def _allow_phone_ctrl_firewall(self):
        for name in ("btn_pctrl_firewall", "btn_pctrl_inline_firewall"):
            if hasattr(self, name):
                btn = getattr(self, name)
                btn.setEnabled(False)
                btn.setText("Allowing...")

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
        for name in ("btn_pctrl_firewall", "btn_pctrl_inline_firewall"):
            if hasattr(self, name):
                getattr(self, name).setEnabled(True)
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
        if self._active_session_mode() == "phone_ctrl":
            self.controller.session.stop_tracking()
        try:
            self.controller.devices.disconnect_phone_ctrl(rotate_token=True)
            self._populate_phone_ctrl_ip_combo()
            self._refresh_phone_ctrl_qr()
        except Exception:
            pass
        self._update_phone_ctrl_status()
        self._update_exp_phone_telemetry_status()

    def _on_exp_connect_phone_telemetry(self):
        """Opens the existing Phone Controller QR dialog from Settings -> Experimental for passive IMU logging."""
        self._open_phone_ctrl_qr_dialog(allow_empty=True)

    def _on_exp_disconnect_phone_telemetry(self):
        """Disconnects the passive Phone IMU reference probe."""
        self._on_disconnect_phone_ctrl()

    def _update_exp_energy_calibration(self):
        """Shows the running session's phone energy calibration on the Experimental page."""
        exp_page = getattr(self, "experimental_page", None)
        if exp_page is None or not hasattr(exp_page, "set_energy_calibration"):
            return
        try:
            from sensor.tracking_session import get_energy_calibration_status
            st = get_energy_calibration_status()
        except Exception:
            return
        if not st.get("active"):
            if st.get("ready"):
                exp_page.set_energy_calibration(
                    f"Last session suggested Energy Scale {st['suggested']:.2f}.", st["suggested"], "ok")
            else:
                exp_page.set_energy_calibration("")
            return
        if st.get("ready"):
            factor = 1.0 / max(1e-6, float(st.get("ratio", 1.0)))
            exp_page.set_energy_calibration(
                f"The camera sees your {st.get('hand', '')} hand move {factor:.2f}x as much as the phone "
                f"({st['windows']} checks). Suggested Energy Scale: {st['suggested']:.2f}.",
                st["suggested"],
                "ok",
            )
        else:
            exp_page.set_energy_calibration(
                f"Measuring… dance with the phone in one hand ({st.get('windows', 0)}/3 good checks). "
                "Small or still moves are skipped.",
                None,
                "warn",
            )

    def _update_exp_phone_telemetry_status(self):
        """Updates the temporary Experimental Phone IMU Reference status & auto-closes QR dialog on connect."""
        self._update_exp_energy_calibration()
        exp_page = getattr(self, "experimental_page", None)
        if not self.controller.devices.is_phone_ctrl_server_running():
            if exp_page is not None and hasattr(exp_page, "set_phone_telemetry_status"):
                exp_page.set_phone_telemetry_status(
                    False,
                    "Not connected — pair a phone first, then press Start Tracking with your camera.",
                    "neutral",
                )
            return

        try:
            st = self.controller.devices.get_phone_ctrl_status()
        except Exception:
            return

        slots = st.get("slots") or []
        conn_cnt = int(st.get("connected_count", 0))
        active_slot = next(
            (s for s in slots if bool(s.get("connected", False)) or bool(s.get("reserved", False))),
            None,
        )

        # Auto-close modal QR dialog as soon as a phone connects even when camera_mode != "phone_ctrl"
        if (
            self.cfg.get("camera_mode") != "phone_ctrl"
            and hasattr(self, "pctrl_qr_dialog")
            and self.pctrl_qr_dialog.isVisible()
        ):
            base_cnt = getattr(self, "_qr_dialog_base_conn_count", conn_cnt)
            if conn_cnt > base_cnt:
                self.pctrl_qr_dialog.close()

        if exp_page is None or not hasattr(exp_page, "set_phone_telemetry_status"):
            return

        if active_slot is None:
            exp_page.set_phone_telemetry_status(
                False,
                "Not connected — pair a phone first, then press Start Tracking with your camera.",
                "neutral",
            )
            return

        dev_name = active_slot.get("device_name") or "Smartphone"
        connected = bool(active_slot.get("connected", False))
        sensors_on = bool(active_slot.get("sensors_active", False))
        hz = float(active_slot.get("hz", 0.0) or 0.0)
        if connected and sensors_on:
            hz_str = f" • {hz:.0f} Hz" if hz > 1.0 else ""
            exp_page.set_phone_telemetry_status(
                True,
                f"Connected: {dev_name}{hz_str} — Ready: hold it in one hand and press Start Tracking",
                "ok",
            )
        elif connected:
            exp_page.set_phone_telemetry_status(
                True,
                f"Connected: {dev_name} — Tap phone screen to allow motion sensors",
                "warn",
            )
        else:
            exp_page.set_phone_telemetry_status(
                True,
                f"Reconnecting: {dev_name} — Keep phone screen awake",
                "warn",
            )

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
        has_any_player = any(
            bool(s.get("reserved", False)) or bool(s.get("connected", False))
            for s in slots
        )

        # Toggle between First-Connection Inline QR Card (0 players) and 4-Slot Add Player UI (>= 1 player)
        if hasattr(self, "phone_ctrl_disconnected_box"):
            want_inline = not has_any_player
            if self.phone_ctrl_disconnected_box.isHidden() == want_inline:
                self.phone_ctrl_disconnected_box.setVisible(want_inline)
        if hasattr(self, "phone_ctrl_connected_card"):
            if self.phone_ctrl_connected_card.isHidden() == has_any_player:
                self.phone_ctrl_connected_card.setVisible(has_any_player)

        # Auto-close modal QR dialog as soon as a newly scanned phone connects (or when returning to inline QR)
        if hasattr(self, "pctrl_qr_dialog") and self.pctrl_qr_dialog.isVisible():
            base_cnt = getattr(self, "_qr_dialog_base_conn_count", conn_cnt)
            allow_empty = bool(getattr(self, "_qr_dialog_allow_empty", False))
            if conn_cnt > base_cnt or (not has_any_player and not allow_empty):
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
                    if btn_add.isHidden():
                        btn_add.setVisible(True)
                    if not filled_box.isHidden():
                        filled_box.setVisible(False)
                    continue

                if not btn_add.isHidden():
                    btn_add.setVisible(False)
                if filled_box.isHidden():
                    filled_box.setVisible(True)

                r, g, b = sst.get("rgb", (0, 112, 209))
                dev_name = sst.get("device_name") or "Smartphone"
                batt = sst.get("battery")
                chg_str = "⚡" if sst.get("is_charging") else ""
                batt_str = f" • {int(batt)}%{chg_str}" if batt is not None else ""

                self._set_text_if_changed(lbl_title, f"P{idx + 1} • {dev_name}")
                if connected:
                    if in_song:
                        sub_txt = f"Dancing{batt_str}"
                    elif sensors_on:
                        sub_txt = f"Ready{batt_str}"
                    else:
                        sub_txt = "Tap phone to allow motion"
                    border_css = f"rgb({r},{g},{b})"
                    dot_css = f"rgb({r},{g},{b})"
                    sub_color = PALETTE["status_ok"] if sensors_on else PALETTE["status_warn"]
                elif reconnecting:
                    sub_txt = "Reconnecting..."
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

        self._update_start_button_state()


__all__ = ["UIPhoneCtrlHandlersMixin"]
