"""
Device Readout & Live Status Presentation Mixin for Legacy PSCam Sensor Qt 6 GUI.
Encapsulates real-time UI presentation updates for Phone Camera, DualShock 4,
and PlayStation Move Emulator views, decoupled from `ui/gui_qt.py`.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Optional

from PySide6 import QtCore
from PySide6.QtCore import Qt

from ui.theme import PALETTE

if TYPE_CHECKING:
    from PySide6.QtWidgets import QFrame, QLabel, QWidget

    from ui.controllers import SensorAppController


class UIDeviceReadoutMixin:
    """Mixin providing live status readout updates for connected input devices.

    Host methods it calls: `_update_start_button_state`, `_update_video_view_visibility`
    (UICameraHandlersMixin); `_update_phone_ctrl_status` and, behind a hasattr guard,
    `_update_exp_phone_telemetry_status` (UIPhoneCtrlHandlersMixin); `_active_session_mode`
    (UITrackingHandlersMixin); behind a hasattr guard `_refresh_ds4_conn_badge_icon` (UIDS4PageMixin);
    `_finish_ds4_reconnect` (UIDS4HandlersMixin slot, invoked through QMetaObject).
    """

    # Host contract. Annotations only: no class attribute is created, so every hasattr() guard
    # below behaves the same on the full window and on the partial windows the tests build.
    # Always present after LegacySensorQtGUI.__init__ / _build_ui (read directly):
    cfg: dict
    controller: SensorAppController
    font_heading: str
    font_body: str
    webapp_slot_dots: list
    webapp_slot_titles: list
    webapp_slot_subs: list
    # Optional (only read behind hasattr/getattr guards):
    is_tracking_active: bool
    _is_closing: bool
    experimental_page: Any
    lbl_qr_caption: QLabel
    phone_qr_instr_widget: QWidget
    webapp_slots_widget: QWidget
    webapp_slot_boxes: list
    webapp_slot_remove_btns: list
    lbl_phone_cam_ready_info: QLabel
    lbl_ds4_status: QLabel
    lbl_ds4_accel: QLabel
    lbl_ds4_conn_title: QLabel
    lbl_ds4_conn_info: QLabel
    lbl_ds4_pm_status: QLabel
    lbl_psmove_swatch: QLabel
    ds4_disconnected_box: QFrame
    ds4_info_frame: QFrame
    # Owned state:
    _last_phone_cam_conn: Optional[bool]  # lazy: first set by _update_phone_cam_status
    _phone_cam_dc_since: Optional[float]  # lazy: first set by _update_phone_cam_status
    _ds4_reconnect_backoff_s: float  # lazy: first set by _update_ds4_ui_readout
    _ds4_next_reconnect_ts: float  # lazy: first set by _update_ds4_ui_readout

    def _update_phone_cam_status(self):
        st = self.controller.devices.get_phone_cam_status()
        is_conn = st.get("is_connected", False)
        is_unified = bool(st.get("unified_webapp", False))
        prev_conn = getattr(self, "_last_phone_cam_conn", None)

        # Unified Phone WebApp: keep QR Code visible, hide instructions on connect, and show 6 player slots beside QR
        if is_unified:
            if hasattr(self, "lbl_qr_caption"):
                self._set_text_if_changed(self.lbl_qr_caption, "Read the QR code with your phone")
            if hasattr(self, "phone_qr_instr_widget"):
                if self.phone_qr_instr_widget.isHidden() == (not is_conn):
                    self.phone_qr_instr_widget.setVisible(not is_conn)
            if hasattr(self, "webapp_slots_widget"):
                if self.webapp_slots_widget.isHidden() == is_conn:
                    self.webapp_slots_widget.setVisible(is_conn)
            if is_conn and hasattr(self, "webapp_slot_boxes"):
                slots = st.get("slots") or []
                for idx in range(min(6, len(self.webapp_slot_boxes))):
                    sst = slots[idx] if idx < len(slots) else {}
                    connected = bool(sst.get("connected", False))
                    reserved = bool(sst.get("reserved", False))
                    box = self.webapp_slot_boxes[idx]
                    dot = self.webapp_slot_dots[idx]
                    lbl_t = self.webapp_slot_titles[idx]
                    lbl_s = self.webapp_slot_subs[idx]
                    btn_rm = (
                        self.webapp_slot_remove_btns[idx]
                        if hasattr(self, "webapp_slot_remove_btns") and idx < len(self.webapp_slot_remove_btns)
                        else None
                    )
                    if connected or reserved:
                        rgb = sst.get("rgb") or [0, 112, 209]
                        r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
                        name = sst.get("profile_name") or sst.get("device_name") or "Phone"
                        hz = float(sst.get("hz", 0.0) or 0.0)
                        hz_s = f" • {hz:.0f} Hz" if hz > 1.0 else ""
                        sub_txt = (f"Connected{hz_s}" if connected else "Reconnecting...")
                        self._set_text_if_changed(lbl_t, f"P{idx + 1} • {name}")
                        self._set_text_if_changed(lbl_s, sub_txt)
                        bdr = f"rgb({r},{g},{b})" if connected else PALETTE["status_warn"]
                        sub_col = PALETTE["status_ok"] if connected else PALETTE["status_warn"]
                        self._set_style_if_changed(
                            box,
                            f"QFrame#webappSlot{idx} {{ background-color: {PALETTE['bg_card_subtle']}; "
                            f"border: 1.5px solid {bdr}; border-radius: 12px; }}",
                        )
                        self._set_style_if_changed(dot, f"background-color: {bdr}; border: none; border-radius: 5px;")
                        self._set_style_if_changed(
                            lbl_t,
                            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 700; "
                            f"color: {PALETTE['text_main']}; background: transparent; border: none;",
                        )
                        self._set_style_if_changed(
                            lbl_s,
                            f"font-family: '{self.font_body}'; font-size: 10px; font-weight: 600; "
                            f"color: {sub_col}; background: transparent; border: none;",
                        )
                        if btn_rm is not None:
                            if btn_rm.isHidden():
                                btn_rm.setVisible(True)
                            self._set_style_if_changed(
                                btn_rm,
                                f"QPushButton {{ background-color: transparent; color: {PALETTE['text_muted']}; "
                                f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 11px; "
                                f"font-size: 13px; font-weight: 700; padding: 0px; }}"
                                f"QPushButton:hover {{ background-color: {PALETTE['status_err']}; color: #FFFFFF; "
                                f"border-color: {PALETTE['status_err']}; }}",
                            )
                    else:
                        if btn_rm is not None and not btn_rm.isHidden():
                            btn_rm.setVisible(False)
                        self._set_text_if_changed(lbl_t, f"P{idx + 1}")
                        self._set_text_if_changed(lbl_s, "Empty slot")
                        self._set_style_if_changed(
                            box,
                            f"QFrame#webappSlot{idx} {{ background-color: {PALETTE['input_bg']}; "
                            f"border: 1px dashed {PALETTE['border_subtle']}; border-radius: 12px; }}",
                        )
                        self._set_style_if_changed(
                            dot,
                            f"background-color: {PALETTE['border_subtle']}; border: none; border-radius: 5px;",
                        )
                        self._set_style_if_changed(
                            lbl_t,
                            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; "
                            f"color: {PALETTE['text_dim']}; background: transparent; border: none;",
                        )
                        self._set_style_if_changed(
                            lbl_s,
                            f"font-family: '{self.font_body}'; font-size: 10px; "
                            f"color: {PALETTE['text_dim']}; background: transparent; border: none;",
                        )
        else:
            if hasattr(self, "lbl_qr_caption"):
                self._set_text_if_changed(self.lbl_qr_caption, "Scan with your phone")
            if hasattr(self, "phone_qr_instr_widget") and self.phone_qr_instr_widget.isHidden():
                self.phone_qr_instr_widget.setVisible(True)
            if hasattr(self, "webapp_slots_widget") and not self.webapp_slots_widget.isHidden():
                self.webapp_slots_widget.setVisible(False)

        if is_conn:
            info_txt = st.get("info_text")
            if not info_txt:
                lens_lbl = "Rear Camera" if st.get("client_lens") == "environment" else "Front Camera"
                if st.get("streaming_active"):
                    fps_disp = st.get("fps", 0.0) if st.get("fps", 0.0) > 0.5 else float(st.get("target_fps", 30))
                    stream_lbl = f"{st.get('width', 640)}x{st.get('height', 480)} @ {fps_disp:.0f} FPS"
                else:
                    stream_lbl = "Standby (Cool Mode)"
                info_txt = (
                    f"{st.get('device_name', 'Smartphone')} connected ({st.get('client_ip', '127.0.0.1')} • "
                    f"{stream_lbl} • {lens_lbl})"
                )
            if hasattr(self, "lbl_phone_cam_ready_info"):
                self.lbl_phone_cam_ready_info.setText(info_txt)

        if prev_conn != is_conn:
            self._last_phone_cam_conn = is_conn
            if is_conn:
                self._phone_cam_dc_since = None
            elif self._active_session_mode() == "phone_cam":
                import time as _t
                self._phone_cam_dc_since = _t.monotonic()
            self._update_video_view_visibility()
        elif (
            not is_conn
            and self._active_session_mode() == "phone_cam"
        ):
            import time as _t
            dc_since = getattr(self, "_phone_cam_dc_since", None)
            if dc_since is None:
                self._phone_cam_dc_since = _t.monotonic()
            elif (_t.monotonic() - dc_since) >= 6.5:
                self._phone_cam_dc_since = None
                self.controller.session.stop_tracking()
        self._update_start_button_state()

    @staticmethod
    def _set_style_if_changed(widget, css: str) -> None:
        if widget is None:
            return
        if widget.property("_cached_qss") != css:
            widget.setProperty("_cached_qss", css)
            widget.setStyleSheet(css)

    @staticmethod
    def _set_text_if_changed(widget, text: str) -> None:
        if widget is None:
            return
        if widget.text() != text:
            widget.setText(text)

    def _update_device_readout(self):
        """Real-time (150 ms) readout updater for DualShock 4, PS Move Emulator, and Phone Camera."""
        mode = self.cfg.get("camera_mode", "pscam")
        if mode == "ds4":
            self._update_ds4_ui_readout()
            self._update_psmove_ui_readout()
        elif mode == "phone_cam":
            self._update_phone_cam_status()
        elif mode == "phone_ctrl":
            self._update_phone_ctrl_status()
        exp_page = getattr(self, "experimental_page", None)
        if (
            hasattr(self, "_update_exp_phone_telemetry_status")
            and exp_page is not None
            and exp_page.isVisible()
        ):
            self._update_exp_phone_telemetry_status()

    def _update_psmove_ui_readout(self):
        if not hasattr(self, "lbl_ds4_pm_status"):
            return
        try:
            pm = self.controller.devices.get_psmove_readout()
        except Exception:
            return

        status_text = pm.get("status_text", "Ready")
        if pm.get("game_connected"):
            color = PALETTE["status_ok"]
        elif pm.get("streaming") or pm.get("psmove_hooked"):
            color = PALETTE["ps_blue"]
        else:
            color = PALETTE["text_muted"]

        st_style = (
            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {color}; background: transparent; border: none;"
        )
        self._set_text_if_changed(self.lbl_ds4_pm_status, f"Status: {status_text}")
        self._set_style_if_changed(self.lbl_ds4_pm_status, st_style)

        if hasattr(self, "lbl_psmove_swatch"):
            r, g, b = pm.get("sphere_rgb", (0, 67, 156))
            swatch_css = f"background-color: rgb({r}, {g}, {b}); border: 1px solid #CBD5E1; border-radius: 6px;"
            self._set_style_if_changed(self.lbl_psmove_swatch, swatch_css)

    def _update_ds4_ui_readout(self):
        if not hasattr(self, "lbl_ds4_status") or not hasattr(self, "lbl_ds4_accel"):
            return
        if self.cfg.get("camera_mode") != "ds4" and self.controller.devices._ds4 is None:
            return
        try:
            st = self.controller.devices.get_ds4_readout()
        except Exception:
            return
        if st.get("is_connected"):
            # Reset DS4 auto-reconnect backoff on active connection
            self._ds4_reconnect_backoff_s = 1.0
            self._ds4_next_reconnect_ts = 0.0
            if hasattr(self, "ds4_disconnected_box"):
                self.ds4_disconnected_box.setVisible(False)
            if hasattr(self, "ds4_info_frame"):
                self.ds4_info_frame.setVisible(True)

            ctrl_name = st.get("controller_name", "DualShock 4")
            conn_type = st.get("connection_type", "Connected")
            charging_str = st.get("charging_str", "")
            batt = st.get("battery_pct", 0)
            is_bt = "bluetooth" in str(conn_type).lower() or "bt" in str(conn_type).lower()
            conn_kind = "bluetooth" if is_bt else "usb"

            if st.get("imu_frozen", False):
                if hasattr(self, "_refresh_ds4_conn_badge_icon"):
                    self._refresh_ds4_conn_badge_icon(conn_kind, error=True)
                self._set_text_if_changed(
                    self.lbl_ds4_status,
                    f"{ctrl_name} — Motion sensor paused; plug in via USB cable.",
                )
                self._set_style_if_changed(
                    self.lbl_ds4_status,
                    f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; color: {PALETTE['status_err']}; background: transparent; border: none;",
                )
            else:
                if hasattr(self, "_refresh_ds4_conn_badge_icon"):
                    self._refresh_ds4_conn_badge_icon(conn_kind, error=False)
                self._set_text_if_changed(
                    self.lbl_ds4_status,
                    f"{ctrl_name} • Battery {batt}%{charging_str}",
                )
                self._set_style_if_changed(
                    self.lbl_ds4_status,
                    f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; color: {PALETTE['ps_blue']}; background: transparent; border: none;",
                )

            if self.lbl_ds4_accel.isVisible():
                ax, ay, az = st.get("accel_g", (0.0, 0.0, 0.0))
                tot = st.get("total_g", 0.0)
                act_btns = st.get("buttons", [])
                btn_str = f"  |  Buttons: {', '.join(act_btns)}" if act_btns else ""

                if st.get("imu_frozen", False):
                    self._set_text_if_changed(
                        self.lbl_ds4_accel,
                        f"3D Accelerometer: 0.00G (IMU Inactive/Zeroed over BT)  |  Buttons: {', '.join(act_btns) if act_btns else 'None'}",
                    )
                    self._set_style_if_changed(
                        self.lbl_ds4_accel,
                        f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 600; color: {PALETTE['status_err']}; background: transparent; border: none;",
                    )
                else:
                    self._set_text_if_changed(
                        self.lbl_ds4_accel,
                        f"3D Accelerometer: X: {ax:+.2f}G  |  Y: {ay:+.2f}G  |  Z: {az:+.2f}G  |  |G|: {tot:.2f}G{btn_str}",
                    )
                    self._set_style_if_changed(
                        self.lbl_ds4_accel,
                        f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;",
                    )
        else:
            if hasattr(self, "ds4_disconnected_box"):
                self.ds4_disconnected_box.setVisible(True)
            if hasattr(self, "ds4_info_frame"):
                self.ds4_info_frame.setVisible(False)
            if st.get("device_present"):
                det_name = st.get("controller_name", "DualShock 4")
                det_str = st.get("connection_type", "")
                if hasattr(self, "lbl_ds4_conn_title"):
                    self._set_text_if_changed(self.lbl_ds4_conn_title, f"{det_name} detected {det_str}")
                if hasattr(self, "lbl_ds4_conn_info"):
                    self._set_text_if_changed(self.lbl_ds4_conn_info, f"Connecting to {det_name} {det_str}...")
                self._set_text_if_changed(self.lbl_ds4_status, f"Status: {det_name} detected {det_str} (Connecting...)")
                self._set_style_if_changed(
                    self.lbl_ds4_status,
                    f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {PALETTE['status_warn']}; background: transparent; border: none;",
                )
                now_ts = time.monotonic()
                next_ts = getattr(self, "_ds4_next_reconnect_ts", 0.0)
                if (
                    now_ts >= next_ts
                    and not self.controller.devices.is_connecting_ds4
                    and not getattr(self, "is_tracking_active", False)
                ):
                    backoff = getattr(self, "_ds4_reconnect_backoff_s", 1.0)
                    self._ds4_next_reconnect_ts = now_ts + backoff
                    self._ds4_reconnect_backoff_s = min(8.0, backoff * 2.0)

                    def _done(ok):
                        if ok:
                            self._ds4_reconnect_backoff_s = 1.0
                            self._ds4_next_reconnect_ts = 0.0
                        if getattr(self, "_is_closing", False):
                            return
                        try:
                            QtCore.QMetaObject.invokeMethod(self, "_finish_ds4_reconnect", Qt.ConnectionType.QueuedConnection)
                        except (RuntimeError, Exception):
                            pass

                    self.controller.devices.connect_ds4_async(callback=_done)
            else:
                self._ds4_reconnect_backoff_s = 1.0
                self._ds4_next_reconnect_ts = 0.0
                if hasattr(self, "lbl_ds4_conn_title"):
                    self._set_text_if_changed(self.lbl_ds4_conn_title, "DualShock® 4 not connected")
                if hasattr(self, "lbl_ds4_conn_info"):
                    self._set_text_if_changed(self.lbl_ds4_conn_info, "Connect via USB cable or pair via Windows Bluetooth Settings.")
                self._set_text_if_changed(
                    self.lbl_ds4_status,
                    "Status: Controller Disconnected (Connect via USB cable or pair via Bluetooth.)",
                )
                self._set_style_if_changed(
                    self.lbl_ds4_status,
                    f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {PALETTE['text_muted']}; background: transparent; border: none;",
                )
            if self.lbl_ds4_accel.isVisible():
                self._set_text_if_changed(self.lbl_ds4_accel, "3D Accelerometer: Disconnected")
                self._set_style_if_changed(
                    self.lbl_ds4_accel,
                    f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; color: {PALETTE['text_muted']}; background: transparent; border: none;",
                )
        self._update_start_button_state()


__all__ = ["UIDeviceReadoutMixin"]
