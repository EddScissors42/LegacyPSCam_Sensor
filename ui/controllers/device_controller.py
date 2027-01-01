"""
Device Controller for Legacy PSCam Sensor.
Handles secondary peripherals: Phone Camera WebApp and DualShock 4 Controller
(with native PlayStation Move ZCM2 emulation).
Decoupled from Qt UI presentation. Fully lazy via PEP 562.
"""
import sys
import math
import threading
import time
from typing import Optional, Tuple, Dict, Any, Callable

from sensor.config_manager import ConfigManager, parse_preset


def _log_dev_ctrl_warn(key: str, message: str, interval_s: float = 15.0) -> None:
    """Emits a rate-limited device controller warning to `session.log` without raising."""
    try:
        from sensor.session_logger import get_session_logger
        get_session_logger().log_throttled(key, "WARN", "DEVICE_CTRL", message, interval_s=interval_s)
    except (ImportError, OSError, RuntimeError, AttributeError):
        return


class DeviceController:
    """
    Manages non-optical hardware and network inputs:
    - Smartphone Camera WebApp (Wi-Fi HTTPS/WSS + QR Code)
    - DualShock 4 & compatible clone controllers (Bluetooth/USB HID -> PS Move ZCM2)
    """
    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.cfg_mgr = config_manager or ConfigManager()
        self.cfg = self.cfg_mgr.config

        # Lazy references & non-blocking DS4 probe/connect state
        self._ds4 = None
        self._ds4_conn_lock = threading.Lock()
        self._is_connecting_ds4 = False
        self._ds4_probe_lock = threading.Lock()
        self._ds4_probe_cache: Dict[str, Any] = {"is_connected": False, "device_present": False}
        self._ds4_probe_ts: float = 0.0
        self._ds4_probe_inflight: bool = False
        self._last_phone_cam_conn = None
        self._phone_start_lock = threading.Lock()
        self._starting_lock = threading.Lock()  # guards only the two "starting" flags
        self._phone_starting: bool = False
        self._phone_ctrl_start_lock = threading.Lock()
        self._phone_ctrl_starting: bool = False
        # DS4 auto-reconnect backoff (driven by the 150 ms UI readout): 1 s, doubling up to 8 s
        self._ds4_reconnect_backoff_s: float = 1.0
        self._ds4_next_reconnect_ts: float = 0.0

    @property
    def is_connecting_ds4(self) -> bool:
        with self._ds4_conn_lock:
            return self._is_connecting_ds4

    # =========================================================================
    # PHONE CAMERA / UNIFIED PHONE WEBAPP (WI-FI HTTPS/WSS)
    # =========================================================================
    def is_unified_webapp_enabled(self) -> bool:
        return bool(self.cfg.get("webapp_controller_enabled", True))

    def ensure_phone_cam_server_started(self):
        """Starts PhoneWebAppServer (:8445) when experimental WebApp Controller is enabled, else PhoneCameraServer (:8443)."""
        if self.is_unified_webapp_enabled():
            from webapp.server import get_phone_webapp_server
            with self._phone_start_lock:
                srv = get_phone_webapp_server()
                srv.dark_mode = bool(self.cfg.get("dark_mode", False))
                srv.skalitz_js = bool(self.cfg.get("webapp_skalitz_js", True))
                srv.pose_record = bool(self.cfg.get("webapp_pose_record", False))
                if not srv.running:
                    srv.start()
                return srv

        import sensor
        with self._phone_start_lock:
            srv = sensor.get_phone_camera_server(port=int(self.cfg.get("phone_cam_port", 8443)))
            srv.dark_mode = bool(self.cfg.get("dark_mode", False))
            just_started = not srv.running
            if just_started:
                srv.start()
            w, h, fps = parse_preset(self.cfg.get("phone_cam_preset", "640x480 @ 30 FPS"))
            # Preserve the live lens chosen on the phone while a client is connected
            lens = str(self.cfg.get("phone_cam_lens", "user")).strip().lower() if (just_started or not srv.is_client_connected) else None
            srv.configure_stream(width=w, height=h, fps=fps, lens=lens)
            return srv

    def is_phone_cam_server_running(self) -> bool:
        """Non-blocking check for whether the active Phone server is already running."""
        if self.is_unified_webapp_enabled():
            if "webapp.server" not in sys.modules:
                return False
            try:
                from webapp.server import get_phone_webapp_server
                return bool(get_phone_webapp_server().running)
            except Exception:
                return False
        if "sensor.phone_camera" not in sys.modules:
            return False
        try:
            import sensor
            srv = sensor.get_phone_camera_server(port=int(self.cfg.get("phone_cam_port", 8443)))
            return bool(srv.running)
        except Exception:
            return False

    def start_phone_cam_server_async(self, callback: Optional[Callable[[bool], None]] = None) -> None:
        """Starts Phone Camera TLS/HTTPS server off the Qt main thread so RSA-2048 keygen never freezes the UI."""
        with self._starting_lock:  # not the start lock: the worker holds that one through the key generation
            if self._phone_starting:
                return
            self._phone_starting = True

        def _worker():
            ok = False
            try:
                srv = self.ensure_phone_cam_server_started()
                ok = bool(srv and srv.running)
            except Exception:
                ok = False
            finally:
                with self._starting_lock:
                    self._phone_starting = False
            if callback:
                try:
                    callback(ok)
                except Exception as exc:
                    _log_dev_ctrl_warn("phone_cam_start_cb_err", f"Phone Camera start callback failed: {exc}")

        threading.Thread(target=_worker, daemon=True, name="PhoneCamStartThread").start()

    def get_phone_cam_url(self, rotate_token: bool = False) -> str:
        srv = self.ensure_phone_cam_server_started()
        if self.is_unified_webapp_enabled():
            if rotate_token:
                srv.regenerate_token()
            return srv.get_url()
        if rotate_token:
            srv.rotate_session_token()
        return srv.get_connect_url()

    def list_phone_cam_ips(self) -> Tuple[list, str]:
        """Returns (ranked_interfaces, active_ip) for the Phone Camera QR selector."""
        srv = self.ensure_phone_cam_server_started()
        items = srv.list_local_lan_ips()
        active_ip = srv.get_active_ip()
        return items, active_ip

    def set_phone_cam_ip(self, ip: str) -> str:
        """Selects which local LAN IPv4 address should be used for Phone Camera QR pairing."""
        srv = self.ensure_phone_cam_server_started()
        return srv.set_preferred_ip(ip)

    def get_phone_cam_firewall_status(self) -> Dict[str, Any]:
        """Checks Windows Defender Firewall for Phone Camera / WebApp WITHOUT starting any HTTPS server."""
        from sensor.phone_camera import PhoneCameraServer

        if self.is_unified_webapp_enabled():
            port = 8445
            if "webapp.server" in sys.modules:
                try:
                    import webapp.server as _pw_mod
                    srv = getattr(_pw_mod, "_GLOBAL_PHONE_WEBAPP_SERVER", None)
                    if srv is not None and srv.running:
                        port = int(srv.actual_port)
                except (ImportError, AttributeError, TypeError, ValueError) as exc:
                    _log_dev_ctrl_warn("webapp_fw_port_err", f"Failed to read Phone WebApp active port: {exc}")
        else:
            port = int(self.cfg.get("phone_cam_port", 8443))
            if "sensor.phone_camera" in sys.modules:
                try:
                    import sensor.phone_camera as _pcam_mod
                    srv = getattr(_pcam_mod, "_GLOBAL_PHONE_CAMERA_SERVER", None)
                    if srv is not None and srv.running:
                        port = int(srv.actual_port)
                except (ImportError, AttributeError, TypeError, ValueError) as exc:
                    _log_dev_ctrl_warn("phone_cam_fw_port_err", f"Failed to read Phone Camera active port: {exc}")

        kind = "Phone WebApp" if self.is_unified_webapp_enabled() else "Phone Camera"
        fw = dict(PhoneCameraServer.check_windows_firewall_rule(port, rule_name=f"Legacy PSCam Sensor ({kind})"))
        fw.setdefault("port", port)
        return fw

    def stop_inactive_phone_server(self) -> None:
        """Stops whichever phone camera/webapp server is NOT currently selected by webapp_controller_enabled."""
        if self.is_unified_webapp_enabled():
            if "sensor.phone_camera" in sys.modules:
                try:
                    import sensor.phone_camera as _pcam_mod
                    srv = getattr(_pcam_mod, "_GLOBAL_PHONE_CAMERA_SERVER", None)
                    if srv is not None and srv.running:
                        srv.stop()
                except Exception as exc:
                    _log_dev_ctrl_warn("stop_inactive_pcam_err", f"Failed to stop inactive Phone Camera server: {exc}")
        else:
            if "webapp.server" in sys.modules:
                try:
                    import webapp.server as _pw_mod
                    srv = getattr(_pw_mod, "_GLOBAL_PHONE_WEBAPP_SERVER", None)
                    if srv is not None and srv.running:
                        srv.stop()
                except Exception as exc:
                    _log_dev_ctrl_warn("stop_inactive_webapp_err", f"Failed to stop inactive Phone WebApp server: {exc}")

    def allow_phone_cam_firewall_async(self, callback: Optional[Callable[[bool, str], None]] = None):
        """Adds the Windows Defender Firewall inbound rule on a background thread (never blocks Qt UI)."""
        srv = self.ensure_phone_cam_server_started()
        port = srv.actual_port

        def worker():
            if hasattr(srv, "ensure_windows_firewall_rule"):
                ok, msg = srv.ensure_windows_firewall_rule(port)
            else:
                ok, msg = srv.add_windows_firewall_rule(port)
            if callback:
                callback(ok, msg)

        threading.Thread(target=worker, daemon=True, name="PhoneCamFirewallThread").start()

    def render_pairing_qr_image(self, rotate_token: bool = False):
        """Generates PIL Image of pairing QR code."""
        import sensor
        url = self.get_phone_cam_url(rotate_token=rotate_token)
        try:
            pil_qr = sensor.QRCodeGenerator.render_pil_image(
                url,
                box_size_px=154 * 2,
                fg_color=(15, 23, 42, 255),
                bg_color=(255, 255, 255, 255),
                quiet_zone=2,
            )
            return pil_qr, url
        except Exception as e:
            print(f"[WARN] Failed to render Phone Camera QR Code: {e}")
            return None, url

    def update_phone_cam_preset(self, preset_str: str):
        self.cfg["phone_cam_preset"] = preset_str
        self.cfg_mgr.save()
        w, h, fps = parse_preset(preset_str)
        import sensor
        srv = sensor.get_phone_camera_server()
        srv.configure_stream(width=w, height=h, fps=fps)

    def set_phone_cam_dark_mode(self, enabled: bool) -> None:
        """Pushes PC Light/Dark theme live to the active Phone WebApp if running."""
        if not self.is_phone_cam_server_running():
            return
        try:
            if self.is_unified_webapp_enabled():
                from webapp.server import get_phone_webapp_server
                get_phone_webapp_server().set_dark_mode(bool(enabled))
                return
            import sensor
            srv = sensor.get_phone_camera_server()
            if hasattr(srv, "set_dark_mode"):
                srv.set_dark_mode(bool(enabled))
        except Exception as exc:
            _log_dev_ctrl_warn("phone_cam_theme_err", f"Failed to push theme to Phone Camera server: {exc}")

    def disconnect_phone_webapp_slot(self, slot_idx: int) -> bool:
        """Disconnects a single player slot (0..5) in Unified Phone WebApp mode."""
        if not self.is_unified_webapp_enabled():
            return False
        from webapp.server import get_phone_webapp_server
        return bool(get_phone_webapp_server().disconnect_slot(int(slot_idx)))

    def disconnect_phone_cam(self, rotate_token: bool = True):
        if self.is_unified_webapp_enabled():
            from webapp.server import get_phone_webapp_server
            get_phone_webapp_server().disconnect_all(rotate_token=rotate_token)
            return
        import sensor
        srv = sensor.get_phone_camera_server()
        srv.disconnect_client(rotate_token=rotate_token)

    def get_phone_cam_status(self) -> Dict[str, Any]:
        """Returns snapshot of Phone Camera (or Unified Phone WebApp) server and client status."""
        if self.is_unified_webapp_enabled():
            from webapp.server import get_phone_webapp_server
            st = get_phone_webapp_server().get_status()
            conn_cnt = int(st.get("connected_count", 0))
            slots = st.get("slots") or []
            active = next((s for s in slots if s.get("connected")), None)
            ll_ok = bool(st.get("legacylab_detected", False))
            ll_name = st.get("legacylab_console") or "Legacy Lab"
            if active is not None:
                dev = active.get("profile_name") or active.get("device_name") or "Smartphone"
                mode_lbl = "Camera" if active.get("scoring_mode") == "camera" else "Hand Tracking"
                ll_lbl = f"Legacy Lab ({ll_name})" if active.get("ll_connected") else ("Legacy Lab Ready" if ll_ok else "Waiting for Legacy Lab")
                info_txt = f"{dev} connected • {mode_lbl} • {ll_lbl}"
            else:
                info_txt = f"Ready ({ll_name} detected)" if ll_ok else "Waiting for Legacy Lab"
            return {
                "is_connected": conn_cnt > 0,
                "info_text": info_txt,
                "device_name": (active.get("device_name") if active else "Phone WebApp"),
                "client_ip": "",
                "client_lens": "user",
                "width": 640,
                "height": 480,
                "fps": float(active.get("hz", 0.0)) if active else 0.0,
                "target_fps": 60,
                "streaming_active": bool(active.get("in_song", False)) if active else False,
                "unified_webapp": True,
                "legacylab_detected": ll_ok,
                "slots": slots,
                "max_slots": int(st.get("max_slots", 6)),
            }

        import sensor
        srv = sensor.get_phone_camera_server()
        is_conn = bool(srv.is_client_connected)
        lens_lbl = "Rear Camera" if srv.client_lens == "environment" else "Front Camera"
        if srv.streaming_active:
            fps_disp = srv.measured_fps if srv.measured_fps > 0.5 else float(srv.target_fps)
            stream_lbl = f"{srv.actual_w}x{srv.actual_h} @ {fps_disp:.0f} FPS"
        else:
            stream_lbl = "Standby (Cool Mode)"
        info_txt = (
            f"{srv.client_device_name} connected ({srv.client_ip} • "
            f"{stream_lbl} • {lens_lbl})"
        ) if is_conn else "Disconnected"

        res = {
            "is_connected": is_conn,
            "info_text": info_txt,
            "device_name": srv.client_device_name,
            "client_ip": srv.client_ip,
            "client_lens": srv.client_lens,
            "width": srv.actual_w,
            "height": srv.actual_h,
            "fps": srv.measured_fps,
            "target_fps": srv.target_fps,
            "streaming_active": srv.streaming_active,
        }
        return res

    @staticmethod
    def describe_phone_cam_link(st: Dict[str, Any]) -> str:
        """Link line shown under a connected phone: `info_text` when the status has one, else built from it."""
        info_txt = st.get("info_text")
        if info_txt:
            return info_txt
        lens_lbl = "Rear Camera" if st.get("client_lens") == "environment" else "Front Camera"
        if st.get("streaming_active"):
            fps_disp = st.get("fps", 0.0) if st.get("fps", 0.0) > 0.5 else float(st.get("target_fps", 30))
            stream_lbl = f"{st.get('width', 640)}x{st.get('height', 480)} @ {fps_disp:.0f} FPS"
        else:
            stream_lbl = "Standby (Cool Mode)"
        return (
            f"{st.get('device_name', 'Smartphone')} connected ({st.get('client_ip', '127.0.0.1')} • "
            f"{stream_lbl} • {lens_lbl})"
        )

    @staticmethod
    def describe_webapp_slot(sst: Dict[str, Any], idx: int) -> Dict[str, Any]:
        """
        Row text of Phone WebApp player slot `idx` (0-based): title, sub, connected, active
        (connected or reserved) and rgb (the player colour as an int tuple, None for an empty slot).
        """
        connected = bool(sst.get("connected", False))
        reserved = bool(sst.get("reserved", False))
        if not (connected or reserved):
            return {"title": f"P{idx + 1}", "sub": "Empty slot", "connected": False, "active": False, "rgb": None}
        rgb = sst.get("rgb") or [0, 112, 209]
        r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
        name = sst.get("profile_name") or sst.get("device_name") or "Phone"
        hz = float(sst.get("hz", 0.0) or 0.0)
        hz_s = f" • {hz:.0f} Hz" if hz > 1.0 else ""
        return {
            "title": f"P{idx + 1} • {name}",
            "sub": f"Connected{hz_s}" if connected else "Reconnecting...",
            "connected": connected,
            "active": True,
            "rgb": (r, g, b),
        }

    # =========================================================================
    # PHONE CONTROLLER WEBAPP (WI-FI SMARTPHONE MOTION CONTROLLER -> PS MOVE ZCM2)
    # =========================================================================
    def get_phone_ctrl_server(self):
        """Returns the singleton PhoneControllerServer configured with the saved port."""
        from sensor.phone_controller import get_phone_controller_server
        port = int(self.cfg.get("phone_ctrl_port", 8444))
        return get_phone_controller_server(port=port)

    def ensure_phone_ctrl_server_started(self):
        """Starts the Phone Controller HTTPS/WSS server if not running and applies saved config."""
        with self._phone_ctrl_start_lock:
            srv = self.get_phone_ctrl_server()
            srv.sensitivity = float(self.cfg.get("phone_ctrl_sensitivity", 1.0))
            srv.sync_feedback = bool(self.cfg.get("phone_ctrl_sync_feedback", True))
            srv.dark_mode = bool(self.cfg.get("dark_mode", False))
            if not srv.running:
                srv.start()
            return srv

    def is_phone_ctrl_server_running(self) -> bool:
        """Non-blocking check for whether the Phone Controller server is already running."""
        if "sensor.phone_controller" not in sys.modules:
            return False
        try:
            import sensor.phone_controller as _pc_mod
            srv = getattr(_pc_mod, "_GLOBAL_PHONE_CTRL_SERVER", None)
            return bool(srv is not None and srv.running)
        except Exception:
            return False

    def start_phone_ctrl_server_async(self, callback: Optional[Callable[[bool], None]] = None) -> None:
        """Starts the Phone Controller TLS/HTTPS server off the Qt main thread."""
        with self._starting_lock:
            if self._phone_ctrl_starting:
                return
            self._phone_ctrl_starting = True

        def _worker():
            ok = False
            try:
                srv = self.ensure_phone_ctrl_server_started()
                ok = bool(srv and srv.running)
            except Exception:
                ok = False
            finally:
                with self._starting_lock:
                    self._phone_ctrl_starting = False
            if callback:
                try:
                    callback(ok)
                except Exception as exc:
                    _log_dev_ctrl_warn("phone_ctrl_start_cb_err", f"Phone Controller start callback failed: {exc}")

        threading.Thread(target=_worker, daemon=True, name="PhoneCtrlStartThread").start()

    def list_phone_ctrl_ips(self) -> Tuple[list, str]:
        """Returns (ranked_interfaces, active_ip) for the Phone Controller QR selector."""
        srv = self.get_phone_ctrl_server()
        return srv.list_local_lan_ips(), srv.get_active_ip()

    def set_phone_ctrl_ip(self, ip: str) -> str:
        """Selects which local LAN IPv4 address should be used for Phone Controller QR pairing."""
        srv = self.get_phone_ctrl_server()
        return srv.set_preferred_ip(ip)

    def render_phone_ctrl_qr_image(self, rotate_token: bool = False):
        """Generates a 2x HiDPI PIL Image of the Phone Controller pairing QR code and its URL."""
        import sensor
        srv = self.get_phone_ctrl_server()
        if not srv.running:
            return None, ""
        if rotate_token:
            srv.regenerate_token()
        url = srv.get_url()
        try:
            pil_qr = sensor.QRCodeGenerator.render_pil_image(
                url,
                box_size_px=150 * 2,
                fg_color=(15, 23, 42, 255),
                bg_color=(255, 255, 255, 255),
                quiet_zone=2,
            )
            return pil_qr, url
        except Exception as e:
            print(f"[WARN] Failed to render Phone Controller QR Code: {e}")
            return None, url

    def get_phone_ctrl_firewall_status(self) -> Dict[str, Any]:
        """Checks Windows Defender Firewall for Phone Controller WITHOUT waking an uninstantiated server."""
        from sensor.phone_camera import PhoneCameraServer

        port = int(self.cfg.get("phone_ctrl_port", 8444))
        if "sensor.phone_controller" in sys.modules:
            try:
                import sensor.phone_controller as _pc_mod
                srv = getattr(_pc_mod, "_GLOBAL_PHONE_CTRL_SERVER", None)
                if srv is not None and srv.running:
                    port = int(srv.actual_port)
            except (ImportError, AttributeError, TypeError, ValueError) as exc:
                _log_dev_ctrl_warn("phone_ctrl_fw_port_err", f"Failed to read Phone Controller active port: {exc}")
        fw = dict(PhoneCameraServer.check_windows_firewall_rule(port, rule_name="Legacy PSCam Sensor (Phone Controller)"))
        fw.setdefault("port", port)
        return fw

    def allow_phone_ctrl_firewall_async(self, callback: Optional[Callable[[bool, str], None]] = None) -> None:
        """Adds the Windows Defender Firewall inbound rule for Phone Controller on a background thread."""
        try:
            srv = self.get_phone_ctrl_server()
            port = srv.actual_port if srv.running else int(self.cfg.get("phone_ctrl_port", 8444))
        except Exception:
            port = int(self.cfg.get("phone_ctrl_port", 8444))

        def _worker():
            try:
                from sensor.phone_controller import PhoneControllerServer
                ok, msg = PhoneControllerServer.add_windows_firewall_rule(port)
            except Exception as e:
                ok, msg = False, str(e)
            if callback:
                try:
                    callback(bool(ok), str(msg))
                except Exception as exc:
                    _log_dev_ctrl_warn("phone_ctrl_fw_cb_err", f"Phone Controller firewall callback failed: {exc}")

        threading.Thread(target=_worker, daemon=True, name="PhoneCtrlFirewallThread").start()

    def regenerate_phone_ctrl_token(self) -> bool:
        """Rotates the Phone Controller session token if the server is running."""
        srv = self.get_phone_ctrl_server()
        if not srv.running:
            return False
        srv.regenerate_token()
        return True

    def set_phone_ctrl_sensitivity(self, sens: float) -> None:
        self.cfg["phone_ctrl_sensitivity"] = float(sens)
        try:
            self.get_phone_ctrl_server().sensitivity = float(sens)
        except Exception as exc:
            _log_dev_ctrl_warn("phone_ctrl_sens_err", f"Failed to update Phone Controller sensitivity: {exc}")
        self.cfg_mgr.save()

    def set_phone_ctrl_sync_feedback(self, enabled: bool) -> None:
        self.cfg["phone_ctrl_sync_feedback"] = bool(enabled)
        try:
            self.get_phone_ctrl_server().sync_feedback = bool(enabled)
        except Exception as exc:
            _log_dev_ctrl_warn("phone_ctrl_sync_err", f"Failed to update Phone Controller feedback sync: {exc}")
        self.cfg_mgr.save()

    def set_phone_ctrl_dark_mode(self, enabled: bool) -> None:
        """Pushes PC Light/Dark theme live to the Phone Controller WebApp if running."""
        if not self.is_phone_ctrl_server_running():
            return
        try:
            self.get_phone_ctrl_server().set_dark_mode(bool(enabled))
        except Exception as exc:
            _log_dev_ctrl_warn("phone_ctrl_theme_err", f"Failed to push theme to Phone Controller server: {exc}")

    def remove_phone_ctrl_slot(self, slot_idx: int) -> bool:
        """Explicitly removes a player from slot 0..3 and frees its exclusive reconnect reservation."""
        try:
            return bool(self.get_phone_ctrl_server().remove_slot(int(slot_idx)))
        except Exception:
            return False

    def disconnect_phone_ctrl(self, rotate_token: bool = True) -> None:
        srv = self.get_phone_ctrl_server()
        srv.stop_psmove_streaming()
        if rotate_token:
            srv.regenerate_token()

    def get_phone_ctrl_status(self) -> Dict[str, Any]:
        """Returns live Phone Controller pairing, IMU, and PS Move streaming snapshot."""
        srv = self.get_phone_ctrl_server()
        return srv.get_status()

    # =========================================================================
    # DUALSHOCK 4 CONTROLLER
    # =========================================================================
    def get_ds4(self):
        if self._ds4 is None:
            with self._ds4_conn_lock:
                if self._ds4 is None:
                    import sensor
                    ds4 = sensor.get_ds4_controller()
                    ds4.hand = str(self.cfg.get("ds4_hand", "right"))
                    ds4.sensitivity = float(self.cfg.get("ds4_sensitivity", 1.0))
                    ds4.permissive_mode = bool(self.cfg.get("ds4_permissive_mode", True))
                    ds4.sync_lightbar = bool(self.cfg.get("ds4_sync_lightbar", True))
                    self._ds4 = ds4
        return self._ds4

    def _init_ds4_config(self):
        ds4 = self.get_ds4()
        ds4.hand = str(self.cfg.get("ds4_hand", "right"))
        ds4.sensitivity = float(self.cfg.get("ds4_sensitivity", 1.0))
        ds4.permissive_mode = bool(self.cfg.get("ds4_permissive_mode", True))
        ds4.sync_lightbar = bool(self.cfg.get("ds4_sync_lightbar", True))

    def get_ds4_readout(self) -> Dict[str, Any]:
        """Returns structured dictionary of DualShock 4 connection, battery and IMU metrics."""
        ds4 = self.get_ds4()
        is_conn = ds4.is_connected
        if is_conn:
            st = ds4.state
            charging_str = " [Charging]" if st.is_charging else ""
            conn_type = "Connected on USB" if ds4.is_usb else "Connected via Bluetooth"
            ctrl_name = getattr(st, "controller_name", "DualShock 4")
            ax, ay, az = st.accel_g
            tot = math.sqrt(ax * ax + ay * ay + az * az)
            act_btns = [b.upper() for b, pressed in st.buttons.items() if pressed]
            imu_frozen = bool(getattr(st, "imu_frozen", False))

            rate = st.sample_rate_hz if (time.perf_counter() - getattr(st, "last_update_ts", 0.0) < 1.0) else 0.0

            return {
                "is_connected": True,
                "controller_name": ctrl_name,
                "connection_type": conn_type,
                "sample_rate_hz": rate,
                "battery_pct": st.battery_pct,
                "is_charging": st.is_charging,
                "charging_str": charging_str,
                "imu_frozen": imu_frozen,
                "accel_g": (ax, ay, az),
                "total_g": tot,
                "buttons": act_btns,
            }

        # Controller is not connected: return cached snapshot immediately (<0.01ms on Qt UI thread)
        # and refresh Win32 SetupAPI HID enumeration asynchronously at most once per 1.0s.
        self._trigger_ds4_probe_async()
        with self._ds4_probe_lock:
            return dict(self._ds4_probe_cache)

    def _trigger_ds4_probe_async(self, min_interval_s: float = 1.0) -> None:
        now = time.perf_counter()
        with self._ds4_probe_lock:
            if self._ds4_probe_inflight or (now - self._ds4_probe_ts) < min_interval_s:
                return
            self._ds4_probe_inflight = True
            perm = bool(self.cfg.get("ds4_permissive_mode", True))

        def _probe_worker():
            result: Dict[str, Any] = {"is_connected": False, "device_present": False}
            try:
                from sensor.ds4_controller import find_ds4_devices, detect_controller_name
                paths = find_ds4_devices(permissive=perm)
                if paths:
                    is_usb = any(
                        "bth" not in p.lower() and "bluetooth" not in p.lower() and "00001124" not in p.lower()
                        for p in paths
                    )
                    detected_type = "on USB" if is_usb else "via Bluetooth"
                    detected_name = detect_controller_name(paths[0])
                    result = {
                        "is_connected": False,
                        "device_present": True,
                        "controller_name": detected_name,
                        "connection_type": detected_type,
                        "open_denied": bool(self._ds4 is not None and self._ds4.open_denied),
                    }
            except Exception as exc:
                _log_dev_ctrl_warn("ds4_probe_err", f"Background DualShock 4 HID probe failed: {exc}", interval_s=30.0)
            finally:
                with self._ds4_probe_lock:
                    self._ds4_probe_cache = result
                    self._ds4_probe_ts = time.perf_counter()
                    self._ds4_probe_inflight = False

        threading.Thread(target=_probe_worker, daemon=True, name="DS4ProbeThread").start()

    def connect_ds4_async(self, callback: Optional[Callable[[bool], None]] = None):
        """Asynchronously attempts connection to DualShock 4 (single source of truth for connection state)."""
        with self._ds4_conn_lock:
            if self._is_connecting_ds4:
                return
            self._is_connecting_ds4 = True
        perm = bool(self.cfg.get("ds4_permissive_mode", True))

        def worker():
            ok = False
            try:
                ds4 = self.get_ds4()
                if ds4.is_connected:
                    ok = True
                else:
                    ok = ds4.connect(permissive=perm)
                    if ok:
                        ds4.trigger_rumble(small=140, large=80, duration_sec=0.15)
            except Exception:
                ok = False
            finally:
                with self._ds4_conn_lock:
                    self._is_connecting_ds4 = False
            if callback:
                try:
                    callback(ok)
                except Exception as exc:
                    _log_dev_ctrl_warn("ds4_connect_cb_err", f"DS4 connect callback failed: {exc}")

        threading.Thread(target=worker, daemon=True, name="DS4ConnectThread").start()

    def reset_ds4_reconnect_backoff(self) -> None:
        """Makes the next automatic DS4 reconnect attempt immediate, with a 1 s backoff after it."""
        self._ds4_reconnect_backoff_s = 1.0
        self._ds4_next_reconnect_ts = 0.0

    def maybe_auto_reconnect_ds4(
        self, now: float, tracking_active: bool, on_done: Callable[[bool], None]
    ) -> bool:
        """
        Starts a background DS4 connect if the backoff allows it at monotonic time `now`, no connect
        is in flight and no tracking session runs. Each attempt doubles the wait (1, 2, 4, 8, 8 s...).
        A successful connect resets the backoff before `on_done(ok)` runs. Returns True if started.
        """
        if not (now >= self._ds4_next_reconnect_ts and not self.is_connecting_ds4 and not tracking_active):
            return False
        backoff = self._ds4_reconnect_backoff_s
        self._ds4_next_reconnect_ts = now + backoff
        self._ds4_reconnect_backoff_s = min(8.0, backoff * 2.0)

        def _done(ok):
            if ok:
                self.reset_ds4_reconnect_backoff()
            on_done(ok)

        self.connect_ds4_async(callback=_done)
        return True

    def disconnect_ds4(self):
        if self._ds4 is not None:
            try:
                self._ds4.disconnect()
            except Exception as exc:
                _log_dev_ctrl_warn("ds4_disconnect_err", f"Failed to disconnect DualShock 4: {exc}")

    def trigger_test_rumble(self) -> bool:
        ds4 = self.get_ds4()
        perm = bool(self.cfg.get("ds4_permissive_mode", True))
        if not ds4.is_connected:
            ds4.connect(permissive=perm)
        if ds4.is_connected:
            ds4.trigger_rumble(small=180, large=120, duration_sec=0.35)
            return True
        return False

    def set_ds4_permissive(self, val: bool):
        self.cfg["ds4_permissive_mode"] = bool(val)
        self.get_ds4().permissive_mode = bool(val)
        self.cfg_mgr.save()

    def set_ds4_hand(self, hand: str):
        self.cfg["ds4_hand"] = hand
        self.get_ds4().hand = hand
        self.cfg_mgr.save()

    def set_ds4_sensitivity(self, sens: float):
        self.cfg["ds4_sensitivity"] = sens
        self.get_ds4().sensitivity = sens
        self.cfg_mgr.save()

    def set_ds4_sync_lightbar(self, enabled: bool):
        self.cfg["ds4_sync_lightbar"] = bool(enabled)
        self.get_ds4().sync_lightbar = bool(enabled)
        self.cfg_mgr.save()

    def get_psmove_readout(self) -> Dict[str, Any]:
        """Returns live PlayStation Move (ZCM2) emulator link status and sphere color feedback."""
        from sensor.kinect_emulator import get_kinect_emulator
        from sensor.psmove_shared_memory import get_psmove_bridge

        emu_st = get_kinect_emulator(self.cfg).get_status()
        fb = get_psmove_bridge().read_feedback()
        ds4 = self._ds4
        streaming = bool(ds4 is not None and ds4.is_connected and ds4.psmove_streaming)
        game_conn = bool(fb.get("game_connected", False)) and streaming
        sphere_rgb = tuple(fb.get("led_rgb", (0, 67, 156))) if game_conn else (0, 67, 156)
        game_name = emu_st.get("game_name", "")

        if game_conn:
            status_text = f"Connected to {game_name or 'Just Dance'} (ZCM2 Active)"
        elif streaming and emu_st.get("psmove_hooked"):
            status_text = f"Streaming to {game_name or 'Just Dance'} — Discovering PS Move..."
        elif streaming:
            status_text = "Streaming Ready — Waiting for Just Dance..."
        elif emu_st.get("psmove_hooked"):
            status_text = f"Hook Ready ({game_name}) — Click START CONTROLLER (DS4)"
        else:
            status_text = "Ready — Click START CONTROLLER (DS4) to emulate PS Move"

        return {
            "streaming": streaming,
            "game_connected": game_conn,
            "psmove_hooked": bool(emu_st.get("psmove_hooked", False)),
            "game_name": game_name,
            "sphere_rgb": sphere_rgb,
            "rumble": int(fb.get("rumble", 0)) if game_conn else 0,
            "status_text": status_text,
        }

    def cleanup(self):
        """Safely terminates all secondary device services without waking uninstantiated modules."""
        if self._ds4 is not None:
            try:
                self._ds4.disconnect()
            except Exception as exc:
                _log_dev_ctrl_warn("cleanup_ds4_err", f"DS4 cleanup warning: {exc}")
        if "sensor.phone_camera" in sys.modules:
            try:
                import sensor.phone_camera as _pcam_mod
                srv = getattr(_pcam_mod, "_GLOBAL_PHONE_CAMERA_SERVER", None)
                if srv is not None:
                    srv.stop()
            except Exception as exc:
                _log_dev_ctrl_warn("cleanup_pcam_err", f"Phone Camera server cleanup warning: {exc}")
        if "sensor.phone_controller" in sys.modules:
            try:
                import sensor.phone_controller as _pc_mod
                srv = getattr(_pc_mod, "_GLOBAL_PHONE_CTRL_SERVER", None)
                if srv is not None:
                    srv.stop()
            except Exception as exc:
                _log_dev_ctrl_warn("cleanup_pctrl_err", f"Phone Controller server cleanup warning: {exc}")
        if "webapp.server" in sys.modules:
            try:
                import webapp.server as _pw_mod
                srv = getattr(_pw_mod, "_GLOBAL_PHONE_WEBAPP_SERVER", None)
                if srv is not None:
                    srv.stop()
            except Exception as exc:
                _log_dev_ctrl_warn("cleanup_webapp_err", f"Phone WebApp server cleanup warning: {exc}")
