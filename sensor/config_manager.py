"""
Configuration Manager for Legacy PSCam Sensor.
Saves and loads user preferences to/from config.json.
"""
import sys
import copy
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_CONFIG = {
    "camera_mode": "pscam",  # "pscam", "webcam", "phone_cam", "phone_ctrl", or "ds4"
    "camera_index": 0,
    "webcam_index": -1,  # Last webcam picked by the user (-1 = none); survives PlayStation Camera mode
    "camera_orientation": 0,
    "ps4_camera_backend": "native",  # "native" (WinUSB direct) or "pscam4win" (legacy fallback)
    "ps4_eye": "right",              # "right" (default) or "left"
    "pscam_preset": "1280x800 @ 60 FPS",
    "webcam_preset": "640x480 @ 30 FPS",
    "phone_cam_preset": "640x480 @ 30 FPS",
    "phone_cam_port": 8443,
    "phone_cam_lens": "user",
    "phone_ctrl_port": 8444,
    "phone_ctrl_sensitivity": 1.0,
    "phone_ctrl_sync_feedback": True,
    "tracking_preset": "balanced",  # "performance", "balanced", "high", or "custom"
    "pose_model": "full",
    "infer_quality_mode": "auto",   # "low" (320p), "auto" (adaptive 640p-320p), or "high" (640p)
    "segmentation_mode": "fast",  # "fast" (80x60 neural silhouette in pixel blocks) or "accurate" (320x240 neural mask)
    "smoothing_alpha": 0.75,
    "detection_confidence": 0.50,
    "max_players": 1,
    "webcam_players": 1,  # webcam: 1 or 2 dancers (PS4 Camera always up to 4, phone camera 1)
    "infer_max_w_2p": 640,
    "target_height_m": 1.75,
    "hip_height_m": 1.0,
    "baseline_z_m": 2.2,
    "depth_gain": 0.78,
    "energy_scale": 1.0,
    "energy_z_scale": 1.0,
    "energy_deadzone_deg": 0.0,
    "root_sway_filter_enabled": True,
    "confidence_hold_enabled": True,
    "kinect_proportions_enabled": True,
    "body_output_pacing": True,
    "show_hud": True,
    "ballistic_jump_physics": True,
    "camera_x_slot_tracking": True,
    "camera_x_reverse_for_coach_selection": True,
    "camera_x_range_m": 2.2,
    "camera_x_deadzone": 0.025,
    "coach_assist_enabled": False,
    "coach_assist_multiplier": 1.0,
    "coach_assist_max_m": 1.20,
    "slot_snap_enabled": False,
    "slot_snap_gain": 1.0,
    "slot_snap_deadzone": 0.06,
    "tracking_tuning_version": 6,
    "person_lock_enabled": True,
    "inertial_coasting_enabled": True,
    "inertial_coasting_max_ms": 250,
    "dancer_lock_enabled": True,
    "dancer_lock_color_thresh": 0.35,
    "dancer_lock_roi_focus": True,
    "relay_1p_enabled": True,
    # 1P on slow PCs: MediaPipe keeps following through bigger frame-to-frame jumps below 15 poses/s
    "low_fps_tracking_assist": True,
    # 1P: for 6 s after a loss, a dancer reappearing near the same place uses the tracking gate
    "warm_reacquire_enabled": True,
    "arm_raise_gesture_enabled": True,
    "arm_raise_hold_seconds": 2.0,
    "ds4_hand": "right",
    "ds4_sensitivity": 1.0,
    "ds4_permissive_mode": True,
    "ds4_sync_lightbar": True,
    "stereo_mode": "sparse_metric",
    "emulate_kinect_enabled": True,
    "adaptive_phase_lead_enabled": True,
    "kinect_target_latency_ms": 0.0,
    "static_ghost_filter_enabled": True,
    "exclusion_zones": [],
    "room_memory_enabled": True,
    "room_calibration_cache": {},
    "dark_mode": False,
    "gpu_acceleration_enabled": False,
    "macos_gpu_delegate": True,  # macOS only: MediaPipe on Metal (see skalitz.engine.gpu_accelerator)
    "low_end_mode": False,
    "small_space_assist_enabled": False,
    "small_space_lateral_boost": 1.40,
    "webapp_controller_enabled": True,
    "webapp_skalitz_js": True,     # Skalitz JS (Lite) refines the camera pose on the phone
    "webapp_pose_record": False,   # writes the phone's pose points to logs/webapp_pose_*.jsonl (tuning)
    "ipc_bgra_fps_cap": 30.0,
    "ipc_silhouette_hz": 30.0,
    "tracking_fps_cap": 30.0,  # steady tracking rate (the PS4 Camera still captures at 60); 0 = every frame
    # Background Mode: lives in the system tray and starts tracking (no preview window) when Just Dance opens
    "background_mode_enabled": False,
    # Background Mode keeps a selected webcam open in standby so Legacy Lab cannot take it before tracking starts
    "webcam_hold_in_background": True,
    # Startup read-only check against GitHub Releases API (set to False to disable automatic startup network checks)
    "auto_check_updates": True,
}

PRESETS_PSCAM = [
    "1280x800 @ 60 FPS",
    "1280x800 @ 30 FPS",
    "1280x800 @ 15 FPS",
    "640x400 @ 120 FPS",
    "640x400 @ 60 FPS",
    "640x400 @ 30 FPS",
    "320x192 @ 240 FPS",
    "320x192 @ 120 FPS",
    "320x192 @ 60 FPS",
    "640x480 @ 60 FPS",
    "640x480 @ 30 FPS"
]

PRESETS_WEBCAM = [
    "640x480 @ 30 FPS",
    "1280x720 @ 30 FPS",
    "1920x1080 @ 30 FPS",
    "640x480 @ 60 FPS",
    "1280x720 @ 60 FPS"
]

PRESETS_PHONE_CAM = [
    "640x480 @ 30 FPS",
    "640x480 @ 60 FPS",
    "1280x720 @ 30 FPS",
    "1280x720 @ 60 FPS"
]


def parse_preset(preset_str):
    """
    Parses a string like '1280x800 @ 60 FPS' into (width, height, fps).
    """
    try:
        parts = preset_str.split('@')
        res_part = parts[0].strip()
        fps_part = parts[1].replace('FPS', '').strip()
        w, h = res_part.split('x')
        return int(w), int(h), int(fps_part)
    except Exception:
        return 640, 480, 30


def is_portable_mode() -> bool:
    """
    Checks whether the application should run in portable mode.
    Portable mode is enabled if:
    1. '--portable' is in sys.argv, or
    2. Environment variable 'LEGACY_PSCAM_PORTABLE' is set ('1', 'true'), or
    3. A file named 'portable.txt' or '.portable' exists next to the executable (or project root).
    """
    if "--portable" in sys.argv or os.environ.get("LEGACY_PSCAM_PORTABLE", "").strip().lower() in ("1", "true"):
        return True

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
    else:
        exe_dir = Path(__file__).resolve().parent.parent

    return (exe_dir / "portable.txt").exists() or (exe_dir / ".portable").exists()


def get_app_data_dir(portable: Optional[bool] = None) -> Path:
    """
    Returns the dedicated application directory for user configuration and logs.
    In standard mode (default):
      - Windows: %APPDATA%/LegacyPSCam_Sensor (e.g. C:/Users/<User>/AppData/Roaming/LegacyPSCam_Sensor)
      - macOS: ~/Library/Application Support/LegacyPSCam_Sensor
      - Other: ~/.config/LegacyPSCam_Sensor
      (`LEGACYPSCAM_DATA_DIR` overrides all of them; see sensor/platform_support.py)
    In portable mode:
      - Next to the executable (frozen) or project root (dev).
    Ensures the directory exists.
    """
    if portable is None:
        portable = is_portable_mode()

    if portable:
        if getattr(sys, "frozen", False):
            base = Path(sys.executable).resolve().parent
        else:
            base = Path(__file__).resolve().parent.parent
        return base

    from sensor.platform_support import user_data_root

    base = user_data_root()

    try:
        base.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"[WARN] Failed to create AppData directory at {base}: {e}. Falling back to home.")
        base = Path.home() / ".legacy_pscam_sensor"
        base.mkdir(parents=True, exist_ok=True)

    return base


def get_logs_dir(portable: Optional[bool] = None) -> Path:
    """
    Returns the dedicated directory for diagnostic session logs and telemetry CSVs.
    Always located in <AppData>/logs (or <PortableDir>/logs).
    Ensures the directory exists.
    """
    logs_dir = get_app_data_dir(portable=portable) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def players_for_camera_mode(camera_mode: str, cfg: Optional[Dict[str, Any]] = None) -> int:
    """
    Dancers tracked by each camera: up to 4 on the PlayStation 4 Camera (the engine runs the 1P/2P
    paths while at most 2 are in view), 1 or 2 on a webcam (`webcam_players`, default 1), 1 on the
    phone camera.
    """
    mode = str(camera_mode or "").strip().lower()
    if mode == "pscam":
        return 4
    if mode == "webcam":
        try:
            return max(1, min(2, int((cfg or {}).get("webcam_players", 1))))
        except (TypeError, ValueError):
            return 1
    return 1


def get_models_dir(portable: Optional[bool] = None) -> Path:
    """
    Returns the persistent directory for cached MediaPipe AI `.task` models.
    Always located in <AppData>/models (or <PortableDir>/models).
    Ensures the directory exists.
    """
    models_dir = get_app_data_dir(portable=portable) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def get_config_path(portable: Optional[bool] = None) -> Path:
    """
    Returns the canonical path for config.json.
    If config.json does not yet exist in the AppData directory, attempts to seed it
    from candidate local/bundled config.json files (or writes DEFAULT_CONFIG).
    """
    app_data_dir = get_app_data_dir(portable=portable)
    target_config = app_data_dir / "config.json"

    if target_config.exists():
        return target_config

    # Seed / migrate from local template if available
    try:
        candidates = []
        if getattr(sys, "frozen", False):
            exe_dir = Path(sys.executable).resolve().parent
            candidates.append(exe_dir / "config.json")
            if hasattr(sys, "_MEIPASS"):
                candidates.append(Path(sys._MEIPASS) / "config.json")
        else:
            proj_root = Path(__file__).resolve().parent.parent
            candidates.append(proj_root / "config.json")
            candidates.append(Path(__file__).resolve().parent / "config.json")

        seed_file = next((c for c in candidates if c.exists() and c.resolve() != target_config.resolve()), None)
        seed = dict(DEFAULT_CONFIG)
        if seed_file:
            try:
                seed = json.loads(seed_file.read_text(encoding="utf-8-sig"))
            except ValueError:
                pass
        if not seed_file or not (Path(sys.executable).resolve().parent == seed_file.parent):
            # A new install, not a settings file the user keeps beside the exe: Eco Mode on for up to 4 threads
            seed["low_end_mode"] = (os.cpu_count() or 8) <= 4
        with open(target_config, "w", encoding="utf-8") as f:
            json.dump(seed, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"[WARN] Failed to seed initial config at {target_config}: {e}")

    return target_config


class ConfigManager:
    _VALID_CAMERA_MODES = frozenset({"pscam", "webcam", "phone_cam", "phone_ctrl", "ds4"})
    _VALID_ORIENTATIONS = frozenset({0, 90, 180, 270})
    _VALID_PS4_BACKENDS = frozenset({"native", "pscam4win"})
    _VALID_PS4_EYES = frozenset({"right", "left"})
    _VALID_POSE_MODELS = frozenset({"full"})
    _VALID_INFER_QUALITY = frozenset({"low", "auto", "high"})
    _VALID_SEG_MODES = frozenset({"fast", "accurate"})
    _VALID_DS4_HANDS = frozenset({"left", "right"})

    def __init__(self, config_path=None):
        if config_path is None:
            self.config_path = get_config_path()
        else:
            self.config_path = Path(config_path)
        self._io_lock = threading.Lock()
        self._cli_override_values: Dict[str, Any] = {}
        self._cli_original_values: Dict[str, Any] = {}
        self.config = dict(DEFAULT_CONFIG)
        self.load()

    @classmethod
    def _sanitize_loaded_config(cls, data: Any) -> Dict[str, Any]:
        """
        Validates and coerces critical config fields so corrupted or wrong-typed JSON values
        gracefully fall back to DEFAULT_CONFIG per field without crashing UI/controllers.
        """
        if not isinstance(data, dict):
            return {}
        clean: Dict[str, Any] = dict(data)
        # Strip obsolete removed Stage Focus / Face Follow keys from older config.json files
        for obsolete_key in (
            "stage_zone_roi_enabled",
            "stage_focus_enabled",
            "dynamic_body_roi_enabled",
            "face_follow_zoom",
            "face_follow_adaptive_zoom",
            # Anti-Motion-Blur setting was removed: webcams always run their own auto-exposure
            "anti_motion_blur_enabled",
            "shutter_exposure_ev",
            # LimbAngleTremorFilter was removed (it was off by default)
            "limb_angle_filter_enabled",
            # The legacy smoother chain is gone: the unified skeleton estimator always runs
            "unified_estimator_enabled",
            # Keys no code ever read (the PSCam4Win tray launch and the calibration do not depend on them)
            "phone_cam_processing_mode",
            "auto_calibrate",
            "launch_pscam_tray",
            "camera_x_smoothing",
            # Removed Shenanigans / local weather balloon widget
            "show_local_weather",
        ):
            clean.pop(obsolete_key, None)

        def _enum_str(key: str, allowed: frozenset) -> None:
            if key not in clean:
                return
            val = clean[key]
            if not isinstance(val, str) or val.strip().lower() not in allowed:
                clean[key] = DEFAULT_CONFIG[key]
            else:
                clean[key] = val.strip().lower()

        def _int_range(key: str, lo: int, hi: int, allowed_set=None) -> None:
            if key not in clean:
                return
            val = clean[key]
            if isinstance(val, bool):
                clean[key] = DEFAULT_CONFIG[key]
                return
            try:
                ival = int(val)
            except (ValueError, TypeError):
                clean[key] = DEFAULT_CONFIG[key]
                return
            if allowed_set is not None:
                clean[key] = ival if ival in allowed_set else DEFAULT_CONFIG[key]
            else:
                clean[key] = max(lo, min(hi, ival))

        def _float_range(key: str, lo: float, hi: float) -> None:
            if key not in clean:
                return
            val = clean[key]
            if isinstance(val, bool):
                clean[key] = DEFAULT_CONFIG[key]
                return
            try:
                fval = float(val)
            except (ValueError, TypeError):
                clean[key] = DEFAULT_CONFIG[key]
                return
            if fval != fval:  # NaN guard
                clean[key] = DEFAULT_CONFIG[key]
            else:
                clean[key] = max(lo, min(hi, fval))

        _enum_str("camera_mode", cls._VALID_CAMERA_MODES)
        _enum_str("ps4_camera_backend", cls._VALID_PS4_BACKENDS)
        _enum_str("ps4_eye", cls._VALID_PS4_EYES)
        _enum_str("pose_model", cls._VALID_POSE_MODELS)
        _enum_str("infer_quality_mode", cls._VALID_INFER_QUALITY)
        _enum_str("segmentation_mode", cls._VALID_SEG_MODES)
        _enum_str("ds4_hand", cls._VALID_DS4_HANDS)

        _int_range("camera_index", 0, 64)
        _int_range("webcam_index", -1, 64)
        _int_range("camera_orientation", 0, 270, allowed_set=cls._VALID_ORIENTATIONS)
        _int_range("phone_cam_port", 0, 65535)
        _int_range("phone_ctrl_port", 0, 65535)
        _int_range("max_players", 1, 4)
        _int_range("webcam_players", 1, 2)
        _int_range("infer_max_w_2p", 256, 1280)
        _int_range("inertial_coasting_max_ms", 0, 2000)

        _float_range("smoothing_alpha", 0.05, 1.0)
        _float_range("detection_confidence", 0.10, 0.99)
        _float_range("ds4_sensitivity", 0.25, 3.0)
        _float_range("phone_ctrl_sensitivity", 0.25, 3.0)
        _float_range("depth_gain", 0.10, 2.50)
        _float_range("energy_scale", 0.30, 1.00)
        _float_range("energy_z_scale", 0.30, 1.00)
        _float_range("energy_deadzone_deg", 0.0, 12.0)
        _float_range("arm_raise_hold_seconds", 0.5, 10.0)
        _float_range("ipc_bgra_fps_cap", 0.0, 60.0)
        _float_range("ipc_silhouette_hz", 0.0, 60.0)
        _float_range("tracking_fps_cap", 0.0, 120.0)
        _float_range("kinect_target_latency_ms", 0.0, 60.0)

        for key, default_val in DEFAULT_CONFIG.items():
            if isinstance(default_val, bool) and key in clean and not isinstance(clean[key], bool):
                clean[key] = bool(clean[key]) if isinstance(clean[key], (int, float)) else default_val

        # Sanitize fixed-room calibration cache (camera geometry & wizard measurements per mode:camera_index)
        if "room_calibration_cache" in clean:
            raw_cache = clean["room_calibration_cache"]
            valid_cache: Dict[str, Dict[str, Any]] = {}
            if isinstance(raw_cache, dict):
                for rk, entry in list(raw_cache.items())[:16]:
                    if not isinstance(rk, str) or not rk.strip() or not isinstance(entry, dict):
                        continue
                    clean_entry: Dict[str, Any] = {}
                    for field, lo, hi, ndigits in (
                        ("pitch_deg", -25.0, 25.0, 3),
                        ("floor_y_norm", 0.55, 0.99, 4),
                        ("baseline_z_m", 0.35, 4.50, 3),
                        ("center_x_offset_norm", -0.20, 0.20, 4),
                        ("span_x_m", 0.35, 4.20, 3),
                        ("front_z_m", 0.30, 4.50, 3),
                        ("back_z_m", 0.35, 5.00, 3),
                        ("empty_room_z_m", 0.50, 6.00, 3),
                        ("lighting_luma", 0.0, 255.0, 1),
                    ):
                        if field in entry and not isinstance(entry[field], bool):
                            try:
                                val = float(entry[field])
                                if val == val and lo <= val <= hi:
                                    clean_entry[field] = round(val, ndigits)
                            except (TypeError, ValueError):
                                pass

                    if "feet_visible" in entry and isinstance(entry["feet_visible"], bool):
                        clean_entry["feet_visible"] = entry["feet_visible"]
                    if "calibrated_via_wizard" in entry and isinstance(entry["calibrated_via_wizard"], bool):
                        clean_entry["calibrated_via_wizard"] = entry["calibrated_via_wizard"]
                    if "body_framing" in entry and isinstance(entry["body_framing"], str):
                        bf_v = entry["body_framing"].strip().lower()
                        if bf_v in ("full", "knees", "upper", "bust"):
                            clean_entry["body_framing"] = bf_v
                    if "play_space_tier" in entry and isinstance(entry["play_space_tier"], str):
                        tier_v = entry["play_space_tier"].strip().lower()
                        if tier_v in ("compact", "standard", "wide"):
                            clean_entry["play_space_tier"] = tier_v

                    if clean_entry:
                        try:
                            ts_val = float(entry.get("updated_ts", 0.0))
                            clean_entry["updated_ts"] = ts_val if ts_val == ts_val else 0.0
                        except (TypeError, ValueError):
                            clean_entry["updated_ts"] = 0.0
                        valid_cache[rk.strip()[:48]] = clean_entry
            clean["room_calibration_cache"] = valid_cache

        # Sanitize optional normalized exclusion zones [[x1, y1, x2, y2], ...]
        if "exclusion_zones" in clean:
            raw_zones = clean["exclusion_zones"]
            valid_zones = []
            if isinstance(raw_zones, list):
                for z in raw_zones[:8]:
                    if isinstance(z, (list, tuple)) and len(z) == 4:
                        try:
                            coords = [float(c) for c in z]
                            if all(c == c and 0.0 <= c <= 1.0 for c in coords):
                                lo_x, hi_x = min(coords[0], coords[2]), max(coords[0], coords[2])
                                lo_y, hi_y = min(coords[1], coords[3]), max(coords[1], coords[3])
                                if (hi_x - lo_x) > 0.01 and (hi_y - lo_y) > 0.01:
                                    valid_zones.append([round(lo_x, 4), round(lo_y, 4), round(hi_x, 4), round(hi_y, 4)])
                        except (TypeError, ValueError):
                            continue
            clean["exclusion_zones"] = valid_zones

        return clean

    def apply_cli_overrides(self, overrides: Optional[Dict[str, Any]]) -> None:
        """
        Applies transient CLI overrides in memory without permanently overwriting the user's
        persisted config.json unless the user later changes those settings interactively.
        """
        if not overrides:
            return
        sanitized = self._sanitize_loaded_config(overrides)
        if "camera_index" in sanitized:
            # An explicit --camera must win over the remembered webcam
            sanitized.setdefault("webcam_index", sanitized["camera_index"])
        for key, val in sanitized.items():
            if key not in self._cli_original_values:
                self._cli_original_values[key] = self.config.get(key, DEFAULT_CONFIG.get(key))
            self._cli_override_values[key] = val
            self.config[key] = val

    def load(self):
        if self.config_path.exists():
            try:
                with self._io_lock:
                    with open(self.config_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                sanitized = self._sanitize_loaded_config(data)
                with self._io_lock:
                    self.config.update(sanitized)
                migrated = False
                if isinstance(data, dict) and self._migrate_legacy_tracking_defaults(data):
                    migrated = True
                if isinstance(data, dict) and "insta_open_enabled" in data:
                    # Insta-Open was replaced by Background Mode: carry the user's choice over once
                    if "background_mode_enabled" not in data:
                        self.config["background_mode_enabled"] = bool(data.get("insta_open_enabled"))
                    self.config.pop("insta_open_enabled", None)
                    migrated = True
                if isinstance(data, dict) and "low_end_mode" not in data and (os.cpu_count() or 8) <= 4:
                    self.config["low_end_mode"] = True
                    migrated = True
                if migrated:
                    self.save()
            except Exception as e:
                print(f"[WARN] Failed to load config: {e}. Using defaults.")
                try:
                    import time as _time
                    backup_path = self.config_path.with_name(
                        f"{self.config_path.name}.corrupt.{int(_time.time())}.bak"
                    )
                    with self._io_lock:
                        if self.config_path.exists():
                            shutil.copy2(self.config_path, backup_path)
                except Exception:
                    pass
        elif (os.cpu_count() or 8) <= 4:
            self.config["low_end_mode"] = True
        return self.config

    def _migrate_legacy_tracking_defaults(self, loaded_data: dict) -> bool:
        """
        One-time migration for existing AppData config.json files so users automatically
        receive true 1:1 Kinect lateral scale, calibrated monocular depth_gain=0.78,
        and 30+ FPS High preset without overwriting custom user overrides.
        """
        try:
            ver = int(loaded_data.get("tracking_tuning_version", 1))
        except (ValueError, TypeError):
            ver = 1
        if ver >= 6:
            return False
        if ver < 2:
            try:
                if (
                    bool(self.config.get("coach_assist_enabled", False))
                    and abs(float(self.config.get("coach_assist_multiplier", 1.0)) - 1.25) < 1e-4
                ):
                    self.config["coach_assist_enabled"] = False
                    self.config["coach_assist_multiplier"] = 1.0
                if (
                    bool(self.config.get("slot_snap_enabled", False))
                    and abs(float(self.config.get("slot_snap_gain", 1.0)) - 1.25) < 1e-4
                ):
                    self.config["slot_snap_enabled"] = False
                    self.config["slot_snap_gain"] = 1.0
                if str(self.config.get("tracking_preset", "")).strip().lower() == "high":
                    if abs(float(self.config.get("smoothing_alpha", 0.65)) - 0.55) < 1e-4:
                        self.config["smoothing_alpha"] = 0.65
                    if str(self.config.get("infer_quality_mode", "auto")).strip().lower() == "high":
                        self.config["infer_quality_mode"] = "auto"
            except (ValueError, TypeError):
                pass
        # v4: Differentiated torso/limb Z depth_gain=0.78 (torso 0.72x calm, limbs 1.0x for Legacy Lab EnergyFactor)
        if ver < 4:
            try:
                cur_dg = float(self.config.get("depth_gain", 0.78))
                if any(abs(cur_dg - prev_def) < 1e-4 for prev_def in (0.65, 0.68, 0.80)):
                    self.config["depth_gain"] = 0.78
            except (ValueError, TypeError):
                self.config["depth_gain"] = 0.78
        # v5: Disable MediaPipe neural segmentation head on Balanced preset (matching LegacyLab Controller)
        # to gain +5..10 FPS and lower latency while keeping geometric silhouette in HUD.
        if ver < 5:
            if (
                str(self.config.get("tracking_preset", "balanced")).strip().lower() == "balanced"
                and str(self.config.get("segmentation_mode", "accurate")).strip().lower() == "accurate"
            ):
                self.config["segmentation_mode"] = "fast"
        # v6: Promote Unified Phone WebApp to default smartphone mode (users can still
        # re-enable classic Phone Camera & Phone Controller anytime in Settings -> General).
        if ver < 6:
            self.config["webapp_controller_enabled"] = True
        self.config["tracking_tuning_version"] = 6
        return True

    def update_room_calibration(
        self,
        room_key: str,
        pitch_deg: Optional[float] = None,
        floor_y_norm: Optional[float] = None,
        *,
        baseline_z_m: Optional[float] = None,
        center_x_offset_norm: Optional[float] = None,
        span_x_m: Optional[float] = None,
        front_z_m: Optional[float] = None,
        back_z_m: Optional[float] = None,
        empty_room_z_m: Optional[float] = None,
        lighting_luma: Optional[float] = None,
        feet_visible: Optional[bool] = None,
        body_framing: Optional[str] = None,
        play_space_tier: Optional[str] = None,
        calibrated_via_wizard: Optional[bool] = None,
    ) -> bool:
        """
        Persists fixed-room camera geometry and Play Space Wizard measurements
        for `room_key` (e.g., 'pscam:1' or 'webcam:0') in `room_calibration_cache`.
        """
        if not room_key or not isinstance(room_key, str):
            return False
        rk = room_key.strip()[:48]
        if not rk:
            return False
        with self._io_lock:
            cache = self.config.get("room_calibration_cache")
            if not isinstance(cache, dict):
                cache = {}
            entry = dict(cache.get(rk, {}))
            changed = False

            def _apply_float(field: str, raw_val: Optional[float], lo: float, hi: float, ndigits: int) -> None:
                nonlocal changed
                if raw_val is None or isinstance(raw_val, bool):
                    return
                try:
                    val = float(raw_val)
                    if val == val and lo <= val <= hi:
                        entry[field] = round(val, ndigits)
                        changed = True
                except (TypeError, ValueError):
                    pass

            # Fresh wizard runs clear stale optional metrics if the new pass didn't observe them
            if calibrated_via_wizard:
                if floor_y_norm is None and "floor_y_norm" in entry:
                    entry.pop("floor_y_norm", None)
                    changed = True
                if front_z_m is None and "front_z_m" in entry:
                    entry.pop("front_z_m", None)
                    changed = True
                if back_z_m is None and "back_z_m" in entry:
                    entry.pop("back_z_m", None)
                    changed = True
                if empty_room_z_m is None and "empty_room_z_m" in entry:
                    entry.pop("empty_room_z_m", None)
                    changed = True

            _apply_float("pitch_deg", pitch_deg, -25.0, 25.0, 3)
            _apply_float("floor_y_norm", floor_y_norm, 0.55, 0.99, 4)
            _apply_float("baseline_z_m", baseline_z_m, 0.35, 4.50, 3)
            _apply_float("center_x_offset_norm", center_x_offset_norm, -0.20, 0.20, 4)
            _apply_float("span_x_m", span_x_m, 0.35, 4.20, 3)
            _apply_float("front_z_m", front_z_m, 0.30, 4.50, 3)
            _apply_float("back_z_m", back_z_m, 0.35, 5.00, 3)
            _apply_float("empty_room_z_m", empty_room_z_m, 0.50, 6.00, 3)
            _apply_float("lighting_luma", lighting_luma, 0.0, 255.0, 1)

            if feet_visible is not None:
                entry["feet_visible"] = bool(feet_visible)
                changed = True
            if body_framing is not None and isinstance(body_framing, str):
                bf_v = body_framing.strip().lower()
                if bf_v in ("full", "knees", "upper", "bust"):
                    entry["body_framing"] = bf_v
                    changed = True
            if calibrated_via_wizard is not None:
                entry["calibrated_via_wizard"] = bool(calibrated_via_wizard)
                changed = True
            if play_space_tier is not None and isinstance(play_space_tier, str):
                tier_v = play_space_tier.strip().lower()
                if tier_v in ("compact", "standard", "wide"):
                    entry["play_space_tier"] = tier_v
                    changed = True

            if not changed:
                return False
            import time as _time
            entry["updated_ts"] = round(_time.time(), 1)
            cache[rk] = entry
            # Cap stored room profiles to 16 most recent entries
            if len(cache) > 16:
                oldest_key = min(cache.keys(), key=lambda k: float(cache[k].get("updated_ts", 0.0)))
                cache.pop(oldest_key, None)
            self.config["room_calibration_cache"] = cache
        return bool(self.save())

    def clear_room_calibration(self, room_key: str) -> bool:
        """Removes the cached play-space/room calibration profile for `room_key`."""
        if not room_key or not isinstance(room_key, str):
            return False
        rk = room_key.strip()[:48]
        if not rk:
            return False
        with self._io_lock:
            cache = self.config.get("room_calibration_cache")
            if not isinstance(cache, dict) or rk not in cache:
                return False
            cache.pop(rk, None)
            self.config["room_calibration_cache"] = cache
        return bool(self.save())

    def save(self):
        with self._io_lock:
            tmp_path = None
            try:
                self.config_path.parent.mkdir(parents=True, exist_ok=True)
                to_persist = copy.deepcopy(self.config)
                # Preserve original persisted values for keys that still hold transient CLI overrides
                for key, override_val in self._cli_override_values.items():
                    if to_persist.get(key) == override_val and key in self._cli_original_values:
                        to_persist[key] = self._cli_original_values[key]
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.config_path.parent,
                    prefix=f".{self.config_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as f:
                    tmp_path = Path(f.name)
                    json.dump(to_persist, f, indent=4, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, self.config_path)
                return True
            except Exception as e:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                print(f"[ERROR] Failed to save config: {e}")
                return False

    def get(self, key, default=None):
        with self._io_lock:
            return self.config.get(key, default)

    def set(self, key, value):
        with self._io_lock:
            self.config[key] = value
