"""
Tracking Session Telemetry, Phone Energy Reference & Room Calibration Helpers.

Separates diagnostic logging, failure state tracking, passive smartphone IMU
energy calibration, and passive/Skalitz-Tuner room calibration persistence from
the real-time camera tracking session orchestrator.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Callable, Optional, Tuple


_last_failure = ""

# Latest phone energy calibration result of the running session (read by the Experimental page)
_ENERGY_CALIBRATION_LOCK = threading.Lock()
_ENERGY_CALIBRATION_STATUS: dict = {}


def _safe_log_throttled(
    session_logger: Any,
    key: str,
    level: str,
    category: str,
    message: str,
    interval_s: float = 15.0,
) -> None:
    """Writes a rate-limited diagnostic entry without letting a broken logger disrupt teardown."""
    try:
        logger = session_logger
        if logger is None:
            from sensor.session_logger import get_session_logger
            logger = get_session_logger()
        fn = getattr(logger, "log_throttled", None)
        if fn is not None:
            fn(key, level, category, message, interval_s=interval_s)
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError):
        return


def _note_failure(tag: str, what: str, exc: BaseException) -> None:
    """Keeps and logs why a session failed: the packaged app has no console to print to."""
    global _last_failure
    _last_failure = str(exc) or type(exc).__name__
    print(f"[ERROR] {what}: {exc}")
    try:
        from sensor.session_logger import get_session_logger
        get_session_logger().log_event("ERROR", tag, f"{what}: {exc}")
    except (ImportError, OSError, RuntimeError, AttributeError):
        return


def take_last_failure() -> str:
    """Why the last session failed, once ("" when nothing was noted)."""
    global _last_failure
    text, _last_failure = _last_failure, ""
    return text


def get_energy_calibration_status() -> dict:
    """Copy of the phone energy calibration status: empty when no phone is paired for it."""
    with _ENERGY_CALIBRATION_LOCK:
        return dict(_ENERGY_CALIBRATION_STATUS)


def _sync_energy_scale(config, tracker, applied):
    """Pushes a changed `energy_scale` (Experimental slider) into every player slot while tracking runs."""
    try:
        value = min(1.0, max(0.30, float(config.get("energy_scale", 1.0))))
    except (TypeError, ValueError):
        value = 1.0
    if value != applied:
        for slot in getattr(tracker, "slots", None) or []:
            slot_cfg = getattr(slot, "cfg", None)
            if isinstance(slot_cfg, dict):
                slot_cfg["energy_scale"] = value
    return value


def _publish_energy_calibration(calibrator, current_scale, session_logger) -> None:
    """Runs the phone energy comparison when due and publishes the result for the Experimental page and the log."""
    status = calibrator.update(time.perf_counter(), current_scale if current_scale is not None else 1.0)
    if status is None:
        return
    with _ENERGY_CALIBRATION_LOCK:
        _ENERGY_CALIBRATION_STATUS.update(status)
        _ENERGY_CALIBRATION_STATUS["active"] = True
        _ENERGY_CALIBRATION_STATUS["energy_scale"] = current_scale
    if status.get("ready"):
        _safe_log_throttled(
            session_logger,
            "phone_energy_calibration",
            "INFO",
            "ENERGY",
            f"Phone energy calibration: camera hand ({status.get('hand')}) moves "
            f"{1.0 / max(1e-6, status['ratio']):.2f}x the phone over {status['windows']} windows "
            f"(match {status.get('corr', 0.0):.2f}); suggested energy_scale {status['suggested']:.2f} "
            f"(now {current_scale:.2f}).",
            interval_s=20.0,
        )


def attach_phone_reference(session_logger: Any) -> Tuple[Any, Any, bool]:
    """
    Attaches optional passive Phone IMU Reference Telemetry when a phone is already paired via
    `PhoneControllerServer`. Returns `(phone_ref_srv, energy_cal, telemetry_started)`.
    """
    phone_ref_srv = None
    energy_cal = None
    telemetry_started = False
    with _ENERGY_CALIBRATION_LOCK:
        _ENERGY_CALIBRATION_STATUS.clear()
    try:
        pc_mod = sys.modules.get("sensor.phone_controller")
        cand_srv = getattr(pc_mod, "_GLOBAL_PHONE_CTRL_SERVER", None) if pc_mod is not None else None
        if cand_srv is not None and getattr(cand_srv, "running", False):
            st = cand_srv.get_status()
            slots = st.get("slots") or []
            active_slot = next(
                (s for s in slots if bool(s.get("connected", False)) or bool(s.get("reserved", False))),
                None,
            )
            if active_slot is not None:
                dev_name = str(active_slot.get("device_name") or "Smartphone")
                telemetry_started = True
                session_logger.start_phone_telemetry_tracking(device_name=dev_name)
                from skalitz.kinematics.energy_scale import PhoneEnergyCalibrator
                cal = energy_cal = PhoneEnergyCalibrator()
                with _ENERGY_CALIBRATION_LOCK:
                    _ENERGY_CALIBRATION_STATUS.update(active=True, device_name=dev_name, windows=0, ready=False)

                # Runs on the phone server thread: closes over locals, never over the session object.
                def _on_phone_ref_imu(slot_idx, d_name, accel_g, gyro_rad_s, hz, btns):
                    cal.feed_phone(time.perf_counter(), accel_g)
                    ts_ms = int(time.time() * 1000)
                    btn_str = "+".join(sorted(k for k, v in (btns or {}).items() if v))
                    session_logger.record_phone_telemetry_sample(
                        ts_ms=ts_ms,
                        slot_idx=slot_idx,
                        device_name=d_name,
                        ax=float(accel_g[0]),
                        ay=float(accel_g[1]),
                        az=float(accel_g[2]),
                        gx=float(gyro_rad_s[0]),
                        gy=float(gyro_rad_s[1]),
                        gz=float(gyro_rad_s[2]),
                        hz=float(hz),
                        buttons=btn_str,
                    )

                cand_srv.set_imu_observer(_on_phone_ref_imu)
                phone_ref_srv = cand_srv
    except Exception as exc:
        phone_ref_srv = None
        _safe_log_throttled(
            session_logger,
            "phone_ref_attach_err",
            "WARN",
            "TELEMETRY",
            f"Failed to attach passive phone IMU reference observer: {exc}",
        )
    return phone_ref_srv, energy_cal, telemetry_started


def detach_phone_reference(phone_ref_srv: Any, pose_worker: Any, session_logger: Any = None) -> None:
    """Detaches passive Phone IMU telemetry observer before stopping and flushing session CSVs."""
    if phone_ref_srv is not None:
        try:
            phone_ref_srv.set_imu_observer(None)
        except Exception as exc:
            _safe_log_throttled(
                session_logger,
                "phone_ref_detach_err",
                "WARN",
                "TELEMETRY",
                f"Failed to detach passive phone IMU reference observer: {exc}",
            )
    if pose_worker is not None:
        pose_worker.body_observer = None
    with _ENERGY_CALIBRATION_LOCK:
        _ENERGY_CALIBRATION_STATUS["active"] = False


def _room_calibration_values(tracker) -> Tuple[Optional[float], Optional[float]]:
    """(pitch_deg, floor_y_norm) of player 1 worth persisting (>= 20 samples each); None where not converged."""
    p0_slot = tracker.slots[0] if getattr(tracker, "slots", None) else None
    if p0_slot is None:
        return None, None
    p0_cal = getattr(p0_slot, "calibrator", None)
    p0_bc = getattr(p0_slot, "body_cache", None)
    save_pitch = (
        float(p0_cal.camera_pitch_deg)
        if (
            p0_cal is not None
            and len(getattr(p0_cal, "_pitch_samples", ())) >= 20
            and not getattr(p0_cal, "_pitch_from_torso", False)  # a posture, not proven to be the camera
        )
        else None
    )
    save_floor = (
        float(p0_bc.floor_y_norm)
        if (
            p0_bc is not None
            and getattr(p0_bc, "floor_y_norm", None) is not None
            and int(getattr(p0_bc, "_floor_samples", 0)) >= 20
        )
        else None
    )
    return save_pitch, save_floor


def _has_wizard_room_profile(config, room_key: str) -> bool:
    """True when the live config holds an explicit Skalitz Tuner calibration for this camera (never overwritten)."""
    existing_rc = config.get("room_calibration_cache")
    existing_re = existing_rc.get(room_key) if isinstance(existing_rc, dict) else None
    from skalitz.kinematics.play_space_calibrator import play_space_calibration_enabled
    return (
        play_space_calibration_enabled()
        and isinstance(existing_re, dict)
        and bool(existing_re.get("calibrated_via_wizard"))
    )


def _log_tuner_profile(session_logger, session_cfg, room_key: str) -> None:
    """Logs whether the Skalitz Tuner profile of this camera is applied or skipped by the safety gate."""
    try:
        from skalitz.kinematics.play_space_calibrator import (
            compute_play_space_score,
            is_room_calibration_usable,
            play_space_calibration_enabled,
        )
        rc = session_cfg.get("room_calibration_cache")
        re_entry = rc.get(room_key) if isinstance(rc, dict) else None
        if play_space_calibration_enabled() and isinstance(re_entry, dict) and re_entry.get("calibrated_via_wizard"):
            if is_room_calibration_usable(re_entry):
                rep = compute_play_space_score(re_entry)
                session_logger.log_event(
                    "INFO",
                    "TUNER",
                    f"Applied Skalitz Tuner profile '{room_key}': Z={re_entry.get('baseline_z_m')}m, "
                    f"span={re_entry.get('span_x_m')}m, center_x={re_entry.get('center_x_offset_norm')}, "
                    f"floor_y={re_entry.get('floor_y_norm')}, pitch={re_entry.get('pitch_deg')}deg, "
                    f"wall_z={re_entry.get('empty_room_z_m')}m (Score {rep.score}/100 - {rep.rating})",
                )
            else:
                session_logger.log_event(
                    "INFO",
                    "TUNER",
                    f"Skipped Skalitz Tuner profile '{room_key}' via safety gate "
                    f"(too close / bust framing: Z={re_entry.get('baseline_z_m')}m, "
                    f"framing={re_entry.get('body_framing')})",
                )
    except Exception as exc:
        _safe_log_throttled(
            session_logger,
            "tuner_profile_log_err",
            "WARN",
            "TUNER",
            f"Failed to inspect Skalitz Tuner profile '{room_key}': {exc}",
        )


def save_room_calibration(
    config: Any,
    room_key: str,
    total_frames: int,
    tracker: Any,
    session_logger: Any = None,
) -> None:
    """
    Persists fixed-room camera geometry (`pitch_deg` + `floor_y_norm`) when converged during a valid session.
    Never overwrites an explicit Skalitz Tuner calibration with passive session drift.
    """
    try:
        has_wizard_profile = _has_wizard_room_profile(config, room_key)
    except Exception as exc:
        _safe_log_throttled(
            session_logger,
            "room_cal_wizard_chk_err",
            "WARN",
            "CALIBRATION",
            f"Could not verify Skalitz Tuner profile state for '{room_key}', skipping passive save: {exc}",
        )
        return
    if bool(config.get("room_memory_enabled", True)) and total_frames >= 60 and not has_wizard_profile:
        try:
            save_pitch, save_floor = _room_calibration_values(tracker)
            if save_pitch is not None or save_floor is not None:
                from sensor.config_manager import ConfigManager
                cm = ConfigManager()
                cm.update_room_calibration(
                    room_key,
                    pitch_deg=save_pitch,
                    floor_y_norm=save_floor,
                )
                # Sync back into caller's live config dict so GUI save() never erases it
                if isinstance(config, dict):
                    config["room_calibration_cache"] = dict(cm.config.get("room_calibration_cache") or {})
        except Exception as exc:
            _safe_log_throttled(
                session_logger,
                "room_cal_save_err",
                "WARN",
                "CALIBRATION",
                f"Failed to persist passive room calibration for '{room_key}': {exc}",
            )


def _build_telemetry_summary(
    dur,
    total_frames,
    preview_frames,
    cv2_threads,
    image_worker,
    camera,
    gpu_snap,
    gpu_aux_worker,
    turbo_stats,
    pool_stats,
) -> dict:
    """Session summary metrics handed to `stop_telemetry_tracking`."""
    pool_allocs, pool_reuses = pool_stats
    return {
        "duration_s": dur,
        "total_frames": total_frames,
        "preview_frames": preview_frames,
        "avg_fps": round(total_frames / max(1.0, dur), 1),
        "cv2_threads": cv2_threads,
        "ipc_img_writes": image_worker.writes_completed,
        "ipc_bgra_writes": int(getattr(image_worker, "bgra_writes", 0)),
        "ipc_mask_only_writes": int(getattr(image_worker, "mask_only_writes", 0)),
        "ipc_img_dropped": image_worker.dropped_stale,
        "ipc_img_ema_ms": round(image_worker.write_ms_ema, 2),
        "mask_offload_ema_ms": round(getattr(image_worker, "mask_build_ms_ema", 0.0), 2),
        "frame_pool_allocs": pool_allocs,
        "frame_pool_reuses": pool_reuses,
        "parallel_2p_pct": turbo_stats.get("parallel_2p_pct", 0.0),
        "relay_1p_pct": turbo_stats.get("relay_1p_pct", 0.0),
        "webcam_recoveries": int(getattr(camera, "_stall_recovery_count", 0)),
        "gpu_backend": gpu_snap.get("active_backend", "cpu_disabled"),
        "gpu_aux_jobs": gpu_aux_worker.jobs_completed if gpu_aux_worker else 0,
        "gpu_aux_hits": gpu_aux_worker.cache_hits if gpu_aux_worker else 0,
        "gpu_aux_ema_ms": round(gpu_aux_worker.gpu_ms_ema, 2) if gpu_aux_worker else 0.0,
        "gpu_preproc_ema_ms": gpu_snap.get("preproc_ms_ema", 0.0),
        "infer_ema_ms": gpu_snap.get("infer_ms_ema", 0.0),
    }


def log_camera_session_start(
    *,
    session_logger: Any,
    config: dict,
    session_cfg: dict,
    room_key: str,
    mode: str,
    w: int,
    h: int,
    target_fps: float,
    max_players: int,
    pose_model: str,
    active_cv2_threads: int,
    camera: Any,
) -> bool:
    """
    Logs camera pipeline configuration, Skalitz Tuner integration state, and controller mapping,
    then opens `session_telemetry.csv`. Returns True if telemetry recording was started.
    """
    telemetry_started = False
    try:
        preset_name = str(config.get("tracking_preset", "balanced"))
        infer_q = str(config.get("infer_quality_mode", "auto"))
        seg_m = str(config.get("segmentation_mode", "accurate"))
        p_lock = bool(config.get("person_lock_enabled", True))
        cfg_summary = (
            f"{w}x{h}@{target_fps}FPS, mode={mode}, players={max_players}P, "
            f"preset={preset_name}, model={pose_model}, infer={infer_q}, seg={seg_m}, lock={p_lock}, "
            f"cv2_threads={active_cv2_threads}/{os.cpu_count() or 4}c"
        )
        session_logger.log_event(
            "INFO",
            "PIPELINE",
            f"Multi-core async pipeline started: cpu_cores={os.cpu_count() or 4}, "
            f"cv2_threads={active_cv2_threads}, "
            f"webcam_backend={getattr(camera, '_webcam_backend_name', '') or mode}, "
            f"fourcc={getattr(camera, '_webcam_fourcc', '') or 'native'}",
        )
        _log_tuner_profile(session_logger, session_cfg, room_key)
        cam_title = (
            "PlayStation 4 Camera"
            if mode == "pscam"
            else ("Phone Camera (Wi-Fi)" if mode == "phone_cam" else "Standard Webcam")
        )
        session_logger.map_active_controller(
            controller_type="camera",
            name=cam_title,
            details=cfg_summary,
        )
        telemetry_started = True
        session_logger.start_telemetry_tracking(
            source="camera",
            song_name="DanceSession",
            coach_id=0,
            config_summary=cfg_summary,
        )
    except Exception as exc:
        _safe_log_throttled(
            session_logger,
            "session_start_log_err",
            "WARN",
            "TELEMETRY",
            f"Failed to initialize session start telemetry: {exc}",
        )
    return telemetry_started


def log_camera_session_summary(
    *,
    session_logger: Any,
    tracker: Any,
    max_players: int,
    t_start_session: float,
    total_frames: int,
    preview_frames: int,
    active_cv2_threads: int,
    image_worker: Any,
    gpu_aux_worker: Any,
    pose_worker: Any,
    camera: Any,
    gpu_accel: Any,
    on_before_telemetry_stop: Callable[[], None],
) -> None:
    """
    Logs per-player `SessionBodyCache` snapshots, multi-core pipeline summary, and GPU diagnostics,
    then stops telemetry tracking with the structured summary dictionary.
    """
    dur = round(time.time() - t_start_session, 2)
    for s_idx, slot in enumerate(tracker.slots[:max_players]):
        bc = getattr(slot, "body_cache", None)
        if bc is not None:
            summ = bc.get_summary()
            if summ.get("bones_cm"):
                if s_idx == 0:
                    bc.save_session_snapshot(slot_index=s_idx)
                session_logger.log_event(
                    "INFO",
                    "TRACKING",
                    f"SessionBodyCache P{s_idx + 1} (learned={summ.get('learning_pct', 0)}%): "
                    f"bones_cm={summ['bones_cm']}, comp_h={summ.get('composite_height_m')}m, "
                    f"room_z={summ['room_z_m']}m, floor_y={summ['floor_y_norm']}",
                )
    session_logger.log_event(
        "INFO",
        "PIPELINE",
        f"Multi-core session summary: pose_frames={total_frames}, preview_frames={preview_frames}, "
        f"ipc_img_writes={image_worker.writes_completed}, ipc_img_dropped={image_worker.dropped_stale}, "
        f"ipc_img_ema={image_worker.write_ms_ema:.2f}ms, cv2_threads={active_cv2_threads}, "
        f"webcam_recoveries={getattr(camera, '_stall_recovery_count', 0)}, "
        f"gpu_aux_jobs={gpu_aux_worker.jobs_completed if gpu_aux_worker else 0}, "
        f"gpu_aux_hits={gpu_aux_worker.cache_hits if gpu_aux_worker else 0}, "
        f"gpu_aux_ema={gpu_aux_worker.gpu_ms_ema if gpu_aux_worker else 0.0:.2f}ms, "
        f"warm_reacquires={getattr(tracker, 'warm_reacquires', 0)}, "
        f"low_fps_tracking={bool(getattr(getattr(tracker, 'backend', None), 'low_fps_tracking', False))}",
    )
    gpu_snap = gpu_accel.get_telemetry_snapshot()
    turbo_stats = tracker.get_turbo_stats() if hasattr(tracker, "get_turbo_stats") else {}
    pool_stats = (
        pose_worker.get_frame_pool_stats() if hasattr(pose_worker, "get_frame_pool_stats") else (0, 0)
    )
    session_logger.log_gpu_diagnostics(gpu_snap, event_label="Tracking Session GPU Summary")
    summary = _build_telemetry_summary(
        dur,
        total_frames,
        preview_frames,
        active_cv2_threads,
        image_worker,
        camera,
        gpu_snap,
        gpu_aux_worker,
        turbo_stats,
        pool_stats,
    )
    on_before_telemetry_stop()
    session_logger.stop_telemetry_tracking(summary)


__all__ = [
    "_ENERGY_CALIBRATION_LOCK",
    "_ENERGY_CALIBRATION_STATUS",
    "_build_telemetry_summary",
    "_has_wizard_room_profile",
    "_log_tuner_profile",
    "_note_failure",
    "_publish_energy_calibration",
    "_room_calibration_values",
    "_safe_log_throttled",
    "_sync_energy_scale",
    "attach_phone_reference",
    "detach_phone_reference",
    "get_energy_calibration_status",
    "log_camera_session_start",
    "log_camera_session_summary",
    "save_room_calibration",
    "take_last_failure",
]
