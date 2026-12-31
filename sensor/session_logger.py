"""
Legacy PSCam Sensor — Session Logger & Dance Telemetry Subsystem.
Provides comprehensive diagnostic session logging and high-throughput real-time
dance telemetry for bug investigation, hardware verification, and motion analysis.

Features:
  1. Startup Lifecycle: Wipes/rotates previous session logs on application boot to
     prevent disk bloat and ensure bug reports reflect the exact latest execution.
  2. Diagnostic Header: Captures Windows version, CPU, RAM (via Win32 API), Python
     runtime, app version, display info, and environment flags.
  3. Controller Mapping: Logs active input controllers (DualShock 4 Bluetooth/USB,
     Virtual Phone, Optical Camera), VID/PID, battery levels, and button events.
  4. Real-time Telemetry Streaming: Non-blocking asynchronous CSV writer (<0.1% CPU)
     capturing 3D accelerations, velocities, joint coordinates, FPS, latency, and
     scoring feedback from the moment START TRACKING is engaged.
  5. Crash & Exception Trapping: Global hooks for sys.excepthook and threading.excepthook
     to capture unhandled exceptions with full tracebacks.
"""

from __future__ import annotations

import atexit
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
import queue
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple
import zipfile

from version import APP_NAME, VERSION_STRING


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


TELEMETRY_CSV_HEADER = (
    "timestamp_ms,rel_time_s,source,song_name,coach_id,is_tracked,"
    "ax,ay,az,mag_g,speed_mps,"
    "hand_x,hand_y,hand_z,"
    "shoulder_r_x,shoulder_r_y,shoulder_r_z,"
    "elbow_r_x,elbow_r_y,elbow_r_z,"
    "wrist_r_x,wrist_r_y,wrist_r_z,"
    "joints_tracked_count,cam_fps,infer_fps,game_feedback,controller_btn,"
    "rumble_game,rumble_ctrl,"
    "gpu_backend,gpu_preproc_ms,infer_ms,"
    "coasting,missing_joints\n"
)

PHONE_TELEMETRY_CSV_HEADER = (
    "timestamp_ms,rel_time_s,slot,device_name,"
    "ax,ay,az,mag_g,gx,gy,gz,gyro_mag_rad_s,hz,buttons\n"
)


class SessionLogger:
    """
    Central logging and telemetry coordinator for Legacy PSCam Sensor.
    Thread-safe singleton managing diagnostic session logs and real-time motion CSV.
    """

    _instance: Optional["SessionLogger"] = None
    _instance_lock = threading.Lock()
    MAX_ARCHIVED_SESSIONS = 5
    ARCHIVE_ZIP_NAME = "previous_sessions.zip"

    def __init__(
        self,
        logs_dir: Optional[str | Path] = None,
        max_archived_sessions: int = MAX_ARCHIVED_SESSIONS,
    ) -> None:
        if logs_dir:
            self.logs_dir = Path(logs_dir)
        else:
            from sensor.config_manager import get_logs_dir
            self.logs_dir = get_logs_dir()

        self._lock = threading.RLock()
        self._initialized = False
        self._session_start_time = time.time()
        self._session_start_perf = time.perf_counter()
        self.max_archived_sessions = max(1, int(max_archived_sessions))

        # Active session loose files (only the current run stays loose in logs/)
        self.session_log_path = self.logs_dir / "session.log"
        self.telemetry_csv_path = self.logs_dir / "session_telemetry.csv"
        self.phone_telemetry_csv_path = self.logs_dir / "session_telemetry_phone.csv"
        # Single compressed archive holding up to the last 5 previous sessions
        self.archive_zip_path = self.logs_dir / self.ARCHIVE_ZIP_NAME
        # Legacy loose backup paths (migrated into previous_sessions.zip and removed on boot)
        self.session_prev_log_path = self.logs_dir / "session_previous.log"
        self.telemetry_prev_csv_path = self.logs_dir / "session_telemetry_previous.csv"
        self.phone_telemetry_prev_csv_path = self.logs_dir / "session_telemetry_phone_previous.csv"

        # Log file handles
        self._session_file: Optional[Any] = None
        self._telemetry_file: Optional[Any] = None
        self._phone_telemetry_file: Optional[Any] = None

        # Telemetry worker queue & synchronized pending batch (zero row loss on stop)
        self._telemetry_queue: queue.Queue[Any] = queue.Queue(maxsize=10000)
        self._telemetry_batch: List[str] = []
        self._phone_telemetry_batch: List[str] = []
        self._telemetry_worker_thread: Optional[threading.Thread] = None
        self._telemetry_active = False
        self._phone_telemetry_active = False
        self._telemetry_start_ts_ms = 0
        self._telemetry_samples_written = 0
        self._phone_telemetry_samples_written = 0

        # State tracking
        self.active_controller_name: str = "None"
        self.active_controller_type: str = "none"
        self.active_controller_details: str = ""
        self.active_song_name: str = "UnknownSong"
        self.active_coach_id: int = 0
        self.last_button_event: str = ""

        # Installed exception hooks
        self._orig_excepthook = sys.excepthook
        self._orig_threading_excepthook = getattr(threading, "excepthook", None)
        self._throttle_timestamps: Dict[str, float] = {}

    @classmethod
    def get_instance(cls, logs_dir: Optional[str | Path] = None) -> "SessionLogger":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls(logs_dir)
            return cls._instance

    def _collect_non_empty_files(
        self, pairs: List[Tuple[Path, str]]
    ) -> List[Tuple[Path, str]]:
        out: List[Tuple[Path, str]] = []
        for src_path, arc_name in pairs:
            try:
                if src_path.is_file() and src_path.stat().st_size > 0:
                    out.append((src_path, arc_name))
            except OSError:
                continue
        return out

    @staticmethod
    def _unique_session_folder(base_ts: float, used_folders: set[str]) -> str:
        base = datetime.fromtimestamp(base_ts).strftime("%Y-%m-%d_%H-%M-%S")
        if base not in used_folders:
            used_folders.add(base)
            return base
        idx = 2
        while True:
            cand = f"{base}_{idx:02d}"
            if cand not in used_folders:
                used_folders.add(cand)
                return cand
            idx += 1

    def _unlink_paths(self, paths: List[Path]) -> None:
        for p in paths:
            try:
                if p.exists():
                    p.unlink(missing_ok=True)
            except OSError:
                pass

    def _archive_in_background(self) -> bool:
        """
        Moves the last session's files aside (instant) and packs them on a thread: an hour of telemetry took seconds,
        with the app waiting. An interrupted run leaves the `*_previous.*` files for the next start.
        """
        pairs = [
            (self.session_log_path, self.session_prev_log_path),
            (self.telemetry_csv_path, self.telemetry_prev_csv_path),
            (self.phone_telemetry_csv_path, self.phone_telemetry_prev_csv_path),
        ]
        if any(prev.exists() for _, prev in pairs):
            return False  # two sessions waiting: pack both now
        try:
            for cur, prev in pairs:
                if cur.exists():
                    os.replace(cur, prev)
        except OSError:
            return False
        threading.Thread(
            target=self._archive_previous_sessions, kwargs={"moved_only": True}, name="SessionLogArchive", daemon=True
        ).start()
        return True

    def _archive_previous_sessions(self, moved_only: bool = False) -> None:
        """
        Packs previous loose session logs (plus any legacy `*_previous.*` backups) into
        `logs/previous_sessions.zip` under timestamped subfolders, pruning older sessions beyond
        `self.max_archived_sessions` (default 5). Writes atomically via a `.tmp` file.
        """
        legacy_pairs = [
            (self.session_prev_log_path, "session.log"),
            (self.telemetry_prev_csv_path, "session_telemetry.csv"),
            (self.phone_telemetry_prev_csv_path, "session_telemetry_phone.csv"),
        ]
        current_pairs = [
            (self.session_log_path, "session.log"),
            (self.telemetry_csv_path, "session_telemetry.csv"),
            (self.phone_telemetry_csv_path, "session_telemetry_phone.csv"),
        ]

        if moved_only:
            current_pairs = []  # these already belong to the session that is running
        legacy_files = self._collect_non_empty_files(legacy_pairs)
        current_files = self._collect_non_empty_files(current_pairs)
        all_loose = [p for p, _ in legacy_pairs + current_pairs]

        if not legacy_files and not current_files:
            # Clean up any 0-byte leftover files without creating an empty archive
            self._unlink_paths(all_loose)
            return

        # 1. Load existing sessions from previous_sessions.zip (gracefully recover if corrupt)
        existing_sessions: Dict[str, List[Tuple[str, bytes]]] = {}
        if self.archive_zip_path.is_file():
            try:
                with zipfile.ZipFile(self.archive_zip_path, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        norm_name = info.filename.replace("\\", "/").lstrip("/")
                        if "/" not in norm_name:
                            continue
                        folder = norm_name.split("/", 1)[0]
                        if not folder or folder in (".", ".."):
                            continue
                        existing_sessions.setdefault(folder, []).append((norm_name, zf.read(info.filename)))
            except Exception:  # BadZipFile, OSError, zlib.error, EOFError: a damaged archive must not stop the app
                existing_sessions = {}

        used_folders: set[str] = set(existing_sessions.keys())
        new_sessions: Dict[str, List[Tuple[Path, str]]] = {}

        for group in (legacy_files, current_files):
            if not group:
                continue
            try:
                ts = float(group[0][0].stat().st_mtime)
            except OSError:
                ts = time.time()
            folder = self._unique_session_folder(ts, used_folders)
            new_sessions[folder] = group

        # 2. Keep only the latest `max_archived_sessions` chronological folders
        all_folders = sorted(set(existing_sessions.keys()) | set(new_sessions.keys()))
        keep_folders = all_folders[-self.max_archived_sessions:]

        # 3. Write updated archive atomically to avoid corrupting history on crash/power loss
        tmp_zip = self.logs_dir / f"{self.ARCHIVE_ZIP_NAME}.tmp"
        try:
            with zipfile.ZipFile(
                tmp_zip,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=3,
            ) as zf_out:
                for folder in keep_folders:
                    if folder in new_sessions:
                        for src_path, dest_name in new_sessions[folder]:
                            zf_out.write(src_path, arcname=f"{folder}/{dest_name}")
                    elif folder in existing_sessions:
                        for arc_name, raw_bytes in existing_sessions[folder]:
                            zf_out.writestr(arc_name, raw_bytes)
            os.replace(tmp_zip, self.archive_zip_path)
        except Exception:
            try:
                if tmp_zip.exists():
                    tmp_zip.unlink(missing_ok=True)
            except OSError:
                pass
            return

        # 4. Remove loose files only after atomic archive replacement succeeded
        self._unlink_paths(all_loose)

    def list_archived_sessions(self) -> List[str]:
        """Returns sorted timestamped session folder names stored in `previous_sessions.zip`."""
        if not self.archive_zip_path.is_file():
            return []
        try:
            with zipfile.ZipFile(self.archive_zip_path, "r") as zf:
                folders = {
                    info.filename.replace("\\", "/").lstrip("/").split("/", 1)[0]
                    for info in zf.infolist()
                    if not info.is_dir() and "/" in info.filename.replace("\\", "/").lstrip("/")
                }
            return sorted(f for f in folders if f and f not in (".", ".."))
        except (zipfile.BadZipFile, OSError):
            return []

    def initialize(self, wipe_old_logs: bool = True, backup_previous: bool = True, archive_async: bool = False) -> None:
        """
        Initializes the session logger on application boot.
        Archives previous loose session files into `previous_sessions.zip` (retaining the last
        `max_archived_sessions`, default 5) and creates fresh loose log files for the current session.
        """
        with self._lock:
            if self._initialized:
                return

            self.logs_dir.mkdir(parents=True, exist_ok=True)

            if wipe_old_logs:
                if backup_previous:
                    if not (archive_async and self._archive_in_background()):
                        self._archive_previous_sessions()
                else:
                    self._unlink_paths([
                        self.session_log_path,
                        self.telemetry_csv_path,
                        self.phone_telemetry_csv_path,
                    ])

            # Open fresh session.log
            try:
                self._session_file = open(self.session_log_path, "w", encoding="utf-8", errors="replace", buffering=1)
            except OSError as e:
                print(f"[ERROR] SessionLogger: Failed to open session log: {e}")
                self._session_file = None

            self._initialized = True
            self.install_exception_hooks()
            atexit.register(self.close)

            # Start asynchronous telemetry consumer thread
            self._telemetry_worker_thread = threading.Thread(
                target=self._telemetry_writer_loop,
                name="SessionTelemetryWriter",
                daemon=True,
            )
            self._telemetry_worker_thread.start()

            self.log_event("INFO", "SESSION", f"Session logger initialized (Logs Dir: {self.logs_dir})")

    def install_exception_hooks(self) -> None:
        """Installs global exception interceptors to trap crashes into session.log."""
        def handle_unhandled_exception(exc_type, exc_value, exc_traceback):
            if issubclass(exc_type, KeyboardInterrupt):
                if self._orig_excepthook:
                    self._orig_excepthook(exc_type, exc_value, exc_traceback)
                return

            tb_str = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
            self.log_event("FATAL", "CRASH", f"Unhandled process exception: {exc_value}\n{tb_str}")
            self.flush()

            if self._orig_excepthook:
                self._orig_excepthook(exc_type, exc_value, exc_traceback)

        def handle_threading_exception(args):
            if issubclass(args.exc_type, KeyboardInterrupt):
                if self._orig_threading_excepthook:
                    self._orig_threading_excepthook(args)
                return

            tb_str = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
            self.log_event(
                "FATAL",
                "CRASH",
                f"Unhandled exception in thread '{getattr(args.thread, 'name', 'Unknown')}': {args.exc_value}\n{tb_str}",
            )
            self.flush()

            if self._orig_threading_excepthook:
                self._orig_threading_excepthook(args)

        sys.excepthook = handle_unhandled_exception
        if hasattr(threading, "excepthook"):
            threading.excepthook = handle_threading_exception

    def log_event(self, level: str, category: str, message: str) -> None:
        """Writes a formatted timestamped entry to session.log."""
        now = datetime.now()
        timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        formatted_entry = f"{timestamp_str} [{level.upper():5s}] [{category.upper():12s}] {message}\n"

        with self._lock:
            if self._session_file and not self._session_file.closed:
                try:
                    self._session_file.write(formatted_entry)
                    self._session_file.flush()
                except OSError:
                    pass

    def log(self, category: str, message: str, level: str = "INFO") -> None:
        """Convenience alias for log_event(level, category, message)."""
        self.log_event(level, category, message)

    def log_throttled(
        self,
        key: str,
        level: str,
        category: str,
        message: str,
        interval_s: float = 5.0,
    ) -> None:
        """
        Writes a diagnostic log entry at most once every `interval_s` seconds per `key`.
        Safe to call inside high-frequency 60 FPS capture/decode/network loops without log flooding.
        """
        now_perf = time.perf_counter()
        with self._lock:
            last_ts = self._throttle_timestamps.get(key, 0.0)
            if (now_perf - last_ts) < interval_s:
                return
            self._throttle_timestamps[key] = now_perf
        self.log_event(level, category, message)

    def log_system_environment(self) -> None:
        """Gathers and logs comprehensive OS, hardware, and runtime diagnostic metadata."""
        try:
            # Memory info via Win32 GlobalMemoryStatusEx
            ram_info = "Unknown"
            try:
                if sys.platform == "win32":
                    stat = MEMORYSTATUSEX()
                    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                        total_gb = stat.ullTotalPhys / (1024 ** 3)
                        avail_gb = stat.ullAvailPhys / (1024 ** 3)
                        ram_info = f"{total_gb:.2f} GB total, {avail_gb:.2f} GB available (Load: {stat.dwMemoryLoad}%)"
                else:
                    total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3)
                    ram_info = f"{total_gb:.2f} GB total"
            except Exception as e:
                ram_info = f"Error querying RAM: {e}"

            # CPU info
            cpu_model = platform.processor() or "Unknown CPU"
            cpu_cores = os.cpu_count() or 1
            cpu_arch = platform.machine()

            # Python and executable details
            is_frozen = getattr(sys, "frozen", False)
            exe_path = sys.executable
            py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

            # Windows details
            win_ver = platform.version()
            win_release = platform.release()
            if sys.platform == "darwin":
                mac_ver = platform.mac_ver()[0] or win_release
                os_details = f"macOS {mac_ver} (Darwin {win_release}) {cpu_arch}"
            elif sys.platform != "win32":
                os_details = f"{platform.system()} {win_release} ({win_ver}) {cpu_arch}"
            else:
                os_details = f"Windows {win_release} (Build {win_ver}) {cpu_arch}"

            # Process elevation (Administrator vs Standard User)
            priv_info = "Unknown"
            if os.name == "nt":
                try:
                    is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
                    priv_info = "Administrator (Elevated)" if is_admin else "Standard User (Non-Elevated)"
                except Exception:
                    priv_info = "Unknown"

            from sensor.config_manager import get_app_data_dir, get_config_path
            app_dir = get_app_data_dir()
            cfg_p = get_config_path()

            gpu_info = "Not available"
            try:
                from skalitz.engine.gpu_accelerator import get_gpu_accelerator
                caps = get_gpu_accelerator().probe_hardware()
                if caps.opencl_available:
                    gpu_info = (
                        f"{caps.device_name} ({caps.device_type}, {caps.vendor_name}, "
                        f"{caps.driver_version or 'OpenCL'}, {caps.compute_units} CUs)"
                    )
                else:
                    gpu_info = f"OpenCL unavailable ({caps.device_name})"
            except Exception as exc:
                gpu_info = f"Probe error ({exc})"

            banner = [
                "=" * 80,
                f"  {APP_NAME} — Session Diagnostic Log",
                f"  Version: {VERSION_STRING}",
                f"  Session Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} Local ({datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC)",
                "=" * 80,
                f"  Operating System: {os_details}",
                f"  Processor:        {cpu_model} ({cpu_cores} Logical Cores)",
                f"  Memory (RAM):     {ram_info}",
                f"  GPU / OpenCL:     {gpu_info}",
                f"  Privileges:       {priv_info}",
                f"  Python Runtime:   {py_ver} ({'Frozen PE Executable' if is_frozen else 'Interpreted Script'})",
                f"  Executable Path:  {exe_path}",
                f"  App Data Dir:     {app_dir}",
                f"  Config Path:      {cfg_p}",
                f"  Logs Directory:   {self.logs_dir}",
                f"  Working Dir:      {os.getcwd()}",
                "=" * 80,
            ]
            header_str = "\n".join(banner)

            with self._lock:
                if self._session_file and not self._session_file.closed:
                    self._session_file.write(header_str + "\n\n")
                    self._session_file.flush()

        except Exception as e:
            self.log_event("ERROR", "SYSTEM", f"Failed to gather complete system diagnostics: {e}")

    def log_camera_discovery(self, cameras: List[Any], pscam_installed: bool = False, pscam_running: bool = False) -> None:
        """Logs discovered cameras, indexes, and PS4 Camera driver state."""
        lines = [f"Camera discovery completed — Found {len(cameras)} video device(s):"]
        if not cameras:
            lines.append("  (None detected)")
        for c in cameras:
            idx = getattr(c, "index", -1)
            name = getattr(c, "name", "Unknown")
            is_ps = getattr(c, "is_pscam", False)
            # Discovery reads device names only (no device is opened), so there is no resolution list to report
            lines.append(f"  • [{idx}] {name} {'(PlayStation 4 Camera)' if is_ps else '(Standard Webcam)'}")

        lines.append(f"PSCam4Win Legacy Status: Installed={pscam_installed}, Running={pscam_running}")
        self.log_event("INFO", "CAMERA", "\n".join(lines))

    def log_gpu_diagnostics(self, snapshot: Dict[str, Any], event_label: str = "GPU Acceleration Status") -> None:
        """Logs structured GPU hardware, benchmark, delegate probe, and runtime telemetry to session.log."""
        try:
            lines = [
                f"{event_label}:",
                f"  • Requested: {snapshot.get('requested_enabled', False)} | Active Backend: {snapshot.get('active_backend', 'cpu_disabled')} | Neural Backend: {snapshot.get('neural_backend', 'mediapipe_cpu')}",
                f"  • Hardware: {snapshot.get('device_name', 'None')} ({snapshot.get('device_type', 'None')}, {snapshot.get('vendor_name', 'Unknown')}, {snapshot.get('driver_version', '')}, CUs={snapshot.get('compute_units', 0)})",
                f"  • MediaPipe GPU Delegate: supported={snapshot.get('mp_gpu_supported')} ({snapshot.get('mp_gpu_reason', 'Not probed')}) | DirectML Ready={snapshot.get('directml_available', False)}",
            ]
            if snapshot.get("bench_ran"):
                lines.append(
                    f"  • Auto-Benchmark: CPU={snapshot.get('bench_cpu_ms', 0.0):.2f} ms vs "
                    f"OpenCL={snapshot.get('bench_gpu_ms', 0.0):.2f} ms (speedup={snapshot.get('bench_speedup', 0.0):.2f}x)"
                )
            if snapshot.get("frames_gpu", 0) or snapshot.get("frames_cpu", 0):
                lines.append(
                    f"  • Session Counters: preproc_gpu={snapshot.get('frames_gpu', 0)}, preproc_cpu={snapshot.get('frames_cpu', 0)}, "
                    f"stereo_remap_gpu={snapshot.get('stereo_remap_gpu', 0)}, stereo_remap_cpu={snapshot.get('stereo_remap_cpu', 0)}, "
                    f"fallbacks={snapshot.get('fallback_count', 0)}"
                )
                lines.append(
                    f"  • Latency EMA: preproc={snapshot.get('preproc_ms_ema', 0.0):.2f} ms | infer={snapshot.get('infer_ms_ema', 0.0):.2f} ms"
                )
            lines.append(f"  • Reason: {snapshot.get('status_reason', '')}")
            if snapshot.get("last_error"):
                lines.append(f"  • Last Error: {snapshot.get('last_error')}")
            self.log_event("INFO", "GPU", "\n".join(lines))
        except Exception:
            pass

    def log_controller_state(self, controller_type: str, name: str, details: Dict[str, Any]) -> None:
        """Logs detailed device hardware state for connected controllers."""
        details_str = ", ".join(f"{k}={v}" for k, v in details.items())
        self.log_event("INFO", "CONTROLLER", f"Device detected: [{controller_type.upper()}] '{name}' ({details_str})")

    def map_active_controller(self, controller_type: str, name: str, details: str = "") -> None:
        """Sets and logs the active controller mapped for the current session."""
        with self._lock:
            self.active_controller_type = controller_type.lower()
            self.active_controller_name = name
            self.active_controller_details = details

        self.log_event(
            "INFO",
            "MAPPING",
            f"Active dancer control mapped to: [{controller_type.upper()}] '{name}' {f'({details})' if details else ''}",
        )

    def log_controller_button(self, button_name: str, coach_id: int = 0, action: str = "press") -> None:
        """Logs a controller button event."""
        with self._lock:
            self.last_button_event = f"{button_name}:{action}"
            self.active_coach_id = coach_id

        self.log_event("DEBUG", "INPUT", f"Button [{button_name}] {action} (Active Coach: {coach_id + 1})")

    def log_ipc_event(self, channel: str, status: str, details: str = "") -> None:
        """Logs IPC Shared Memory or In-Memory Kinect Emulator state events."""
        msg = f"[{channel}] Status: {status}"
        if details:
            msg += f" — {details}"
        self.log_event("INFO", "IPC", msg)

    def log_rumble_event(
        self,
        source: str,
        game_rumble: int,
        ctrl_rumble: int,
        prev_game_rumble: int = 0,
        prev_ctrl_rumble: int = 0,
        duration_ms: Optional[float] = None,
        peak_game: Optional[int] = None,
        peak_ctrl: Optional[int] = None,
        rgb: Optional[Tuple[int, int, int]] = None,
        slot: int = 1,
        in_song: Optional[bool] = None,
        fb_seq: Optional[int] = None,
        output_reports: Optional[int] = None,
    ) -> None:
        """Logs structured game->controller rumble transitions and pulse durations to session.log."""
        parts = [
            f"[{source.upper()}:P{int(slot)}]",
            f"game={int(prev_game_rumble)}->{int(game_rumble)}",
            f"ctrl={int(prev_ctrl_rumble)}->{int(ctrl_rumble)}",
        ]
        if duration_ms is not None:
            parts.append(f"pulse_dur={float(duration_ms):.0f}ms")
        if peak_game is not None or peak_ctrl is not None:
            pg = int(peak_game) if peak_game is not None else int(game_rumble)
            pc = int(peak_ctrl) if peak_ctrl is not None else int(ctrl_rumble)
            parts.append(f"peak={pg}/{pc}")
        if in_song is not None:
            parts.append(f"in_song={1 if in_song else 0}")
        if rgb is not None and len(rgb) == 3:
            parts.append(f"rgb=({int(rgb[0])},{int(rgb[1])},{int(rgb[2])})")
        if fb_seq is not None:
            parts.append(f"fb_seq={int(fb_seq)}")
        if output_reports is not None:
            parts.append(f"out_rep={int(output_reports)}")
        self.log_event("INFO", "RUMBLE", " ".join(parts))

    # -------------------------------------------------------------------------
    # High-Throughput Real-Time Dance Telemetry Streaming (CSV)
    # -------------------------------------------------------------------------

    def start_telemetry_tracking(
        self,
        source: str = "camera",
        song_name: str = "DanceSession",
        coach_id: int = 0,
        config_summary: str = "",
    ) -> None:
        """
        Activates continuous dance telemetry streaming to session_telemetry.csv.
        Triggered when tracking starts (START TRACKING).
        """
        with self._lock:
            # Close any previously open telemetry handle cleanly to prevent descriptor leaks
            if self._telemetry_file is not None:
                try:
                    self._telemetry_file.flush()
                    self._telemetry_file.close()
                except Exception:
                    pass
                self._telemetry_file = None

            self._telemetry_active = True
            self._telemetry_start_ts_ms = int(time.time() * 1000)
            self._telemetry_samples_written = 0
            self.active_song_name = song_name or "DanceSession"
            self.active_coach_id = coach_id

            try:
                self._telemetry_file = open(self.telemetry_csv_path, "w", encoding="utf-8", buffering=8192)
                self._telemetry_file.write(TELEMETRY_CSV_HEADER)
                self._telemetry_file.flush()
            except OSError as e:
                self.log_event("ERROR", "TELEMETRY", f"Failed to open telemetry CSV for writing: {e}")
                self._telemetry_file = None

        self.log_event(
            "INFO",
            "TELEMETRY",
            f"Real-time dance telemetry recording started -> {self.telemetry_csv_path.name} "
            f"(Source: {source}, Song: '{self.active_song_name}', Config: {config_summary})",
        )

    def record_telemetry_sample(
        self,
        ts_ms: int,
        source: str = "camera",
        song_name: Optional[str] = None,
        coach_id: Optional[int] = None,
        is_tracked: bool = True,
        ax: float = 0.0,
        ay: float = 0.0,
        az: float = 1.0,
        speed_mps: float = 0.0,
        hand_pos: Optional[Tuple[float, float, float]] = None,
        shoulder_r: Optional[Tuple[float, float, float]] = None,
        elbow_r: Optional[Tuple[float, float, float]] = None,
        wrist_r: Optional[Tuple[float, float, float]] = None,
        joints_tracked_count: int = 25,
        cam_fps: float = 0.0,
        infer_fps: float = 0.0,
        game_feedback: str = "",
        btn_override: str = "",
        rumble_game: int = 0,
        rumble_ctrl: int = 0,
        gpu_backend: str = "cpu",
        gpu_preproc_ms: float = 0.0,
        infer_ms: float = 0.0,
        coasting: bool = False,
        missing_joints: str = "",
    ) -> None:
        """
        Pushes a single dance telemetry sample into the non-blocking writer queue.
        Guarantees zero stall on camera capture or MediaPipe thread.
        """
        if not self._telemetry_active:
            return

        mag_g = math.sqrt(ax * ax + ay * ay + az * az)
        rel_s = round((ts_ms - self._telemetry_start_ts_ms) / 1000.0, 3) if self._telemetry_start_ts_ms else 0.0

        hx, hy, hz = hand_pos if hand_pos else (0.0, 0.0, 0.0)
        sx, sy, sz = shoulder_r if shoulder_r else (0.0, 0.0, 0.0)
        ex, ey, ez = elbow_r if elbow_r else (0.0, 0.0, 0.0)
        wx, wy, wz = wrist_r if wrist_r else (0.0, 0.0, 0.0)

        song = song_name or self.active_song_name
        cid = coach_id if coach_id is not None else self.active_coach_id
        if btn_override:
            btn = btn_override
        else:
            with self._lock:
                btn = self.last_button_event
                if btn:
                    self.last_button_event = ""

        def _csv_esc(val: Any) -> str:
            s = str(val) if val is not None else ""
            if "," in s or '"' in s or "\n" in s or "\r" in s:
                return '"' + s.replace('"', '""') + '"'
            return s

        row = (
            f"{ts_ms},{rel_s:.3f},{_csv_esc(source)},{_csv_esc(song)},{_csv_esc(cid)},"
            f"{1 if is_tracked else 0},{ax:.4f},{ay:.4f},{az:.4f},{mag_g:.4f},{speed_mps:.3f},"
            f"{hx:.3f},{hy:.3f},{hz:.3f},{sx:.3f},{sy:.3f},{sz:.3f},"
            f"{ex:.3f},{ey:.3f},{ez:.3f},{wx:.3f},{wy:.3f},{wz:.3f},"
            f"{joints_tracked_count},{cam_fps:.1f},{infer_fps:.1f},"
            f"{_csv_esc(game_feedback)},{_csv_esc(btn)},"
            f"{int(rumble_game)},{int(rumble_ctrl)},"
            f"{_csv_esc(gpu_backend)},{float(gpu_preproc_ms):.3f},{float(infer_ms):.3f},"
            f"{1 if coasting else 0},{_csv_esc(missing_joints)}\n"
        )

        try:
            self._telemetry_queue.put_nowait(row)
        except queue.Full:
            # Drop older sample if queue reaches cap during severe disk stall
            try:
                _ = self._telemetry_queue.get_nowait()
                self._telemetry_queue.put_nowait(row)
            except Exception:
                pass

    def start_phone_telemetry_tracking(self, device_name: str = "Smartphone") -> None:
        """
        Starts synchronized auxiliary Phone IMU telemetry recording (`session_telemetry_phone.csv`).
        Shares `_telemetry_start_ts_ms` with `session_telemetry.csv` for exact time-axis alignment.
        """
        with self._lock:
            self._phone_telemetry_batch.clear()
            if self._phone_telemetry_file is not None:
                try:
                    self._phone_telemetry_file.flush()
                    self._phone_telemetry_file.close()
                except Exception:
                    pass
                self._phone_telemetry_file = None

            if not self._telemetry_start_ts_ms:
                self._telemetry_start_ts_ms = int(time.time() * 1000)
            self._phone_telemetry_active = True
            self._phone_telemetry_samples_written = 0

            try:
                self._phone_telemetry_file = open(
                    self.phone_telemetry_csv_path, "w", encoding="utf-8", buffering=8192
                )
                self._phone_telemetry_file.write(PHONE_TELEMETRY_CSV_HEADER)
                self._phone_telemetry_file.flush()
            except OSError as e:
                self.log_event("ERROR", "TELEMETRY", f"Failed to open phone telemetry CSV for writing: {e}")
                self._phone_telemetry_file = None
                self._phone_telemetry_active = False
                return

        self.log_event(
            "INFO",
            "TELEMETRY",
            f"Synchronized phone IMU telemetry started -> {self.phone_telemetry_csv_path.name} "
            f"(Device: '{device_name}', Epoch: {self._telemetry_start_ts_ms})",
        )

    def record_phone_telemetry_sample(
        self,
        ts_ms: int,
        slot_idx: int = 0,
        device_name: str = "Smartphone",
        ax: float = 0.0,
        ay: float = 1.0,
        az: float = 0.0,
        gx: float = 0.0,
        gy: float = 0.0,
        gz: float = 0.0,
        hz: float = 0.0,
        buttons: str = "",
    ) -> None:
        """Non-blocking enqueue of a synchronized phone IMU sample into `session_telemetry_phone.csv`."""
        if not self._phone_telemetry_active:
            return

        mag_g = math.sqrt(ax * ax + ay * ay + az * az)
        gyro_mag = math.sqrt(gx * gx + gy * gy + gz * gz)
        rel_s = round((ts_ms - self._telemetry_start_ts_ms) / 1000.0, 3) if self._telemetry_start_ts_ms else 0.0

        def _csv_esc(val: Any) -> str:
            s = str(val) if val is not None else ""
            if "," in s or '"' in s or "\n" in s or "\r" in s:
                return '"' + s.replace('"', '""') + '"'
            return s

        row = (
            f"{ts_ms},{rel_s:.3f},{int(slot_idx)},{_csv_esc(device_name)},"
            f"{ax:.4f},{ay:.4f},{az:.4f},{mag_g:.4f},"
            f"{gx:.4f},{gy:.4f},{gz:.4f},{gyro_mag:.4f},"
            f"{float(hz):.1f},{_csv_esc(buttons)}\n"
        )

        try:
            self._telemetry_queue.put_nowait(("phone", row))
        except queue.Full:
            try:
                _ = self._telemetry_queue.get_nowait()
                self._telemetry_queue.put_nowait(("phone", row))
            except Exception:
                pass

    def _flush_telemetry_batch_locked(self) -> None:
        """Flushes pending camera and phone rows to disk (caller must hold self._lock)."""
        if self._telemetry_batch:
            if self._telemetry_file and not self._telemetry_file.closed:
                try:
                    self._telemetry_file.writelines(self._telemetry_batch)
                    self._telemetry_file.flush()
                    self._telemetry_samples_written += len(self._telemetry_batch)
                except OSError:
                    pass
            # Always clear batch so orphaned rows never bleed into a subsequent session CSV
            self._telemetry_batch.clear()

        if self._phone_telemetry_batch:
            if self._phone_telemetry_file and not self._phone_telemetry_file.closed:
                try:
                    self._phone_telemetry_file.writelines(self._phone_telemetry_batch)
                    self._phone_telemetry_file.flush()
                    self._phone_telemetry_samples_written += len(self._phone_telemetry_batch)
                except OSError:
                    pass
            self._phone_telemetry_batch.clear()

    def _telemetry_writer_loop(self) -> None:
        """Background worker thread draining the telemetry queue to disk without dropping rows on stop."""
        try:
            from sensor.cpu_scheduler import CpuScheduler
            CpuScheduler().configure_current_thread("telemetry")
        except Exception:
            pass
        last_flush = time.perf_counter()

        while True:
            try:
                row = self._telemetry_queue.get(timeout=0.1)
                if row is None:  # Shutdown sentinel
                    break
                if isinstance(row, threading.Event):
                    with self._lock:
                        self._flush_telemetry_batch_locked()
                    row.set()
                    last_flush = time.perf_counter()
                    continue
                with self._lock:
                    if isinstance(row, tuple) and len(row) == 2 and row[0] == "phone":
                        self._phone_telemetry_batch.append(row[1])
                    else:
                        self._telemetry_batch.append(row)
                    should_flush = (len(self._telemetry_batch) + len(self._phone_telemetry_batch)) >= 64
                    if should_flush:
                        self._flush_telemetry_batch_locked()
                        last_flush = time.perf_counter()
            except queue.Empty:
                pass

            now = time.perf_counter()
            if (now - last_flush) >= 0.1:
                with self._lock:
                    if self._telemetry_batch or self._phone_telemetry_batch:
                        self._flush_telemetry_batch_locked()
                last_flush = now

        # Write any remaining buffered rows upon thread exit
        with self._lock:
            self._flush_telemetry_batch_locked()

    def stop_phone_telemetry_tracking(self) -> None:
        """Flushes and closes the auxiliary Phone IMU telemetry CSV if active."""
        with self._lock:
            if not self._phone_telemetry_active and self._phone_telemetry_file is None:
                return
            self._phone_telemetry_active = False

        if self._telemetry_worker_thread and self._telemetry_worker_thread.is_alive():
            flush_ev = threading.Event()
            try:
                self._telemetry_queue.put_nowait(flush_ev)
                flush_ev.wait(timeout=0.5)
            except queue.Full:
                pass

        with self._lock:
            self._flush_telemetry_batch_locked()
            if self._phone_telemetry_file and not self._phone_telemetry_file.closed:
                try:
                    self._phone_telemetry_file.flush()
                    self._phone_telemetry_file.close()
                except OSError:
                    pass
                self._phone_telemetry_file = None
            phone_samples = self._phone_telemetry_samples_written

        self.log_event(
            "INFO",
            "TELEMETRY",
            f"Phone IMU telemetry finished -> {self.phone_telemetry_csv_path.name} (Samples: {phone_samples})",
        )

    def stop_telemetry_tracking(self, summary_metrics: Optional[Dict[str, Any]] = None) -> None:
        """Stops telemetry recording, flushes BOTH worker batch and queue to disk, and logs summary."""
        with self._lock:
            if not self._telemetry_active and not self._phone_telemetry_active:
                return
            had_phone = bool(self._phone_telemetry_active or self._phone_telemetry_file is not None)
            self._telemetry_active = False
            self._phone_telemetry_active = False

        # Synchronize with any in-flight row already dequeued by the background writer
        if self._telemetry_worker_thread and self._telemetry_worker_thread.is_alive():
            flush_ev = threading.Event()
            try:
                self._telemetry_queue.put_nowait(flush_ev)
                flush_ev.wait(timeout=0.5)
            except queue.Full:
                pass

        # Drain any remaining items in the queue directly into the shared batch under lock
        remaining: List[str] = []
        remaining_phone: List[str] = []
        saw_shutdown_sentinel = False
        while True:
            try:
                item = self._telemetry_queue.get_nowait()
                if item is None:
                    saw_shutdown_sentinel = True
                elif isinstance(item, threading.Event):
                    item.set()
                elif isinstance(item, tuple) and len(item) == 2 and item[0] == "phone":
                    remaining_phone.append(item[1])
                else:
                    remaining.append(item)
            except queue.Empty:
                break
        if saw_shutdown_sentinel:
            # Preserve concurrent close() shutdown sentinel so writer thread exits promptly
            try:
                self._telemetry_queue.put_nowait(None)
            except queue.Full:
                pass

        with self._lock:
            if remaining:
                self._telemetry_batch.extend(remaining)
            if remaining_phone:
                self._phone_telemetry_batch.extend(remaining_phone)
            self._flush_telemetry_batch_locked()
            if self._telemetry_file and not self._telemetry_file.closed:
                try:
                    self._telemetry_file.flush()
                    self._telemetry_file.close()
                except OSError:
                    pass
                self._telemetry_file = None
            if self._phone_telemetry_file and not self._phone_telemetry_file.closed:
                try:
                    self._phone_telemetry_file.flush()
                    self._phone_telemetry_file.close()
                except OSError:
                    pass
                self._phone_telemetry_file = None

            samples = self._telemetry_samples_written
            phone_samples = self._phone_telemetry_samples_written

        summary_str = f"Samples: {samples}"
        if summary_metrics:
            summary_str += ", " + ", ".join(f"{k}: {v}" for k, v in summary_metrics.items())

        self.log_event("INFO", "TELEMETRY", f"Dance telemetry recording finished -> {self.telemetry_csv_path.name} ({summary_str})")
        if had_phone:
            self.log_event(
                "INFO",
                "TELEMETRY",
                f"Phone IMU telemetry finished -> {self.phone_telemetry_csv_path.name} (Samples: {phone_samples})",
            )

    def update_active_song(self, song_name: str) -> None:
        """Updates detected song name across telemetry records."""
        with self._lock:
            if song_name and song_name != self.active_song_name:
                self.active_song_name = song_name
                self.log_event("INFO", "GAME", f"Song detected / switched to: '{song_name}'")

    def flush(self) -> None:
        """Flushes all open log files immediately."""
        with self._lock:
            if self._session_file and not self._session_file.closed:
                try:
                    self._session_file.flush()
                except OSError:
                    pass
            if self._telemetry_file and not self._telemetry_file.closed:
                try:
                    self._telemetry_file.flush()
                except OSError:
                    pass
            if self._phone_telemetry_file and not self._phone_telemetry_file.closed:
                try:
                    self._phone_telemetry_file.flush()
                except OSError:
                    pass

    def close(self) -> None:
        """Cleanly finalizes all log files, stops background worker, and restores exception hooks."""
        if self._telemetry_active or self._phone_telemetry_active:
            try:
                self.stop_telemetry_tracking()
            except Exception:
                pass

        with self._lock:
            if not self._initialized:
                return
            self._initialized = False

        duration = round(time.time() - self._session_start_time, 2)
        self.log_event("INFO", "SESSION", f"Application shutting down gracefully (Session Duration: {duration}s)")
        self.flush()

        # Restore original exception hooks and unregister atexit handler
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        try:
            sys.excepthook = self._orig_excepthook
            if self._orig_threading_excepthook is not None and hasattr(threading, "excepthook"):
                threading.excepthook = self._orig_threading_excepthook
        except Exception:
            pass

        # Stop telemetry worker reliably even if queue was full
        if self._telemetry_worker_thread and self._telemetry_worker_thread.is_alive():
            try:
                try:
                    self._telemetry_queue.put_nowait(None)
                except queue.Full:
                    try:
                        _ = self._telemetry_queue.get_nowait()
                    except Exception:
                        pass
                    self._telemetry_queue.put_nowait(None)
                self._telemetry_worker_thread.join(timeout=1.5)
            except Exception:
                pass

        with self._lock:
            if self._session_file and not self._session_file.closed:
                try:
                    self._session_file.close()
                except OSError:
                    pass
                self._session_file = None

            if self._telemetry_file and not self._telemetry_file.closed:
                try:
                    self._telemetry_file.close()
                except OSError:
                    pass
                self._telemetry_file = None

            if self._phone_telemetry_file and not self._phone_telemetry_file.closed:
                try:
                    self._phone_telemetry_file.close()
                except OSError:
                    pass
                self._phone_telemetry_file = None


def get_session_logger(logs_dir: Optional[str | Path] = None) -> SessionLogger:
    """Returns the singleton instance of SessionLogger."""
    return SessionLogger.get_instance(logs_dir)
