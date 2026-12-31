"""
WinUSB Driver Association Verifier & Administrative Helper for PlayStation 4 Camera.
Uses official Windows PnPUtil and CfgMgr32 APIs without running the main application elevated.

Security Compliance:
- Never modifies Secure Boot, Driver Signature Enforcement, or Test Signing policies.
- Creates a local self-signed code-signing certificate (`CN=Legacy PSCam Sensor Local Driver Signer`)
  solely when signing `legacy_pscam_device.cat` under explicit user-approved UAC, and removes it
  from `LocalMachine\\My`, `Root`, and `TrustedPublisher` during `uninstall_own_driver()`.
- Never removes WinUSB.sys or third-party device drivers.
- Requests UAC elevation ONLY when installing, repairing, or removing `legacy_pscam_device.inf`.
"""
import ctypes
from ctypes import wintypes
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Optional

from ..camera_win32 import hidden_subprocess_kwargs
from .constants import (
    VID_OMNIVISION,
    PID_BOOTLOADER,
    PID_STREAM_FINAL,
    PID_STREAM_LEGACY,
)
from .winusb_bindings import (
    enumerate_present_device_ids,
    find_ps4_device_paths,
)

OWN_INF_FILENAME = "legacy_pscam_device.inf"
COMPATIBLE_INF_FILENAMES = ("legacy_pscam_device.inf", "ps4cam_device.inf")


class _WIN32_FIND_DATAW(ctypes.Structure):
    _fields_ = [
        ("dwFileAttributes", wintypes.DWORD),
        ("ftCreationTime", wintypes.FILETIME),
        ("ftLastAccessTime", wintypes.FILETIME),
        ("ftLastWriteTime", wintypes.FILETIME),
        ("nFileSizeHigh", wintypes.DWORD),
        ("nFileSizeLow", wintypes.DWORD),
        ("dwReserved0", wintypes.DWORD),
        ("dwReserved1", wintypes.DWORD),
        ("cFileName", wintypes.WCHAR * 260),
        ("cAlternateFileName", wintypes.WCHAR * 14),
    ]


class PS4DriverInstaller:
    """
    Inspects, installs, repairs, and uninstalls the PlayStation 4 Camera WinUSB INF package.
    Includes fast Win32 DriverStore B-tree lookups (~1ms) and thread-safe in-memory caching
    to eliminate synchronous `pnputil.exe` subprocess overhead on the UI thread.
    """

    _cache_lock = threading.Lock()
    _CACHE_TTL_S: float = 30.0
    _fast_store_cached: Optional[bool] = None
    _fast_store_ts: float = 0.0
    _inf_cache_data: Optional[list[dict]] = None
    _inf_cache_ts: float = 0.0

    @classmethod
    def invalidate_cache(cls) -> None:
        """Invalidates cached DriverStore and PnPUtil package lookups."""
        with cls._cache_lock:
            cls._fast_store_cached = None
            cls._fast_store_ts = 0.0
            cls._inf_cache_data = None
            cls._inf_cache_ts = 0.0

    @classmethod
    def find_driver_store_package_path(cls) -> tuple[str, bool]:
        """
        Locates the exact staged WinUSB INF folder inside `System32\\DriverStore\\FileRepository`
        using Win32 `FindFirstFileW` NTFS B-tree prefix seek (~1ms, zero subprocesses).
        Returns `(full_folder_path, is_own_package)`.
        """
        if os.name != "nt":
            return "", False

        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        repo_dir = f"{sys_root}\\System32\\DriverStore\\FileRepository"
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.FindFirstFileW.restype = wintypes.HANDLE
            k32.FindFirstFileW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p]
            k32.FindClose.restype = wintypes.BOOL
            k32.FindClose.argtypes = [wintypes.HANDLE]

            fd = _WIN32_FIND_DATAW()
            invalid_handle = wintypes.HANDLE(-1).value
            for inf_name in COMPATIBLE_INF_FILENAMES:
                pattern = f"{repo_dir}\\{inf_name}_*"
                h_find = k32.FindFirstFileW(pattern, ctypes.byref(fd))
                if h_find and h_find != invalid_handle and h_find != 0 and h_find != -1:
                    folder_name = str(fd.cFileName or "").strip()
                    k32.FindClose(h_find)
                    if folder_name:
                        return f"{repo_dir}\\{folder_name}", (inf_name == OWN_INF_FILENAME)
        except Exception:
            pass
        return "", False

    @classmethod
    def get_driver_install_info(cls, use_cache: bool = True) -> dict:
        """
        Returns a structured snapshot of the PlayStation 4 Camera WinUSB driver and OV580
        firmware installation status and file-system paths for Settings -> General.
        """
        driver_path, is_own = cls.find_driver_store_package_path()
        winusb_active = bool(find_ps4_device_paths()) if os.name == "nt" else False
        installed = bool(driver_path) or winusb_active or cls.has_driver_store_package_fast(use_cache=use_cache)

        firmware_path = ""
        firmware_present = False
        try:
            from .firmware_manager import PS4FirmwareManager
            found_fw = PS4FirmwareManager.find_local_firmware()
            if found_fw is not None and found_fw.is_file():
                firmware_path = str(found_fw)
                firmware_present = True
            else:
                firmware_path = str(PS4FirmwareManager.get_primary_firmware_path())
        except OSError:
            from .firmware_manager import PS4FirmwareManager
            firmware_path = str(PS4FirmwareManager.get_primary_firmware_path())

        if driver_path and is_own:
            status_label = "Installed (Legacy PSCam WinUSB)"
        elif driver_path:
            status_label = "Installed (Compatible WinUSB)"
        elif winusb_active:
            status_label = "Installed (Active WinUSB / Zadig)"
        else:
            status_label = "Not installed"

        return {
            "installed": installed,
            "is_own": is_own,
            "winusb_active": winusb_active,
            "driver_path": driver_path,
            "firmware_path": firmware_path,
            "firmware_present": firmware_present,
            "status_label": status_label,
        }

    @classmethod
    def has_driver_store_package_fast(cls, use_cache: bool = True) -> bool:
        """
        Checks if a compatible PS4 Camera WinUSB INF package is staged in
        `System32\\DriverStore\\FileRepository` using Win32 `FindFirstFileW` NTFS B-tree prefix seek.
        Executes in ~1.0ms on cold check and ~0.001ms when cached, avoiding `pnputil.exe` (~125ms).
        """
        if os.name != "nt":
            return False

        now = time.monotonic()
        if use_cache:
            with cls._cache_lock:
                if cls._fast_store_cached is not None and (now - cls._fast_store_ts) < cls._CACHE_TTL_S:
                    return cls._fast_store_cached

        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        repo_dir = f"{sys_root}\\System32\\DriverStore\\FileRepository"
        found = False
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.FindFirstFileW.restype = wintypes.HANDLE
            k32.FindFirstFileW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p]
            k32.FindClose.restype = wintypes.BOOL
            k32.FindClose.argtypes = [wintypes.HANDLE]

            fd = _WIN32_FIND_DATAW()
            invalid_handle = wintypes.HANDLE(-1).value
            for inf_name in COMPATIBLE_INF_FILENAMES:
                pattern = f"{repo_dir}\\{inf_name}_*"
                h_find = k32.FindFirstFileW(pattern, ctypes.byref(fd))
                if h_find and h_find != invalid_handle and h_find != 0 and h_find != -1:
                    k32.FindClose(h_find)
                    found = True
                    break
        except Exception:
            # If FileRepository check fails for any reason, fall back to pnputil query
            pkgs = cls.query_published_inf_packages(use_cache=False)
            found = len(pkgs) > 0

        with cls._cache_lock:
            cls._fast_store_cached = found
            cls._fast_store_ts = now
        return found

    @staticmethod
    def get_inf_path() -> Path:
        """
        Locates `assets/driver/legacy_pscam_device.inf` (with fallback to legacy `driver/`)
        in either frozen executable or source tree.
        """
        candidates: list[Path] = []
        if getattr(sys, "frozen", False):
            exe_dir = Path(sys.executable).resolve().parent
            candidates.append(exe_dir / "assets" / "driver" / OWN_INF_FILENAME)
            candidates.append(exe_dir / "driver" / OWN_INF_FILENAME)
            if hasattr(sys, "_MEIPASS"):
                candidates.append(Path(sys._MEIPASS) / "assets" / "driver" / OWN_INF_FILENAME)
                candidates.append(Path(sys._MEIPASS) / "driver" / OWN_INF_FILENAME)

        pkg_root = Path(__file__).resolve().parent.parent.parent
        candidates.append(pkg_root / "assets" / "driver" / OWN_INF_FILENAME)
        candidates.append(pkg_root / "driver" / OWN_INF_FILENAME)

        for c in candidates:
            if c.is_file():
                return c
        return pkg_root / "assets" / "driver" / OWN_INF_FILENAME

    @staticmethod
    def get_fallback_installer_path() -> Optional[Path]:
        """
        Locates a local libwdi/Zadig WinUSB helper (`tools/wdi-simple.exe` or cached
        `%APPDATA%\\LegacyPSCam_Sensor\\tools\\zadig-2.9.exe`) used when Windows
        Driver Signature Enforcement rejects an unsigned INF package.
        """
        candidates: list[Path] = []
        if getattr(sys, "frozen", False):
            exe_dir = Path(sys.executable).resolve().parent
            candidates.append(exe_dir / "tools" / "wdi-simple.exe")
            if hasattr(sys, "_MEIPASS"):
                candidates.append(Path(sys._MEIPASS) / "tools" / "wdi-simple.exe")

        pkg_root = Path(__file__).resolve().parent.parent.parent
        candidates.append(pkg_root / "tools" / "wdi-simple.exe")

        try:
            from sensor.config_manager import get_app_data_dir
            appdata_tools = get_app_data_dir() / "tools"
            # Not wdi-simple.exe: it would run elevated, and any program of the user can write in this folder
            candidates.append(appdata_tools / "zadig-2.9.exe")
        except Exception:
            pass

        for c in candidates:
            if c.is_file():
                return c
        return None

    ZADIG_RELEASE_URL = "https://github.com/pbatard/libwdi/releases/download/v1.5.1/zadig-2.9.exe"
    ZADIG_FILENAME = "zadig-2.9.exe"
    ZADIG_SHA256 = "4ecaa95df3da3621486a043aef8b3050b8bafe7c901402871e816229ef82039b"
    LOCAL_CERT_SUBJECT = "CN=Legacy PSCam Sensor Local Driver Signer"

    @classmethod
    def download_zadig_helper(
        cls,
        timeout_s: float = 30.0,
        progress_callback=None,
    ) -> tuple[bool, Optional[Path], str]:
        """
        Downloads the official open-source Zadig (libwdi v1.5.1) WinUSB helper into
        `%APPDATA%\\LegacyPSCam_Sensor\\tools\\zadig-2.9.exe` using atomic swap, PE header,
        and SHA-256 verification.
        Optional `progress_callback(percent: int, step_text: str)` reports live progress.
        """
        import urllib.request

        def _emit(pct: int, step: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(max(0, min(100, int(pct))), str(step))
                except Exception:
                    pass

        try:
            from sensor.config_manager import get_app_data_dir
            tools_dir = get_app_data_dir() / "tools"
            tools_dir.mkdir(parents=True, exist_ok=True)
            dest = tools_dir / cls.ZADIG_FILENAME
            if dest.is_file() and dest.stat().st_size > 1_000_000:
                cached_sha = hashlib.sha256(dest.read_bytes()).hexdigest().lower()
                if cached_sha == cls.ZADIG_SHA256:
                    _emit(100, f"Cached {cls.ZADIG_FILENAME} ready.")
                    return True, dest, f"Cached {cls.ZADIG_FILENAME} ready."
                dest.unlink(missing_ok=True)

            _emit(5, "Connecting to GitHub (libwdi / Zadig 2.9)...")
            tmp_dest = tools_dir / f".{cls.ZADIG_FILENAME}.tmp"
            req = urllib.request.Request(
                cls.ZADIG_RELEASE_URL,
                headers={"User-Agent": "LegacyPSCam-Sensor"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                total_len = 0
                try:
                    hdr_len = resp.headers.get("Content-Length") if getattr(resp, "headers", None) is not None else None
                    total_len = int(hdr_len) if hdr_len else 0
                except Exception:
                    total_len = 0

                if total_len > 0:
                    chunks = []
                    downloaded = 0
                    while downloaded < total_len:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        downloaded += len(chunk)
                        pct = 10 + int(min(1.0, downloaded / float(total_len)) * 80)
                        _emit(
                            pct,
                            f"Downloading {cls.ZADIG_FILENAME} "
                            f"({downloaded / (1024 * 1024):.1f} / {total_len / (1024 * 1024):.1f} MB)...",
                        )
                    data = b"".join(chunks)
                else:
                    _emit(45, f"Downloading {cls.ZADIG_FILENAME}...")
                    data = resp.read(20_000_001)

            _emit(94, "Verifying executable integrity (PE header & SHA-256)...")
            if len(data) < 1_000_000 or len(data) > 20_000_000 or data[:2] != b"MZ":
                return False, None, "Downloaded Zadig binary failed integrity check (invalid PE header or size)."
            actual_sha = hashlib.sha256(data).hexdigest().lower()
            if actual_sha != cls.ZADIG_SHA256:
                return False, None, f"Downloaded Zadig binary failed SHA-256 verification (got {actual_sha[:12]}...)."

            tmp_dest.write_bytes(data)
            os.replace(tmp_dest, dest)
            _emit(100, f"Downloaded {cls.ZADIG_FILENAME} ({len(data) / (1024 * 1024):.1f} MB).")
            return True, dest, f"Downloaded {cls.ZADIG_FILENAME} ({len(data) / (1024 * 1024):.1f} MB)."
        except Exception as exc:
            return False, None, f"Could not download Zadig helper: {exc}"

    @staticmethod
    def trigger_device_rescan() -> bool:
        """Asks Windows PnP Manager to rescan USB devices so a newly installed WinUSB driver binds immediately."""
        if os.name != "nt":
            return False
        try:
            sys_root = os.environ.get("SystemRoot", r"C:\Windows")
            pnputil_exe = Path(sys_root) / "System32" / "pnputil.exe"
            res = subprocess.run(
                [str(pnputil_exe), "/scan-devices"],
                capture_output=True,
                timeout=8,
                **hidden_subprocess_kwargs(),
            )
            return res.returncode == 0
        except Exception:
            return False

    @staticmethod
    def _run_wdi_simple_elevated(wdi_path: Path, vid: int, pid: int, iface: Optional[int] = None) -> tuple[bool, str]:
        """Runs open-source libwdi `wdi-simple.exe` elevated to bind Microsoft WinUSB cleanly even with DSE enabled."""
        if os.name != "nt" or not wdi_path.is_file():
            return False, "wdi-simple.exe not available."
        args = f'--name "PlayStation 4 Camera" --vid 0x{vid:04X} --pid 0x{pid:04X} --type 0'
        if iface is not None:
            args += f" --iid {int(iface)}"
        return PS4DriverInstaller._run_executable_elevated(str(wdi_path), args, timeout_s=45.0)

    @staticmethod
    def query_published_inf_packages(use_cache: bool = True) -> list[dict]:
        """
        Queries `pnputil.exe /enum-drivers` (non-elevated) and returns matching published
        driver packages for PlayStation 4 Camera WinUSB association.
        Caches results in memory to avoid redundant subprocess creation.
        """
        if os.name != "nt":
            return []

        now = time.monotonic()
        if use_cache:
            with PS4DriverInstaller._cache_lock:
                if (
                    PS4DriverInstaller._inf_cache_data is not None
                    and (now - PS4DriverInstaller._inf_cache_ts) < PS4DriverInstaller._CACHE_TTL_S
                ):
                    return list(PS4DriverInstaller._inf_cache_data)

            # Fast negative path (~1ms): if FileRepository has no matching package folder, skip pnputil.exe
            if not PS4DriverInstaller.has_driver_store_package_fast(use_cache=True):
                with PS4DriverInstaller._cache_lock:
                    PS4DriverInstaller._inf_cache_data = []
                    PS4DriverInstaller._inf_cache_ts = now
                return []

        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        pnputil_exe = Path(sys_root) / "System32" / "pnputil.exe"
        if not pnputil_exe.exists():
            pnputil_exe = Path("pnputil.exe")

        try:
            res = subprocess.run(
                [str(pnputil_exe), "/enum-drivers"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=6,
                **hidden_subprocess_kwargs(),
            )
            output = res.stdout or ""
        except Exception:
            return []

        matches: list[dict] = []
        current_oem: Optional[str] = None
        current_orig: Optional[str] = None
        current_provider: Optional[str] = None

        for raw_line in output.splitlines():
            line = raw_line.strip()
            if not line:
                if current_oem and current_orig:
                    orig_lower = current_orig.lower()
                    if any(k in orig_lower for k in COMPATIBLE_INF_FILENAMES):
                        matches.append(
                            {
                                "published_name": current_oem,
                                "original_name": current_orig,
                                "provider": current_provider or "",
                                "is_own": orig_lower == OWN_INF_FILENAME,
                            }
                        )
                current_oem = None
                current_orig = None
                current_provider = None
                continue

            # Match oemXX.inf regardless of Windows display language
            m_oem = re.search(r"\b(oem\d+\.inf)\b", line, re.IGNORECASE)
            if m_oem and current_oem is None:
                current_oem = m_oem.group(1).lower()
                continue

            for inf_name in COMPATIBLE_INF_FILENAMES:
                if inf_name in line.lower():
                    current_orig = inf_name
                    break

            if "Legacy PSCam Sensor" in line or "PSCam4Win" in line:
                parts = line.split(":", 1)
                if len(parts) == 2:
                    current_provider = parts[1].strip()

        if current_oem and current_orig:
            orig_lower = current_orig.lower()
            if any(k in orig_lower for k in COMPATIBLE_INF_FILENAMES):
                matches.append(
                    {
                        "published_name": current_oem,
                        "original_name": current_orig,
                        "provider": current_provider or "",
                        "is_own": orig_lower == OWN_INF_FILENAME,
                    }
                )

        with PS4DriverInstaller._cache_lock:
            PS4DriverInstaller._inf_cache_data = list(matches)
            PS4DriverInstaller._inf_cache_ts = time.monotonic()
            PS4DriverInstaller._fast_store_cached = len(matches) > 0
            PS4DriverInstaller._fast_store_ts = PS4DriverInstaller._inf_cache_ts

        return matches

    @staticmethod
    def is_driver_installed(use_cache: bool = True) -> bool:
        """
        Returns True if either:
        1. A connected PS4 Camera already exposes a WinUSB device interface, or
        2. A compatible PS4 Camera WinUSB INF package is staged in the Windows Driver Store.
        Uses fast Win32 B-tree DriverStore lookup (~1ms) to avoid spawning `pnputil.exe`.
        """
        if os.name != "nt":
            return False
        if find_ps4_device_paths():
            return True
        return PS4DriverInstaller.has_driver_store_package_fast(use_cache=use_cache)

    @staticmethod
    def verify_driver_status() -> dict:
        """
        Comprehensive non-elevated diagnostic of the PS4 Camera WinUSB driver status.
        """
        pnp_devs = enumerate_present_device_ids()
        vid_prefix = f"USB\\VID_{VID_OMNIVISION:04X}"
        hw_present = any(
            f"{vid_prefix}&PID_{pid:04X}" in d
            for d in pnp_devs
            for pid in (PID_BOOTLOADER, PID_STREAM_FINAL, PID_STREAM_LEGACY)
        )
        winusb_paths = find_ps4_device_paths()
        packages = PS4DriverInstaller.query_published_inf_packages()
        inf_path = PS4DriverInstaller.get_inf_path()
        fallback_installer = PS4DriverInstaller.get_fallback_installer_path()

        return {
            "hardware_connected": hw_present,
            "winusb_interface_active": len(winusb_paths) > 0,
            "driver_store_staged": len(packages) > 0,
            "published_packages": packages,
            "inf_file_present": inf_path.is_file(),
            "inf_path": str(inf_path),
            "fallback_installer_present": fallback_installer is not None,
            "fallback_installer_path": str(fallback_installer) if fallback_installer else "",
            "needs_install": hw_present and not winusb_paths and not packages,
        }

    @staticmethod
    def _run_executable_elevated(exe_path: str, args_str: str, timeout_s: float = 30.0) -> tuple[bool, str]:
        """
        Executes `exe_path <args_str>` via a single UAC elevation prompt (ShellExecuteExW 'runas')
        and waits for completion. Never elevates the main LegacyPSCam process.
        """
        if os.name != "nt":
            return False, "Elevated driver helper is only supported on Windows."

        sys_root = os.environ.get("SystemRoot", r"C:\Windows")

        class SHELLEXECUTEINFOW(ctypes.Structure):
            _fields_ = [
                ("cbSize", ctypes.wintypes.DWORD),
                ("fMask", ctypes.wintypes.ULONG),
                ("hwnd", ctypes.wintypes.HWND),
                ("lpVerb", ctypes.wintypes.LPCWSTR),
                ("lpFile", ctypes.wintypes.LPCWSTR),
                ("lpParameters", ctypes.wintypes.LPCWSTR),
                ("lpDirectory", ctypes.wintypes.LPCWSTR),
                ("nShow", ctypes.c_int),
                ("hInstApp", ctypes.wintypes.HINSTANCE),
                ("lpIDList", ctypes.c_void_p),
                ("lpClass", ctypes.wintypes.LPCWSTR),
                ("hkeyClass", ctypes.wintypes.HKEY),
                ("dwHotKey", ctypes.wintypes.DWORD),
                ("hIconOrMonitor", ctypes.wintypes.HANDLE),
                ("hProcess", ctypes.wintypes.HANDLE),
            ]

        SEE_MASK_NOCLOSEPROCESS = 0x00000040
        SW_HIDE = 0

        sei = SHELLEXECUTEINFOW()
        sei.cbSize = ctypes.sizeof(SHELLEXECUTEINFOW)
        sei.fMask = SEE_MASK_NOCLOSEPROCESS
        sei.hwnd = None
        sei.lpVerb = "runas"
        sei.lpFile = exe_path
        sei.lpParameters = args_str
        sei.lpDirectory = str(Path(exe_path).parent if Path(exe_path).parent.exists() else Path(sys_root) / "System32")
        sei.nShow = SW_HIDE

        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(SHELLEXECUTEINFOW)]
        shell32.ShellExecuteExW.restype = ctypes.wintypes.BOOL

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.WaitForSingleObject.argtypes = [ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = ctypes.wintypes.DWORD
        kernel32.GetExitCodeProcess.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(ctypes.wintypes.DWORD)]
        kernel32.GetExitCodeProcess.restype = ctypes.wintypes.BOOL
        kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
        kernel32.CloseHandle.restype = ctypes.wintypes.BOOL

        if not shell32.ShellExecuteExW(ctypes.byref(sei)):
            err = ctypes.get_last_error()
            if err == 1223:  # ERROR_CANCELLED
                return False, "Administrator UAC prompt was cancelled by the user."
            return False, f"Failed to launch administrative helper (Win32 error {err})."

        if sei.hProcess:
            try:
                WAIT_OBJECT_0 = 0x00000000
                WAIT_TIMEOUT = 0x00000102
                wait_res = kernel32.WaitForSingleObject(sei.hProcess, int(timeout_s * 1000))
                if wait_res == WAIT_TIMEOUT:
                    return False, f"Driver installer timed out after {timeout_s:.0f}s (process still active)."
                if wait_res != WAIT_OBJECT_0:
                    return False, f"Failed waiting for driver installer completion (wait code {wait_res})."
                exit_code = ctypes.wintypes.DWORD(0)
                if not kernel32.GetExitCodeProcess(sei.hProcess, ctypes.byref(exit_code)):
                    return False, f"Could not retrieve installer exit code (Win32 error {ctypes.get_last_error()})."
                code = exit_code.value
                # 0 = installed, 259 = ERROR_NO_MORE_ITEMS (staged while device unplugged), 3010 = reboot needed
                if code in (0, 259, 3010):
                    return True, f"WinUSB driver package staged successfully (code {code})."
                return False, f"PnPUtil returned exit code {code} (Windows Driver Signature Enforcement may require libwdi/Zadig)."
            finally:
                kernel32.CloseHandle(sei.hProcess)

        return True, "Administrative helper executed."

    @staticmethod
    def _prepare_inf_with_catalog(src_inf: Path, dst_inf: Path, cat_name: str = "legacy_pscam_device.cat") -> None:
        """
        Copies `legacy_pscam_device.inf` into a temporary staging folder and injects
        `CatalogFile = <cat_name>` under `[Version]` so `pnputil.exe` verifies the
        locally signed security catalog without mutating the repository INF file.
        """
        text = src_inf.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        out_lines = []
        injected = False
        in_version = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                if in_version and not injected:
                    out_lines.append(f"CatalogFile = {cat_name}")
                    injected = True
                in_version = (stripped.lower() == "[version]")
            if in_version and stripped.lower().startswith("catalogfile"):
                continue
            out_lines.append(line)
            if in_version and not injected and stripped.lower().startswith("provider"):
                out_lines.append(f"CatalogFile = {cat_name}")
                injected = True
        if not injected:
            out_lines.insert(1, f"CatalogFile = {cat_name}")
        dst_inf.write_text("\r\n".join(out_lines) + "\r\n", encoding="utf-8")

    @staticmethod
    def _build_signed_install_ps1(
        pkg_dir: Path,
        inf_name: str,
        cat_name: str,
        progress_file: Path,
        result_file: Path,
    ) -> str:
        """
        Builds a self-contained elevated PowerShell 5.1 script that:
          1. Creates a temporary local Code Signing certificate (same PKI approach as libwdi/Zadig),
          2. Installs only its public certificate into LocalMachine\\Root & LocalMachine\\TrustedPublisher,
          3. Generates a native Windows Catalog v2.0 (`New-FileCatalog`) for the WinUSB INF,
          4. Signs the catalog with SHA-256 (`Set-AuthenticodeSignature`),
          5. Immediately deletes the private key from LocalMachine\\My,
          6. Installs the signed INF via `pnputil /add-driver ... /install` and triggers `/scan-devices`.
        """
        def _ps_escape(p: Path) -> str:
            return str(p).replace("'", "''")

        return f"""$ErrorActionPreference = 'Stop'
$PkgDir = '{_ps_escape(pkg_dir)}'
$InfPath = Join-Path $PkgDir '{inf_name}'
$CatPath = Join-Path $PkgDir '{cat_name}'
$ProgressFile = '{_ps_escape(progress_file)}'
$ResultFile = '{_ps_escape(result_file)}'
$CertThumb = $null

function Write-Step([int]$Pct, [string]$Msg) {{
    try {{
        [System.IO.File]::WriteAllText($ProgressFile, "$Pct|$Msg", [System.Text.Encoding]::UTF8)
    }} catch {{}}
}}

try {{
    Write-Step 20 'Creating local WinUSB code-signing certificate...'
    $cert = New-SelfSignedCertificate `
        -Subject 'CN=Legacy PSCam Sensor Local Driver Signer' `
        -Type CodeSigningCert `
        -KeyAlgorithm RSA `
        -KeyLength 2048 `
        -HashAlgorithm SHA256 `
        -CertStoreLocation 'Cert:\\LocalMachine\\My' `
        -NotAfter (Get-Date).AddYears(5)
    $CertThumb = $cert.Thumbprint

    Write-Step 35 'Trusting local certificate (Root & TrustedPublisher)...'
    $cerPath = Join-Path (Split-Path $PkgDir -Parent) 'local_driver_signer.cer'
    Export-Certificate -Cert $cert -FilePath $cerPath -Force | Out-Null
    Import-Certificate -FilePath $cerPath -CertStoreLocation 'Cert:\\LocalMachine\\Root' | Out-Null
    Import-Certificate -FilePath $cerPath -CertStoreLocation 'Cert:\\LocalMachine\\TrustedPublisher' | Out-Null

    Write-Step 52 'Generating Windows security catalog (legacy_pscam_device.cat)...'
    New-FileCatalog -Path $PkgDir -CatalogFilePath $CatPath -CatalogVersion 2.0 | Out-Null

    Write-Step 66 'Signing security catalog (SHA-256 Authenticode)...'
    $sig = Set-AuthenticodeSignature -FilePath $CatPath -Certificate $cert -HashAlgorithm SHA256
    if ($sig.Status -ne 'Valid') {{
        throw "Catalog signature validation failed: $($sig.Status) ($($sig.StatusMessage))"
    }}

    Write-Step 74 'Removing temporary private signing key...'
    if ($CertThumb) {{
        Remove-Item "Cert:\\LocalMachine\\My\\$CertThumb" -DeleteKey -Force -ErrorAction SilentlyContinue
        $CertThumb = $null
    }}

    Write-Step 82 'Installing signed WinUSB driver via pnputil...'
    $pnpExe = Join-Path $env:SystemRoot 'System32\\pnputil.exe'
    $pnpOut = (& $pnpExe /add-driver "$InfPath" /install 2>&1 | Out-String).Trim()
    $pnpCode = $LASTEXITCODE

    if ($pnpCode -in @(0, 259, 3010)) {{
        Write-Step 92 'Rescanning Windows USB devices (PnP)...'
        & $pnpExe /scan-devices 2>&1 | Out-Null
        [System.IO.File]::WriteAllText($ResultFile, "OK|$pnpCode|$pnpOut", [System.Text.Encoding]::UTF8)
        exit 0
    }} else {{
        [System.IO.File]::WriteAllText($ResultFile, "ERR|$pnpCode|$pnpOut", [System.Text.Encoding]::UTF8)
        exit $pnpCode
    }}
}} catch {{
    $errMsg = $_.Exception.Message
    [System.IO.File]::WriteAllText($ResultFile, "EXC|1|$errMsg", [System.Text.Encoding]::UTF8)
    exit 1
}} finally {{
    if ($CertThumb) {{
        Remove-Item "Cert:\\LocalMachine\\My\\$CertThumb" -DeleteKey -Force -ErrorAction SilentlyContinue
    }}
}}
"""

    @staticmethod
    def _run_signed_catalog_install_elevated(
        inf_path: Path,
        progress_callback=None,
        timeout_s: float = 60.0,
    ) -> tuple[bool, str]:
        """
        Generates a locally signed `.cat` for `inf_path` and installs it via elevated
        PowerShell + `pnputil.exe` in a single UAC prompt, bypassing unsigned-INF DSE blocks
        using the same local-PKI mechanism as libwdi/Zadig.
        """
        if os.name != "nt":
            return False, "WinUSB driver installation is only supported on Windows."

        import shutil
        import tempfile

        def _emit(pct: int, step: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(max(0, min(100, int(pct))), str(step))
                except Exception:
                    pass

        work_dir = Path(tempfile.mkdtemp(prefix="legacy_pscam_winusb_"))
        try:
            pkg_dir = work_dir / "pkg"
            pkg_dir.mkdir(parents=True, exist_ok=True)
            inf_name = OWN_INF_FILENAME
            cat_name = "legacy_pscam_device.cat"
            staged_inf = pkg_dir / inf_name
            PS4DriverInstaller._prepare_inf_with_catalog(inf_path, staged_inf, cat_name=cat_name)

            progress_file = work_dir / "progress.txt"
            result_file = work_dir / "result.txt"
            # Pre-create with standard user ownership so elevated process writes and non-elevated reads cleanly
            progress_file.write_text("", encoding="utf-8")
            result_file.write_text("", encoding="utf-8")
            ps1_path = work_dir / "install_winusb.ps1"
            # UTF-8 with BOM: Windows PowerShell 5.1 misparses UTF-8 scripts without BOM as Windows-1252,
            # which corrupts non-ASCII / accented Windows usernames in %TEMP% paths.
            ps1_path.write_text(
                PS4DriverInstaller._build_signed_install_ps1(
                    pkg_dir=pkg_dir,
                    inf_name=inf_name,
                    cat_name=cat_name,
                    progress_file=progress_file,
                    result_file=result_file,
                ),
                encoding="utf-8-sig",
            )

            sys_root = os.environ.get("SystemRoot", r"C:\Windows")
            ps_exe = str(Path(sys_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")
            ps_args = f'-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "{ps1_path}"'

            class _SHELLEXECUTEINFOW(ctypes.Structure):
                _fields_ = [
                    ("cbSize", wintypes.DWORD),
                    ("fMask", wintypes.ULONG),
                    ("hwnd", wintypes.HWND),
                    ("lpVerb", wintypes.LPCWSTR),
                    ("lpFile", wintypes.LPCWSTR),
                    ("lpParameters", wintypes.LPCWSTR),
                    ("lpDirectory", wintypes.LPCWSTR),
                    ("nShow", ctypes.c_int),
                    ("hInstApp", wintypes.HINSTANCE),
                    ("lpIDList", ctypes.c_void_p),
                    ("lpClass", wintypes.LPCWSTR),
                    ("hkeyClass", wintypes.HKEY),
                    ("dwHotKey", wintypes.DWORD),
                    ("hIcon", wintypes.HANDLE),
                    ("hProcess", wintypes.HANDLE),
                ]

            shell32 = ctypes.WinDLL("shell32", use_last_error=True)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(_SHELLEXECUTEINFOW)]
            shell32.ShellExecuteExW.restype = wintypes.BOOL
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            sei = _SHELLEXECUTEINFOW()
            sei.cbSize = ctypes.sizeof(_SHELLEXECUTEINFOW)
            sei.fMask = 0x00000040  # SEE_MASK_NOCLOSEPROCESS
            sei.lpVerb = "runas"
            sei.lpFile = ps_exe
            sei.lpParameters = ps_args
            sei.nShow = 0  # SW_HIDE

            _emit(15, "Requesting Windows Administrator approval (UAC)...")
            ok = shell32.ShellExecuteExW(ctypes.byref(sei))
            if not ok:
                err = ctypes.get_last_error()
                if err == 1223:
                    return False, "Elevation cancelled by user (UAC declined)."
                return False, f"Failed to launch elevated driver installer (Win32 error {err})."

            last_progress_raw = ""
            exit_code = 0
            if sei.hProcess:
                try:
                    deadline = time.monotonic() + max(10.0, float(timeout_s))
                    while True:
                        if progress_file.is_file():
                            try:
                                raw = progress_file.read_text(encoding="utf-8-sig", errors="ignore").strip()
                                if raw and raw != last_progress_raw and "|" in raw:
                                    last_progress_raw = raw
                                    pct_s, step_s = raw.split("|", 1)
                                    _emit(int(pct_s), step_s)
                            except Exception:
                                pass
                        wait_rc = kernel32.WaitForSingleObject(sei.hProcess, 150)
                        if wait_rc == 0:  # WAIT_OBJECT_0
                            break
                        if time.monotonic() >= deadline:
                            return False, "Timed out waiting for signed WinUSB driver installation."
                    ec = wintypes.DWORD(0)
                    kernel32.GetExitCodeProcess(sei.hProcess, ctypes.byref(ec))
                    exit_code = int(ec.value)
                finally:
                    kernel32.CloseHandle(sei.hProcess)

            # Parse structured result written by the elevated script
            if result_file.is_file():
                try:
                    res_raw = result_file.read_text(encoding="utf-8-sig", errors="ignore").strip()
                    parts = res_raw.split("|", 2)
                    if len(parts) == 3:
                        tag, code_s, detail = parts
                        if tag == "OK":
                            return True, f"Signed WinUSB driver package installed successfully (code {code_s})."
                        return False, detail or f"Signed WinUSB installer failed (code {code_s})."
                except Exception:
                    pass

            if exit_code in (0, 259, 3010):
                return True, f"Signed WinUSB driver package installed successfully (code {exit_code})."
            return False, f"Signed WinUSB installer exited with code {exit_code}."
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    @staticmethod
    def _run_pnputil_elevated(args_str: str, timeout_s: float = 30.0) -> tuple[bool, str]:
        """Executes `pnputil.exe <args_str>` via a single UAC elevation prompt."""
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        pnputil_exe = str(Path(sys_root) / "System32" / "pnputil.exe")
        return PS4DriverInstaller._run_executable_elevated(pnputil_exe, args_str, timeout_s=timeout_s)

    @staticmethod
    def install_or_repair_driver_detailed(
        force_reinstall: bool = False,
        allow_fallback_installer: bool = True,
        progress_callback=None,
    ) -> dict:
        """
        Ensures Microsoft WinUSB is associated with the PlayStation 4 Camera and returns
        a structured result dict: `{"ok": bool, "code": str, "message": str, "helper_path": str}`.
        Optional `progress_callback(percent: int, step_text: str)` reports step-by-step progress.
        """
        def _emit(pct: int, step: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(max(0, min(100, int(pct))), str(step))
                except Exception:
                    pass

        _emit(10, "Checking current WinUSB driver status...")
        status = PS4DriverInstaller.verify_driver_status()
        # A package in the driver store is enough only while the camera is unplugged: plugged in, it has to be bound to it
        if not force_reinstall and (
            status["winusb_interface_active"] or (status["driver_store_staged"] and not status["hardware_connected"])
        ):
            _emit(100, "WinUSB driver already installed and verified.")
            return {
                "ok": True,
                "code": "already_installed",
                "message": "PlayStation 4 Camera WinUSB driver is already installed and verified.",
                "helper_path": "",
            }

        # Path A: Native libwdi CLI (wdi-simple.exe) if available locally (works even with DSE enabled)
        fallback = PS4DriverInstaller.get_fallback_installer_path() if allow_fallback_installer else None
        if fallback is not None and fallback.name.lower() == "wdi-simple.exe":
            _emit(30, "Binding WinUSB to Bootloader interface (UAC)...")
            ok_wdi, msg_wdi = PS4DriverInstaller._run_wdi_simple_elevated(fallback, VID_OMNIVISION, PID_BOOTLOADER)
            if ok_wdi:
                _emit(65, "Binding WinUSB to Streaming interface...")
                PS4DriverInstaller._run_wdi_simple_elevated(fallback, VID_OMNIVISION, PID_STREAM_FINAL, iface=0)
                _emit(85, "Rescanning Windows USB devices (PnP)...")
                PS4DriverInstaller.trigger_device_rescan()
                PS4DriverInstaller.invalidate_cache()
                _emit(95, "WinUSB driver bound via libwdi.")
                return {
                    "ok": True,
                    "code": "ok",
                    "message": "PlayStation 4 Camera WinUSB driver installed via libwdi.",
                    "helper_path": str(fallback),
                }
            if "cancelled" in msg_wdi.lower():
                _emit(0, "Installation cancelled (UAC declined).")
                return {"ok": False, "code": "cancelled", "message": msg_wdi, "helper_path": str(fallback)}

        # Path B: Native `assets/driver/legacy_pscam_device.inf` with locally signed Windows Catalog v2.0
        # (New-FileCatalog + Set-AuthenticodeSignature + pnputil /add-driver /install, 1 single UAC prompt)
        _emit(12, "Locating native WinUSB INF package...")
        inf_path = PS4DriverInstaller.get_inf_path()
        if not inf_path.is_file():
            _emit(0, "Driver INF package not found.")
            return {
                "ok": False,
                "code": "error",
                "message": f"Driver INF file not found at {inf_path}.",
                "helper_path": "",
            }

        ok, msg = PS4DriverInstaller._run_signed_catalog_install_elevated(
            inf_path,
            progress_callback=_emit,
        )
        _emit(94, "Verifying WinUSB driver registration...")
        PS4DriverInstaller.invalidate_cache()
        if not ok and "cancelled" in msg.lower():
            _emit(0, "Installation cancelled (UAC declined).")
            return {"ok": False, "code": "cancelled", "message": msg, "helper_path": ""}

        if ok or (not force_reinstall and PS4DriverInstaller.is_driver_installed(use_cache=False)):
            _emit(96, "WinUSB driver package registered successfully.")
            return {"ok": True, "code": "ok", "message": msg, "helper_path": ""}

        _emit(50, "Windows blocked driver package — Zadig fallback available.")
        return {
            "ok": False,
            "code": "dse_blocked",
            "message": msg,
            "helper_path": str(fallback) if (fallback is not None and fallback.is_file()) else "",
        }

    @staticmethod
    def install_or_repair_driver(
        force_reinstall: bool = False,
        allow_fallback_installer: bool = True,
    ) -> tuple[bool, str]:
        """Backwards-compatible tuple wrapper around `install_or_repair_driver_detailed()`."""
        res = PS4DriverInstaller.install_or_repair_driver_detailed(
            force_reinstall=force_reinstall,
            allow_fallback_installer=allow_fallback_installer,
        )
        return bool(res["ok"]), str(res["message"])

    @staticmethod
    def _build_remove_local_cert_ps1() -> str:
        """Builds a PowerShell snippet that removes only Legacy PSCam's local driver signer cert."""
        subj = PS4DriverInstaller.LOCAL_CERT_SUBJECT.replace("'", "''")
        return (
            f"foreach ($store in @('Cert:\\LocalMachine\\My', 'Cert:\\LocalMachine\\Root', 'Cert:\\LocalMachine\\TrustedPublisher')) {{\n"
            f"    Get-ChildItem -Path $store -ErrorAction SilentlyContinue | "
            f"Where-Object {{ $_.Subject -eq '{subj}' }} | "
            f"ForEach-Object {{\n"
            f"        if ($store -like '*\\My') {{ Remove-Item -Path \"$store\\$($_.Thumbprint)\" -DeleteKey -Force -ErrorAction SilentlyContinue }}\n"
            f"        else {{ Remove-Item -Path \"$store\\$($_.Thumbprint)\" -Force -ErrorAction SilentlyContinue }}\n"
            f"    }}\n"
            f"}}\n"
            f"exit @(Get-ChildItem -Path 'Cert:\\LocalMachine\\Root' | Where-Object {{ $_.Subject -eq '{subj}' }}).Count\n"
        )

    @staticmethod
    def _local_driver_certificate_present() -> bool:
        """True when this PC still trusts the local driver signer (no administrator rights needed)."""
        name = PS4DriverInstaller.LOCAL_CERT_SUBJECT.removeprefix("CN=")
        try:
            return subprocess.run(
                ["certutil", "-store", "Root", name], capture_output=True, stdin=subprocess.DEVNULL, timeout=10.0,
                **hidden_subprocess_kwargs(),
            ).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    @staticmethod
    def _remove_local_driver_certificates() -> bool:
        """Elevated removal of the local code-signing certificates installed by this app. False if any is left."""
        if os.name != "nt":
            return True
        tmp_dir: Optional[Path] = None
        try:
            import secrets
            import tempfile
            tmp_dir = Path(tempfile.mkdtemp(prefix="legacy_pscam_rmcert_"))
            ps1 = tmp_dir / f"rmcert_{secrets.token_hex(8)}.ps1"
            ps1.write_text(PS4DriverInstaller._build_remove_local_cert_ps1(), encoding="utf-8-sig")
            sys_root = os.environ.get("SystemRoot", r"C:\Windows")
            ps_exe = str(Path(sys_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")
            ps_args = f'-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "{ps1}"'
            shell32 = ctypes.WinDLL("shell32", use_last_error=True)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

            class _SEI(ctypes.Structure):
                _fields_ = [
                    ("cbSize", wintypes.DWORD), ("fMask", wintypes.ULONG),
                    ("hwnd", wintypes.HWND), ("lpVerb", wintypes.LPCWSTR),
                    ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
                    ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int),
                    ("hInstApp", wintypes.HINSTANCE), ("lpIDList", ctypes.c_void_p),
                    ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
                    ("dwHotKey", wintypes.DWORD), ("hIcon", wintypes.HANDLE),
                    ("hProcess", wintypes.HANDLE),
                ]

            shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(_SEI)]
            shell32.ShellExecuteExW.restype = wintypes.BOOL
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            sei = _SEI()
            sei.cbSize = ctypes.sizeof(_SEI)
            sei.fMask = 0x00000040
            sei.lpVerb = "runas"
            sei.lpFile = ps_exe
            sei.lpParameters = ps_args
            sei.nShow = 0
            if shell32.ShellExecuteExW(ctypes.byref(sei)) and sei.hProcess:
                try:
                    done = kernel32.WaitForSingleObject(sei.hProcess, 20000) == 0
                    code = wintypes.DWORD(1)
                    kernel32.GetExitCodeProcess(sei.hProcess, ctypes.byref(code))
                    return done and code.value == 0
                finally:
                    kernel32.CloseHandle(sei.hProcess)
        except Exception:
            pass   # reported as not removed
        finally:
            if tmp_dir is not None:
                try:
                    import shutil
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                except Exception:
                    pass
        return False

    @staticmethod
    def uninstall_own_driver() -> tuple[bool, str]:
        """
        Removes ONLY `legacy_pscam_device.inf` packages and the local driver-signing certificate
        published by Legacy PSCam Sensor. Never removes `WinUSB.sys` or third-party drivers.
        """
        packages = PS4DriverInstaller.query_published_inf_packages(use_cache=False)
        own_pkgs = [p for p in packages if p.get("is_own")]
        if not own_pkgs and not PS4DriverInstaller._local_driver_certificate_present():
            return True, "No Legacy PSCam Sensor driver package found to remove."

        for pkg in own_pkgs:
            oem = pkg["published_name"]
            ok, msg = PS4DriverInstaller._run_pnputil_elevated(f"/delete-driver {oem} /uninstall")
            if not ok:
                PS4DriverInstaller.invalidate_cache()
                return False, msg

        certs_gone = PS4DriverInstaller._remove_local_driver_certificates()
        PS4DriverInstaller.invalidate_cache()
        if not certs_gone:
            return False, "The driver was removed, but its local signing certificate was not. Uninstall again to remove it."
        return True, "Legacy PSCam Sensor driver package and local signing certificate removed cleanly."
