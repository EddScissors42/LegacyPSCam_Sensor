"""
In-App Auto-Updater for Legacy PSCam Sensor (Windows).

Supports:
  - `--onefile` standalone executable (`LegacyPSCam.exe`): atomic backup + swap + relaunch.
  - `--onedir` fast-launch portable folder (`LegacyPSCam-Portable-Windows.zip`): replaces
    `LegacyPSCam.exe` and `_internal/` while preserving `portable.txt`, `config.json`,
    `logs/`, and `Firmware/`.
  - `source` (developer `python main.py` mode): never overwrites Git files; opens release page.

Security guarantees:
  - Strictly validates official GitHub Release download URLs (HTTPS).
  - Enforces SHA-256 verification against `SHA256SUMS.txt` before staging or replacing files.
  - Protects ZIP extraction against Zip-Slip path traversal and verifies PE `MZ` header.
  - Runs without UAC when the install directory is user-writable; requests a single UAC
    elevation only when installed in a protected folder (e.g., `C:\\Program Files`).
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Callable, Dict, Literal, Optional
from urllib.request import Request, urlopen
import zipfile

from .config_manager import get_app_data_dir
from .update_checker import (
    ASSET_ONEFILE_EXE,
    ASSET_PORTABLE_ZIP,
    UpdateInfo,
    is_allowed_download_url,
)

InstallMode = Literal["onefile", "onedir", "source"]

_SHA256_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
_MAX_ASSET_BYTES = 512 * 1024 * 1024  # 512 MB safety ceiling


@dataclass(frozen=True)
class StagedUpdate:
    """Verified update payload ready to be applied on restart."""

    tag_name: str
    install_mode: InstallMode
    staged_path: Path  # .exe file for onefile, extracted directory for onedir
    sha256: str
    staging_root: Path


class UpdateCancelledError(Exception):
    """Raised when the user cancels an in-progress update download."""


def detect_install_mode(
    frozen: Optional[bool] = None,
    executable_path: Optional[Path] = None,
) -> InstallMode:
    """Detects whether the app is running as `--onefile`, `--onedir` portable, or Python source."""
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else bool(frozen)
    if not is_frozen:
        return "source"
    exe_p = Path(executable_path) if executable_path is not None else Path(sys.executable)
    if (exe_p.parent / "_internal").is_dir():
        return "onedir"
    return "onefile"


def parse_sha256sums(text: str) -> Dict[str, str]:
    """Parses standard `SHA256SUMS.txt` lines (`<64-hex>  <filename>`) into `{filename_lower: hex_lower}`."""
    mapping: Dict[str, str] = {}
    if not text:
        return mapping
    for raw_line in text.splitlines():
        m = _SHA256_LINE_RE.match(raw_line)
        if not m:
            continue
        digest = m.group(1).lower()
        fname = Path(m.group(2).strip()).name.lower()
        if fname:
            mapping[fname] = digest
    return mapping


def verify_file_sha256(file_path: Path, expected_hex: str) -> bool:
    """Computes streaming SHA-256 of `file_path` and compares against `expected_hex`."""
    expected = str(expected_hex or "").strip().lower()
    if len(expected) != 64 or not file_path.is_file():
        return False
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(131072)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower() == expected


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extracts a ZIP archive into `dest_dir` while strictly preventing Zip-Slip traversal."""
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_name = member.filename
            if not member_name or member_name.startswith(("/", "\\")):
                raise ValueError(f"Unsafe ZIP entry path: {member_name!r}")
            target_path = (dest_dir / member_name).resolve()
            try:
                target_path.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"Zip-Slip path traversal blocked: {member_name!r}") from exc
        zf.extractall(dest_dir)


def _is_directory_writable(directory: Path) -> bool:
    """Checks if the current user can create/delete files inside `directory` without elevation."""
    try:
        probe = directory / f".legacy_update_write_probe_{os.getpid()}.tmp"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def download_and_stage_update(
    info: UpdateInfo,
    install_mode: Optional[InstallMode] = None,
    *,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    updates_root: Optional[Path] = None,
    timeout_s: float = 30.0,
    allow_untrusted_urls: bool = False,
) -> StagedUpdate:
    """
    Downloads the matching release asset + `SHA256SUMS.txt`, verifies SHA-256 integrity
    and binary/ZIP structure, and stages it into `%APPDATA%\\LegacyPSCam_Sensor\\updates\\<tag>\\`.
    """
    def _emit(pct: int, step: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(max(0, min(100, int(pct))), str(step))
            except Exception:
                pass

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise UpdateCancelledError("Update cancelled by user.")

    mode: InstallMode = install_mode or detect_install_mode()
    if mode == "source":
        raise RuntimeError("Automatic in-place update is disabled in Python source mode.")

    if mode == "onedir":
        asset_name = ASSET_PORTABLE_ZIP
        asset_url = info.portable_zip_url
        asset_expected_size = info.portable_zip_size
    else:
        asset_name = ASSET_ONEFILE_EXE
        asset_url = info.exe_asset_url
        asset_expected_size = info.exe_asset_size

    if not asset_url or not info.checksums_url:
        raise RuntimeError(
            f"Release {info.tag_name} is missing required update assets ({asset_name} or SHA256SUMS.txt)."
        )
    if not allow_untrusted_urls:
        if not is_allowed_download_url(asset_url) or not is_allowed_download_url(info.checksums_url):
            raise RuntimeError("Refusing to download update from an untrusted URL.")

    base_updates = Path(updates_root) if updates_root is not None else (get_app_data_dir() / "updates")
    safe_tag = re.sub(r"[^A-Za-z0-9._-]", "_", info.tag_name or info.latest_version or "latest")
    stage_dir = base_updates / safe_tag
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        _check_cancel()
        _emit(4, "Fetching SHA-256 verification checksums...")
        req_sum = Request(info.checksums_url, headers={"User-Agent": f"LegacyPSCamSensor/{info.latest_version}"})
        with urlopen(req_sum, timeout=timeout_s) as resp:
            sums_text = resp.read(64 * 1024).decode("utf-8", errors="replace")
        sums_map = parse_sha256sums(sums_text)
        expected_sha = sums_map.get(asset_name.lower(), "")
        if not expected_sha:
            raise RuntimeError(f"Checksum for {asset_name} not found in SHA256SUMS.txt.")

        _check_cancel()
        _emit(8, f"Downloading {asset_name}...")
        dl_tmp = stage_dir / f".{asset_name}.part"
        dl_final = stage_dir / asset_name
        req_asset = Request(asset_url, headers={"User-Agent": f"LegacyPSCamSensor/{info.latest_version}"})
        downloaded = 0
        with urlopen(req_asset, timeout=timeout_s) as resp:
            total_len = 0
            try:
                hdr_len = resp.headers.get("Content-Length") if getattr(resp, "headers", None) is not None else None
                total_len = int(hdr_len) if hdr_len else 0
            except Exception:
                total_len = 0
            if total_len <= 0 and asset_expected_size > 0:
                total_len = int(asset_expected_size)
            if total_len > _MAX_ASSET_BYTES:
                raise RuntimeError("Update file exceeds maximum allowed size.")

            with open(dl_tmp, "wb") as out_f:
                while True:
                    _check_cancel()
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > _MAX_ASSET_BYTES:
                        raise RuntimeError("Downloaded update exceeded maximum allowed size.")
                    out_f.write(chunk)
                    if total_len > 0:
                        pct = 8 + int(min(1.0, downloaded / float(total_len)) * 74)
                        _emit(
                            pct,
                            f"Downloading {asset_name} "
                            f"({downloaded / (1024 * 1024):.1f} / {total_len / (1024 * 1024):.1f} MB)...",
                        )
                    else:
                        _emit(45, f"Downloading {asset_name} ({downloaded / (1024 * 1024):.1f} MB)...")

        os.replace(dl_tmp, dl_final)

        _check_cancel()
        _emit(85, "Verifying SHA-256 checksum...")
        if not verify_file_sha256(dl_final, expected_sha):
            raise RuntimeError("SHA-256 verification failed! The downloaded file may be corrupted.")

        if mode == "onefile":
            _emit(92, "Verifying Windows executable header...")
            with open(dl_final, "rb") as f:
                if f.read(2) != b"MZ":
                    raise RuntimeError("Downloaded executable failed PE header validation.")
            _emit(98, "Update verified and ready to install.")
            return StagedUpdate(
                tag_name=info.tag_name,
                install_mode="onefile",
                staged_path=dl_final,
                sha256=expected_sha,
                staging_root=stage_dir,
            )

        # onedir portable ZIP
        _emit(90, "Extracting portable update package...")
        extracted_dir = stage_dir / "extracted"
        _safe_extract_zip(dl_final, extracted_dir)
        # Handle ZIP with either flat root (LegacyPSCam.exe + _internal/) or single top subfolder
        candidate_root = extracted_dir
        if not (candidate_root / ASSET_ONEFILE_EXE).is_file():
            subdirs = [p for p in extracted_dir.iterdir() if p.is_dir()]
            if len(subdirs) == 1 and (subdirs[0] / ASSET_ONEFILE_EXE).is_file():
                candidate_root = subdirs[0]

        staged_exe = candidate_root / ASSET_ONEFILE_EXE
        staged_internal = candidate_root / "_internal"
        if not staged_exe.is_file() or not staged_internal.is_dir():
            raise RuntimeError("Portable update ZIP is missing LegacyPSCam.exe or _internal/ directory.")
        with open(staged_exe, "rb") as f:
            if f.read(2) != b"MZ":
                raise RuntimeError("Extracted LegacyPSCam.exe failed PE header validation.")

        _emit(98, "Portable update verified and ready to install.")
        return StagedUpdate(
            tag_name=info.tag_name,
            install_mode="onedir",
            staged_path=candidate_root,
            sha256=expected_sha,
            staging_root=stage_dir,
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def build_update_script(
    staged: StagedUpdate,
    target_exe: Path,
    current_pid: int,
) -> str:
    """
    Generates a self-contained PowerShell 5.1 swap & relaunch script with atomic `.bak`
    rollback protection. For `--onedir`, updates ONLY `LegacyPSCam.exe` and `_internal/`,
    preserving `portable.txt`, `config.json`, `logs/`, and `Firmware/`.
    """
    def _esc(p: Path) -> str:
        return str(p).replace("'", "''")

    target_dir = target_exe.parent
    exe_name = target_exe.name

    if staged.install_mode == "onefile":
        return f"""$ErrorActionPreference = 'Stop'
$TargetPid = {int(current_pid)}
$TargetExe = '{_esc(target_exe)}'
$BackupExe = '{_esc(target_exe)}.bak'
$StagedExe = '{_esc(staged.staged_path)}'
$StageRoot = '{_esc(staged.staging_root)}'

for ($i = 0; $i -lt 80; $i++) {{
    if (-not (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 250
}}
Start-Sleep -Milliseconds 350

$movedBackup = $false
try {{
    if (Test-Path $BackupExe) {{ Remove-Item $BackupExe -Force -ErrorAction SilentlyContinue }}
    if (Test-Path $TargetExe) {{
        Move-Item -Path $TargetExe -Destination $BackupExe -Force
        $movedBackup = $true
    }}
    Copy-Item -Path $StagedExe -Destination $TargetExe -Force
    Start-Process -FilePath $TargetExe -WorkingDirectory '{_esc(target_dir)}'
    Start-Sleep -Milliseconds 500
    if (Test-Path $BackupExe) {{ Remove-Item $BackupExe -Force -ErrorAction SilentlyContinue }}
    if (Test-Path $StageRoot) {{ Remove-Item $StageRoot -Recurse -Force -ErrorAction SilentlyContinue }}
}} catch {{
    if ($movedBackup -and (Test-Path $BackupExe) -and -not (Test-Path $TargetExe)) {{
        Move-Item -Path $BackupExe -Destination $TargetExe -Force -ErrorAction SilentlyContinue
    }}
    throw
}} finally {{
    Remove-Item -Path $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
}}
"""

    # onedir portable swap (preserves portable.txt, config.json, logs/, Firmware/)
    return f"""$ErrorActionPreference = 'Stop'
$TargetPid = {int(current_pid)}
$TargetDir = '{_esc(target_dir)}'
$TargetExe = '{_esc(target_exe)}'
$BackupExe = '{_esc(target_exe)}.bak'
$TargetInternal = Join-Path $TargetDir '_internal'
$BackupInternal = Join-Path $TargetDir '_internal.bak'
$StagedDir = '{_esc(staged.staged_path)}'
$StagedExe = Join-Path $StagedDir '{exe_name}'
$StagedInternal = Join-Path $StagedDir '_internal'
$StageRoot = '{_esc(staged.staging_root)}'

for ($i = 0; $i -lt 80; $i++) {{
    if (-not (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 250
}}
Start-Sleep -Milliseconds 400

$movedExe = $false
$movedInternal = $false
try {{
    if (Test-Path $BackupExe) {{ Remove-Item $BackupExe -Force -ErrorAction SilentlyContinue }}
    if (Test-Path $BackupInternal) {{ Remove-Item $BackupInternal -Recurse -Force -ErrorAction SilentlyContinue }}
    if (Test-Path $TargetExe) {{
        Move-Item -Path $TargetExe -Destination $BackupExe -Force
        $movedExe = $true
    }}
    if (Test-Path $TargetInternal) {{
        Move-Item -Path $TargetInternal -Destination $BackupInternal -Force
        $movedInternal = $true
    }}
    Move-Item -Path $StagedExe -Destination $TargetExe -Force
    Move-Item -Path $StagedInternal -Destination $TargetInternal -Force
    Start-Process -FilePath $TargetExe -WorkingDirectory $TargetDir
    Start-Sleep -Milliseconds 600
    if (Test-Path $BackupExe) {{ Remove-Item $BackupExe -Force -ErrorAction SilentlyContinue }}
    if (Test-Path $BackupInternal) {{ Remove-Item $BackupInternal -Recurse -Force -ErrorAction SilentlyContinue }}
    if (Test-Path $StageRoot) {{ Remove-Item $StageRoot -Recurse -Force -ErrorAction SilentlyContinue }}
}} catch {{
    if ($movedInternal -and (Test-Path $BackupInternal) -and -not (Test-Path $TargetInternal)) {{
        Move-Item -Path $BackupInternal -Destination $TargetInternal -Force -ErrorAction SilentlyContinue
    }}
    if ($movedExe -and (Test-Path $BackupExe) -and -not (Test-Path $TargetExe)) {{
        Move-Item -Path $BackupExe -Destination $TargetExe -Force -ErrorAction SilentlyContinue
    }}
    throw
}} finally {{
    Remove-Item -Path $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
}}
"""


def launch_update_helper(
    staged: StagedUpdate,
    target_exe: Optional[Path] = None,
    current_pid: Optional[int] = None,
) -> bool:
    """
    Writes the temporary PowerShell swap helper and launches it detached so the current
    process can exit cleanly. Uses UAC (`runas`) ONLY if the target folder is not writable.
    """
    if os.name != "nt":
        return False

    exe_path = Path(target_exe) if target_exe is not None else Path(sys.executable)
    pid = int(current_pid) if current_pid is not None else os.getpid()
    ps1_path = Path(tempfile.gettempdir()) / f"legacy_pscam_update_{pid}.ps1"
    ps1_path.write_text(build_update_script(staged, exe_path, pid), encoding="utf-8")

    sys_root = os.environ.get("SystemRoot", r"C:\Windows")
    ps_exe = str(Path(sys_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")
    ps_args_list = [
        ps_exe,
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-File",
        str(ps1_path),
    ]

    if _is_directory_writable(exe_path.parent):
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
            subprocess, "DETACHED_PROCESS", 0x00000008
        )
        subprocess.Popen(ps_args_list, creationflags=creation_flags, close_fds=True)
        return True

    # Protected directory (e.g. Program Files): request a single UAC prompt
    ps_args_str = f'-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "{ps1_path}"'
    shell32 = ctypes.windll.shell32
    shell32.ShellExecuteW.argtypes = [
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_int,
    ]
    shell32.ShellExecuteW.restype = wintypes.HINSTANCE
    rc = shell32.ShellExecuteW(None, "runas", ps_exe, ps_args_str, str(exe_path.parent), 0)
    return int(rc) > 32


__all__ = [
    "InstallMode",
    "StagedUpdate",
    "UpdateCancelledError",
    "detect_install_mode",
    "parse_sha256sums",
    "verify_file_sha256",
    "download_and_stage_update",
    "build_update_script",
    "launch_update_helper",
]
