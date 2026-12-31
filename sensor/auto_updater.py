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
import secrets
import shutil
import subprocess
import sys
import threading
from typing import Callable, Dict, Literal, Optional
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen
import zipfile

from .config_manager import get_app_data_dir
from .update_checker import (
    ASSET_ONEFILE_EXE,
    ASSET_PORTABLE_ZIP,
    UpdateInfo,
    is_allowed_download_url,
    is_allowed_redirect_url,
)

InstallMode = Literal["onefile", "onedir", "source"]

_SHA256_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
_MAX_ASSET_BYTES = 512 * 1024 * 1024  # 512 MB download ceiling
_MAX_ZIP_ENTRIES = 10_000
_MAX_ZIP_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024  # 1 GB uncompressed Zip-Bomb ceiling


UPDATE_FAILURE_FILE = "update_failed.txt"


class _SafeGitHubRedirectHandler(HTTPRedirectHandler):
    """Blocks HTTP downgrades and redirects to untrusted external hosts during update downloads."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_allowed_redirect_url(newurl):
            raise RuntimeError(f"Blocked untrusted update redirect target: {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@dataclass(frozen=True)
class StagedUpdate:
    """Verified update payload ready to be applied on restart."""

    tag_name: str
    install_mode: InstallMode
    staged_path: Path  # .exe file for onefile, extracted directory for onedir
    sha256: str
    staging_root: Path
    exe_sha256: str = ""


class UpdateCancelledError(Exception):
    """Raised when the user cancels an in-progress update download."""


def detect_install_mode(
    frozen: Optional[bool] = None,
    executable_path: Optional[Path] = None,
) -> InstallMode:
    """
    Detects whether the app is running as `--onefile`, `--onedir` portable, or Python source.

    In-app install exists only for the Windows builds (the release assets are the Windows .exe / zip and
    the swap helper is PowerShell). Elsewhere, macOS included, this reports "source": the update dialog
    then offers the GitHub release page instead of downloading a Windows build.
    """
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else bool(frozen)
    if not is_frozen or sys.platform != "win32":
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


def _compute_file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(131072)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def verify_file_sha256(file_path: Path, expected_hex: str) -> bool:
    """Computes streaming SHA-256 of `file_path` and compares against `expected_hex`."""
    expected = str(expected_hex or "").strip().lower()
    if len(expected) != 64 or not file_path.is_file():
        return False
    return _compute_file_sha256(file_path) == expected


def _safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_entries: int = _MAX_ZIP_ENTRIES,
    max_total_bytes: int = _MAX_ZIP_UNCOMPRESSED_BYTES,
) -> None:
    """
    Extracts a ZIP archive into `dest_dir` while strictly preventing Zip-Slip traversal,
    NTFS Alternate Data Streams (`:`), drive-relative paths, and Zip-Bomb disk exhaustion.
    """
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        if len(members) > max_entries:
            raise ValueError(f"ZIP archive exceeds maximum entry limit ({len(members)} > {max_entries}).")

        declared_total = 0
        validated: list[tuple[zipfile.ZipInfo, Path]] = []
        for member in members:
            member_name = member.filename
            if (
                not member_name
                or member_name.startswith(("/", "\\"))
                or ":" in member_name
                or "\x00" in member_name
            ):
                raise ValueError(f"Unsafe ZIP entry path: {member_name!r}")
            declared_total += max(0, int(member.file_size))
            if declared_total > max_total_bytes:
                raise ValueError("ZIP archive exceeds maximum allowed uncompressed size (Zip-Bomb protection).")
            target_path = (dest_dir / member_name).resolve()
            try:
                target_path.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"Zip-Slip path traversal blocked: {member_name!r}") from exc
            validated.append((member, target_path))

        extracted_bytes = 0
        for member, target_path in validated:
            if member.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_f, open(target_path, "wb") as dst_f:
                while True:
                    chunk = src_f.read(65536)
                    if not chunk:
                        break
                    extracted_bytes += len(chunk)
                    if extracted_bytes > max_total_bytes:
                        raise ValueError("ZIP extraction exceeded uncompressed size ceiling (Zip-Bomb protection).")
                    dst_f.write(chunk)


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

    def _open_url(req: Request):
        if allow_untrusted_urls:
            return urlopen(req, timeout=timeout_s)
        opener = build_opener(_SafeGitHubRedirectHandler())
        return opener.open(req, timeout=timeout_s)

    try:
        _check_cancel()
        _emit(4, "Fetching SHA-256 verification checksums...")
        req_sum = Request(info.checksums_url, headers={"User-Agent": f"LegacyPSCamSensor/{info.latest_version}"})
        with _open_url(req_sum) as resp:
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
        with _open_url(req_asset) as resp:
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
                exe_sha256=expected_sha,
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
        extracted_exe_sha = _compute_file_sha256(staged_exe)

        _emit(98, "Portable update verified and ready to install.")
        return StagedUpdate(
            tag_name=info.tag_name,
            install_mode="onedir",
            staged_path=candidate_root,
            sha256=expected_sha,
            staging_root=stage_dir,
            exe_sha256=extracted_exe_sha,
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def _detect_onefile_bootloader_pid(exe_path: Path) -> Optional[int]:
    """
    In PyInstaller `--onefile` builds, the Python runtime (`os.getpid()`) is a child process
    spawned by the outer bootloader (`os.getppid()`), which holds a file lock on `exe_path`
    briefly while cleaning up `_MEI*`. Returns the parent PID when it points to the same
    executable so the updater waits for BOTH processes to exit before swapping.
    """
    if os.name != "nt":
        return None
    try:
        ppid = int(os.getppid())
        if ppid <= 0 or ppid == os.getpid():
            return None
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h_proc = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, wintypes.DWORD(ppid))
        if not h_proc:
            return None
        try:
            buf_len = wintypes.DWORD(32768)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            ok = k32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(buf_len))
            if not ok:
                return None
            parent_exe = Path(buf.value)
            if parent_exe.name.lower() == exe_path.name.lower():
                return ppid
        finally:
            k32.CloseHandle(h_proc)
    except Exception:
        return None
    return None


def build_update_script(
    staged: StagedUpdate,
    target_exe: Path,
    current_pid: int,
    *,
    elevated: bool = False,
    parent_pid: Optional[int] = None,
    log_path: Optional[Path] = None,
    relaunch: bool = True,
) -> str:
    """
    Generates a self-contained PowerShell 5.1 swap & relaunch script with atomic `.bak`
    rollback protection, `-LiteralPath` safety, cross-volume copy support, in-script
    SHA-256 verification (anti-TOCTOU), PyInstaller `--onefile` parent bootloader wait,
    transient file-lock retry loop, diagnostic logging, and non-elevated relaunch when
    invoked via UAC.
    For `--onedir`, updates ONLY `LegacyPSCam.exe` and `_internal/`, preserving
    `portable.txt`, `config.json`, `logs/`, and `Firmware/`.
    """
    def _esc(val: object) -> str:
        return str(val).replace("'", "''")

    target_dir = target_exe.parent
    expected_exe_sha = (staged.exe_sha256 or (staged.sha256 if staged.install_mode == "onefile" else "")).strip().lower()
    if len(expected_exe_sha) != 64:
        expected_exe_sha = ""

    wait_pids = [int(current_pid)]
    if parent_pid is not None and int(parent_pid) > 0 and int(parent_pid) != int(current_pid):
        wait_pids.append(int(parent_pid))
    wait_pids_ps = ", ".join(str(p) for p in wait_pids)

    log_file_str = _esc(log_path) if log_path is not None else ""
    fail_file_str = _esc(log_path.with_name(UPDATE_FAILURE_FILE)) if log_path is not None else ""
    log_helper = f"""$UpdateLog = '{log_file_str}'
$FailureFile = '{fail_file_str}'
function Write-UpdateFailure([string]$Msg) {{
    # Read and removed by the next start of the app, which shows it
    if (-not $FailureFile) {{ return }}
    try {{ [System.IO.File]::WriteAllText($FailureFile, $Msg) }} catch {{}}
}}
function Write-UpdateLog([string]$Msg) {{
    if (-not $UpdateLog) {{ return }}
    try {{
        $logDir = Split-Path -Parent $UpdateLog
        if ($logDir -and -not (Test-Path -LiteralPath $logDir)) {{ [System.IO.Directory]::CreateDirectory($logDir) | Out-Null }}
        $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Msg"
        # Retry briefly: a reader (antivirus, log viewer) holding the file would silently lose the line
        for ($w = 0; $w -lt 10; $w++) {{
            try {{ Add-Content -LiteralPath $UpdateLog -Value $line -Encoding UTF8 -ErrorAction Stop; break }}
            catch {{ Start-Sleep -Milliseconds 30 }}
        }}
    }} catch {{}}
}}
function Invoke-WithRetry([scriptblock]$Action, [string]$Label, [int]$MaxAttempts = 20, [int]$DelayMs = 300) {{
    for ($a = 1; $a -le $MaxAttempts; $a++) {{
        try {{
            & $Action
            return
        }} catch {{
            if ($a -ge $MaxAttempts) {{ throw }}
            Write-UpdateLog "Retry $a/$MaxAttempts for $Label : $($_.Exception.Message)"
            Start-Sleep -Milliseconds $DelayMs
        }}
    }}
}}
"""

    sha_check_block = ""
    if expected_exe_sha:
        # Use .NET SHA256 directly instead of Get-FileHash: Get-FileHash fails in Windows
        # PowerShell 5.1 whenever PSModulePath is inherited from PowerShell 7 (pwsh / CI).
        sha_check_block = f"""    $ExpectedExeSha256 = '{expected_exe_sha}'
    $shaObj = [System.Security.Cryptography.SHA256]::Create()
    $fs = [System.IO.File]::OpenRead($StagedExe)
    try {{
        $ActualExeSha256 = ([System.BitConverter]::ToString($shaObj.ComputeHash($fs))).Replace('-', '').ToLowerInvariant()
    }} finally {{
        $fs.Dispose()
        $shaObj.Dispose()
    }}
    if ($ActualExeSha256 -ne $ExpectedExeSha256) {{
        throw "Staged executable SHA-256 mismatch (possible tampering)."
    }}
    Write-UpdateLog "SHA-256 verified OK."
"""

    if not relaunch:
        relaunch_cmd = 'Write-UpdateLog "Relaunch skipped (test mode)."'
    elif elevated:
        relaunch_cmd = (
            'Write-UpdateLog "Relaunching de-elevated via explorer.exe..."\n'
            '    Start-Process -FilePath (Join-Path $env:SystemRoot \'explorer.exe\') -ArgumentList (\'"\' + $TargetExe + \'"\')'
        )
    else:
        relaunch_cmd = (
            'Write-UpdateLog "Relaunching updated application..."\n'
            '    Start-Process -FilePath $TargetExe -WorkingDirectory $TargetDir'
        )

    # The app already exited: after a failed swap bring the (restored) previous version back
    relaunch_on_failure_cmd = (
        "if (Test-Path -LiteralPath $TargetExe) { try { " + relaunch_cmd.replace("\n    ", "; ") + " } catch {} }"
    )

    wait_loop = f"""$WaitPids = @({wait_pids_ps})
Write-UpdateLog ("Updater started (mode={staged.install_mode}, tag=" + '{_esc(staged.tag_name)}' + ", target=$TargetExe, waitPids=$($WaitPids -join ','))")
for ($i = 0; $i -lt 80; $i++) {{
    $alive = $false
    foreach ($wp in $WaitPids) {{
        if (Get-Process -Id $wp -ErrorAction SilentlyContinue) {{ $alive = $true; break }}
    }}
    if (-not $alive) {{ break }}
    Start-Sleep -Milliseconds 250
}}
Start-Sleep -Milliseconds 400
"""

    if staged.install_mode == "onefile":
        return f"""$ErrorActionPreference = 'Stop'
$TargetPid = {int(current_pid)}
$TargetDir = '{_esc(target_dir)}'
$TargetExe = '{_esc(target_exe)}'
$BackupExe = '{_esc(target_exe)}.bak'
$StagedExe = '{_esc(staged.staged_path)}'
$StageRoot = '{_esc(staged.staging_root)}'
{log_helper}
{wait_loop}
$movedBackup = $false
try {{
{sha_check_block}    if (Test-Path -LiteralPath $BackupExe) {{ Remove-Item -LiteralPath $BackupExe -Force -ErrorAction SilentlyContinue }}
    if (Test-Path -LiteralPath $TargetExe) {{
        Invoke-WithRetry -Label 'Move target to backup' -Action {{
            Move-Item -LiteralPath $TargetExe -Destination $BackupExe -Force
        }}
        $movedBackup = $true
    }}
    Invoke-WithRetry -Label 'Copy staged exe' -Action {{
        Copy-Item -LiteralPath $StagedExe -Destination $TargetExe -Force
    }}
    Write-UpdateLog "Swap completed successfully."
    {relaunch_cmd}
    Start-Sleep -Milliseconds 500
    if (Test-Path -LiteralPath $BackupExe) {{ Remove-Item -LiteralPath $BackupExe -Force -ErrorAction SilentlyContinue }}
    if (Test-Path -LiteralPath $StageRoot) {{ Remove-Item -LiteralPath $StageRoot -Recurse -Force -ErrorAction SilentlyContinue }}
    Write-UpdateLog "Update finished cleanly."
}} catch {{
    Write-UpdateLog "ERROR: $($_.Exception.Message)"
    Write-UpdateFailure $_.Exception.Message
    if ($movedBackup -and (Test-Path -LiteralPath $BackupExe)) {{
        if (Test-Path -LiteralPath $TargetExe) {{ Remove-Item -LiteralPath $TargetExe -Force -ErrorAction SilentlyContinue }}
        Move-Item -LiteralPath $BackupExe -Destination $TargetExe -Force -ErrorAction SilentlyContinue
        Write-UpdateLog "Rollback restored original executable."
    }}
    {relaunch_on_failure_cmd}
    throw
}} finally {{
    Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
}}
"""

    # onedir portable swap (preserves portable.txt, config.json, logs/, Firmware/)
    # Uses Copy-Item (not Move-Item) so staging on C:\ works seamlessly for installs on D:\ or USB.
    # Compute a deterministic SHA-256 manifest of all executable/native payloads inside `_internal`
    # so elevated swaps verify `_internal` integrity too (closing DLL-hijack TOCTOU).
    internal_dir = staged.staged_path / "_internal"
    internal_manifest_entries = []
    if internal_dir.is_dir():
        for fpath in sorted(internal_dir.rglob("*"), key=lambda p: p.relative_to(internal_dir).as_posix().lower()):
            if fpath.is_file() and fpath.suffix.lower() in (".dll", ".pyd", ".exe", ".task"):
                rel_posix = fpath.relative_to(internal_dir).as_posix().lower()
                fsha = _compute_file_sha256(fpath)
                internal_manifest_entries.append(f"{rel_posix}={fsha}")
    internal_manifest_block = ""
    if internal_manifest_entries:
        expected_internal_sha = hashlib.sha256(
            "\n".join(internal_manifest_entries).encode("utf-8")
        ).hexdigest()
        internal_manifest_block = f"""    if (Test-Path -LiteralPath $StagedInternal) {{
        $ExpectedInternalSha256 = '{expected_internal_sha}'
        $rootNorm = [System.IO.Path]::GetFullPath($StagedInternal).TrimEnd('\\') + '\\'
        $shaMan = [System.Security.Cryptography.SHA256]::Create()
        try {{
            $entries = New-Object System.Collections.Generic.List[string]
            $payloadFiles = Get-ChildItem -LiteralPath $StagedInternal -Recurse -File | Where-Object {{
                $_.Extension.ToLowerInvariant() -in @('.dll', '.pyd', '.exe', '.task')
            }} | ForEach-Object {{
                $rel = $_.FullName.Substring($rootNorm.Length).Replace('\\', '/').ToLowerInvariant()
                [PSCustomObject]@{{ Rel = $rel; Full = $_.FullName }}
            }} | Sort-Object -Property Rel
            foreach ($pf in $payloadFiles) {{
                $fsP = [System.IO.File]::OpenRead($pf.Full)
                try {{
                    $hP = ([System.BitConverter]::ToString($shaMan.ComputeHash($fsP))).Replace('-', '').ToLowerInvariant()
                }} finally {{
                    $fsP.Dispose()
                }}
                $entries.Add(($pf.Rel + '=' + $hP))
            }}
            $manBytes = [System.Text.Encoding]::UTF8.GetBytes(($entries -join "`n"))
            $ActualInternalSha256 = ([System.BitConverter]::ToString($shaMan.ComputeHash($manBytes))).Replace('-', '').ToLowerInvariant()
        }} finally {{
            $shaMan.Dispose()
        }}
        if ($ActualInternalSha256 -ne $ExpectedInternalSha256) {{
            throw "Staged _internal payload manifest SHA-256 mismatch (possible tampering)."
        }}
        Write-UpdateLog "Staged _internal manifest SHA-256 verified OK."
    }}
"""

    return f"""$ErrorActionPreference = 'Stop'
$TargetPid = {int(current_pid)}
$TargetDir = '{_esc(target_dir)}'
$TargetExe = '{_esc(target_exe)}'
$BackupExe = '{_esc(target_exe)}.bak'
$TargetInternal = Join-Path $TargetDir '_internal'
$BackupInternal = Join-Path $TargetDir '_internal.bak'
$StagedDir = '{_esc(staged.staged_path)}'
$StagedExe = Join-Path $StagedDir '{ASSET_ONEFILE_EXE}'
$StagedInternal = Join-Path $StagedDir '_internal'
$StageRoot = '{_esc(staged.staging_root)}'
{log_helper}
{wait_loop}
$movedExe = $false
$movedInternal = $false
try {{
{sha_check_block}{internal_manifest_block}    if (Test-Path -LiteralPath $BackupExe) {{ Remove-Item -LiteralPath $BackupExe -Force -ErrorAction SilentlyContinue }}
    if (Test-Path -LiteralPath $BackupInternal) {{ Remove-Item -LiteralPath $BackupInternal -Recurse -Force -ErrorAction SilentlyContinue }}
    if (Test-Path -LiteralPath $TargetExe) {{
        Invoke-WithRetry -Label 'Move target exe to backup' -Action {{
            Move-Item -LiteralPath $TargetExe -Destination $BackupExe -Force
        }}
        $movedExe = $true
    }}
    if (Test-Path -LiteralPath $TargetInternal) {{
        Invoke-WithRetry -Label 'Move _internal to backup' -Action {{
            Move-Item -LiteralPath $TargetInternal -Destination $BackupInternal -Force
        }}
        $movedInternal = $true
    }}
    Invoke-WithRetry -Label 'Copy staged exe' -Action {{
        Copy-Item -LiteralPath $StagedExe -Destination $TargetExe -Force
    }}
    Invoke-WithRetry -Label 'Copy staged _internal' -Action {{
        Copy-Item -LiteralPath $StagedInternal -Destination $TargetInternal -Recurse -Force
    }}
    Write-UpdateLog "Portable swap completed successfully."
    {relaunch_cmd}
    Start-Sleep -Milliseconds 600
    if (Test-Path -LiteralPath $BackupExe) {{ Remove-Item -LiteralPath $BackupExe -Force -ErrorAction SilentlyContinue }}
    if (Test-Path -LiteralPath $BackupInternal) {{ Remove-Item -LiteralPath $BackupInternal -Recurse -Force -ErrorAction SilentlyContinue }}
    if (Test-Path -LiteralPath $StageRoot) {{ Remove-Item -LiteralPath $StageRoot -Recurse -Force -ErrorAction SilentlyContinue }}
    Write-UpdateLog "Portable update finished cleanly."
}} catch {{
    Write-UpdateLog "ERROR: $($_.Exception.Message)"
    Write-UpdateFailure $_.Exception.Message
    if ($movedInternal -and (Test-Path -LiteralPath $BackupInternal)) {{
        if (Test-Path -LiteralPath $TargetInternal) {{ Remove-Item -LiteralPath $TargetInternal -Recurse -Force -ErrorAction SilentlyContinue }}
        Move-Item -LiteralPath $BackupInternal -Destination $TargetInternal -Force -ErrorAction SilentlyContinue
    }}
    if ($movedExe -and (Test-Path -LiteralPath $BackupExe)) {{
        if (Test-Path -LiteralPath $TargetExe) {{ Remove-Item -LiteralPath $TargetExe -Force -ErrorAction SilentlyContinue }}
        Move-Item -LiteralPath $BackupExe -Destination $TargetExe -Force -ErrorAction SilentlyContinue
    }}
    Write-UpdateLog "Rollback completed."
    {relaunch_on_failure_cmd}
    throw
}} finally {{
    Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
}}
"""


def _relaunch_env() -> dict:
    """
    Environment for the helper that starts the updated app. A one-file app started with the variables of the running
    one looks for its files in the folder that one deletes on exit ("Failed to load Python DLL").
    """
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("_PYI_")}
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    return env


def take_update_failure(logs_dir: Optional[Path] = None) -> str:
    """Why the last in-app update failed, once ("" when it did not)."""
    path = (logs_dir or get_app_data_dir() / "logs") / UPDATE_FAILURE_FILE
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
        path.unlink()
        return text[:400]
    except OSError:
        return ""


def launch_update_helper(
    staged: StagedUpdate,
    target_exe: Optional[Path] = None,
    current_pid: Optional[int] = None,
    *,
    log_path: Optional[Path] = None,
    relaunch: bool = True,
) -> bool:
    """
    Writes the temporary PowerShell swap helper into the private staging directory and
    launches it detached so the current process can exit cleanly. Uses UAC (`runas`)
    ONLY if the target folder is not writable.
    """
    if os.name != "nt":
        return False

    exe_path = Path(target_exe) if target_exe is not None else Path(sys.executable)
    pid = int(current_pid) if current_pid is not None else os.getpid()
    parent_pid = _detect_onefile_bootloader_pid(exe_path) if staged.install_mode == "onefile" else None
    needs_elevation = not _is_directory_writable(exe_path.parent)
    eff_log_path = log_path if log_path is not None else (get_app_data_dir() / "logs" / "auto_update.log")

    staged.staging_root.mkdir(parents=True, exist_ok=True)
    ps1_path = staged.staging_root / f"apply_update_{pid}_{secrets.token_hex(6)}.ps1"
    ps1_path.write_text(
        build_update_script(
            staged,
            exe_path,
            pid,
            elevated=needs_elevation,
            parent_pid=parent_pid,
            log_path=eff_log_path,
            relaunch=relaunch,
        ),
        # BOM required: Windows PowerShell 5.1 reads BOM-less scripts as ANSI and corrupts accented paths
        encoding="utf-8-sig",
    )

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

    if not needs_elevation:
        # CRITICAL Win32 rule: NEVER combine CREATE_NO_WINDOW with DETACHED_PROCESS —
        # Windows CreateProcessW silently terminates powershell.exe (rc=0) without running
        # the script! CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP detaches cleanly and runs.
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
        )
        subprocess.Popen(
            ps_args_list,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
            close_fds=True,
            env=_relaunch_env(),
        )
        return True

    # Protected directory (e.g. Program Files): request a single UAC prompt
    ps_args_str = f'-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "{ps1_path}"'
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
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
