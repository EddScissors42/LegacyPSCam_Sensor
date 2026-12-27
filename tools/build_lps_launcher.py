#!/usr/bin/env python3
"""
Builds LPSSkalitz.exe (project root) from tools/lpsskalitz_launcher.cs with the C# compiler that
ships with Windows (.NET Framework 4, csc.exe). Not part of the PyInstaller app build.

Usage:
    python tools/build_lps_launcher.py          # Build and update LPSSkalitz.exe in project root
    python tools/build_lps_launcher.py --check  # CI verification build in a temporary directory
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "tools" / "lpsskalitz_launcher.cs"
OUTPUT = ROOT / "LPSSkalitz.exe"
ICON = ROOT / "assets" / "icons" / "app_icon.ico"


def find_csc() -> Path:
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    for fw in ("Framework64", "Framework"):
        csc = windir / "Microsoft.NET" / fw / "v4.0.30319" / "csc.exe"
        if csc.exists():
            return csc
    raise FileNotFoundError("csc.exe (.NET Framework 4) not found")


def verify_launcher_pe(exe_path: Path) -> None:
    """Verifies PE header, Windows GUI subsystem (2), and absence of obsolete branding strings."""
    data = exe_path.read_bytes()
    if len(data) < 64 or data[:2] != b"MZ":
        raise ValueError(f"{exe_path.name}: missing MZ header")
    pe_off = int.from_bytes(data[0x3C:0x40], "little")
    if data[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"{exe_path.name}: missing PE signature")
    optional = pe_off + 24
    subsystem = int.from_bytes(data[optional + 68 : optional + 70], "little")
    if subsystem != 2:
        raise ValueError(f"{exe_path.name}: expected GUI subsystem 2, got {subsystem}")
    for legacy_token in (b"Legacy Sensor Lite", "Legacy Sensor Lite".encode("utf-16-le"), b"LegacySensor.exe"):
        if legacy_token in data:
            raise ValueError(f"{exe_path.name}: contains obsolete legacy token {legacy_token!r}")


def build(output_path: Optional[Path] = None) -> Path:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing launcher source: {SOURCE}")
    target = Path(output_path) if output_path is not None else OUTPUT
    cmd = [
        str(find_csc()),
        "/nologo",
        "/target:winexe",
        "/optimize+",
        "/platform:anycpu",
        "/reference:System.Windows.Forms.dll",
        f"/out:{target}",
    ]
    if ICON.is_file():
        cmd.append(f"/win32icon:{ICON}")
    cmd.append(str(SOURCE))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"csc failed:\n{res.stdout}\n{res.stderr}")
    verify_launcher_pe(target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and verify LPSSkalitz.exe launcher.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compile into a temporary directory without modifying LPSSkalitz.exe (for CI).",
    )
    args = parser.parse_args()

    if args.check:
        tmp_dir = Path(tempfile.mkdtemp(prefix="legacy_lps_launcher_check_"))
        try:
            built = build(tmp_dir / OUTPUT.name)
            print(f"[OK] Verified launcher build: {built.name} ({built.stat().st_size:,} bytes, GUI PE)")
            return 0
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    built = build()
    print(f"[OK] Built {built} ({built.stat().st_size:,} bytes, GUI PE)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
