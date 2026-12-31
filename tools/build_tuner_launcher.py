"""
Builds SkalitzTuner.exe (project root) from tools/skalitz_tuner_launcher.cs with the C# compiler that ships with
Windows (.NET Framework 4, csc.exe). Standalone development/test tool — not part of the main app build.

    py LegacyPSCam_Sensor/tools/build_tuner_launcher.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "tools" / "skalitz_tuner_launcher.cs"
OUTPUT = ROOT / "SkalitzTuner.exe"
ICON = ROOT / "assets" / "icons" / "app_icon.ico"


def find_csc() -> Path:
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    for fw in ("Framework64", "Framework"):
        csc = windir / "Microsoft.NET" / fw / "v4.0.30319" / "csc.exe"
        if csc.exists():
            return csc
    raise FileNotFoundError("csc.exe (.NET Framework 4) not found")


def build() -> Path:
    cmd = [
        str(find_csc()),
        "/nologo",
        "/target:winexe",
        "/optimize+",
        "/platform:anycpu",
        "/reference:System.Windows.Forms.dll",
        f"/out:{OUTPUT}",
    ]
    if ICON.exists():
        cmd.append(f"/win32icon:{ICON}")
    cmd.append(str(SOURCE))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"csc failed:\n{res.stdout}\n{res.stderr}")
    return OUTPUT


if __name__ == "__main__":
    print(f"Built {build()}")
    sys.exit(0)
