#!/usr/bin/env python3
"""
Unified Native Proxy DLL Build & Verification Script for Legacy PSCam Sensor.

Compiles all 4 zero-dependency Windows proxy DLLs using `ziglang` (LLVM/Clang):
  - tools/Legacy20.dll      (32-bit x86 Kinect v2 / Durango COM proxy — Legacy Offline 2018)
  - tools/Legacy20_x64.dll  (64-bit x64 Kinect v2 / Durango COM proxy — Legacy Lab / Offline)
  - tools/LegacyMove.dll    (32-bit x86 PlayStation Move ZCM2 HID proxy)
  - tools/LegacyMove_x64.dll(64-bit x64 PlayStation Move ZCM2 HID proxy)

Usage:
  python tools/build_dlls.py          # Build and update DLLs in tools/
  python tools/build_dlls.py --check  # CI verification build in a temporary directory
"""
from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
LEGACY20_SRC = TOOLS_DIR / "legacy20_src"
LEGACYMOVE_SRC = TOOLS_DIR / "legacymove_src"

TARGETS = [
    {
        "name": "Legacy20.dll",
        "arch": "x86",
        "pe_magic": 0x010B,
        "zig_target": "x86-windows-gnu",
        "sources": [LEGACY20_SRC / "legacy20.cpp", LEGACY20_SRC / "legacy20.def"],
        "extra_flags": ["-lole32", "-lwinmm"],
        "required_exports": ["GetDefaultKinectSensor"],
    },
    {
        "name": "Legacy20_x64.dll",
        "arch": "x64",
        "pe_magic": 0x020B,
        "zig_target": "x86_64-windows-gnu",
        "sources": [LEGACY20_SRC / "legacy20.cpp", LEGACY20_SRC / "legacy20.def"],
        "extra_flags": ["-lole32", "-lwinmm"],
        "required_exports": ["GetDefaultKinectSensor"],
    },
    {
        "name": "LegacyMove.dll",
        "arch": "x86",
        "pe_magic": 0x010B,
        "zig_target": "x86-windows-gnu",
        "sources": [LEGACYMOVE_SRC / "legacymove.cpp", LEGACYMOVE_SRC / "legacymove.def"],
        "extra_flags": ["-lwinmm"],
        "required_exports": ["LegacyMove_GetHookCount"],
    },
    {
        "name": "LegacyMove_x64.dll",
        "arch": "x64",
        "pe_magic": 0x020B,
        "zig_target": "x86_64-windows-gnu",
        "sources": [LEGACYMOVE_SRC / "legacymove.cpp", LEGACYMOVE_SRC / "legacymove.def"],
        "extra_flags": ["-lwinmm"],
        "required_exports": ["LegacyMove_GetHookCount"],
    },
]


def inspect_pe_exports(dll_path: Path) -> Tuple[int, List[str]]:
    """Parses PE optional header magic (0x010B PE32 / 0x020B PE32+) and export table names."""
    data = dll_path.read_bytes()
    if len(data) < 64 or data[:2] != b"MZ":
        raise ValueError(f"{dll_path.name}: missing MZ header")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"{dll_path.name}: missing PE signature")
    nsec = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    sec_off = opt_off + opt_size

    sections = []
    for i in range(nsec):
        s = sec_off + i * 40
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, s + 8)
        sections.append((vaddr, max(vsize, rsize), rptr))

    def rva_to_off(rva: int) -> Optional[int]:
        for va, vs, rp in sections:
            if va <= rva < va + vs:
                return rp + (rva - va)
        return None

    def read_cstr(off: Optional[int]) -> str:
        if off is None or off >= len(data):
            return ""
        end = data.find(b"\x00", off)
        return data[off:end].decode("ascii", errors="ignore")

    dd_off = opt_off + (112 if magic == 0x20B else 96)
    exp_rva, exp_sz = struct.unpack_from("<II", data, dd_off)
    if exp_rva == 0 or exp_sz == 0:
        return magic, []
    eoff = rva_to_off(exp_rva)
    if eoff is None:
        return magic, []

    n_names = struct.unpack_from("<I", data, eoff + 24)[0]
    names_rva = struct.unpack_from("<I", data, eoff + 32)[0]
    noff = rva_to_off(names_rva)
    if noff is None:
        return magic, []

    names = [
        read_cstr(rva_to_off(struct.unpack_from("<I", data, noff + i * 4)[0]))
        for i in range(n_names)
    ]
    return magic, names


def build_all(check_only: bool = False) -> int:
    tmp_dir: Optional[Path] = None
    try:
        out_dir = Path(tempfile.mkdtemp(prefix="legacy_dll_check_")) if check_only else TOOLS_DIR
        if check_only:
            tmp_dir = out_dir

        for spec in TARGETS:
            out_path = out_dir / spec["name"]
            for src in spec["sources"]:
                if not src.exists():
                    print(f"[ERROR] Missing source file: {src}", file=sys.stderr)
                    return 1

            cmd = [
                sys.executable,
                "-m",
                "ziglang",
                "c++",
                "-target",
                spec["zig_target"],
                "-shared",
                "-O2",
                "-fno-exceptions",
                "-fno-rtti",
                *[str(s) for s in spec["sources"]],
                "-o",
                str(out_path),
                *spec["extra_flags"],
            ]
            print(f"[BUILD] {spec['name']} ({spec['arch']})...")
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(proc.stdout)
                print(proc.stderr, file=sys.stderr)
                return proc.returncode

            # Clean only zig debug/import sidecar files (.pdb / .lib) belonging to this target
            sidecar_stems = {out_path.stem}
            for src in spec["sources"]:
                if src.suffix.lower() == ".def":
                    sidecar_stems.add(src.stem)
                    for def_line in src.read_text(encoding="utf-8", errors="ignore").splitlines():
                        parts = def_line.strip().split()
                        if len(parts) >= 2 and parts[0].upper() == "LIBRARY":
                            sidecar_stems.add(parts[1].strip('"'))
            for stem in sidecar_stems:
                for ext in (".pdb", ".lib"):
                    try:
                        (out_dir / f"{stem}{ext}").unlink(missing_ok=True)
                    except OSError:
                        pass

            magic, exports = inspect_pe_exports(out_path)
            if magic != spec["pe_magic"]:
                print(
                    f"[ERROR] {spec['name']}: expected PE magic {spec['pe_magic']:#x}, got {magic:#x}",
                    file=sys.stderr,
                )
                return 1
            for req_exp in spec["required_exports"]:
                if req_exp not in exports:
                    print(
                        f"[ERROR] {spec['name']}: missing required exact export '{req_exp}' (found: {exports})",
                        file=sys.stderr,
                    )
                    return 1
            print(
                f"  [OK] {spec['name']}: {out_path.stat().st_size:,} bytes | PE={magic:#06x} | exports={exports}"
            )

        print(f"[OK] All {len(TARGETS)} proxy DLLs built and verified successfully.")
        return 0
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and verify Legacy PSCam Sensor proxy DLLs.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compile all targets into a temporary directory without modifying tools/ (for CI).",
    )
    args = parser.parse_args()
    return build_all(check_only=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
