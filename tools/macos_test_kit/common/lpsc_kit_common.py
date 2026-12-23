"""
Shared pieces of the macOS test kit (standard library only: runs on macOS Python and on the
Windows Python inside Wine).

- CHANNELS: every shared-memory channel the game-side DLLs read, with its size. In every channel
  the seqlock counter (`seq`, uint32) sits at byte offset 8 (odd while writing, even when consistent).
  PS Move channels (PSM1) are bidirectional: bytes 0..63 go sensor -> game, bytes 64..127 come back
  game -> sensor with their own counter at offset 64.
- channel_name(): the name actually opened. Like sensor/ipc_names.py, LEGACYPSCAM_IPC_NAMESPACE adds
  a suffix so a test never touches a real app or game.
- load_repo_module(): imports one module of the repository's `sensor` package WITHOUT running
  sensor/__init__.py (which pulls in Win32-only modules, OpenCV and MediaPipe).
"""
from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = KIT_DIR.parent.parent          # LegacyPSCam_Sensor/
IPC_NAMESPACE_ENV = "LEGACYPSCAM_IPC_NAMESPACE"

SEQ_OFFSET = 8
PSM_FEEDBACK_OFFSET = 64

# (channel id, contract name, size in bytes, kind)
CHANNELS = [
    (1, "Local\\LegacyWebcamKinectBody25", 4976, "kinect"),     # JDB2 (25 joints, 6 slots)
    (2, "Local\\LegacyWebcamKinectPose", 344, "kinect"),        # JDP1
    (3, "Local\\LegacyWebcamKinectPoseV2", 664, "kinect"),      # JDP2
    (4, "Local\\LegacyWebcamKinectImage", 1305632, "kinect"),   # JMI1 (640x480 BGRA + 320x240 mask)
    (5, "Local\\LegacyWebcamKinectImageV2", 1305632, "kinect"), # JMI2
    (6, "Local\\LegacyWebcamKinectCoachX", 28, "kinect"),       # JXC1
    (7, "Local\\LegacyPSMoveState", 128, "psmove"),             # PSM1 slot 0
    (8, "Local\\LegacyPSMoveState_1", 128, "psmove"),
    (9, "Local\\LegacyPSMoveState_2", 128, "psmove"),
    (10, "Local\\LegacyPSMoveState_3", 128, "psmove"),
]
CHANNEL_BY_ID = {c[0]: c for c in CHANNELS}
CHANNEL_BY_NAME = {c[1]: c for c in CHANNELS}

MAGICS = {
    0x3242444A: "JDB2", 0x3150444A: "JDP1", 0x3250444A: "JDP2", 0x31494D4A: "JMI1",
    0x32494D4A: "JMI2", 0x3143584A: "JXC1", 0x314D5350: "PSM1",
}

RELAY_PORT = 47820


def ipc_namespace() -> str:
    return os.environ.get(IPC_NAMESPACE_ENV, "").strip()


def channel_name(name: str) -> str:
    """Name as opened: unchanged in normal use, suffixed under a test namespace (same rule as the app)."""
    ns = ipc_namespace()
    return f"{name}_{ns}" if ns else name


def file_name_for(name: str) -> str:
    """File used for a channel in the file-backed mapping mode (no backslashes)."""
    return channel_name(name).replace("Local\\", "").replace("\\", "_") + ".bin"


def ensure_repo_on_path() -> Path:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return REPO_ROOT


def load_repo_module(dotted: str):
    """
    Imports e.g. "sensor.kinect_emulator" without executing sensor/__init__.py: the package is
    replaced by an empty stub whose __path__ points at the real folder, so relative imports work.
    """
    ensure_repo_on_path()
    pkg_name = dotted.split(".", 1)[0]
    if pkg_name == "sensor" and "sensor" not in sys.modules:
        stub = types.ModuleType("sensor")
        stub.__path__ = [str(REPO_ROOT / "sensor")]
        stub.__package__ = "sensor"
        sys.modules["sensor"] = stub
    return importlib.import_module(dotted)


def describe_header(buf: bytes) -> str:
    """'JDB2 v2 seq=1234' style summary of a channel's first 12 bytes."""
    import struct

    if len(buf) < 12:
        return "<short>"
    magic, version, seq = struct.unpack_from("<III", buf, 0)
    return f"{MAGICS.get(magic, hex(magic))} v{version} seq={seq}"
