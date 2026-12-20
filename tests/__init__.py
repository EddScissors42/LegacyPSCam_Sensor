"""Modular unittest package for Legacy PSCam Sensor."""

import atexit as _atexit
import os as _os
import shutil as _shutil
import tempfile as _tempfile
from pathlib import Path as _Path

# `python -m unittest tests.<module>` skips the isolation done by test_suite.py: without this, tests that
# open the main window would save into the user's real %APPDATA%/LegacyPSCam_Sensor/config.json.
_tmp_root = _Path(_tempfile.gettempdir()).resolve()
if _tmp_root not in _Path(_os.environ.get("APPDATA") or _Path.home()).resolve().parents:
    _os.environ["APPDATA"] = _tempfile.mkdtemp(prefix="legacy_pscam_tests_")
    _atexit.register(_shutil.rmtree, _os.environ["APPDATA"], ignore_errors=True)

# Same for the shared-memory channels: tests open suffixed copies, never the ones a running app or game uses,
# and the Kinect emulator never attaches to a running game (see sensor/ipc_names.py).
_os.environ.setdefault("LEGACYPSCAM_IPC_NAMESPACE", f"Test{_os.getpid()}")
