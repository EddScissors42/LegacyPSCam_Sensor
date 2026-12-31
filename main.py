"""
Legacy PSCam Sensor - Main Entry Point.
Supports Standard Webcams & PlayStation 4 Camera (PS4 Camera via PSCam4Win).
"""
import os
import sys
import argparse
from pathlib import Path

# Windowed (console=False) frozen executables have sys.stdout/sys.stderr == None;
# bind them to os.devnull so --version, --help, and print() never crash with AttributeError.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# Setup root package path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Provide lightweight mock for matplotlib only in frozen builds or when matplotlib is not installed
# (MediaPipe drawing_utils imports it unconditionally even when unused)
if "matplotlib" not in sys.modules:
    import importlib.util
    if getattr(sys, "frozen", False) or importlib.util.find_spec("matplotlib") is None:
        import types
        _m = types.ModuleType("matplotlib")
        _plt = types.ModuleType("matplotlib.pyplot")
        _m.pyplot = _plt
        sys.modules["matplotlib"] = _m
        sys.modules["matplotlib.pyplot"] = _plt

from version import WINDOW_TITLE, VERSION_STRING, APP_NAME

def _close_pyi_splash() -> None:
    """Closes the PyInstaller native boot splash if active (prevents --version/--help hangs)."""
    try:
        if "_PYI_SPLASH_IPC" not in os.environ:
            raise ImportError("no boot splash in this build")  # macOS builds have none
        import pyi_splash  # type: ignore[import-not-found]
        if pyi_splash.is_alive():
            pyi_splash.close()
    except Exception:
        pass


def run():
    parser = argparse.ArgumentParser(description=WINDOW_TITLE)
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {VERSION_STRING}")
    parser.add_argument("--portable", action="store_true", help="Store config and logs next to the executable (portable mode)")
    parser.add_argument("--start", action="store_true", help="Start tracking directly without opening GUI menu")
    parser.add_argument(
        "--mode",
        choices=["pscam", "webcam", "phone_cam", "ds4", "phone_ctrl"],
        help="Force input mode (pscam, webcam, phone_cam, ds4, or phone_ctrl)",
    )
    parser.add_argument("--camera", type=int, help="Camera index to use")
    try:
        args = parser.parse_args()
    except SystemExit:
        _close_pyi_splash()
        raise

    # Two copies are explicitly forbidden (cameras, DS4 and the game hook are exclusive). Checked before the
    # logger starts so a refused copy never rotates the running copy's session.log.
    from sensor.single_instance import enforce_single_instance
    if not enforce_single_instance():
        _close_pyi_splash()
        sys.exit(1)

    # Initialize unified diagnostic session logger only after CLI flags (--version/--help) succeed
    from sensor.config_manager import ConfigManager
    from sensor.session_logger import get_session_logger
    logger = get_session_logger()
    logger.initialize(archive_async=True)

    cfg_mgr = ConfigManager()
    cfg = cfg_mgr.config

    cli_overrides = {}
    if args.mode:
        cfg["camera_mode"] = args.mode
        cli_overrides["camera_mode"] = args.mode
    if args.camera is not None:
        cfg["camera_index"] = args.camera
        cli_overrides["camera_index"] = args.camera

    if args.start:
        logger.log_system_environment()
        from sensor.tracking_session import run_tracking_session
        print("[INFO] Starting direct tracking session (--start)...")
        run_tracking_session(cfg)
    else:
        from ui import launch_app
        sys.exit(launch_app(cli_overrides=cli_overrides or None))

if __name__ == "__main__":
    # The silhouette builder runs in a spawned child process; in a frozen build the child
    # starts this same executable, and freeze_support() turns it into that child instead of the app.
    import multiprocessing
    multiprocessing.freeze_support()
    run()
