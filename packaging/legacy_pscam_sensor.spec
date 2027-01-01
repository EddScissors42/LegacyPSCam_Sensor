# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

# One spec for every platform, so the module list below never drifts between builds:
# - Windows: LegacyPSCam.exe (onefile, splash) or the onedir portable folder (LEGACY_BUILD_MODE=onedir)
# - macOS:   LegacyPSCam.app bundle (always onedir inside the bundle)
IS_MACOS = sys.platform == "darwin"
if not IS_MACOS:
    from PyInstaller.utils.win32.versioninfo import (
        VSVersionInfo,
        FixedFileInfo,
        StringFileInfo,
        StringTable,
        StringStruct,
        VarFileInfo,
        VarStruct,
    )

BASE_DIR = Path(SPECPATH).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
from version import __version__, APP_NAME, VERSION_STRING

BUILD_MODE = os.environ.get("LEGACY_BUILD_MODE", "onefile").strip().lower()
IS_ONEDIR = BUILD_MODE == "onedir"

_ver_parts = [int(p) if p.isdigit() else 0 for p in (__version__.split(".") + ["0", "0", "0"])[:4]]
_ver_tuple = (_ver_parts[0], _ver_parts[1], _ver_parts[2], _ver_parts[3])

pe_version_info = None if IS_MACOS else VSVersionInfo(
    ffi=FixedFileInfo(
        filevers=_ver_tuple,
        prodvers=_ver_tuple,
        mask=0x3F,
        flags=0x0,
        OS=0x40004,
        fileType=0x1,
        subtype=0x0,
        date=(0, 0),
    ),
    kids=[
        StringFileInfo(
            [
                StringTable(
                    "040904B0",
                    [
                        StringStruct("CompanyName", "LegacyPSCam"),
                        StringStruct("FileDescription", "LegacyPSCam"),
                        StringStruct("FileVersion", f"{__version__}.0"),
                        StringStruct("InternalName", "LegacyPSCam"),
                        StringStruct("LegalCopyright", "Open Source — Legacy PSCam Sensor Contributors"),
                        StringStruct("OriginalFilename", "LegacyPSCam.exe"),
                        StringStruct("ProductName", "LegacyPSCam"),
                        StringStruct("ProductVersion", VERSION_STRING),
                    ],
                )
            ]
        ),
        VarFileInfo([VarStruct("Translation", [1033, 1200])]),
    ],
)

block_cipher = None

# Collect all required binaries, data and hidden imports for mediapipe
mp_datas, mp_binaries, mp_hiddenimports = collect_all('mediapipe')

# Bundle Full AI (9.0 MB) + optional 3P/4P Lite Crop AI (5.5 MB) offline
added_datas = [
    (str(BASE_DIR / 'models' / 'pose_landmarker_full.task'), 'models'),
    (str(BASE_DIR / 'assets'), 'assets'),
    (str(BASE_DIR / 'webapp' / 'static'), 'webapp/static'),
    (str(BASE_DIR / 'tools' / 'Legacy20.dll'), 'tools'),
    (str(BASE_DIR / 'tools' / 'Legacy20_x64.dll'), 'tools'),
    (str(BASE_DIR / 'tools' / 'LegacyMove.dll'), 'tools'),
    (str(BASE_DIR / 'tools' / 'LegacyMove_x64.dll'), 'tools'),
    (str(BASE_DIR / 'tools' / 'get_cameras.ps1'), 'tools'),
] + mp_datas

if (BASE_DIR / 'models' / 'pose_landmarker_lite.task').exists():
    added_datas.append((str(BASE_DIR / 'models' / 'pose_landmarker_lite.task'), 'models'))

if (BASE_DIR / 'tools' / 'PSCam4Win-Setup.exe').exists():
    added_datas.append((str(BASE_DIR / 'tools' / 'PSCam4Win-Setup.exe'), 'tools'))

added_binaries = [] + mp_binaries

a = Analysis(
    [str(BASE_DIR / 'main.py')],
    pathex=[str(BASE_DIR)],
    binaries=added_binaries,
    datas=added_datas,
    hiddenimports=[
        'PySide6.QtCore',
        'PySide6.QtGui',
        'PySide6.QtWidgets',
        'PySide6.QtSvg',
        'skalitz',
        'skalitz.types',
        'skalitz.logging_bridge',
        'skalitz.overlay',
        'skalitz.engine',
        'skalitz.engine.tracker',
        'skalitz.engine.crop_scheduler',
        'skalitz.engine.game_slots',
        'skalitz.engine.second_player_probe',
        'skalitz.engine.player_slot',
        'skalitz.engine.async_pipeline',
        'skalitz.engine.gpu_accelerator',
        'skalitz.engine.silhouette_process',
        'skalitz.kinematics',
        'skalitz.kinematics.arm_guards',
        'skalitz.kinematics.arm_surgery',
        'skalitz.kinematics.skeleton_estimator',
        'skalitz.kinematics.energy_scale',
        'skalitz.kinematics.energy_meter',
        'skalitz.kinematics.small_space',
        'skalitz.kinematics.body_cache',
        'skalitz.kinematics.calibration',
        'skalitz.kinematics.confidence_hold',
        'skalitz.kinematics.durango_body25',
        'skalitz.kinematics.landmarks',
        'skalitz.kinematics.play_space_calibrator',
        'skalitz.kinematics.tuner_flow',
        'skalitz.kinematics.pose_filters',
        'skalitz.vision',
        'skalitz.vision.body_mask',
        'skalitz.vision.gesture_detector',
        'skalitz.vision.person_lock',
        'skalitz.vision.player_reid',
        'skalitz.vision.stereo_matcher',
        'webapp',
        'webapp.server',
        'webapp.legacylab_bridge',
        'pose_backends',
        'pose_backends.mediapipe',
        'pose_backends.mediapipe.backend',
        'pose_backends.mediapipe.model_manager',
        'sensor',
        'sensor.auto_updater',
        'sensor.camera_capture',
        'sensor.camera_manager',
        'sensor.camera_devices_win32',
        'sensor.camera_win32',
        'sensor.config_manager',
        'sensor.controller_sessions',
        'sensor.cpu_scheduler',
        'sensor.ds4_controller',
        'sensor.framebus_reader',
        'sensor.gesture_win32',
        'sensor.ipc_names',
        'sensor.kinect_emulator',
        'sensor.kinect_shared_memory',
        'sensor.lan_wss',
        'sensor.phone_camera',
        'sensor.phone_controller',
        'sensor.platform_support',
        'sensor.preview_window',
        'sensor.qr_encoder',
        'sensor.tls_manager',
        'sensor.ps4_backend',
        'sensor.ps4_backend.constants',
        'sensor.ps4_backend.diag',
        'sensor.ps4_backend.driver_installer',
        'sensor.ps4_backend.firmware_manager',
        'sensor.ps4_backend.frame_streamer',
        'sensor.ps4_backend.usb_device',
        'sensor.ps4_backend.winusb_bindings',
        'sensor.psmove_shared_memory',
        'sensor.session_logger',
        'sensor.session_telemetry',
        'sensor.single_instance',
        'sensor.telemetry_benchmark',
        'sensor.tracking_session',
        'sensor.update_checker',
        'ui',
        'ui.credits_dialog',
        'ui.update_dialog',
        'ui.gui_qt',
        'ui.loading_window',
        'ui.play_space_wizard',
        'ui.pages',
        'ui.pages.video_page',
        'ui.pages.tracking_page',
        'ui.pages.calibration_page',
        'ui.pages.experimental_page',
        'ui.pages.ds4_page',
        'ui.pages.phone_ctrl_page',
        'ui.pages.settings_page',
        'ui.styles',
        'ui.tray',
        'ui.mixins',
        'ui.mixins.device_readout',
        'ui.mixins.camera_handlers',
        'ui.mixins.phone_handlers',
        'ui.mixins.phone_ctrl_handlers',
        'ui.mixins.ds4_handlers',
        'ui.mixins.tracking_handlers',
        'ui.theme',
        'ui.icons',
        'ui.widgets',
        'ui.controllers',
        'ui.controllers.app_controller',
        'ui.controllers.camera_controller',
        'ui.controllers.device_controller',
        'ui.controllers.session_controller',
        'assets',
        'version',
        'PIL',
        'PIL.Image',
        'PIL.ImageDraw',
        'PIL.ImageFont',
    ] + mp_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(BASE_DIR / 'packaging' / 'rthook_mediapipe.py')],
    excludes=[
        'tkinter',
        'matplotlib',
        'scipy',
        'unittest',
        'sounddevice',
        '_sounddevice_data',
        'websockets',
        'PySide6.QtQml',
        'PySide6.QtQuick',
        'PySide6.QtPdf',
        'PySide6.QtNetwork',
        'PySide6.QtOpenGL',
        'PySide6.QtSql',
        'PySide6.QtTest',
        'PySide6.QtWebEngine',
        'PySide6.QtMultimedia',
        'PySide6.Qt3DCore',
        'PIL.AvifImagePlugin',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Surgical pruning of unused heavy DLLs/plugins (~92 MB uncompressed saved on every launch)
_PRUNE_SUBSTRINGS = (
    'opencv_videoio_ffmpeg',
    'opengl32sw.dll',
    'qt6quick',
    'qt6qml',
    'qt6pdf',
    'qt6opengl',
    'qt6network',
    'qtnetwork.pyd',
    'qdirect2d.dll',
    'qtiff.dll',
    'qwebp.dll',
    'pil/_avif',
    'pil\\_avif',
    '_sounddevice_data',
    'websockets',
    '__pycache__',
    '.pyc',
)


def _should_keep(entry) -> bool:
    dest = str(entry[0]).replace('\\', '/').lower()
    src = str(entry[1]).replace('\\', '/').lower() if len(entry) > 1 else ''
    return not any(tok in dest or tok in src for tok in _PRUNE_SUBSTRINGS)


a.binaries = [b for b in a.binaries if _should_keep(b)]
a.datas = [d for d in a.datas if _should_keep(d)]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
_icon_file = BASE_DIR / 'assets' / 'icons' / 'app_icon.ico'
icon_path = str(_icon_file) if _icon_file.exists() else None

# Generate build-time splash inside build/ so tracked assets/icons/splash.png is never dirtied
_build_splash = BASE_DIR / 'build' / 'splash.png'
_fallback_splash = BASE_DIR / 'assets' / 'icons' / 'splash.png'
splash_path = str(_fallback_splash)
try:
    from tools.generate_splash import generate_splash
    _build_splash.parent.mkdir(parents=True, exist_ok=True)
    generate_splash(_build_splash)
    splash_path = str(_build_splash)
except Exception as _splash_err:
    print(f"[WARN] Could not regenerate splash screen automatically: {_splash_err}")

if IS_MACOS:
    # macOS .app bundle. Camera and local-network prompts need their usage strings, or macOS ends the app
    # the first time it asks for the camera.
    _icns = BASE_DIR / 'build' / 'app_icon.icns'
    mac_icon = None
    try:
        from PIL import Image

        _icns.parent.mkdir(parents=True, exist_ok=True)
        Image.open(_icon_file).save(_icns)
        mac_icon = str(_icns)
    except Exception as _icns_err:
        print(f"[WARN] Could not build the macOS icon: {_icns_err}")
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name='LegacyPSCam',
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=True,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name='LegacyPSCam',
    )
    app = BUNDLE(
        coll,
        name='LegacyPSCam.app',
        icon=mac_icon,
        bundle_identifier='io.github.eddscissors42.legacypscam',
        version=__version__,
        info_plist={
            'CFBundleDisplayName': APP_NAME,
            'CFBundleName': 'LegacyPSCam',
            'CFBundleShortVersionString': __version__,
            'CFBundleVersion': __version__,
            'LSMinimumSystemVersion': '12.0',
            'NSHighResolutionCapable': True,
            'NSCameraUsageDescription': 'Legacy PSCam Sensor uses the camera to track your body for Just Dance.',
            'NSLocalNetworkUsageDescription': 'Legacy PSCam Sensor connects to your phone over Wi-Fi (Phone Camera / Phone Controller).',
        },
    )
elif IS_ONEDIR:
    # Fast-launch Portable Folder build (< 1s startup, zero %TEMP% re-extraction)
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name='LegacyPSCam',
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=True,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        version=pe_version_info,
        icon=icon_path,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name='LegacyPSCam',
    )
else:
    # Slim Single-File Executable. While it unpacks, the boot splash draws the app's loading window (same size,
    # title bar and picture as ui/loading_window.py, which then opens right over it).
    import base64
    import io

    from PIL import Image
    from version import WINDOW_TITLE

    def _tk_icons() -> str:
        names = []
        lines = []
        for size in (32, 16):
            buf = io.BytesIO()
            Image.open(_icon_file).convert('RGBA').resize((size, size), Image.Resampling.LANCZOS).save(buf, 'PNG')
            lines.append(f'image create photo app_icon_{size} -data {{{base64.b64encode(buf.getvalue()).decode()}}}')
            names.append(f'app_icon_{size}')
        return '\n'.join(lines + ['wm iconphoto . ' + ' '.join(names)])

    class LoadingWindowSplash(Splash):
        def generate_script(self):
            script = super().generate_script()
            borderless = 'wm overrideredirect . 1'
            if script.count(borderless) != 1:
                raise SystemExit('PyInstaller changed its splash script: update LoadingWindowSplash')
            script = script.replace(borderless, '\n'.join([
                f'wm title . {{{WINDOW_TITLE}}}',
                'wm resizable . 0 0',
                # The X does nothing while unpacking (an empty command would restore Tk's default: close)
                'wm protocol . WM_DELETE_WINDOW {set _close_ignored 1}',
                _tk_icons(),
            ]))
            # Shown only once it has its size and place (Tk maps a small empty window first)
            script = script.replace('package require Tk\n', 'package require Tk\nwm withdraw .\n', 1)
            script += '\nupdate idletasks\nwm deiconify .\nraise .\n'
            Path(self.script_name).write_text(script, encoding='utf-8')
            return script

    splash_args = []
    if Path(splash_path).exists():
        splash = LoadingWindowSplash(
            splash_path,
            binaries=a.binaries,
            datas=a.datas,
            text_pos=None,
            text_size=12,
            minify_script=True,
            max_img_size=(960, 640),
            always_on_top=False,
        )
        splash_args = [splash, splash.binaries]

    exe = EXE(
        pyz,
        a.scripts,
        *splash_args,
        a.binaries,
        a.zipfiles,
        a.datas,
        [],
        name='LegacyPSCam',
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=True,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        version=pe_version_info,
        icon=icon_path,
    )
