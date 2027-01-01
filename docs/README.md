# Legacy PSCam Sensor - Technical Documentation

Legacy PSCam Sensor is a high-performance, ultra-low latency, and zero-bloatware body motion tracking sensor designed for Just Dance PC (Legacy Offline). It unifies support for standard USB/integrated webcams and the PlayStation 4 Camera (PS4 Camera Slim & V1 via a Native WinUSB User-Space Backend at 1280x800 @ 60 FPS).

---

## Project Goal

The original community emulator accumulated hundreds of megabytes of secondary bloatware (MP3 background music, coin systems, XP levels, gifts, opening videos, and telemetry) that made the application bulky (~632 MB) and slow to start.

Legacy PSCam Sensor was rebuilt from the ground up with a single goal:
> "Launch, pick your camera, and jump straight into dancing."

All non-essential overhead has been removed while perfecting the core components:
1. Anatomical body tracking via Google MediaPipe Pose with the Hand Anchor Filter.
2. 60 FPS support dedicated to the PlayStation 4 Camera and high-speed webcams.
3. Complete Windows shared memory IPC bridge (`JDB2` 25-joint Kinect v2 / Durango body, `JMI1`/`JMI2` Image/Mask, `JXC1` CoachX) using atomic seqlock consumed by the unified open-source `Legacy20` (`Kinect20.dll`) COM proxy in Just Dance PC.
4. Player silhouette shadow and neon contour, restoring visual feedback in both the sensor preview window and the in-game Just Dance HUD and dancer selection screen.

---

## Key Features

| Feature | Description | Status |
|---|---|---|
| Skeletal Tracking (25 Kinect v2 Joints) | The whole engine works on the 25 Kinect v2 joints in `JointType` order and writes them with bone quaternions to the `JDB2` channel consumed by Just Dance PC. | Implemented |
| Silhouette & Neon Contour | Real-time anatomical segmentation mask rendering player shadow and feeding Just Dance PC. | Implemented |
| Image & Depth Bridge (JMI1 & JMI2) | `Local\LegacyWebcamKinectImage` buffer (1.3 MB) streaming BGRA frame and player mask to the game. | Implemented |
| PlayStation 4 Camera Native WinUSB Backend | Direct user-space WinUSB driver (`sensor/ps4_backend/`), integrated 1-click **Install / Repair PlayStation Camera Driver** UI flow (`pnputil` + `wdi-simple` + on-demand official Zadig/libwdi helper), automatic OV580 firmware upload, 1280x800 @ 60 FPS isochronous capture, and eye selection. | Implemented |
| Multi-Core Async Pipeline (4 Threads) | Decoupled `LatestFrameCamera` → `AsyncPoseWorker` → `AsyncBridgeImageWorker` + Main OpenCV preview (`skalitz/engine/async_pipeline.py`), lock-isolated `KinectBridge` (`write_pose_only` <0.1 ms vs `write_image_only` 1.3 MB), adaptive OpenCV thread scaling, and event-driven webcam capture with MSMF→DSHOW fallback & USB stall recovery. | Implemented |
| Real-time Hotplug Detection | Instant PnP Win32 connection/disconnection polling (< 3ms) without freezing the UI. | Implemented |
| Hand Anchor & Palm Center Filter | Palm-center (`INDEX + PINKY`) synthesis, forearm vector extrapolation, and anatomical stretch/fold guards preventing distorted hand vectors during rapid routines. | Implemented |
| Unified Skeleton Estimator | Single skeleton fit per frame (`skalitz/kinematics/skeleton_estimator.py`) with fixed-length bones, each measurement weighted by its uncertainty, hidden arms following the torso within joint limits, and the end-to-end latency predicted forward. It replaced the old 3D `AdaptiveSmoother.apply` EMA chain, which no longer runs in the app (only its 2D preview smoothing, `AdaptiveSmoother.apply_pixel`, is still used). | Implemented |
| Multi-Tier Auto-Height & Vertical Bounce Tracking | Automatic height calibration with progressive upright scale refinement, independent per-leg synthesis, and `CameraSpaceYTracker` for squats, bounces, and jumps. | Implemented |
| Modern Device Status Cards | Visual connection badges (supersampled error 'X', warning, and success checks) with diagnostic status and integrated action buttons matching the console-inspired sidebar style. | Implemented |
| 6-Player Coach Selection Support | Expanded lateral tracking range allowing selection of all dancer slots (Slots 1 to 6). | Implemented |
| Multi-Player Tracking (1P–4P Elastic) & Anti-Swap Memory | Elastic tracking of up to 4 dancers on PS4 Camera and 1P–2P on Webcam (`JDB2` 4976B + `JMI2` indexed silhouettes) with long-term appearance & trajectory memory across waltz turns and crossovers (`skalitz/engine/player_slot.py`). | Implemented |
| Native Durango Face Framing | Exact head-UV face framing integrated directly into `Legacy20.dll` / `Legacy20_x64.dll` without software PTZ cropping overhead. | Implemented |
| Dark Mode & Unified Settings View | Full live-switching PlayStation Dark Mode (with Windows DWM dark title bar and persisted `dark_mode` preference) housed inside a full-window Settings view (`ui/pages/settings_page.py`: General, Experimental, About) launched from the sidebar. | Implemented |
| Unified Phone WebApp (Legacy Lab Bridge — Experimental) | Experimental 6-slot HTTPS/WSS server (`webapp/` package: `webapp/server.py` :8445 + `webapp/static/phone_webapp.html`) bridging iOS/Android smartphones directly to `Legacy Lab.exe`'s native WebSocket protocol (`webapp/legacylab_bridge.py`, zero DLL injection) with Hand Tracking & on-device Camera Tracking modes. | Experimental |
| GPU Camera Assist (5th Thread — Experimental) | Lightweight asynchronous OpenCL background thread (`AsyncGPUCameraWorker`) running in parallel with CPU pose tracking to prepare `640x480 BGRA` IPC frames with iGPU Eco Cap (`30 Hz` iGPU / `60 Hz` dGPU), Contention Guard (`15 Hz` backoff), DirectML-ready `GPUPoseBackend` protocol, and `[GPU-AUX]` telemetry. | Experimental |
| Camera Orientation Control | Real-time 0°, 90°, 180°, and 270° rotation block supporting inverted or sideways camera mounts. | Implemented |
| Responsive Scroll & Anti-Collision | Transparent QScrollArea with minimum card heights preventing widget overlap on compact window sizes. | Implemented |
| PlayStation Move Emulator (Native ZCM2 for DS4 & Phone Controller) | Emulates a native PlayStation Move (`VID 0x054C / PID 0x0C5E`) in game memory (`LegacyMove.dll` / `LegacyMove_x64.dll`) driven by either a DualShock 4 or a Phone Controller (6-axis IMU) with live sphere RGB & rumble sync. | Implemented |
| DualShock 4 & Clones (Level A) | Native Bluetooth/USB HID driver supporting official DS4, licensed pads (Hori, Nacon, Razer, Astro, Scuf) and clone chips (ShanWan, DragonRise) with automatic IMU frozen (0G) diagnostic and resting gyro zero-bias calibration. | Implemented |
| Emulate Kinect v2 & PS Move (Zero-File-Replacement) | Emulates Kinect v2 / Durango (`Legacy20.dll` x86 / `Legacy20_x64.dll` x64) and PlayStation Move (`LegacyMove*.dll`) directly in 32-bit and 64-bit game memory via process detection; keeps all game files on disk intact. | Implemented |
| High-Resolution Windows Timer (1ms) | Python timer synchronization ensuring QPC 30.000 Hz pacing in `Legacy20*.dll` delivers rock-solid 30 FPS. | Implemented |
| Person Lock-In Subsystem | Modular tracking lock combining 3D/2D inertial coasting, HSV torso color identity signature, and ROI attenuation. | Implemented |
| High-Speed Stereo Luminance | Direct monochrome extraction and zero-cost rectification achieving rock-solid 60 FPS on PS4 Camera. | Implemented |
| Phone Camera via Wi-Fi WebApp | Use any iOS or Android phone as camera via QR code & local HTTPS without app installation. Sidebar card located below DualShock 4 with crisp `device_phone.svg` vector rendering. | Implemented |
| Phone Controller via Wi-Fi WebApp | Use any iOS (Safari) or Android (Chrome) smartphone as a 6-axis motion controller via QR code & local HTTPS/WSS (`sensor/phone_controller.py`) feeding the native PlayStation Move ZCM2 emulator. | Implemented |

---

## System Requirements

- Operating System: Windows 10 or Windows 11 (64-bit). macOS 12+ on Apple Silicon runs the sensor (webcam, phone, MediaPipe on Metal) but does not reach the game yet: see `docs/SETUP.md`, section 10.
- Python: Version 3.10+ (64-bit).
- Dependencies: `opencv-python`, `mediapipe`, `numpy`, `Pillow`, `PySide6`.
- Hardware: USB webcam (720p/1080p recommended), PlayStation 4 Camera (with AUX-to-USB3 adapter), Android/iOS smartphone (Wi-Fi WebApp), or DualShock 4.
- Drivers (for PS4 Camera): Built-in Native WinUSB Backend (`assets/driver/legacy_pscam_device.inf` + `winusb.dll`).

---

## Directory Overview

```
LegacyPSCam_Sensor/
├── main.py                     # CLI launcher and entry point (--version, --portable, --start, --mode, --camera)
├── version.py                  # Official versioning & build metadata (app + Skalitz ENGINE_VERSION single source of truth)
├── test_suite.py               # 19 isolated automated test suites + modular unittest runner (--only, --module, --list; 19/19 PASSED)
├── tests/                      # 94 modular unittest suites (tests/test_*.py: tracking_math, controllers_and_cli, audit_fixes, lan_wss, skalitz_isolation, critical_audit_fixes, hardening_and_debt_fixes, ...)
├── pyproject.toml              # Static analysis (ruff) configuration
├── CHANGELOG.md                # Chronological version & release history
├── config.json                 # Local template for user preferences (stored in %APPDATA%\LegacyPSCam_Sensor\)
├── packaging/                  # Reproducible PyInstaller spec & runtime hook (--onefile / --onedir)
│   ├── legacy_pscam_sensor.spec
│   └── rthook_mediapipe.py
├── docs/                       # Technical documentation & THIRD_PARTY_NOTICES.md
├── .github/workflows/
│   ├── ci.yml                  # Automated push/PR Windows test workflow
│   └── release.yml             # Tag-validated Windows build, smoke test, SHA256SUMS & GitHub Release workflow
├── assets/
│   └── driver/
│       └── legacy_pscam_device.inf # WinUSB association package for PS4 Camera
├── skalitz/                    # Standalone Skalitz Tracking Engine (zero mediapipe, pose_backends, PySide6/ui, sensor, or Win32)
│   ├── __init__.py             # Public PEP 562 lazy-load API (re-exports ENGINE_VERSION from version.py)
│   ├── types.py                # Backend-agnostic RawPoseDetection, PoseBackend, PoseBackendFactory, optional capability protocols & probes
│   ├── logging_bridge.py       # Injectable logging sink (set_logger_sink, log_event, log_throttled)
│   ├── overlay.py              # Skeleton, HUD, and silhouette renderer
│   ├── engine/                 # Tracker orchestrator, per-player slots, multi-core async pipeline & GPU assist
│   │   ├── tracker.py          # SkalitzTracker / PoseTracker (1P-4P) requiring an injected backend= or backend_factory=
│   │   ├── player_slot.py      # Per-player slot pipeline (PlayerSlotState) & indexed mask compositor
│   │   ├── async_pipeline.py   # Multi-core 4/5-thread workers (AsyncPoseWorker, AsyncBridgeImageWorker, AsyncGPUCameraWorker)
│   │   └── gpu_accelerator.py  # Experimental GPU Camera Assist (OpenCL UMat, Eco Cap, Contention Guard & GPUPoseBackend hook)
│   ├── kinematics/             # Metric calibration, Durango 25-joint builder, arm surgery, arm guards & kinematic filters
│   │   ├── durango_body25.py   # Kinect v2 / Durango 25-joint skeleton, palm-roll quaternions & HandState builder
│   │   ├── confidence_hold.py  # Holds each published joint confidence through short dips (last step before the game)
│   │   ├── landmarks.py        # Canonical MediaPipe 33-landmark indices, KINECT_CONNECTIONS & avg/lerp helpers
│   │   ├── arm_guards.py       # Torso frame, 360° spin continuity, entanglement, rear-occlusion & spike guards mixin
│   │   ├── pose_filters.py     # HandAnchorFilter & AdaptiveSmoother (arm guards & 2D preview base; legacy 3D apply no longer used in live sessions)
│   │   ├── small_space.py        # SmallSpaceAssist (optional mode): completes limbs cut by the image border
│   │   ├── skeleton_estimator.py # UnifiedSkeletonEstimator (always active): per-measurement uncertainty, fixed bones, joint limits, latency prediction
│   │   ├── calibration.py      # Metric 3-tier SkeletonCalibrator, uncertainty-weighted stereo fusion, CameraSpaceX/YTracker & SlotSnap
│   │   ├── arm_surgery.py      # Post-detection arm surgery (PyrLK wrist optical flow + ArmTwoBoneIKSolver utility)
│   │   └── body_cache.py       # Ephemeral per-session body proportion learning & rigid-limb constraint solver
│   └── vision/                 # Pure computer vision, stereo depth, Re-ID & gesture FSM
│       ├── body_mask.py        # SilhouetteMaskBuilder, geometric anatomical silhouette mask & 2D Kinect joint projection
│       ├── stereo_matcher.py   # Stereo Vision Engine (Rectification, Sub-Pixel PyrLK 3D, Depth Mask)
│       ├── person_lock.py      # Modular Person Lock-In (InertialCoastingFilter, DancerIdentityLock)
│       ├── player_reid.py      # Long-Term Identity Memory (Anti-Swap Re-ID), StaticBackgroundRejector & Pose NMS
│       └── gesture_detector.py # Pure raised-arm ENTER gesture FSM (injectable Win32 callbacks)
├── pose_backends/              # Pluggable Pose Inference Backends
│   ├── __init__.py             # create_pose_backend() factory
│   └── mediapipe/              # ONLY package allowed to import mediapipe
│       ├── backend.py          # MediaPipePoseBackend (PoseLandmarker -> RawPoseDetection)
│       └── model_manager.py    # Persistent %APPDATA%\models manager (strict SHA-256 + on-demand download)
├── sensor/                     # Hardware, IPC, Session & Network layer
│   ├── ps4_backend/            # Native WinUSB PlayStation 4 Camera Backend
│   ├── camera_manager.py       # Camera discovery, PS4 state machine & compatibility facade
│   ├── camera_devices_win32.py # Finds a webcam in the MSMF / DirectShow lists + Windows camera privacy switches
│   ├── camera_win32.py         # Win32 ctypes helpers (CfgMgr32 PnP <3ms, SetupAPI ~3ms, Toolhelp32)
│   ├── gesture_win32.py        # Isolated Win32 callbacks for raised-arm ENTER gesture
│   ├── framebus_reader.py      # Direct seqlock IPC reader for PSCam4Win FrameBus YUY2 memory
│   ├── camera_capture.py       # Zero-latency event-driven LatestFrameCamera (Phone, PS4 WinUSB, FrameBus, MSMF/DSHOW + USB stall recovery)
│   ├── lan_wss.py              # Shared LAN HTTPS/WSS transport primitives, Origin validation & RFC 6455 codec (used by phone_camera, phone_controller, webapp/server & legacylab_bridge)
│   ├── phone_camera.py         # HTTPS/WSS Phone Camera server for iOS & Android smartphones (:8443)
│   ├── phone_controller.py     # HTTPS/WSS Phone Controller server (iOS/Android IMU -> PS Move ZCM2, :8444)
│   ├── cpu_scheduler.py        # Windows P/E-core thread priority & affinity scheduler
│   ├── qr_encoder.py           # Pure-Python ISO/IEC 18004 QR Code encoder
│   ├── tls_manager.py          # Per-installation RSA-2048 & X.509v3 TLS certificate manager (0o600 keys on POSIX)
│   ├── psmove_shared_memory.py # Windows shared memory IPC driver (Local\LegacyPSMoveState, PSM1 128B) & ZCM2 encoder
│   ├── ds4_controller.py       # Native Bluetooth/USB HID DualShock 4 driver (6-axis IMU -> PS Move ZCM2 + Light Bar sync)
│   ├── telemetry_benchmark.py  # Comparative telemetry benchmark utilities (CSV parser & cross-correlation)
│   ├── kinect_emulator.py      # In-memory Kinect & PlayStation Move emulator & Game Process Monitor (x86/x64, SHA-256 re-check before LoadLibraryW)
│   ├── tracking_session.py     # Tracking loop orchestrator (wires MediaPipePoseBackend into SkalitzTracker) and hotkeys
│   ├── kinect_shared_memory.py # Windows shared memory IPC driver (JDB2, JMI1/2, JXC1)
│   ├── session_logger.py       # Rotating session diagnostics & async CSV telemetry
│   ├── single_instance.py      # Only one copy may run (named mutex + bring-to-front event)
│   ├── update_checker.py       # Asynchronous GitHub Stable/Latest release checker & asset metadata extractor (stdlib only)
│   ├── auto_updater.py         # In-app auto-updater (SHA-256 verification, Zip-Slip guard, atomic onefile/onedir swap & relaunch)
│   └── config_manager.py       # config.json persistence & AppData/Portable path resolution
├── ui/                         # User Interface package
│   ├── controllers/            # Decoupled MVP controllers (App, Camera, Device, Session)
│   ├── gui_qt.py               # Lean PlayStation-themed Qt 6 window shell (signals, layout shell, pixmaps, lifecycle)
│   ├── pages/                  # Declarative Qt 6 page builders package (video, tracking, ds4, phone_ctrl, settings, experimental)
│   ├── styles.py               # Centralized QSS stylesheet builder
│   ├── mixins/                 # 6 modular Qt 6 event/readout mixins (device_readout, camera, phone, phone_ctrl, ds4, tracking)
│   ├── widgets.py              # Reusable Qt 6 widgets (SlidingStackedWidget, DeviceNavCard, CalibPresetCard, SettingBlock)
│   ├── theme.py                # Palette, fonts, and calibration presets
│   ├── icons.py                # Supersampled icons, SVGs, and status badges
│   └── tray.py                 # Background Mode system tray icon
├── assets/                     # Visual assets and media
│   ├── icons/                  # Standardized icons (device_*, tab_*, mode_*, ui_*, guide_*)
│   ├── fonts/                  # Bundled typography (Kanit, National Park, Inter Tight)
│   ├── sfx/                    # Functional gameplay SFX (`gold_move.mp3`, Base64-embedded for iOS Safari Gold Move cue)
│   └── webapp/                 # Static HTML5/CSS/JS templates of the older WebApps (`mobile_webapp.html`, `phone_controller.html`, `expired_session.html`)
├── webapp/                     # New Phone WebApp (Legacy Lab), its own package
│   ├── server.py               # 6-slot HTTPS/WSS server (:8445)
│   ├── legacylab_bridge.py     # Native Legacy Lab UDP :6000 discovery & WebSocket client bridge (zero DLL injection)
│   └── static/                 # phone_webapp.html + skalitz_js/ (Skalitz JS Lite, runs on the phone)
├── models/                     # Pre-trained neural network models (bundled offline)
│   └── pose_landmarker_full.task  # Google MediaPipe Pose Full AI model (bundled offline)
└── tools/                      # Setup utilities, C++ build script & in-memory proxy DLLs
    ├── build_dlls.py           # Unified ziglang C++ cross-compiler & PE export verifier (x86 + x64)
    ├── build_lps_launcher.py   # Reproducible C#/.NET 4 builder & PE verifier for LPSSkalitz.exe
    ├── lpsskalitz_launcher.cs  # Open-source windowless launcher source for LPSSkalitz.exe (main.py)
    ├── replay_kinematics.py    # Offline kinematic regression suite (30/60 FPS) & telemetry CSV replay CLI
    ├── Legacy20.dll            # 32-bit native Kinect v2 / Durango 25-joint COM proxy DLL for Legacy 2018 (Legacy.exe)
    ├── Legacy20_x64.dll        # 64-bit native Kinect v2 / Durango 25-joint COM proxy DLL for Legacy Lab / Offline
    ├── legacy20_src/           # Unified C++ source, kinect20_abi.h & legacy20.def for Legacy20.dll & Legacy20_x64.dll
    ├── LegacyMove.dll          # 32-bit in-memory PS Move (ZCM2) HID proxy DLL for Just Dance Legacy (Legacy.exe)
    ├── LegacyMove_x64.dll      # 64-bit in-memory PS Move (ZCM2) HID proxy DLL for Legacy Lab & Legacy Lab Offline
    ├── legacymove_src/         # C++ source & legacymove.def for LegacyMove.dll & LegacyMove_x64.dll
    └── get_cameras.ps1         # WinRT camera enumeration fallback script
```

---

## Quick Steps

1. Run the Sensor:
   Launch `LegacyPSCam.exe` or execute `python main.py`.
2. Automatic In-Memory Kinect Emulation:
   The built-in in-memory Kinect emulator starts automatically on boot and streams poses/silhouettes via the Shared Memory IPC Bridge (zero game file replacement).
3. Select Device & Start Tracking:
   Choose PlayStation 4 Camera (built-in Stereo Vision active by default), Standard Webcam, Phone Camera (QR Code), DualShock 4, or Phone Controller (QR Code), click **START TRACKING**, and launch Just Dance PC.
