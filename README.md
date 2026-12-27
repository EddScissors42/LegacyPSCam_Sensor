# Legacy PSCam Sensor

This application is written in Python with zero bloatware to deliver low-latency 60 FPS body and controller motion tracking for **Just Dance PC**.

### Available Devices & Tracking Modes

- **PlayStation 4 Camera (PS4 Camera / OV580):** Native user-space WinUSB driver (`sensor/ps4_backend/`) with automatic firmware upload, 60 FPS dual-eye streaming, built-in Stereo Vision depth (`PyrLK`).
- **Standard Webcam (USB / Integrated):** DirectShow low-latency capture with asynchronous frame polling (`LatestFrameCamera`).
- **Unified Phone WebApp (Legacy Lab — up to 6 Players):** Scan a single QR Code (`webapp/`, HTTPS/WSS `:8445`, Legacy Lab UDP discovery `:6000`) to use Android or iOS phones as either a 6-axis Hand Controller or an on-device Camera Sensor powered by **Skalitz JS Lite** (no APK/IPA required). Classic standalone **Phone Camera** (`:8443`) and **Phone Controller** (`:8444`) modes remain available in *Settings → General*.
- **DualShock 4 / DualSense (USB / Bluetooth HID → Native PS Move ZCM2):** Native Windows HID driver with 500+ Hz 6-axis IMU readout, battery monitoring, vertical thumbs-up grip alignment, 1:1 PS Move button mapping, and live sphere RGB Light Bar & Gold Move rumble feedback.
- **Multi-Player Body Tracking (1P–4P Elastic on PS4 Camera / 1P–2P on Webcam):** Automatic elastic player detection with anti-swap `PlayerReID` identity memory, `JDB2` (25-joint Kinect v2, 6 slots) and `JMI2` indexed player silhouettes.
- **Background Mode (System Tray):** Optional tray mode (*Settings → General*) that waits idle with cameras closed and automatically starts/stops tracking when Just Dance opens or closes.

### Skalitz Tracking Engine

Camera-based body tracking is powered by the **Skalitz Tracking Engine** (`skalitz/`), an isolated, backend-agnostic real-time motion engine (decoupled from MediaPipe, Qt/UI, and Win32):

- **Small Space Assist (optional):** For dancing about 1.1-1.6 m from the camera: completes arms and legs that leave the picture, adds lateral reach and uses the full field of view (Tracking page).
- **Kinematics & Low-Latency Filtering:** Combines `UnifiedSkeletonEstimator` (fixed-bone skeleton fit with per-measurement uncertainty, joint limits and prediction by the measured latency), `HandAnchorFilter` (3D/2D forearm extrapolation), `WristOpticalFlowTracker`, `SkeletonCalibrator` (3-tier metric Kinect coordinate calibration), and `SessionBodyCache` (soft rigid-limb proportions).
- **Computer Vision & Multi-Player:** Includes `StereoVisionEngine` (sub-pixel `PyrLK` depth for PS4 Camera), `PersonLock` (inertial coasting & HSV identity lock), `PlayerReID` (anti-swap memory for multi-player 1P–4P), and `body_mask` (320×240 anatomical and *Retro Pixelated* silhouettes for the in-game HUD).
- **Multi-Core Async Pipeline:** Decouples camera capture, pose inference, zero-copy `FrameBufferPool` shared-memory IPC, and optional OpenCL **GPU Assist** preprocessing so frame I/O never stalls tracking.

### Zero-File-Replacement In-Memory Emulation (Kinect & PlayStation Move)

- **In-Memory Kinect v2 Emulator (`Legacy20`):** Automatically hooks 32-bit Just Dance Legacy 2018 (`tools/Legacy20.dll`) and 64-bit Legacy Lab / Legacy Lab Offline (`tools/Legacy20_x64.dll`) via native `Kinect20.dll` COM emulation in RAM without modifying or replacing any DLL in the game directory.
- **In-Memory PlayStation Move (ZCM2) Emulator:** Hooks the game's Windows HID/SetupAPI calls (`tools/LegacyMove.dll` / `tools/LegacyMove_x64.dll`) to expose a native PlayStation Move controller (`VID 0x054C / PID 0x0C5E`) fed by either a **DualShock 4** or a **Phone Controller** via shared memory (`Local\LegacyPSMoveState`), syncing the game's sphere RGB color and rumble directly back to the controller.

### Compatibility

- **Just Dance Legacy 2018 Offline** by DIEGUINDG
- **Just Dance Legacy Lab** by Shira, Maryposah and Legacy Team
- **Just Dance Legacy Lab (Offline)** by Legacy Team and DIEGUINDG

### System Requirements

#### Camera Tracking (PlayStation 4 Camera, Webcam, or Phone Camera)

| Component | Minimum (1P and ~30 FPS) | Recommended (1P - 60 FPS or Multi-Player 2P–4P) |
| :--- | :--- | :--- |
| **OS** | Windows 10 / Windows 11 (64-bit) | Windows 10 / Windows 11 (64-bit) |
| **CPU** | Intel Core i3 8th Gen or any 4-core x86-64 CPU with **AVX2** | Intel Core i5 10th Gen / AMD Ryzen 5 3600+ (6+ cores, **AVX2**) |
| **RAM** | 8 GB (for OS, Just Dance, and sensor) | 16 GB |
| **GPU** | Any DirectX 11+ integrated GPU | Intel Iris Xe, AMD Radeon, or NVIDIA GTX/RTX (OpenCL 1.2+ for experimental **GPU Assist**) |
| **Storage** | 1 GB free | 1 GB free (SSD recommended) |
| **Connectivity** | USB 2.0+ (webcam) / Wi-Fi (Phone Camera) | **USB 3.0** (required for PlayStation 4 Camera) / **5 GHz Wi-Fi** (recommended for Phone Camera) |


### How to Play

1. Open **Legacy PSCam**.
2. Select your capture device (PlayStation 4 Camera, Webcam, Smartphone Camera, DualShock 4, or Phone Controller).
3. Click **Start Tracking**.
4. Open a compatible game.
5. In-game, select **Kinect** (for camera tracking) or **Motion Controller** (if using a DualShock 4 or Phone Controller).

### Security, Code Signing Policy & False Positives

- **100% Open Source & Reproducible CI Builds:** Official Windows releases (`LegacyPSCam.exe` and `LegacyPSCam-Portable-Windows.zip`) are built directly from this public repository on GitHub-hosted Actions runners with verifiable `SHA256SUMS.txt` checksums.
- **Privacy:** Legacy PSCam records diagnostic session logs and motion telemetry locally on the user's PC (`session.log` and `session_telemetry.csv`) to help troubleshoot tracking issues. **Nothing is ever uploaded or sent over the internet** — the user is solely responsible for manually sharing these local files with the developer if support is needed. On startup, the app performs a lightweight, anonymous read-only request to the public GitHub Releases API (`api.github.com`) to notify you when a new version is available (this can be disabled by setting `"auto_check_updates": false` in `config.json`). All other network activity happens only when explicitly triggered by the user (e.g., on-demand OV580 firmware / Zadig / MediaPipe model downloads, local LAN Wi-Fi pairing for Phone Camera / Phone Controller / WebApp, or the optional local weather balloon in *Settings → Shenanigans*, which is off by default). Zero ads or online analytics are used.
- **Antivirus False Positives:** Standalone Python/PyInstaller `--onefile` executables (`LegacyPSCam.exe`) may occasionally trigger generic heuristic flags from a few antivirus engines due to self-extraction into `%TEMP%` and in-memory Kinect/PS Move emulation. If preferred, use the **`LegacyPSCam-Portable-Windows.zip`** (`--onedir`) build or run directly from source (`python main.py`).

### License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.

For detailed setup, architecture, API contracts, and developer docs, see [`docs/`](docs/README.md) and [`CHANGELOG.md`](CHANGELOG.md).
