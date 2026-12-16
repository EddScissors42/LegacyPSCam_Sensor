# Legacy PSCam Sensor

This project is inspired by **[Legacy Sensor by itsVexor]**.

This application is written in Python with zero bloatware to deliver low-latency 60 FPS body and controller motion tracking for **Just Dance PC**.

### Available Devices & Tracking Modes

- **PlayStation 4 Camera (PS4 Camera / OV580):** Native user-space WinUSB driver (`sensor/ps4_backend/`) with automatic firmware upload, 60 FPS dual-eye streaming, built-in Stereo Vision depth (`PyrLK`), plus PSCam4Win fallback.
- **Standard Webcam (USB / Integrated):** DirectShow low-latency capture with asynchronous frame polling (`LatestFrameCamera`).
- **Smartphone Camera (Wi-Fi WebApp):** Use any Android or iOS browser as a 30/60 FPS wireless camera via QR Code pairing over self-signed TLS/WSS (no APK/IPA required).
- **DualShock 4 (USB / Bluetooth HID → Native PS Move ZCM2):** Native Windows HID driver with 500+ Hz 6-axis IMU readout, battery monitoring, vertical thumbs-up grip alignment, 1:1 PS Move button mapping, and live sphere RGB Light Bar & Gold Move rumble feedback.
- **Phone Controller (iOS / Android Wi-Fi Motion → Native PS Move ZCM2):** Turn any iPhone (Safari) or Android (Chrome) into a wireless 6-axis motion controller via QR Code over self-signed HTTPS/WSS (`sensor/phone_controller.py`, no app install required), with virtual PS Move buttons, Dance Lock, live player sphere color, and Android haptic feedback.
- **2-Player [Experimental] (2P Duo) Tracking:** Full 2-player body tracking with anti-swap identity memory and `JDB2` / `JDP2` / `JMI2` shared memory channels.

### Zero-File-Replacement In-Memory Emulation (Kinect & PlayStation Move)

- **In-Memory Kinect v2 Emulator (`Legacy20`):** Automatically hooks 32-bit Just Dance Legacy 2018 (`tools/Legacy20.dll`) and 64-bit Legacy Lab / Legacy Lab Offline (`tools/Legacy20_x64.dll`) via native `Kinect20.dll` COM emulation in RAM without modifying or replacing any DLL in the game directory.
- **In-Memory PlayStation Move (ZCM2) Emulator:** Hooks the game's Windows HID/SetupAPI calls (`tools/LegacyMove.dll` / `tools/LegacyMove_x64.dll`) to expose a native PlayStation Move controller (`VID 0x054C / PID 0x0C5E`) fed by either a **DualShock 4** or a **Phone Controller** via shared memory (`Local\LegacyPSMoveState`), syncing the game's sphere RGB color and rumble directly back to the controller.

### Compatibility

- **Just Dance Legacy 2018 Offline** by DIEGUINDG
- **Just Dance Legacy Lab** by Shira, Maryposah and Legacy Team
- **Just Dance Legacy Lab (Offline)** by Legacy Team and DIEGUINDG

#### Minimal Requirements (1P and ~30FPS)

OS: Windows 11
CPU: Intel Core i3 8th Gen or any 4-Core CPU (With AVX2 instructions) 
RAM: 8GB (to hold your OS, the game and the sensor)
Storage: 1GB Free

#### Recommended Requirements (1P at 60FPS or 2P+)

OS: Windows 11
CPU: Intel Core i5 10th Gen/AMD Ryzen 5 3600+
GPU: Intel Iris Xe / AMD Radeon (if you want to use GPU Assist - Experimental)
RAM: 16GB
Storage: 1GB Free (SSD Recommended)
Other: USB 3.0 for PlayStation Camera and 5Ghz Wi-Fi for Phone Connection

### How to Play

1. Open **Legacy PSCam**.
2. Select your capture device (PlayStation 4 Camera, Webcam, Smartphone Camera, DualShock 4, or Phone Controller).
3. Click **Start Tracking**.
4. Open a compatible game.
5. In-game, select **Kinect** (for camera tracking) or **Motion Controller** (if using a DualShock 4 or Phone Controller).

### Security, Code Signing Policy & False Positives

- **100% Open Source & Reproducible CI Builds:** Official Windows releases (`LegacyPSCam.exe` and `LegacyPSCam-Portable-Windows.zip`) are built directly from this public repository on GitHub-hosted Actions runners with verifiable `SHA256SUMS.txt` checksums.
- **Privacy:** Legacy PSCam records diagnostic session logs and motion telemetry locally on the user's PC (`session.log` and `session_telemetry.csv`) to help troubleshoot tracking issues. **Nothing is ever uploaded or sent over the internet** — the user is solely responsible for manually sharing these local files with the developer if support is needed. The program does not transfer any information to networked systems unless explicitly requested by the user (e.g., on-demand AI model download from Google MediaPipe or local LAN Wi-Fi pairing for Smartphone Camera). Zero ads or online analytics are used.
- **Antivirus False Positives:** Standalone Python/PyInstaller `--onefile` executables (`LegacyPSCam.exe`) may occasionally trigger generic heuristic flags from a few antivirus engines due to self-extraction into `%TEMP%` and in-memory Kinect/PS Move emulation. If preferred, use the **`LegacyPSCam-Portable-Windows.zip`** (`--onedir`) build or run directly from source (`python main.py`).

### License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.

For detailed setup, architecture, API contracts, and developer docs, see [`docs/`](docs/README.md) and [`CHANGELOG.md`](CHANGELOG.md).
