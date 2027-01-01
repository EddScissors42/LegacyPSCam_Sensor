# Changelog — Legacy PSCam Sensor

All notable chronological changes to **Legacy PSCam Sensor** are documented here.
For the current feature catalog, see [`docs/FEATURES.md`](docs/FEATURES.md).

---

## Unreleased

### Two to four dancers
- **Somebody who joins late, or dances beside player 1 from the start:** two people in view from the first second could take turns in player 1's slot on every frame, and the second one never joined. Each now keeps their own slot, also with three or four people close together: whoever is missing from a frame is looked for where they were, with the others painted over. Who joins is measured from one side of every move to the other, so quick moves that end where they began count, and so do steps with the arms down; time spent walking does not.

---

## v0.15.4 (Alpha)

### Webcams opened by device, with the reason when they fail (DroidCam report)
- **The right camera (`sensor/camera_devices_win32.py`, `sensor/camera_capture.py`):** Media Foundation, DirectShow and the app list cameras in different orders, but the app used one number for all three, so a fallback or a recovery could open another camera. The webcam is now looked up in each backend's own list by device id, then by name, and a backend that does not have it is skipped.
- **Says why:** the log records the camera name and what each backend answered (`MSMF #1: refused after 12 ms; DSHOW: not listed`), and the error window names the camera and the Windows privacy switch that blocks it, if one is off. It also has tips for virtual cameras (DroidCam, Iriun, OBS).
- **No image:** a webcam that opens but sends no image, even through DirectShow, ends the session with that reason instead of leaving an empty preview.
- **Message boxes (`ui/styles.py`):** with Windows in dark mode and the app in the light theme, the buttons were white on white. Text and buttons are now black on white in the light theme, and light on dark in the dark theme.

### Full review of the app and the engine
- **Update and settings:** the updated app no longer starts from the old copy's deleted unpack folder ("Failed to load Python DLL"), a renamed one-file exe updates correctly, a failed update is explained once on the next start, and Background Mode no longer keeps the app open during an update. New installs turn Eco Mode on by CPU count, and leaving the Performance preset gives back the previous Eco Mode.
- **Camera:** the PS4 Camera reopens after 3 s without a whole frame and keeps its LED and anti motion blur, a webcam never stands in for it, and a camera that does not open says why in the window.
- **Engine:** slow, self-correcting camera tilt while only the torso is seen, steady size for a seated body, no false jump when stepping back, legs and hands follow a corrected left/right swap, a dancer gone for 6 s leaves an empty room, one `ENTER` per raised arm, and the relay, silhouette process and 30 Hz grid recover from errors by themselves.
- **Controllers and phones:** the DS4 motion scale locks only with the controller at rest, a DS4 held by another app is named as such, the phone gyroscope axes follow the W3C order, the new WebApp keeps the screen awake on Android, dead Wi-Fi links reconnect after 10 s, two tabs no longer fight for one slot, and a phone that left frees its player.
- **Game link:** a game without elevation can write to an elevated app's channels, and rumble stops when the game closes.
- **Release build:** the Windows steps stop at the first command that fails.

---

## v0.15.3 (Alpha)

### Security hardening, macOS UI guards & runtime lifecycle fixes
- **Security hardening (`sensor/tls_manager.py`, `sensor/lan_wss.py`, `sensor/kinect_emulator.py`):** TLS private keys (`device_key.pem` and service keys) enforce `0o600` permissions on POSIX; `/ws` upgrades on Phone Camera (`:8443`), Phone Controller (`:8444`) and Phone WebApp (`:8445`) validate browser `Origin` headers via `ws_origin_allowed()` (rejecting cross-site origins with `403 Forbidden`); and `KinectEmulatorDaemon` records and re-verifies each proxy DLL's SHA-256 digest immediately before `LoadLibraryW` injection (`DLL_INTEGRITY_MISMATCH` on tampering).
- **Cross-platform UI guards & lazy wizard (`ui/gui_qt.py`, `ui/pages/settings_page.py`, `ui/mixins/tracking_handlers.py`):** UI dynamically reads `sensor.platform_support.CAPABILITIES` to hide Windows-only cards (PS4 Camera, DualShock 4, empty Hand Controllers header, and PS4 WinUSB driver card) on macOS with automatic mode fallback, and `PlaySpaceWizardPage` is lazy-loaded only when `play_space_calibration_enabled()` is enabled.
- **MediaPipe warmup, silhouette & multi-player race fixes (`pose_backends/mediapipe/backend.py`, `skalitz/engine/`, `tools/legacy20_src/`, `tools/legacymove_src/`):** `reconfigure()` pre-builds new configs while prior warm-ups run; swapping the main landmarker preserves monotonic `detect_video` timestamps; stale warm-up threads are pruned; `SilhouetteProcess.close()` during startup stops the child cleanly; 2P crop lanes match slot floor-move thresholds and drop stale probe streaks when both dancers are already in view; 3P/4P crop-miss cooldown decrements once per frame, per-frame crossover decisions return the squad to the checkerboard, `get_turbo_stats()` counts 3P/4P checkerboard frames, and `recalibrate()` resets admission records so game slots follow dancers; `Legacy20` COM objects answer `QueryInterface` for their own interfaces; and `LegacyMove` queues up to 16 concurrent overlapped reads with `GetOverlappedResult(bWait=TRUE)` support.
- **Minor stability & tooling fixes:** `sensor/tracking_session.py` protects `_ENERGY_CALIBRATION_STATUS` with `_ENERGY_CALIBRATION_LOCK`; `skalitz/engine/gpu_accelerator.py` accurately reports `"GPU slower than CPU"` when `opencl_aux` is rejected for speedup < `AUX_MIN_SPEEDUP`; `sensor/ds4_controller.py` decomposes `_run_worker_poll_loop` into focused helpers; and the macOS/Wine test kit uses monotonic `perf_counter()` `capture_ts` and stops the Wine relay feedback thread cleanly on disconnect.

### Steadier output for Legacy Lab's energy (`body_output_pacing`, `root_sway_filter_enabled`, both on by default)
- **Paced skeleton output (`sensor/kinect_shared_memory.py`, `Body25Pacer`):** poses finished inference 17-51 ms apart while `Legacy20*.dll` reads the latest body on its own 30 Hz tick, so on ~12% of the ticks the game got the same pose twice and then a double step, which read as extra acceleration. With `body_output_pacing` on, each pose is placed on a regular timeline and every 5 ms the pose for `now - delay` is written to `Local\LegacyWebcamKinectBody25`, interpolated between frames (the delay is the 90th percentile of how late poses land, at most 60 ms). A pose set that changes which slots are tracked is never blended, and writes stop after 0.3 s without a new pose.
- **Whole-body sway filter (`skalitz/kinematics/energy_scale.py`, `RootSwayFilter`):** a speed-adaptive One-Euro low-pass on the body's position (carried by `SpineBase`) shifts the whole skeleton rigidly, so the pose itself is untouched. On a replayed Just Sweat workout the lightest 10% of moves lose ~23% of their energy, the median ~6% and the strongest ~0%; steps and jumps raise the cutoff and pass through.

### Idle mode tracks someone who walks in and stands still
- **Fix (`skalitz/engine/second_player_probe.py`):** a skipped idle search counted as a miss and restarted the 4-frame entry confirmation, so a dancer who stopped in an idle room was found 4 times a second and never taken. The idle search now keeps running every frame while a found pose waits for its entry confirmation; a lone false hit still falls back to `idle_detect_hz` searches.

### Old smoother chain, limb angle filter and unused config keys removed
- **One filter chain (`skalitz/engine/player_slot.py`):** every slot now always runs `UnifiedSkeletonEstimator` with uncertainty-weighted stereo fusion. `unified_estimator_enabled: false` no longer brings back the old chain (`AdaptiveSmoother.apply` + `SessionBodyCache.constrain` + `ArmTwoBoneIKSolver.solve`), and the hidden `arm_two_bone_ik_enabled` no longer does anything. `AdaptiveSmoother`, `constrain` and `ArmTwoBoneIKSolver` stay as classes for tests, `sensor/telemetry_benchmark.py` and `tools/replay_kinematics.py`. Default output is unchanged (golden replay bit-identical).
- **`LimbAngleTremorFilter` removed:** it was off by default; `limb_angle_filter_enabled` no longer exists.
- **Retired keys stripped from saved settings (`sensor/config_manager.py`):** `unified_estimator_enabled`, `limb_angle_filter_enabled` and four keys no code read (`phone_cam_processing_mode`, `auto_calibrate`, `launch_pscam_tray`, `camera_x_smoothing`) left `DEFAULT_CONFIG` and `config.json`, and `_sanitize_loaded_config` removes them from an older user `config.json` on load. The PSCam4Win tray launch never depended on `launch_pscam_tray`.

### Tracking session and 2P fixes
- **Re-ID swap moves all per-dancer state (`skalitz/vision/player_reid.py`, `skalitz/vision/body_mask.py`):** when the Post-Separation Re-ID Audit swaps P1 and P2, `LimbEnergyScaler`, `RootSwayFilter`, `HandQuaternionSmoother` and `SmallSpaceAssist` now swap too, so neither slot blends the other dancer's root position, limb averages, hand rotations or cut-limb memory into its output. The silhouette child process keys its temporal state by each `SilhouetteMaskBuilder`'s `state_key`, which follows the slot through a swap and is renewed on a reset, so it no longer blends the other (or the lost) dancer's old mask for 2-3 frames.
- **Camera session cleanup (`sensor/tracking_session.py`):** an error during setup (PS4 bring-up, bridge or emulator start, overlay, preview window, scheduler, workers) now releases everything already acquired, once each and in teardown order, then re-raises the original error; before, the camera stayed open, the timer/QoS and cv2 thread count were not restored and `on_close_callback` never fired. A failing teardown step prints a warning and the next steps still run, a raising `on_close_callback` no longer hides the setup error, and the telemetry CSVs stop even when the session summary fails.
- **Pose worker (`skalitz/engine/async_pipeline.py`):** a `TypeError` raised inside the tracker no longer makes the worker run the same frame up to three times through older `process_frame_multi` signatures; that fallback now happens only when the call rejects the `offload_mask` / `on_pose_ready` keyword, and any other `TypeError` stops the pose loop like every other tracker error.
- **WebApp slot freed on a failed setup (`webapp/server.py`):** an exception between taking a slot and starting the read loop left the slot reserved with a dead socket, so six such failures filled every slot (new phones got Close `4409`). The slot is now cleared and its Legacy Lab client stopped.

### Phone servers on the LAN: one hardened stack (`sensor/lan_wss.py`)
- **Shared primitives:** the phone camera (8443), phone controller (8444) and WebApp (8445) servers now share one module for the accept loop, TLS sniff, request-head reader, token check, bad-token limiter, WebSocket handshake, frame codec and outbox; the Legacy Lab client (`webapp/legacylab_bridge.py`) uses its frame codec, `ws_accept` and head cap.
- **Same limits everywhere:** pairing tokens are compared in constant time as UTF-8 bytes (a non-ASCII token now gets the normal 403 and counts as a failed attempt), request heads are capped at 16 KiB (the WebApp now answers 431 too), the TLS handshake and request head get 5 s on all three servers, and the camera and controller bad-token logs keep at most 256 IPs.
- **Stricter WebSocket handling:** a cleartext WebSocket upgrade from the LAN gets 426 instead of a 302 redirect; when TLS cannot be initialized the camera and WebApp answer 426 to LAN peers instead of serving the page, token and data in cleartext (loopback stays plain); a missing or non-ASCII `Sec-WebSocket-Key` gets 400; the camera opens a WebSocket only for `GET /ws` with `Upgrade: websocket` and drops a malformed request line; an unmasked client frame closes the connection at once; the controller's pong echoes at most 125 bytes and an orphan continuation closes it; the camera's Close `4001` is always the last frame sent.
- **Legacy Lab bridge:** the client now checks Legacy Lab's `Sec-WebSocket-Accept` (a wrong or missing value fails the upgrade and it retries) and caps the upgrade reply head at 16 KiB. Legacy Lab.exe always sends the correct value.
- **Ports:** a busy port no longer makes one server take a sibling's default. The camera tries its port, then an ephemeral one; the controller its port, then port + 1 and port + 2 except a sibling's default (8444, 8446 at the default port), then an ephemeral one.

### For developers
- **`skalitz/` no longer imports `pose_backends`:** `SkalitzTracker` / `PoseTracker` need `backend=` or `backend_factory=` (every in-repo caller passes `pose_backends.create_pose_backend`) and raise `TypeError` without either. Optional backend capabilities are typing-only Protocols with probe helpers in `skalitz/types.py`, and `MediaPipePoseBackend.ensure_crop_lanes` is public (`_ensure_crop_lanes` stays as an alias).
- **Large methods split without behavior change:** `run_tracking_session` hands camera modes to `_CameraTrackingSession`; `AsyncPoseWorker._loop`, `PlayerSlotState.process_detection` (now stage methods behind the same signature), `_admit_for_game`, `_finalize_detections` and `process_frame_multi` are split into named steps. The silhouette code moved into `SilhouetteMaskBuilder` (`skalitz/vision/body_mask.py`), so the silhouette child process no longer builds a `PlayerSlotState`.
- **Mixins declare their host contract:** the tracker mixins and the UI handler mixins carry annotation-only host contracts checked by tests. The START button decision (`SensorAppController.start_button_state`), the DS4 auto-reconnect backoff (`DeviceController.maybe_auto_reconnect_ds4`) and the phone readout texts moved into `ui/controllers/`, `FestiveSidebarFrame` into `ui/widgets.py`, and the Settings PS4-driver handlers into `UICameraHandlersMixin`.
- **Test suite (`test_suite.py`, `tests/`):** `--only`, `--module` / `-m` and `--list` select what runs (the default run and its 19/19 output are unchanged). No test opens a physical camera or a fixed port any more: the live PS4 Camera capture runs only with `LEGACYPSCAM_HW_TESTS=1`, heartbeat timing tests only with `LEGACYPSCAM_SLOW_TESTS=1`, and the phone servers take `bind_host` / port 0 in tests. Characterization tests pin the refactored paths (golden replays: `LEGACYPSCAM_REGEN_GOLDEN`, `LEGACYPSCAM_GOLDEN_STRICT`, `LEGACYPSCAM_PRINT_GOLDEN`), and fixed sleeps that were really waits became events. 70 → 83 modules, 709 → 1,142 test methods.

### Modular `SkalitzTracker` & selective energy shaping (`energy_z_scale`, `energy_deadzone_deg`)
- **Tracker monolith split (`skalitz/engine/crop_scheduler.py`, `game_slots.py`, `second_player_probe.py`):** extracted 2P–4P crop scheduling / partner rescue / close-dancer padding, game admission / duplicate-slot release / stable Kinect v2 slot mapping, and the newcomer probe / static-ghost memory / idle mode into three focused mixin modules (`tracker.py` shrunk from 3,246 to ~1,845 lines with 100% API and test compatibility).
- **Z-selective scaling & smooth angular deadzone (`skalitz/kinematics/energy_scale.py`):** `LimbEnergyScaler` now supports optional `energy_z_scale` (`0.30–1.00`, default `1.0`) to trim excess monocular/stereo depth-axis energy without shrinking XY pose amplitude, plus optional `energy_deadzone_deg` (`0.0–12.0°`, default `0.0°`) for a C¹-smooth per-bone frame-to-frame angular deadzone that suppresses resting angular tremor while passing real dance moves at full speed.

### Compressed 5-session log history (`logs/previous_sessions.zip`)
- **Last 5 sessions archived in one zip (`sensor/session_logger.py`):** only the active session's logs (`session.log`, `session_telemetry.csv`, `session_telemetry_phone.csv`) stay loose in `logs/`; previous runs are atomically packed into timestamped subfolders inside `logs/previous_sessions.zip` (retaining the last 5 sessions FIFO, migrating any legacy loose `*_previous.*` backups on first boot, and recovering cleanly if an archive is corrupted). Prevents losing support diagnostics when a user reopens the app several times before reporting an issue.

### Floor moves & Dance Lock armor (1P–4P, PS4 Camera & Webcam)
- **Horizontal floor poses no longer dropped (`skalitz/vision/player_reid.py`):** during active tracking (`acquiring=False`), `is_plausible_human_dancer` now recognizes real human floor postures (lying down, planks, bridges, floor rolls on 16:10 PS4 Camera and 16:9/4:3 webcams) down to `aspect >= 0.08`, `bbox_h >= 0.08`, and `score >= 2.0`, while keeping empty-room acquisition (`acquiring=True`) and flat furniture artifacts strictly rejected. `MultiPlayerAssociator` now uses anisotropic vertical distance (`dy * 0.45`) so a rapid drop to the floor stays in P1 instead of spawning a phantom P2.
- **Upgraded Dance Lock & floor coasting (`skalitz/vision/person_lock.py`):** `DancerIdentityLock` now samples its HSV shirt fingerprint along the real shoulder-to-hip torso axis (works upright, tilted, or lying at 90°), freezes shirt color and upright `locked_sh_w` while on the floor, avoids false impostor triggers from sideways shoulder foreshortening or lateral floor rolls (`1.45×` roll allowance), and automatically bypasses peripheral `apply_roi_focus` darkening when crouched/horizontal. `InertialCoastingFilter` damps downward velocity near the floor so coasting never pushes the spine off the bottom border and extends floor coasting to `900 ms` (`FLOOR_COAST_MS`).
- **Anisotropic Warm Re-acquire across 1P–4P + 1st-frame recovery (`skalitz/engine/tracker.py`, `skalitz/engine/player_slot.py`, `pose_backends/mediapipe/backend.py`):** warm re-acquire now covers 2P–4P (PS4 Camera elastic mode) in addition to 1P, uses anisotropic vertical distance (`dy * 0.35`) so a rapid standing-to-floor drop stays inside the warm anchor, and bypasses `entry_confirm_frames=4` on 1P warm pickup to reconnect on frame 1. MediaPipe `track_c` in 1P (`0.38..0.52`, keeping `det_c`/`pres_c >= 0.50`) and 2P–4P crop slots (`pres_c=0.28..0.45`, `track_c=0.22..0.38`) now stay stickier through floor drops and rolls.

### The webcam is held from the first second
- **Opened at launch:** in Background Mode with the webcam selected, the app opens the webcam before it builds the window and loads MediaPipe (`start_early_webcam_hold`), and the camera controller adopts that camera. On 2026-12-25 Legacy Lab took the webcam 4-5 s after the app started, and the earlier hold, which waited for the hidden window, arrived later because Media Foundation alone needs about 3 s to open the camera. When the app had the webcam first, a 6-minute session ran at 29.2 frames/s with no reopen.

### Energy scale (`energy_scale`, off by default)
- **8-articulation EnergyFactor debug meter (`skalitz/kinematics/energy_meter.py`, `skalitz/overlay.py`):** the `[D]` debug overlay now computes `EnergyFactor` from the same 8 articulations Legacy Lab reads (`SL`, `EL`, `SR`, `ER`, `HL`, `KL`, `HR`, `KR`: 3D torso-local angular speed for shoulders/hips and hinge speed for elbows/knees), showing `EF` (`0.00–1.00` + `%`), Arms/Legs split, an 8-joint mini-bar strip, a `0.40` Perfect-floor tick, raw `rad/s`, and duplicate-frame protection when 60 Hz preview redraws 30 Hz AI poses, alongside the Right Hand `m/s` / `g` readout for phone accelerometer correlation.
- **Leg depth stabilization & smooth occlusion decay (`skalitz/kinematics/skeleton_estimator.py`, `skalitz/engine/player_slot.py`):** hips and knees are half of the 8 energy articulations. Added `_rest_leg_depth` (adaptive low-pass + 5.5 cm depth hold relative to each hip, released on squats/kicks/XY motion), `_leg_evidence` for half-visible knees with hidden ankles, hidden-leg hip carry in `_predict`, and continuous `dt`-aware exponential decay in `_resolve_leg` (eliminating 1-frame vertical snaps when an ankle or knee leaves view).
- **New key `energy_scale` (0.30-1.00, default 1.0):** Legacy Lab's energy comes from eight articulations only (`motion_EnergyFactor_*` for shoulders, elbows, hips and knees in `Legacy Lab.exe`). Below 1.0, `LimbEnergyScaler` (`skalitz/kinematics/energy_scale.py`) pulls each limb bone's direction toward its average of the last 0.8 s, so those angles swing `energy_scale` times as much, keeping bone lengths and the dancer's place. Caveat: the camera scoring removes Perfect below an energy factor of 0.4 (JD2022 `scoringcameraparams`), so weak moves may lose Perfects.

### Still ghosts no longer switch the song to 2P
- **Ghost memory in the probe:** on 2026-12-25 17:43, while the dancer stood still, the probe confirmed an object read as a still person as a second dancer: the song went to the 2P path, tracking fell to 13-22 frames/s for 5 s and the real player's slot was lost. A pose that was tracked, never moved, never joined the game and was lost now marks its place for 3 minutes (`STATIC_GHOST_S`); the probe ignores a pose of similar size standing there unless its wrists moved since the last probe saw it, so a real person moving there still joins.

### Gentle moves no longer look intense
- **Body fit eased for still joints:** the bone-length fit turned the x/y wobble of a nearly flat forearm into depth back-and-forth every frame (on a 41 min 4P PS Camera session the calm wrist depth was still 2.4x rougher than x/y after the filter). The fit's correction is now eased over 150 ms for a still joint and passes untouched as the joint speeds up (`FIT_EASE_TAU`, `FIT_EASE_SPEED`). Synthetic calm arms: 30-40% less depth speed sent to the game; a 0.3 s reach forward reaches 90% at the same time as before.
- **Jitter radius, as in the Kinect SDK:** the stillest second of that session still moved the wrist 0.29 m/s (a real Kinect: about 0.03 m/s), and a developer saw Legacy Lab's energy counter pinned at 100. The estimator's last stage now shrinks every step smaller than a per-joint radius by step / radius; the radius is 2.5x the joint's own frame-to-frame step, learned while it moves slower than 0.6 m/s (6 mm to 5 cm). Synthetic still wrist: tremor speed roughly halved; slow and fast waves keep their full speed and their position error.
- **Arm depth held at rest:** a test recording (30 s still, 30 s light, 30 s normal, same Just Sweat opening) showed the hanging arm's x/y as still as a Kinect but the wrist depth wandering slowly at 0.15 m/s, and the energy counter still at 4-12% while standing. Each arm joint's depth relative to its shoulder now goes through an adaptive low-pass (0.6 Hz plus 3 Hz per m/s) and is held while the arm is still in the picture (5 cm hold, drifts over 0.8 s, released from 0.35 m/s of image-plane motion). Replayed on the recording: still wrist 0.16 -> 0.09 m/s, normal dancing without added delay; a punch straight at the camera from rest is followed.

## v0.15.2 (Alpha)

### The webcam is no longer taken by the game
- **Background Mode holds the selected webcam:** Legacy Lab opens a webcam by itself since its December 2026 update. When it got there before tracking started, the session saw 0-1 frames per second for the whole song, and reopening the camera did not help. In Background Mode a selected webcam now stays open in low-CPU standby (under 0.4% CPU, camera light on), the session adopts that same open camera when the game starts, and the camera goes back to standby when the session ends. `webcam_hold_in_background` (default on) turns it off. The PS4 Camera and the other devices stay off in the tray as before.

### On the floor: real silhouette and the same dancer
- **No more phantom P2 after a floor move:** seated or lying down, MediaPipe sometimes fits a second, smaller pose onto part of the dancer's body (the folded legs, say). Its shoulders sit far from the dancer's, so the duplicate check missed it. On 2026-12-25 that extra pose entered the game while the real one was lost, and the dancer came back as P2. A pose lying inside another (80% of its box) and clearly shorter (under 80% of its height) is now the same person: after 0.3 s the extra slot is released and the whole body keeps the slot and the game slot. With stereo, a gap of more than 0.5 m in depth means a second person behind. The probe also no longer reads such a pose as a second dancer, so the solo path is not left for it.
- **Silhouette:** in elastic 4P the whole-picture search, which runs while a lone dancer is being lost or found again (on the floor, for instance), had no neural silhouette. At exactly those moments the dancer's silhouette turned into the anatomical figure. The search now always asks for the neural mask. It comes out of the same landmark network, so it costs nothing measurable: 41 ms with it against 44 ms without, in a 4P search with one dancer. With 3+ dancers tracked the silhouette stays anatomical, as before.
- **Bones kept on the floor:** the 1P "different dancer" check reset the learned bones when torso or shoulders changed by 22% for 1 s. A crouch shrinks the torso by more than that, and on 2026-12-25 the check fired while the dancer was on the floor. It now only counts upright frames: spine within about 20° of vertical, and visible knees at least 25 cm below the hips.

### Calm moves no longer look intense (forearm depth tremor)
- **Stereo no longer lets the tremor through:** on the PS Camera the estimator received, as the depth noise of each arm joint, how well the offset between stereo and the network depth was known (about 1 cm). The depth it was fed is the network depth plus that offset, so the network's tremor went through, and the learned depth doubt was overridden. On 2026-12-25, in calm moves, wrist depth still moved faster than the wrist did across the picture (0.37 against 0.26 m/s). The frame's own depth noise is now added back. A still stereo-tracked wrist moves at less than 65% of the earlier speed, and a 0.3 s forward reach still reaches 90% in 0.27 s.
- In a 4P PS Camera session the wrist depth trembled 2.4–3x more than its x/y, while the shoulders stayed normal. The filter learned camera noise from x/y only, so this tremor reached the game as motion. In the calmest moves 68% of the wrist speed was depth back-and-forth, and Just Sweat counted it as intense dancing.
- `UnifiedSkeletonEstimator` now learns each joint's depth noise against that joint's own x/y noise, and widens its depth uncertainty by up to 5x (`z_noise_scale`). The extra doubt fades as the joint moves across the picture (half of it at 0.5 m/s), because a real reach moves it in x/y too.
- Synthetic test: the false speed of a still wrist dropped from 0.36 to 0.19 m/s. A 0.3 s forward reach reaches 90% of its depth in 253 ms (207 ms before).
- On the PS Camera the elbow and wrist depth also comes from stereo, and a stereo reading overrides that depth doubt. The fusion trusted every reading as if it were a sharp match (about 3 cm at 2 m). A blurred, swinging wrist mismatches by 2–3 px, which at 2 m is a 15–20 cm jump, and those jumps reached the game.
  - `SkeletonCalibrator` now measures each joint's real reading noise from the third difference of its torso-relative readings, and scales the reading variance by the excess over `stereo_sigma`, up to 100x (`limb_scatter`).
  - Synthetic test with 7 cm stereo noise: the wrist depth back-and-forth dropped by 35%, and the estimator is told the depth is unsure. Sharp readings keep full trust, and a consistent 30 cm reach is still followed.

### No more tracking freezes when extra MediaPipe models are created
- The app builds extra MediaPipe models when it first needs them: the crops for 2P–4P, the 2P lanes, the relay workers, the second-player probe, and the main model when the low-FPS mode switches. Each build used to run on the tracking thread and froze tracking for 0.4–1.6 s. In 4P the first crop (for example a second pose showing up while the dancer crouches) froze it for about 3.5 s in total. The dancer then dropped out of the game. Both tracking losses in the 2026-12-24 sessions (16:43:47 and 20:05:09) started with this freeze.
- These models are now built on a background thread (`background_warmup` in `MediaPipePoseBackend`, on through `create_pose_backend`). Tracking keeps running on the paths already available: the whole-picture search instead of crops, synchronous inference instead of the relay, and the old low-FPS model until the new one is ready. In 2P–4P the crops and the probe start building as soon as the backend is created.
- Measured with a 30 Hz loop in 4P: the longest tracking pause dropped from 3.5 s to 89 ms.
- A failed build is retried after 10 s. `background_model_warmup: false` in the config brings back the old behaviour.

### New WebApp in its own `webapp/` package
- The new Phone WebApp (Legacy Lab) moved out of `sensor/` and `assets/` into the root package `webapp/`:
  - `webapp/server.py` (was `sensor/phone_webapp.py`)
  - `webapp/legacylab_bridge.py` (was `sensor/legacylab_bridge.py`)
  - `webapp/static/phone_webapp.html` and `webapp/static/skalitz_js/`
- `sensor/` never imports it (checked by the suite). The packaged app ships `webapp/static/` as data.
- Same behaviour; only paths and imports changed.

### Skalitz JS (Lite): the Skalitz Engine on the phone (new WebApp)
- **New module `webapp/static/skalitz_js/`:** a JavaScript port of the core of the Skalitz Engine (`UnifiedSkeletonEstimator`) for the 33 BlazePose points. It refines the camera pose on the phone before it goes to the PC and the game:
  - Kalman filter with 3 motion models, each point weighted by its visibility, with camera noise learned on the fly;
  - one-frame glitches ignored, a real move confirmed on the next frame;
  - a hidden arm rides along with the torso turn;
  - latency prediction (capture to game, up to 60 ms, only for a clearly real speed);
  - learned bone lengths (median of 90 good samples, then locked) applied to the pose;
  - elbow range, torso volume, frontal punch depth and knee direction;
  - left/right swaps of an arm or leg undone.
- **Cost:** about 30 us per frame (measured in Node).
- **Camera loop:** it now uses `requestVideoFrameCallback` (one call per camera frame, with its capture time) and reuses its buffers.
- **Left out (too heavy or not applicable on the phone):** silhouette, stereo, multi-player and the 25-joint conversion.
- **PC side:**
  - A pose already refined (`sk: 1`) skips the PC's One-Euro filter, and older pages still go through it.
  - `webapp_skalitz_js` (default true) turns the engine on or off.
  - `webapp_pose_record` (default false) writes the pose points (no image) to `logs/webapp_pose_*.jsonl`, for tuning with a real phone.

### Each player keeps one game slot; a lone player is P1
- **The bug:** the game knows a body by its slot (the DLL gives slot N the TrackingId 1001 + N). When the app moved a dancer from one of its slots to another, the game saw one body leave and a new one arrive, and the dancer blinked out. A dancer alone could also play the whole song as P2 with P1 empty.
- **The fix (`SkalitzTracker._to_game_slots`):** the app now keeps each in-game player in one game slot while it moves them between its own slots. The first player into an empty game gets P1, and the slot handover keeps the game slot too. A player who is lost is still sent, frozen, for 0.8 s (`GAME_HOLD_S`), which rides through a crouch, a spin or a short loss.

### A second pose on one dancer no longer takes a slot
- When MediaPipe puts two poses on one person and they sit in two slots for 0.3 s, the extra slot is released (`_release_duplicate_slots`). The slot with the live pose stays; with two live poses, the one in the game, else the older one.

### Zoomed-out picture for a dancer too close to the camera (off by default, for testing)
- In the 1P relay, with `close_dancer_padding: true`, a dancer taller than 1.15 of the picture for 3 frames makes MediaPipe get the picture shrunk inside a 25% grey border, so the head and feet are back in view; the points are mapped back to the frame, unmirrored. It stays on at least 1 s (each switch rescales the picture and MediaPipe must find the dancer again), turns off below 0.95 and stays on 1.5 s after a loss.
- **Why it is off:** on a synthetic clip made from a low-resolution photo, the gain changed from run to run (at 1.6 of the picture: from 55% to 100% in one run, from 100% to 60% in another), and in one real session P1 was lost right after it turned on. It needs a test on the real camera first.

### A released duplicate hands the player's place to the live copy
- When the duplicate-pose release frees the in-game slot because the copy holds the live pose, the copy now takes the place and the game slot at once. Before, it depended on the position handover, which fails when the frozen slot has drifted away from the dancer: the game got a frozen body for about 0.9 s.

### You are no longer dropped from the game when you crouch
- **The bug:** a second pose of one dancer sat on them in another slot. When they crouched, their own pose froze where it was and was lost, while the second pose followed them down. The slot handover only accepted a pose within 1.5 shoulder widths of where the lost pose froze, so the dancer was out of the game until they danced in again (8.6 s in the session where this happened).
- **The fix:** a pose kept out of the game that sat on an in-game player within the last 1 s (`ADMIT_SHADOW_S`) inherits the place when that player is lost, wherever it is now. A watcher who never stood on the player still has to dance.

### Coach-select face crop centred again when you play in P2-P4
- **The bug:** the game centres the face crop on the first slot in the game, but the app sent the face position only from P1. A dancer playing alone in P2 (P1 empty) got no face point, so the game fell back to its default projection and the crop sat above and to the right of the face.
- **The fix (`skalitz/engine/async_pipeline.py`):** both publish paths now take the face position from the first slot set in the game's tracked mask, the same slot the DLL anchors on. No DLL change.

### Prediction compensates the whole latency again
- `kinect_target_latency_ms` now defaults to **0**, so the prediction compensates the whole end-to-end delay instead of only the part above 30 ms. The 30 frames/s tracking cap stays.

### Silhouette no longer blinks when the app moves you to another slot
- **The bug:** in a session with one dancer, the app sometimes saw them as several poses at once, mostly while they stood very close to the camera, or lost them in P1 and found them again in P2. The game-admission safeguard treated the new slot as a newcomer and kept them out until they danced again. The body and silhouette disappeared from the game for 1.9 s, 5.6 s and 3 s in the middle of a song.
- **The fix:** a player lost from their slot and found within 3 s at the same place (0.12 of the picture, or 1.5 shoulder widths) keeps playing at once. This also covers a second pose that sat on them and takes over. A watcher standing elsewhere still does not inherit the place.

### Tracking locked at a steady 30 frames/s
- **What it does:** `tracking_fps_cap` (default 30) sets the tracking rate. The PS4 Camera still captures at 60, so stereo and exposure are unchanged, and the pose loop takes every second frame on an even grid. The game gets a steady rate instead of 30-60 depending on how many dancers are in view.
- **No added wait:** a pose finished while a frame is skipped is published at once. A loop slower than 30 is never held back.
- **Measured** in the pipeline benchmark, on a busy PC:
  - 1P: exactly 30 every second (before: 51-60). About 27 inferences/s instead of 45, and app CPU 135-290% instead of 440-470%.
  - 4P: 30 every second once all four were in (uncapped: 20-46).
  - Webcam (already 30) is unchanged.
- **To turn it off:** `0` tracks every camera frame.

### Two players far from the camera, or close together, stay tracked
- **2P crops are split between the dancers:**
  - The problem: each dancer's crop is padded by half their body width on each side. With two dancers a normal distance apart (arms out), the crops overlapped past the 0.24 limit, so the frame went to the full-picture search.
  - That search is slow: 13-18 frames/s in the harness, against 22-43 with crops. It also misses dancers far from the camera: MediaPipe found nobody under ~40% of a 1280x800 frame's height.
  - Now each crop is cut at the line between the two dancers, never into the dancer's own landmarks, and the crossover limit is the 3P/4P one (0.45). When the dancers' hands overlap, the boxes are kept as they were and the overlap limit decides.
  - Real pipeline benchmark on the PS Camera (sample photo, with the safeguard against people who are not dancing turned off):
    - 2P: 37 frames/s (before: 27).
    - 3P: 37 frames/s, 24.5 poses/s for each player.
    - 4P: 28 frames/s, 14 poses/s for each player, all 4 tracked the whole time.
  - Webcam 2P, dancers apart: 24-29 frames/s (before: 17-19).
  - A first version refused to split when the dancers' hands overlapped, which lost the 4P acquisition in that benchmark. It was corrected before release.
- **A newcomer joins through crops:**
  - When the probe confirms a newcomer (1->2, or 2->3/4), the next frames run one crop per followed dancer plus one for the newcomer.
  - Before, that took the full-picture search. With a second dancer far back (35% of the picture's height), the PS Camera harness lost both dancers. Now both stay tracked, through the pipelined 2P crops.
  - A newcomer joins in 0.2-0.5 s.
- **Unchanged:**
  - Dancers touching each other still go to the full-picture search.
  - People under ~30% of the picture's height are not found at all (about 4.5 m or more from the PS Camera).
  - The six engine replays are byte-identical.

### Webcam stuck at 1 FPS reopens itself
- **The bug:** sometimes Media Foundation gave no first frame, and the DirectShow fallback then ran at ~1 FPS for the whole session. Re-applying auto exposure every 8 s did not help, and the player was not detected.
- **The fix:** when an exposure reset does not bring the frame rate back, the webcam is closed and reopened from scratch, through Media Foundation first. Opened again in a fresh process, the same webcam gave 29 FPS on both backends.

### Watchers and passers-by stay out of the game
- **Only people dancing become players (2P-4P):** the first dancer into an empty game plays at once. Anyone else is tracked, but their body, tracked bit and silhouette stay out of the game until they dance. To join, they must:
  - be in view for 1.5 s;
  - move their wrists relative to their own shoulders (3.2 body units over 3 s, sampled every 0.4 s, ignoring 0.3 units of jitter per sample);
  - stand in place (at most 1.5 body units of drift over 1 s), so people walking past never qualify;
  - on the PlayStation Camera, stand within 1.2 m (stereo depth) of a dancer already playing.
- **Who leaves:** a player who stands still for 8 s while another dances leaves the game until they dance again. Someone kept out (watching, filming) does not take over when the player leaves: they too must dance.
- **Measured:**
  - The replayed 2P dancer, a slow dance with the arms opening and closing about once a second, joins 2.2 s after appearing (before, at once). The slow dance scores 4.0-5.6.
  - Still people from the sample photo never joined in 15 s, with 2 or 3 in view: they score up to 1.6, and up to 2.5 on the 3P/4P Lite crops.
  - 1P is unchanged: the five 1P replays are byte-identical.
- **Preview:** people kept out are not drawn in the preview. `game_admission_enabled: false` turns it off.

### 4P on the PlayStation Camera, 1P/2P selector back for the webcam
- **The PlayStation 4 Camera tracks up to 4 dancers by default**, and the path follows how many are in view. With 0-1 dancers it takes the 1P relay; with 2, the 2P parallel crops on Full detectors; from 3 on, the 3P/4P crop scheduler with the anatomical silhouette.
  - **Joining:** with 2 or 3 in view, the probe paints the followed dancers grey and looks for one more. Its own detection is added to the next frames' candidates, because the 4-pose whole-picture search usually misses a third person standing beside the others.
  - **Duplicates:** a pose put on an empty slot while it stands on a tracked dancer goes back to that dancer, so one person no longer takes two slots.
  - **Measured on this PC with Legacy Lab playing:** 1 dancer 42-44 poses/s in both 2P and 4P; 2 dancers 30 against 29 poses/s for the old 2P; 3P 24.5 frames/s (16 poses/s each); 4P 25 frames/s (12.5 each).
  - **Simulated with copies of the sample photo:** 1 → 2 → 3 → 2 → 1 dancers, each newcomer found in 0.4-0.8 s, and back to the 1P relay at the end.
  - **Not verified:** a fourth dancer joining (four copies of the sample photo do not fit side by side without overlapping).
  - **Limit:** a newcomer standing more than half inside a neighbour's column (arms included) is found only once they step apart.
- **Webcam Players selector (1P / 2P)** is back in the Tracking tab, shown only while the webcam is selected (`webcam_players`, default 1). The Phone Camera stays 1P.

### Idle mode and fair 3P/4P crops
- **Idle mode when the room is empty:** with nobody in front of the camera, the engine ran the full-picture person search on every frame (on the PlayStation Camera, 2.6 cores with the game playing songs). Six seconds after the last tracked dancer, and while a 64 px thumbnail of the picture does not change, the search now runs 4 times a second; any change since the last search runs it on that very frame, so someone walking in is found at once. The 6 s wait is longer than the warm re-acquisition window, so a dancer lost for a moment is still searched for on every frame. Measured with Legacy Lab playing: 2.6 → 0.6 cores with the room empty. Frames without a search still reach the game as an empty room. `idle_mode_enabled: false` turns it off; `TRACK-PATH` shows `idle=searches/frames`.
- **3P/4P crops shared fairly:** the 3P/4P scheduler used fixed pairs and sent a pair to the full-picture search whenever its two crops touched (IoU > 0.28). With two players standing close, their pair failed 84 % of the time: they got 10-12 poses/s while the third got 17-22, plus 7-10 full-picture searches per second. Each tracked player now earns 2/n of a crop per frame and the two with the most credit are inferred, so all get the same rate and none waits more than 2 frames; only a real crossover (crops with IoU > 0.45) takes the full-picture search. With the game playing, 3P went from 26-33 to 35-40 frames/s with 23-27 poses/s for each player; 4P is unchanged. The measurements, including why a smaller crop does not help (MediaPipe always works at 256x256), are in `docs/ESTUDO_4P_PSCAM.md`.

### Native 25-joint Kinect v2 skeleton
- **The engine works on the 25 Kinect v2 joints end to end:** Legacy 2018 and Legacy Lab both read Kinect v2, but the engine still carried a 20-joint Kinect v1 skeleton and expanded it to 25 only when writing `JDB2`. Every stage (filters, arm guards, calibrator, skeleton estimator, body cache, coasting, overlay, Skalitz Studio, telemetry) now uses the Kinect v2 `JointType` order: `SpineShoulder` is joint 20 (index 2 was the v1 shoulder centre), `Neck` is joint 2 and the hand tips and thumbs are 21-24. `Neck`, `HandTip` and `Thumb` ride along as estimates and are rebuilt from their parents at the end of each frame (`refresh_derived_joints`), so the values sent to the game are the same as before: a deterministic replay of six scenarios (webcam, PlayStation Camera 1P/2P with stereo, the older filter chain, Small Space Assist, 60 fps) gives byte-identical `JDB2` bodies.
- **Kinect v1 pose channels removed:** `Local\LegacyWebcamKinectPose` (`JDP1`, 344 B) and `Local\LegacyWebcamKinectPoseV2` (`JDP2`, 664 B) were written on every frame but no DLL read them. `KinectBridge` now writes `JDB2`, `JMI1`/`JMI2` and `JXC1`; `body25_from_joints` replaces `expand_joints20_to_body25`. `tools/Legacy20*.dll` and `tools/LegacyMove*.dll` are unchanged.
- **Silhouette child exits quietly** when the app closed before it started, instead of printing a `FileNotFoundError` traceback.

### Player count follows the camera
- **No more 1P/2P selector:** the PlayStation 4 Camera always tracks up to 2 dancers and the webcam and Phone Camera track 1 (`players_for_camera_mode`). The saved `max_players` setting is no longer used. The 2-player tip in the Tracking tab shows only while the PlayStation Camera is selected.

### MediaPipe speed-ups
- **2P with one dancer is as fast as 1P:** while only one dancer is tracked on the PlayStation Camera, frames go through the 1-pose relay instead of the 2-pose search on the whole picture (about 125 ms per frame before, 69 ms now on an i5-1334U). A 2-pose probe on its own thread looks for a second dancer every 0.3 s and switches to the full 2P path when one joins. Live test with one dancer: 59 output frames/s and 99.9 % tracked, against 30 frames/s and 39 % with the old path. `solo_relay_2p_enabled: false` turns it off.
- **2 CPU threads per pose (MediaPipe 1.4+):** each MediaPipe call used one CPU thread; on CPUs with 8 or more threads it now uses 2 (`cpu_num_threads`), 68 → 37 ms per pose on an i5-1334U. The relay keeps 2 workers: 2 workers × 2 threads gave 72 poses/s, against 46 with one thread each. Eco Mode keeps 1 thread; `mediapipe_cpu_threads` (1–4) overrides it.
- **GPU works on Windows with MediaPipe 1.5:** the GPU setting used to fall back to the CPU on Windows; with MediaPipe 1.5 the main landmarker runs on the GPU (WebGPU, 18 ms per pose on Iris Xe, same result as the CPU). The relay and the 2P probe stay on the CPU.
- **2P no longer gets stuck on the slow path with one dancer:** a slot counted as a dancer while it only held an old pose (coasting) or an identity lock, so a dancer re-found in the second slot looked like two dancers and the PlayStation Camera stayed on the full 2P path for the whole song (in game: 36 poses and silhouette frames per second instead of ~60). The fast path now leaves only when both slots had a real detection in the last 0.3 s, or the probe sees a second dancer. Every 15 s a `TRACK-PATH` line in `session.log` says which path the frames took, why, and each slot's state.
- **2P with two dancers is pipelined:** with both dancers tracked and apart, the PlayStation Camera's 2P path waited for both crops of a frame, finished that frame, and only then started the next. Now the two crops of frame N+1 infer while frame N is finished, on their own set of per-player landmarkers (one set per relay worker, threads `MP2PLane1..`), the way the 1-dancer relay already worked. Measured with two dancers on an i5-1334U: 9-11 → 16-18 frames/s idle, 14 → 20 under CPU load. Crossovers, acquisition and a missed crop still take the synchronous path. `TRACK-PATH` counts these frames as `duo=`. `pipelined_2p_enabled: false` turns it off.
- **Silhouettes built in a child process:** the "accurate" silhouette (~3 ms of Python per player) shared the GIL with the pose thread. It now runs in a spawned child process (`skalitz/engine/silhouette_process.py`, process `LegacySilhouette`) that gets each player's 320x240 probability map through shared memory and runs the same mask code, with identical output. With two players at 30 Hz the work after MediaPipe went from 13.3-14.0 ms to 10.8-12.2 ms per frame. While the child starts, if it does not answer within 0.5 s or if it dies, the silhouette is built in the app as before. `TRACK-PATH` shows `sil_proc=ready`; `silhouette_process_enabled: false` turns it off. `main.py` calls `multiprocessing.freeze_support()` so the packaged app can start the child.
- **Cheaper second-dancer probe:** the 2P probe ran a 2-pose search on the whole picture every 0.3 s while one dancer was followed (about 80 ms of CPU each). It now paints the followed dancer's column grey and runs a 1-pose search on the copy, so whoever it finds is someone else (33 ms alone, 46 ms with a second dancer, who is still found). It runs only if a 64 px thumbnail outside that column changed since the last probe, while a hit waits for its confirmation, or at least every 2 s, and not at all while nobody is followed. `TRACK-PATH` reports `probes=run/due`.
- **Leaner post-processing, same results:** the work after MediaPipe went from 10.5-11.0 to 8.9-9.1 ms per frame with one dancer and from 25.0 to 20.6-21.9 ms with two (PlayStation Camera stereo on, three alternating runs). Stereo joints measure patch contrast with `cv2.meanStdDev` instead of NumPy's `std` and first search only ±16 px around each joint's disparity from the last 0.12 s, going back to the whole band when that peak is weak or on the band's edge (6.3 → 4.3 ms per call, depth within 0.1 mm of the old search). The identity features and the calibrator clamp single numbers without `np.clip` (identity similarity 0.10 → 0.02 ms).
- **3P/4P always use the geometric silhouette:** `auto_geometric_3p4p` did not apply when `segmentation_mode` was `accurate`, so 3P/4P built a neural silhouette per player (~3.4-5.5 ms of Python each, against ~0.6 ms for the anatomical one). The measurements and the 4P plan are in `docs/ESTUDO_4P_PSCAM.md`.
- **Steadier in-game silhouette:** in game, the silhouette and the pose had fallen to about 31 per second because each silhouette took ~22 ms. Three changes:
  - The silhouette and camera image for the game are built on an even 30 Hz grid (the Kinect v2 body index rate, `ipc_silhouette_hz`, default `30`; `0` = after every pose) instead of after every pose, so they stop competing with the pose thread for Python time and each game tick gets a fresh silhouette. Every paced frame carries the camera image.
  - The silhouette writer thread is no longer pinned to the upper efficiency cores of hybrid CPUs.
  - The GPU camera assist no longer starts when its benchmark measured the GPU slower than the CPU (on Iris Xe: 1.17 ms vs 0.80 ms); an integrated GPU also draws the game.
- **The in-game silhouette no longer pans or zooms:** to fit the PlayStation Camera's 16:10 image into the Kinect v2 512:424 body index, the mask was cropped to a central window that slid after the dancer near an edge and widened when the body got wide (going to the floor, arms out), so the silhouette jumped as if the camera had moved. The window is now fixed in the centre, like a real Kinect's field of view; body parts outside it leave the silhouette, while the skeleton still uses the whole image.
- **The camera image reaches the game at its full rate again:** the silhouette writer keeps only the newest frame, and when a frame carrying the camera image was replaced by a mask-only one before it was written, the image was lost while the 30 Hz cap had already counted it. In game the image arrived at about 16 frames per second. The newer frame now keeps the pending image.
- **2P stereo no longer falls back to mono when an arm is half hidden:** the PlayStation Camera's 2P mode passed `skip_non_arm_lk` to the occluded-arm rescue, which does not take it, so each such frame lost its stereo depth and the depth-gated silhouette.
- **Faster silhouette anchoring:** the components that touch the dancer's landmarks are now found in one lookup instead of one `np.unique` per landmark.
- **Fewer false second dancers in 2P:** the second-player probe must now see the other dancer in two probes in a row, and that body must be at least 60% as tall as the tallest one in view. In a 43-minute session it had switched to the slow 2P path 11 times with nobody else there, once for a partial body 22% of the image tall. The `TRACK-PATH` line also reports how long each relay frame waited for MediaPipe and how long the work after it took (`relay_wait`, `post`), plus silhouette writes, drops, the wait before the writer picks a frame up and its write time (`img_writes`, `img_dropped`, `img_lag`, `img_job`).
- **Fixed inference width:** "auto" quality always feeds MediaPipe 480 px. The adaptive 640 → 320 px ladder is gone: MediaPipe resizes its input to 224/256 px itself, so a smaller picture saved no time and only lost detail.

### macOS groundwork
- **Platform layer (`sensor/platform_support.py`):** one table says what each system has (`CAPABILITIES`), plus the data folder (`~/Library/Application Support/LegacyPSCam_Sensor` on macOS, `LEGACYPSCAM_DATA_DIR` to override) and Explorer/Finder opening. Windows behaves exactly as before.
- **IPC channels through one opener (`open_shared_channel`):** named `Local\` mappings on Windows as before; on macOS, files of the same size and layout in `ipc/` (the macOS test kit's `filemap` format).
- **Runs on macOS without the Windows-only parts:** the Just Dance hook stays inert and says why, DualShock 4 and PS4 Camera report nothing found, one-instance lock via `flock`, the webcam opens through AVFoundation only (OpenCV's FFmpeg fallback crashed the process when camera access was refused), camera names come from `system_profiler`, MediaPipe uses the Metal GPU delegate by default (`macos_gpu_delegate`), and tracking runs without the preview window with a **STOP TRACKING** button. The in-app updater sends macOS users to the release page.
- **CI and release:** a macOS (Apple Silicon) CI job runs the whole suite and builds `LegacyPSCam.app`; the release workflow builds `LegacyPSCam-macOS-arm64.zip` and attaches it only when the repository variable `PUBLISH_MACOS` is `true`. Windows-only tests are marked `@windows_only`, and `tests/test_platform_support.py` checks the macOS paths on any system.
- **Not yet:** the game does not receive the data on macOS; that needs the Wine-side bridge of `tools/macos_test_kit/`, not yet tried on a Mac.

## v0.15.1 (Alpha)

### Not in this release: guided Play Space Calibration
- **Off until it is finished (`skalitz/kinematics/play_space_calibrator.py`):** the Skalitz Tuner work on `main` (Calibration tab with the 0–100 Play Space Score, the 4-step Play Space Calibration wizard and the engine using the saved profile) ships switched off with `PLAY_SPACE_CALIBRATION_ENABLED = False`. The tab is hidden, the wizard cannot open, and the engine ignores profiles saved by the wizard (baseline distance, back wall, lateral center and width); the passive room memory from 0.15.0 (camera pitch and floor height) still applies. Developers turn it on with `LEGACYPSCAM_DEV_PLAY_SPACE=1`.

### Skalitz Engine
- **Phase-lead against the Kinect v2 timing (`skalitz/engine/player_slot.py`, `skalitz/kinematics/skeleton_estimator.py`):** the estimated end-to-end latency now includes half a frame of exposure, and only the part above the game's native ~30 ms window is compensated (`kinect_target_latency_ms`, default 30).
- **Three arm and hand corrections (`skalitz/kinematics/arm_guards.py`, `skalitz/kinematics/durango_body25.py`, `skalitz/kinematics/skeleton_estimator.py`):** wrists keep their side through crossed arms (Cross-Arm X continuity), forward punches get their depth back (Z-Thrust), and hand orientations are blended smoothly (quaternion SLERP) with forearm twist limited to ±85°.

### Capture & IPC
- **Lighter image channel (`sensor/tracking_session.py`, `sensor/ps4_backend/frame_streamer.py`, `skalitz/overlay.py`):** the 640x480 BGRA frame for the game's HUD is written at most 30 times per second (`ipc_bgra_fps_cap`; 12 in Eco Mode), while the player mask keeps every frame; the PS4 Camera streamer, mask compositor and overlay reuse buffers instead of copying each frame.
- **Stage Focus leftovers removed (`skalitz/engine/tracker.py`, `sensor/config_manager.py`):** its remaining telemetry and old config keys are gone.

### Tracking quality cards
- **Only Balanced keeps a badge (`ui/theme.py`):** the Performance and High cards on the Tracking page no longer show the "LIGHTWEIGHT" and "MAX DETAIL" badges; Balanced still shows "RECOMMENDED".

### Anti-Motion-Blur removed
- **Webcams always use auto-exposure (`ui/pages/video_page.py`, `ui/mixins/camera_handlers.py`, `sensor/config_manager.py`, `sensor/tracking_session.py`, `ui/controllers/camera_controller.py`, `ui/play_space_wizard.py`):** the Anti-Motion-Blur toggle is gone from the Video page, and webcams and Phone Camera are never opened with a locked fast shutter. `anti_motion_blur_enabled` and `shutter_exposure_ev` are dropped from older `config.json` files when they load. `LatestFrameCamera` still accepts `anti_motion_blur=True`, now off by default. The PS4 Camera keeps its own fast-shutter setup, which never read this setting.

### Slow PCs (1P)
Checked against a session log from a 2-core / 4-thread laptop with 4 GB of RAM: with Legacy Lab open, MediaPipe went from 47 to 126 ms per frame (about 7 poses/s). Tracking was lost 23 times for 111 s in 11 minutes; almost every loss lasted 3–27 s while the dancer was being found again. Several came right after the dancer had been close to the camera or at the side of the picture.
- **Keep following at a low pose rate (`pose_backends/mediapipe/backend.py`, `skalitz/engine/tracker.py`):** below 15 poses/s for 3 s, or from the start in Eco Mode, the 1P landmarker accepts presence 0.38 and tracking 0.30 instead of 0.50+. It keeps the pose it is following through the bigger jumps between frames instead of dropping it and searching the whole picture; finding a new person keeps the usual threshold. Back to normal above 22 poses/s for 10 s, at most one switch every 20 s; only the main landmarker is rebuilt. Off with `low_fps_tracking_assist: false`.
- **Warm re-acquisition (`skalitz/engine/tracker.py`):** for 6 s after a loss, a pose whose shoulders appear near where the dancer was lost is judged by the tracking gate instead of the strict empty-room one. That gate refused a dancer close to the camera with the legs out of the picture (`score=3.58<4.60`). Anywhere else the strict gate still applies (`warm_reacquire_enabled`). The session summary logs `warm_reacquires` and `low_fps_tracking`.
- **Performance preset turns Eco Mode on (`ui/theme.py`, `ui/mixins/tracking_handlers.py`, `ui/gui_qt.py`):** choosing Performance switches on Low-End PC / Eco Mode (Lite AI 256p); turning Eco Mode off while on Performance makes the preset Custom. The other presets leave Eco Mode as it was.

### Background Mode starts faster
- **Tray icon first (`ui/__init__.py`, `ui/tray.py`, `ui/gui_qt.py`):** with Background Mode on, the tray icon now appears as soon as Qt starts, as "Starting..." with the menu disabled. Before, it appeared only after every page of the hidden window had been built: measured here, 2–5.5 s after Qt started depending on load, and about 3 times longer on a slow PC. The window takes over the same icon when it is ready.

### macOS test kit
- **`tools/macos_test_kit/` (outside the app and the build):** step-by-step tests for someone with a Mac to find out whether the app can drive the Legacy Lab for Mac (a Wine wrapper) the same way it drives the Windows game. It runs the original `sensor/kinect_emulator.py` injection inside the game's own Wine with a portable Windows Python. It bridges the shared-memory channels from macOS into Wine, either through files mapped on both sides (`filemap`) or over TCP on localhost (`relay`, PS Move feedback included), and checks them the way the DLL reads them (`probe`). Then it sends a synthetic dancer and real webcam tracking (MediaPipe + Skalitz + `KinectBridge`) to the game; the PS4 Camera probe (firmware, descriptors, LED via libusb) is optional. The README asks the tester's AI agent to keep trying alternatives and to write a full report (`REPORT_TEMPLATE.md`). The bridge, the synthetic dancer, the webcam path and relay reconnection were tested on Windows under a test IPC namespace; nothing has run on macOS yet.

### Single instance
- **Two copies are explicitly forbidden (`sensor/single_instance.py`, `main.py`):** they would fight over the PS4 Camera / webcam, the DualShock 4, the phone server ports, the shared-memory channels and the Just Dance hook. The first copy holds a named mutex; a second one (GUI or `--start`) shows "Legacy PSCam Sensor is already running", brings the open copy to the front (even from the tray) and exits, without touching the running copy's `session.log`. The lock is retried for 3 s so the auto-updater relaunch is not refused.

### Background Mode (replaces Insta-Open)
- **Waits in the system tray and wakes when Just Dance opens (`ui/tray.py`, `ui/mixins/tracking_handlers.py`, `ui/gui_qt.py`):** Settings → General → *Background Mode (System Tray)* (`background_mode_enabled`, off by default) replaces Insta-Open completely; a saved `insta_open_enabled` choice is carried over once and the old key is dropped. The app starts with no window, only a tray icon ("Legacy PSCam — Idle"). When the Kinect emulator hooks Just Dance it starts tracking with the last PS4 Camera, webcam or DS4, waiting up to 30 s for the device (PS4 Camera firmware upload and USB re-enumeration included); when the game closes the session stops and the app goes back to Idle. No preview or status window opens while you play; problems are shown as tray notifications, never as the menu. Phone Camera / Phone Controller only get a tray notice, since they need the menu to pair. The tray menu has Open, Stop Tracking and Quit (tracking from the tray starts only with Just Dance); the window's X hides it to the tray. While idle the PS4 Camera gets its firmware but stays closed (LED off), and MediaPipe is preloaded with one warm-up inference so a wake costs no model load.
- **Idle really is off (`ui/controllers/camera_controller.py`, `ui/mixins/tracking_handlers.py`):** with Background Mode on, camera pre-warming is refused everywhere (mode switch, tab change, PS4 Camera ready, resolution/orientation/anti-blur changes), so no camera opens until Just Dance wakes tracking, not even while the menu is open. Hiding the window to the tray, and the end of a background session, close any pre-warmed or staged camera (PS4 Camera LED off), drop the DualShock 4 link and pause the menu's 150 ms device readout. Before, a camera warmed by the menu kept streaming at 60 FPS in the tray (~94% of a core measured).
- **Cheaper Just Dance watch (`sensor/kinect_emulator.py`):** the 10 Hz game scan took a full Toolhelp32 snapshot every tick (~11.6 ms of CPU, ~12% of a core around the clock). It now lists PIDs (~0.3 ms) and names only new ones, with a full snapshot every 5 s. Measured idle of the whole app hidden in the tray: ~0.6% of a core.
- **Tray menu readable in Windows dark mode (`ui/tray.py`):** the menu now has its own colors (black text on white); before, it could show white text on a white menu.
- **Headless tracking sessions (`sensor/tracking_session.py`, `ui/controllers/`):** `run_tracking_session(..., headless=True)` (and the DS4 session) run with no OpenCV window: the game still gets the body, the silhouette and the PS Move state, preview work is skipped, and the session ends through `stop_event`.

### PS4 Camera front LED
- **The LED now lights while the app uses the camera (`sensor/ps4_backend/usb_device.py`):** it turns on when the PS4 Camera opens and off when it is stopped or closed, including automatic reconnects. It is OV580 register `0x2706` written over the vendor register channel `0xa4` (found in the bigboss-ps3dev/PS4EYECam driver, with the payload layout PSCam4Win uses for the microphone). Checked on a CUH-ZEY2 with the final firmware: the LED followed start/stop and the stream stayed at about 60 FPS (484 frames in 8 s). If the camera refuses the write, the video is unaffected.

### Tracking continuity (1P)
Checked against the 2026-12-21 dance session log (51.7 min): while dancing (shoulders more than 1.5 m from the camera) tracking dropped twice, 0.2 s in all; 111 of the 114 drops (155 s) happened about 1 m from the camera between songs.
- **Longer bridge for blinks mid-frame (`skalitz/vision/person_lock.py`):** when detection stops while the torso is well inside the picture (more than 12% from the sides), the skeleton is now carried for up to 650 ms instead of 250-380 ms, since the dancer cannot have left the picture that fast. At the side edges the old budget stays, so a player walking out still disappears promptly. The two drops while dancing were 60 and 150 ms past the old budget. New setting `inertial_coasting_inframe_max_ms`. The 2P/3P/4P budgets are unchanged.
- **The whole picture is searched again after a drop (`skalitz/engine/tracker.py`):** in 1P the area far outside the dancer's last position is dimmed to a quarter before MediaPipe, to ignore people at the sides. That dimming kept running after tracking had dropped, so a dancer who had moved sideways (for example to the PC) was looked for in a dark area. It now applies only while the pose is live. In a synthetic test the side edges reached MediaPipe at 25% brightness after a drop before the fix and at 100% after. This is not shown to be the cause of yesterday's drops near the camera.
- **Half body was already handled:** on webcam frames cut to show only the top 75%, 55% and 40% of the body, MediaPipe still found the pose in 100% of the frames and all passed the plausibility gate, so no separate half-body mode was added.
- **Telemetry names the missing joints (`sensor/session_logger.py`, `skalitz/engine/async_pipeline.py`):** `session_telemetry.csv` gets two columns at the end: `coasting` (1 while the skeleton is being carried through a miss) and `missing_joints` (the joints at or below confidence 0.3, such as `HandLeft|FootRight`).

## v0.15.0 (Alpha)

### Release Highlights
- **PlayStation 4 Camera Stereo Calibration & Stabilization:** fixed stereo eye geometric order (`geometric_stereo_eye`), left-edge SGBM coverage (`_sgbm_full_width`), CUH-ZEY2 optical calibration (`f = 815 px`, `B = 80.4 mm`), horizontal texture gate (`Sobel_x` + `boxFilter`) with motion-aware temporal depth EMA to suppress floating wall/mirror points, and stabilized room-depth tracking.
- **Webcam Startup & Auto-Exposure Fixes:** fixed backend name ordering before auto-exposure negotiation (`MSMF = 1.0`, `DSHOW = 0.75`) so `MSMF -> DSHOW` fallback never stalls UVC drivers at ~1 FPS, reset pre-warm startup timers on `activate_live()`, added mid-session dynamic auto-shutter monitoring (`_monitor_exposure`) and Auto-FOV lateral scaling.
- **Low-End PC / Eco Mode & Retro Fast Silhouette:** added Eco Mode (Lite AI 256p, 12 Hz BGRA IPC, 10 FPS preview, automatic Low-Core Guard on `<= 4T` CPUs) and crisp pixelated retro rendering for Fast silhouette in the preview window.
- **UI Polish & Support:** aligned `SettingRow` hover highlight cleanly inside card borders, kept UI player selector focused on `1P / 2P`, hid the Anti-Motion-Blur toggle on PlayStation Camera (always running native Fast-Shutter 60 FPS ISP), simplified WebApp slot status to `Connected • Hz`, added PS4 Camera Driver Manager in Settings → General, and added **Buy me a coffee!** Ko-fi links in the footer, Settings → About, and `.github/FUNDING.yml`.

### Skalitz Studio (development tool)
- **New local viewer `tools/skalitz_studio.py`**, opened by `SkalitzStudio.exe` in the project root: RGB with the tracker skeleton and joint depth, the stereo depth heatmap with click-to-measure, a top-down room radar and stereo/kinematics telemetry. It uses the app's stereo calibration (f·B 65.53, d0 0), reads the app settings without saving them, never writes to the game's shared memory and is not part of the app build.
- **Tabs and a 3D scene:** the views now sit in tabs (click or keys 1-6) next to the overview grid. The new 3D tab shows the stereo point cloud in the camera colours, the skeleton, the floor and the camera, and turns with the mouse (drag to rotate, right-drag to pan, wheel to zoom). It keeps what it has already seen of the room where the current frame has no depth. Snapshots also save the view and a `.ply` point cloud.
- **Black-and-white room, highlighted person:** the 3D room is drawn in grey (camera brightness dimmed with distance). The tracked person is the only coloured part (blue, larger points), cut from the tracker silhouette and kept near the body's depth so it does not spill onto the wall, and is left out of the room memory so it leaves no trail.
- **New interface and a real launcher:** a PySide6 window laid out after Kinect Studio 2.0 (MONITOR and LOG tabs, connection and stream panel, live telemetry, 2D view with zoom and click-to-measure, 3D view, room radar, freeze/snapshot/recalibrate/rotate). The camera and tracker run on a worker thread, so the window never stalls. `SkalitzStudio.exe` (a small C# launcher like `LPSSkalitz.exe`, built from `tools/skalitz_studio_launcher.cs`) replaces `Skalitz Studio.cmd` and opens it without a console. `--classic` keeps the OpenCV window.
- **Still walls:** the PS4 Camera now opens at its native 1280x800 a eye and depth is matched at 640x400 with stricter matches (block 9, uniqueness 18), running beside the tracker. Room pixels are averaged while they agree (tolerance grows with distance squared), and flat surfaces (walls, floor, ceiling) are found by RANSAC, refitted without random sampling so they hold still, and drawn exactly flat with small holes filled (`W` toggles). On 90 real frames of a still room, the wall behind the dancer went from 11.6 cm median / 55 cm worst-10% frame-to-frame movement to 0.3 / 4.5 cm.
- **Steadier room, black-and-white person:** edge pixels that blend the body with the wall are dropped, and each room pixel must agree over 4 frames before it is drawn, then is smoothed and replaced only when the room really changes. The person is now drawn near pure white over a mid-grey room, and the skeleton is grey instead of green.

### Small Space Assist
New optional mode (Tracking page, off by default) for dancing about 1.1-1.6 m from the camera. Figures below come from synthetic motion with a known true position, not from a real camera or game session.
- **Reach beyond the picture (`skalitz/kinematics/small_space.py`):** when the wrist or the whole arm leaves the image, it is completed with the dancer's own bone lengths instead of folding back to the shoulder. Wrist error (95th percentile) with arms raised `318 → 67 mm`; a hand hidden inside the image is left to the normal occlusion handling.
- **Steady legs:** legs cut by the bottom border no longer jump between detected and estimated (`207 → 1 mm` per frame while standing still), bend during squats, and cannot change the body scale until both were seen for 1.5 s.
- **Lateral boost:** up to `1.4x` away from the middle, unchanged near it (`small_space_lateral_boost`).
- **Also:** no Stage Focus crop, lower depth gain up close on cameras without stereo, static ghost filter always on, and a small notice in the preview when the dancer touches the border.

### Phone WebApp
Figures below come from synthetic motion and simulated sensor jitter, not from a real phone or game session.
- **Camera Tracking lag (`sensor/phone_webapp.py`):** fast moves were mistaken for glitches and slowed down. A suspicious jump is now held for one frame and accepted if the next reading confirms it. Punch towards the camera at 30 FPS: lag `112 → 12 ms`; speeds use the phone's capture time instead of Wi-Fi arrival time.
- **Hand Controller samples (`assets/webapp/phone_webapp.html`):** the rate limiter dropped readings that arrived slightly early (a 60 Hz phone delivered about `46 Hz`). Samples now follow a steady 60 Hz schedule, and 90/120 Hz phones are averaged.
- **Hand Controller after Camera Tracking:** choosing Hand, or a camera that fails to open, no longer leaves the motion sensor muted.
- **Calibration on later songs:** the camera preview is shown again instead of staying hidden.
- **Other:** correct accelerometer sign on iPads, camera resumed after returning to the page, smaller pose messages.

### Skalitz Engine
Figures below come from synthetic motion with a known true position (unseen noise seeds, 60 and 30 FPS), not from a real camera or Kinect.
- **Unified skeleton estimator (`skalitz/kinematics/skeleton_estimator.py`):** one fixed-bone fit replaces the chain of bone, IK and smoothing filters. Wrist error `120 → 77 mm`, apparent lag `43 → 23 ms`, forearm length variation `15 → 4 mm`, for about `0.2 ms` more CPU per frame. Peak acceleration is somewhat higher (99th percentile `10.4 → 12.9 g`).
- **Real uncertainty:** landmark confidence, stereo quality, distance and the measured camera noise set how much each reading counts.
- **Stereo depth (`skalitz/kinematics/calibration.py`):** the player's distance now follows steps towards and away from the camera (`298 → 11 mm` error) and arm depth during punches improves (`90 → 28 mm`).
- **Prediction by measured latency:** the pose is projected to when the game reads it, instead of a fixed lead.
- **Occlusion:** a hidden arm turns with the torso within joint limits instead of freezing.
- **DLL smoothing checked:** `Legacy20*.dll` adds no delay at 30 FPS or more, so it was left unchanged.
- `unified_estimator_enabled: false` in `config.json` restores the previous chain.

### Tracking
- **Arms no longer stay crossed after a bad first detection (`skalitz/kinematics/arm_guards.py`):** if MediaPipe swapped left/right on the acquisition frame, the un-swap guard kept "correcting" every later (correct) frame. It now yields when the raw arms already fit their own shoulders.
- **3P/4P lag removed (`skalitz/engine/player_slot.py`, `skalitz/vision/person_lock.py`):** the alternating "hold" tick was treated as a dropout, blending every real frame. Holds now project the pose without touching the coasting state (synthetic 2 Hz arm swing: `173 ms` → `8 ms` lag).
- **Short dropouts (`skalitz/engine/player_slot.py`):** filters receive the time actually elapsed since the last detection, so a fast swing is no longer rejected as a spike on return.
- **Vertical reference (`skalitz/kinematics/calibration.py`):** survives dropouts under 3 s (re-acquiring mid-squat no longer leaves the skeleton floating) and is re-learned after standing still for 1.5 s.
- **Depth:** the head follows the body (`≤ 0.12 m` gap), and bowing is no longer read as stepping away from a camera without stereo (`skalitz/kinematics/body_cache.py`).
- **Re-acquisition blend and 2P overlap flag** now take effect (`pose_filters.py`, `player_reid.py`).

### Capture & Latency
- **Webcam FPS and Anti-Motion-Blur (`sensor/camera_capture.py`):** with Anti-Motion-Blur off, the webcam was left in a driver mode that dropped to `1-6 FPS`; auto exposure is now requested explicitly (`30 FPS` on the tested webcam). With it on, the fixed `-7` shutter made the image almost black on that webcam (brightness `2/255`); the shutter now opens one step at a time until the image is usable without losing frame rate (`-3`, brightness `63`, `28 FPS`), or falls back to auto exposure in a dark room. On close the webcam goes back to auto exposure instead of values that Media Foundation reports wrongly.
- **Webcam stuck at 1-2 FPS after pressing Start (`ui/controllers/`):** if the camera warm-up was still opening the webcam (Media Foundation takes about 3 s), the session opened it a second time and the warm-up then closed its own handle, stopping the stream. The session now waits for the warm-up and adopts that camera, so the webcam is opened once.
- **Inference width flapping (`skalitz/engine/tracker.py`):** with a game sharing the CPU, the 1P inference width bounced between 640 and 384 px every few seconds. A step down that follows a restore too soon now delays the next try (3 s, doubling up to 60 s); a normal recovery is as fast as before. Simulated with the per-frame times of a real session with Legacy Lab open: `491 → 18` width changes in 4 minutes.
- **Inference width steps that save nothing are undone (`skalitz/engine/tracker.py`):** with Legacy Lab open on an i5-1334U, the webcam session walked down to `320 px` while the cost stayed at `38-42 ms`; MediaPipe runs its landmark model on a fixed-size crop, so a smaller input often saves no time and only loses detail. A step down that does not lower the cost by `8 %` (at least `1.5 ms`) within 40 frames is reverted and not tried again for `60 s` (doubling up to `300 s`).
- **Wake on inference completion (`skalitz/engine/async_pipeline.py`, `sensor/camera_capture.py`):** the 60 FPS relay publishes as soon as a pose is ready instead of on the next camera frame (synthetic benchmark: `-1.4 ms` at 8 ms inference, `-3.6 ms` at 12 ms, unchanged at 20 ms).
- **OV580 hardware clock:** the tick rate is refined continuously instead of being fixed by the first samples.
- **Camera stall:** after `0.75 s` without frames the game is told that the player is not tracked, instead of keeping a frozen body.
- **Webcam exposure** is restored on close even after a mid-session USB recovery, and a pre-warmed camera honours the current Anti-Motion-Blur options.

### Connections
- **Updater on accented Windows paths (`sensor/auto_updater.py`):** the helper script is written with a BOM; a failed swap relaunches the previous version.
- **Phone Controller / DualShock 4:** rotation is zeroed when packets stop, instead of repeating the last swing; DS4 reconnects by itself during a session (1–8 s backoff); the lightbar keepalive no longer cuts rumble.
- **DualSense:** reports use their own layout (synthetic tests only, not verified on hardware).
- **Phone WebApp:** an old tab no longer locks out a fresh QR Code; expired sessions close with code `4403`; removing a phone no longer freezes the window.
- **Phone Camera page:** detects a dead Wi-Fi link (`10 s`) and reconnects when the page becomes visible again.

### Desktop UI
- Driver installation result reaches the window; browsing another device card no longer stops the running session; the chosen webcam is remembered (`webcam_index`).
- Cards and dropdowns recovered their borders and backgrounds; tab names follow the selected device; a maximized window stays maximized after tracking.
- A declined update keeps the app running and explains why; failed update checks, unsaved settings and phone-server failures are now reported.
- Device and preset cards work from the keyboard, with a visible focus ring and accessible names. Minimum window height is now `540`.
- **Camera discovery runs once:** startup no longer scans twice about a second apart, and the end of a session no longer rescans unless a device was plugged or unplugged meanwhile. The discovery log no longer shows a meaningless `Resolutions: 0`.

### Webcam
- **Webcam busy after stopping (`sensor/camera_capture.py`):** if a session was stopped while the capture thread was stuck in a read or reopening a stalled webcam (longer than the 1.5 s wait), nobody released the webcam and the next session could not open it. The capture thread now frees it when it exits, and a stall recovery no longer reopens the webcam once a release has started.

### PS4 Camera
- **Camera locked after a stop (`sensor/ps4_backend/frame_streamer.py`):** stopping a session while the stream thread was still opening the camera (a firmware upload can take ~20 s) left the WinUSB handle open, and the next session could not open the camera until the app restarted. The thread now closes the device when it exits after a stop.
- **Diagnostics in `session.log`:** firmware, WinUSB and stream errors were printed to a console the installed app does not have; they now also go to `session.log` (repeating ones at most every 5 s).
- **Reconnect backoff:** a camera that keeps failing to restart (e.g. on a USB 2 port) was retried every 0.4–0.5 s forever; waits now double up to 5 s, reset as soon as frames arrive, and the log says what to try.

### Game DLLs
- **No frozen dancer when the app stops (`tools/Legacy20*.dll`, `tools/LegacyMove*.dll`):** if the app crashed, was killed or hung while the game ran, the game kept the last pose as tracked forever, with a frozen silhouette, and a PS Move stayed active with the physical DS4 hidden. The DLLs now watch whether the app still writes: after 1.5 s (body and silhouette) or 2 s (PS Move) without new data they report the player as gone.

### Security
- **Updater script (`sensor/auto_updater.py`, `sensor/update_checker.py`):** the release tag was written inside a double-quoted PowerShell string, so a tag such as `v1$(command)` would have run as code (elevated when installed under Program Files). Tags with characters other than letters, digits, `.`, `_` and `-` are now refused, and the tag is written as literal text.

- **Firewall rule for the phone servers (`sensor/phone_camera.py`):** the rule for ports 8443–8445 accepted any remote address on every network; it now accepts the local subnet only (still on all profiles, since home Wi-Fi is often marked Public). A rule from an older version shows `Allow Firewall` again so it can be re-applied.

### Development
- **Tests next to the app or the game:** the suite opens its own copies of the shared-memory channels (`LEGACYPSCAM_IPC_NAMESPACE`), and its Kinect emulator never attaches to a running game. The 4 tests that load `Legacy20_x64.dll` are skipped while the app or a game uses the real channels.

---

## v0.14.1

### Unified 3-Tab Settings Menu, Branding & Desktop UI Polish
- **Full-Window 3-Tab Settings Page (`ui/pages/settings_page.py`, `ui/gui_qt.py`, `ui/pages/video_page.py`, `assets/icons/dots.png`):** Replaced the separate sidebar **Experimental**, **Open Logs Folder**, and **Info (`i`)** buttons with a single full-width **Settings** button (`dots.png`) opening a PlayStation Camera-style top-tabbed Settings view:
  - **General:** Centralized **Display Stats Overlay** (`show_hud`, removed from PlayStation Camera, Webcam, and Phone Camera *Display & Preview* cards), **Open Logs Folder** with description, and **Check for Updates** (moved from Credits/About).
  - **Experimental:** Embedded **Dark Mode** and **GPU Assist** controls with live status readout.
  - **About:** Embedded Credits & Information view (without duplicate update/back buttons).
- **Phone Controller First-Connection Inline QR & Icon (`ui/pages/phone_ctrl_page.py`, `ui/mixins/phone_ctrl_handlers.py`, `assets/icons/device_phone_controller.svg`):** Displayed the QR pairing card inline on first connection (matching Phone Camera) before automatically transitioning to the 4-slot `+ Add Player` grid once Player 1 links, moved the safety caution above player slots, and added the custom Phone Controller sidebar icon.
- **Redesigned Splash Art & App Icon (`tools/generate_splash.py`, `assets/icons/splash.png`, `assets/icons/app_icon.ico`):** Replaced the legacy boot splash with a clean Modern Light Card design and adopted the new 3× vector PlayStation Blue camera badge as the multi-resolution application icon (`16`–`256 px`).

### Phone Controller & DualShock 4 Responsiveness, Gold Move SFX & Stability
- **Gold Move ("YEAH!") SFX on Phone Controller (`assets/sfx/gold_move.mp3`, `sensor/phone_controller.py`, `assets/webapp/phone_controller.html`):** Plays the Gold Move SFX directly on the dancer's smartphone when hitting a Gold Move (compensating for lack of vibration on iOS Safari), using an embedded Base64 Blob `HTMLAudioElement` (audible even with the iPhone Silent Switch on) + Web Audio API fallback, empirically calibrated to rumble threshold `100` (normal `52` vs Gold Move `127`) starting cleanly at `2.3 s`.
- **Mid-Song TLS Stability & Fast Reconnect (`sensor/phone_controller.py`, `assets/webapp/phone_controller.html`):** Eliminated concurrent OpenSSL `SSL_read` / `SSL_write` thread races by introducing a per-slot `_ws_outbox` drained exclusively inside `_serve_websocket`'s `select.select` loop, paired with fast `250 ms` reconnect backoff and stale-IMU drop protection (`bufferedAmount > 4096`).
- **Snappier D-Pad & Touchpad Navigation (`sensor/ds4_controller.py`, `sensor/phone_controller.py`, `assets/webapp/phone_controller.html`):** Added a lossless FIFO tap queue (`maxlen=6`) to `DS4DpadFlickController` so rapid repeated D-Pad clicks never overwrite mid-flick without releasing Trigger `T`, aligned synthetic flick timings to 100 Hz-safe `14 / 44 / 22 ms` (`0.50 rad`), and sped up hold auto-repeat (`130 ms`).
- **Rumble Telemetry (`sensor/session_logger.py`, `sensor/ds4_controller.py`, `sensor/phone_controller.py`, `sensor/tracking_session.py`):** Added `rumble_game` and `rumble_ctrl` columns to `session_telemetry.csv`, structured `[RUMBLE]` pulse transition logs to `session.log`, fixed Phone Controller CSV kwarg drop, and eliminated a flush race on `stop_telemetry_tracking`.

### Tracking Engine, Silhouettes & Low-Latency Pipeline
- **Retro Pixelated Fast Silhouette (`skalitz/vision/body_mask.py`):** Replaced the stick-figure Fast mask with an authentic `80×60` retro pixelated neural silhouette.
- **MediaPipe Full Turbo (`pose_backends/mediapipe/backend.py`, `skalitz/kinematics/`, `skalitz/engine/async_pipeline.py`, `ui/pages/tracking_page.py`):** Added parallel 2P crop workers, hysteresis-frozen `StageZoneROI` with a **Stage Focus** toggle on the Tracking page, async mask offload to `AsyncBridgeImageWorker`, responsive PS4 Stereo Z fusion, and motion-blur wrist/hand assist.
- **PlayStation 4 Camera Hardware Upgrades (`sensor/ps4_backend/`, `skalitz/vision/stereo_matcher.py`):** Preserved OV580 hardware PTS cadence lock, velocity-guided PyrLK stereo depth tracking, and `extract_depth_foreground_mask`.
- **Legacy20 C++ Smoothing & Zero-Copy FrameBufferPool (`tools/legacy20_src/legacy20.cpp`, `tools/Legacy20*.dll`, `skalitz/engine/async_pipeline.py`):** Added rest deadzone, anti-spike acceleration limiter, 3rd damped repeat tick, anatomical ±10% bone-length tether (`enforceBoneTether25`), and soft re-convergence blend in `Legacy20.dll` / `Legacy20_x64.dll`; introduced thread-safe 4-slot `FrameBufferPool` and mask ping-pong double-buffering to eliminate per-frame allocations.

### Auto-Updater Reliability & Repository Organization
- **Windows `--onefile` Auto-Updater Fix (`sensor/auto_updater.py`, `tests/test_auto_updater.py`):** Replaced the invalid `CREATE_NO_WINDOW | DETACHED_PROCESS` spawn flags with `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP`, added `--onefile` parent bootloader PID wait, 20×300 ms retry swap loop, and `logs/auto_update.log`.
- **Clean Root Structure (`packaging/`, `docs/`, `assets/driver/`):** Moved `legacy_pscam_sensor.spec` and `rthook_mediapipe.py` into `packaging/`, `THIRD_PARTY_NOTICES.md` into `docs/`, and `legacy_pscam_device.inf` into `assets/driver/`.

---

## v0.14.0

### Phone Controller (1P–4P iOS Safari & Android Chrome Motion via PS Move ZCM2)
- **Zero-Sideloading 1P–4P Smartphone Motion Controllers (`sensor/phone_controller.py`, `assets/webapp/phone_controller.html`, `tools/legacymove_src/legacymove.cpp`):** Added a dedicated HTTPS/WSS server and PlayStation-themed mobile WebApp turning up to **4 iPhones (Safari) or Androids (Chrome)** into independent 6-axis **PlayStation Move (ZCM2)** controllers (`Local\LegacyPSMoveState`, `_1`, `_2`, `_3`) via QR Code — with no app install or iOS sideloading required.
- **100% Native PS Move Navigation & Touchpad Controls:** Replaced keyboard emulation with calibrated synthetic PS Move `Hold T + Flick` impulses (`~78 ms` via high-precision wait) driven by a swipe touchpad (`tap = Select`, edge-hold `175 ms` auto-repeat), top rectangular `SELECT` / circular `PS` / rectangular `START` bar, icon-only PlayStation face buttons (`△`, `□`, `○`), and iOS Safari zoom lock.
- **Per-Player BPM Auto Dance Lock & Screen Keep-Awake:** Added `_SongBeatDetector` reading live `led_rgb` player-color feedback to automatically lock the screen during active songs (leaving only `START` available to pause and unlock), plus an embedded pure-Python silent H.264 Baseline MP4 loop (`build_silent_nosleep_mp4()`) preventing iOS Safari idle auto-lock, real Android live battery `%` reporting, and Light/Dark theme parity with Phone Camera and Desktop UI.
- **4-Slot Desktop Pairing UX (`ui/pages/phone_ctrl_page.py`, `ui/mixins/phone_ctrl_handlers.py`):** Added a 2×2 4-player slot grid (`+ Add Player` opening a centered QR-only modal dialog, next-empty-slot assignment, persistent `cid` exclusive reconnect reservation, and per-slot `×` remove buttons).

### DualShock 4 — D-Pad PS Move Navigation & Automatic Physical DS4 Hiding
- **D-Pad Synthetic PS Move Navigation (`sensor/ds4_controller.py`, `sensor/psmove_shared_memory.py`):** Added `DS4DpadFlickController` translating D-Pad directions into the same calibrated `78 ms` synthetic `Hold T + Flick` impulses with `175 ms` hold auto-repeat, alongside native PS Move face/system buttons (`×`, `○`, `△`, `□`, `Options`, `Share`, `PS`, `R1`, `R2`).
- **In-Process Physical DS4 Hiding (`tools/legacymove_src/legacymove.cpp`, `LegacyMove.dll`, `LegacyMove_x64.dll`):** Added `PSMOVE_FLAG_HIDE_DS4` + `hide_vid`/`hide_pid` in the 128-byte `PSM1` contract and hooked `DINPUT8.dll!DirectInput8Create` (`IDirectInput8::EnumDevices`) + `CreateFileW` so **Legacy Lab** sees the controller exclusively as a PlayStation Move while DS4 mode is active (no HidHide driver required).

### Modernized Desktop UI (Qt 6 Light & Dark Mode)
- **Grouped Settings Cards, Segmented Pills & Switches (`ui/widgets.py`, `ui/pages/*`):** Replaced nested `SettingBlock` boxes across all pages (**PlayStation®Camera**, **Standard Webcam**, **Display & Preview**, **Phone Camera**, **Tracking**, **DualShock® 4**, **Phone Controller**, and **Experimental**) with `CardSectionHeader` (tinted header band + vertical PlayStation Blue accent bar), hairline-divided `SettingRow` layouts, direct `SegmentedControl` pills (`480p/720p/1080p`, `30/60 FPS`, `0°/90°/180°/270°`, `1/2 Players`, `Low/Auto/High`, `Fast/Accurate`, `Gentle/Standard/High`), and `ToggleSwitch` controls.
- **Sidebar Grouping & Cleaner Connection Flows (`ui/gui_qt.py`, `ui/pages/video_page.py`, `ui/pages/ds4_page.py`, `ui/mixins/device_readout.py`):** Grouped sidebar devices into **Camera Devices** and **Hand Controllers**, removed exposed URL bars on QR pairing views (QR-only pairing + `New QR Code` + Wi-Fi/Firewall strip), removed the redundant *Automatic Height Adjustment* callout, simplified PS4 Camera connected readout to `"Connected"`, and added tinted USB (`assets/icons/usb.png`) and vector Bluetooth connection icons on the DualShock 4 status line.

### Skalitz Tracking Engine & MediaPipe Backend Isolation
- **Standalone `skalitz/` Package (`skalitz/types.py`, `skalitz/logging_bridge.py`, `skalitz/engine/`, `skalitz/kinematics/`, `skalitz/vision/`, `skalitz/overlay.py`):** Extracted the entire Skalitz Tracking Engine into its own standalone package with **zero imports** of `mediapipe`, `PySide6`/`ui`, `sensor`, or `ctypes.windll`, backed by the backend-agnostic `PoseBackend` protocol (`RawPoseDetection`) and AST-enforced isolation tests (`tests/test_skalitz_isolation.py`).
- **Isolated `pose_backends/mediapipe/` Package (`pose_backends/__init__.py`, `pose_backends/mediapipe/backend.py`, `pose_backends/mediapipe/model_manager.py`):** Confined all `mediapipe` SDK calls and `.task` model resolution behind `create_pose_backend()`.
- **Full AI-Only Pose Engine & Level 1 Stereo/IPC Performance:** Removed `pose_landmarker_lite.task` (~5.5 MB saved) and standardized all presets onto **Full AI** with a `384 px` adaptive floor on PS4 Camera, plus Level 1 zero-skew stereo sync, pose-first IPC ordering, Z-buffered SGBM, and GPU LUT fusion.

### Security, Concurrency, Reliability & Code Quality Hardening (Priorities 1–3)
- **Runtime, Concurrency & Security Fixes (`tests/test_priority1_fixes.py`, `tests/test_priority2_fixes.py`, `tests/test_priority3_contracts.py`):** Resolved seqlock ordering, 2P/GPU/pipeline concurrency races, Win32 ABI safety and resource leaks; hardened Phone Controller/TLS (reusing persisted self-signed certificates), Auto-Updater, and PS4 Driver Installer; modularized `pose_filters` & `kinect_emulator`, routed Phone Controller readiness through `DeviceController`, and expanded Ruff linting (`E9`, `F`, `B`) to **0 errors** across the entire codebase (`19/19` test suites, `230` modular unit tests).

---

## v0.13.2

### 2-Player Duo Tracking Stability Improvements (Anti-Alternating Dropouts)
- **2P Anti-Ping-Pong & Static Ghost Fix (`sensor/player_reid.py`, `sensor/player_slot.py`, `sensor/pose_tracker.py`):**
  - Fixed `StaticBackgroundRejector` in 2P mode so two dancers standing still in menus or between moves never alternately suppress each other when plausibility scores fluctuate (tightened `STATIC_MOTION_THRESH` to `0.0016` and `HUMAN_MOTION_THRESH` to `0.009`, and protected both P1 and P2 whenever `idx == 0` is also stationary while still suppressing frozen background TV ghosts when P1 is moving).
  - Hardened `MultiPlayerAssociator` single-detection fallback (`Case 2`) so an inactive/dropped distant slot with similar clothing can never steal the surviving detection from an active nearby player.
  - Extended non-crowded 2P inertial coasting to `450 ms` (damping `0.70`, keeping `650 ms` for crowded overlaps), raised 2P Performance-mode inference width floor from `384 px` to `480 px`, and tuned 2P MediaPipe detection/presence/tracking floors (`0.35 / 0.25 / 0.20`) so two side-by-side dancers stay locked simultaneously.

### DualShock 4 → PS Move (Legacy 2018 Full Face/Menu Buttons & UI Cleanup)
- **Legacy 2018-Only Full Face & Menu Button Mapping (`sensor/psmove_shared_memory.py`, `sensor/ds4_controller.py`, `sensor/tracking_session.py`):** Enabled full PS Move ZCM2 face & menu button mapping (`Cross (X)/Move`, `Circle`, `Triangle`, `Square`, `Share (Select)`, `Options (Start)`, `PS`) automatically and exclusively when attached to **Just Dance Legacy 2018** (`Legacy.exe` / `JustDance.exe` / `Legacy_Offline.exe`, excluding `Legacy Lab`), while keeping menu/face buttons suppressed in **Legacy Lab** so physical DS4 inputs never double-fire.
- **DualShock 4 UI Cleanup (`ui/pages/ds4_page.py`, `ui/mixins/ds4_handlers.py`):** Removed the **Dance Hand** (`Right Hand` / `Left Hand`) selector from the DualShock 4 settings page, leaving **Motion Sensitivity** as a full-width setting block.

### In-App Auto-Updater (Stable / Latest Only)
- **Verified Auto-Update Engine (`sensor/auto_updater.py`, `sensor/update_checker.py`):** Extended `UpdateInfo` (strictly Stable/Latest via `/releases/latest`, rejecting drafts and pre-releases) with release notes and verified official download asset metadata (`LegacyPSCam.exe`, `LegacyPSCam-Portable-Windows.zip`, `SHA256SUMS.txt`). Added streaming SHA-256 verification, PE `MZ` header checks, Zip-Slip traversal protection, and atomic `.bak`-backed swap + auto-relaunch for both `--onefile` and `--onedir` portable builds (preserving `portable.txt`, `config.json`, `logs/`, and `Firmware/`), requesting UAC only for protected install folders.
- **Update Dialog & Manual Check (`ui/update_dialog.py`, `ui/gui_qt.py`, `ui/credits_dialog.py`, `ui/controllers/app_controller.py`):** Added a clean Light/Dark-themed `UpdateDialog` with release notes, thin `6 px` live progress bar (step + MB + `%`), cancellation, and a **Check for Updates** button in Credits, covered by `tests/test_auto_updater.py`.

### PS4 Camera Native WinUSB Installer, 4-Thread Multi-Core Pipeline & Webcam Resilience
- **PS4 Camera Native WinUSB Installation & UI (`driver/legacy_pscam_device.inf`, `sensor/ps4_backend/driver_installer.py`, `ui/pages/video_page.py`, `ui/mixins/camera_handlers.py`):**
  - Removed the broken missing `CatalogFile` reference from `driver/legacy_pscam_device.inf` (`DriverVer = 12/07/2026, 2.1.0.0`) and retired the dead `PSCam4Win-Setup.exe` fallback.
  - Added structured `install_or_repair_driver_detailed()` (`already_installed`, `ok`, `cancelled`, `dse_blocked`, `error`) with native local-PKI catalog signing (`New-SelfSignedCertificate` + `New-FileCatalog` v2.0 + `Set-AuthenticodeSignature` SHA-256 + immediate private-key cleanup + `pnputil /add-driver /install` + `/scan-devices` in a single UAC prompt) so Windows 10/11 Driver Signature Enforcement accepts the WinUSB INF natively, plus local `wdi-simple.exe` support and verified on-demand `zadig-2.9.exe` (libwdi v1.5.1) fallback.
  - Exposed a styled **Install / Repair PlayStation Camera Driver** button inside the PS4 Camera status balloon for `NOT_INSTALLED` and `DRIVER_STOPPED` states with non-blocking async UAC execution, a clean Light/Dark-themed progress bar showing the latest active step and percentage underneath (including live MB progress during Zadig download), and guided 3-step Zadig instructions if Windows DSE blocks unsigned INF staging.
- **4-Thread Multi-Core Async Pipeline (`sensor/async_pipeline.py`, `sensor/kinect_shared_memory.py`, `sensor/tracking_session.py`):**
  - Split `KinectBridge` into lock-isolated `write_pose_only()` (`< 0.1 ms` skeleton seqlock) and `write_image_only()` (`1.3 MB` BGRA + mask seqlock) so heavy color/mask copies never stall skeleton updates.
  - Decoupled `run_tracking_session` into 4 parallel CPU threads (`LatestFrameCamera` → `AsyncPoseWorker` → `AsyncBridgeImageWorker` depth-1 latest-only writer + Main Thread OpenCV `cv2.imshow`/hotkeys) with adaptive `compute_optimal_opencv_threads()` (`2` / `3` / `4` threads based on CPU core count) and `[PIPELINE]` session telemetry.
- **Webcam FPS & USB Stability (`sensor/camera_capture.py`, `tests/test_async_pipeline_and_webcam.py`):**
  - Added lock-safe event-driven wakeup (`wait_for_new_frame`) eliminating 1.5–3 ms polling sleep jitter between capture and pose threads.
  - Fixed Durango `EnergyCursor` / `CurrentEnergyFactor` sawtooth back-snap in `tools/legacy20_src/legacy20.cpp` (`resolveCoherentBody25`, rebuilt `Legacy20.dll` x86 & `Legacy20_x64.dll` x64): tracks `m_lastDelivered` across repeated 30 Hz ticks so bridged limbs coast monotonically forward (`rep=0` → `rep=1` damped → `rep>=2` hold) and never snap backward to stale `src[p]`, while aligning limb velocity tracking to `8.0 m/s` for strong moves.
  - Added FPS-aware `Adaptive 1P inference width` in `sensor/pose_tracker.py` (30 FPS webcam mode uses 33.3 ms budget thresholds and keeps `640×480` webcams at `>= 480 px` instead of oscillating down to `320 px`), a `~120 ms` post-drop / post-gap re-acquisition soft-blend, and a `+10%` coherent high-energy sensitivity calibration (`BETA_XY`/`BETA_Z`, percussive/fast-attack thresholds, and coherent XY/Z acceleration ceilings) in `AdaptiveSmoother` (`sensor/pose_filters.py`) so fast strong moves register SUPER/PERFECT cleanly without disturbing resting stillness.
  - Added explicit negotiated backend/FourCC decoding & logging (`[MSMF/MJPG]` / `[DSHOW/MJPG]`), automatic `CAP_MSMF → CAP_DSHOW` fallback when MSMF delivers zero frames within 2.0 s, and automatic mid-session USB webcam stall recovery (`>= 20` consecutive read failures or `> 2.5 s` without frames), covered by 14 unit tests in `tests/test_async_pipeline_and_webcam.py`.

### Experimental GPU Camera Assist (5th Thread OpenCL + iGPU Eco Cap & Contention Guard)
- **5th-Thread GPU Camera Assist (`sensor/async_pipeline.py`, `sensor/gpu_accelerator.py`, `sensor/kinect_shared_memory.py`, `sensor/tracking_session.py`):** Repurposed Experimental GPU Acceleration into a lightweight non-blocking 5th thread (`AsyncGPUCameraWorker`) running in parallel with CPU MediaPipe pose inference (`opencl_aux` backend) to prepare mirrored `640×480 BGRA` IPC frames via a single fused OpenCL `UMat` pipeline (`prepare_ipc_bgra_opencl` → `KinectBridge.write_image_only(..., precomputed_bgra=...)`) without blocking the CPU or triggering futile CPU fallbacks on iGPUs like Intel Iris Xe.
- **iGPU Eco Cap & Contention Guard:** Enforces an automatic `30 Hz` Eco Cap on integrated GPUs (`60 Hz` on dGPUs) to keep iGPU usage minimal (~3–5%), automatically backs off to `15 Hz` for 10 s if GPU latency exceeds `8.0 ms` for 5 consecutive jobs (protecting fullscreen Just Dance FPS), logs `[GPU-AUX]` stats (`gpu_aux_jobs`, `gpu_aux_hits`, `gpu_aux_ema_ms`), and keeps the `GPUPoseBackend` protocol ready for future DirectML/ONNX inference.
- **Experimental UI & Tests (`ui/pages/experimental_page.py`, `tests/test_gpu_accelerator.py`, `tests/test_async_pipeline_and_webcam.py`):** Updated the Experimental card to **GPU Camera Assist (5th Thread)** displaying active iGPU/dGPU Eco Cap telemetry (`Active (5th Thread) • <GPU> (iGPU • 30 Hz Eco Cap)`), with unit tests covering `opencl_aux`, Eco Cap rate limiting, Contention Guard backoff, and `precomputed_bgra` seqlock parity.

### UI Refresh — Relocated Experimental View, Full Dark Mode & Auto-Framing Removal
- **Experimental Relocated to Sidebar Full-Window View (`ui/pages/experimental_page.py`, `ui/gui_qt.py`):** Removed the top `Experimental` tab across all devices (`pscam`, `webcam`, `phone_cam`, `ds4`), added a dedicated `Experimental` button directly above `Open Logs Folder` in the sidebar, and moved Experimental into a full-window `root_stack` view styled with Tracking-style `SettingBlock` cards and a bottom-left `<` back button.
- **Full Live-Switching Dark Mode (`ui/theme.py`, `ui/styles.py`, `ui/icons.py`, `ui/widgets.py`, `ui/pages/*`, `ui/credits_dialog.py`):** Added a PlayStation-inspired Dark Mode (`PALETTE_DARK`) toggle inside Experimental, persisted via `dark_mode` in `config.json`, with instant live theme switching across all pages, cards, combobox popups, recolored icons, and native Windows 10/11 dark title bars (`DwmSetWindowAttribute`).
- **Auto-Framing (`FaceFollowPTZ`) Removal (`sensor/calibration.py`, `pose_filters.py`, `pose_tracker.py`, `tracking_session.py`, `tracking_overlay.py`, `config_manager.py`):** Removed legacy software `FaceFollowPTZ` cropping, overlay debug square, UI toggle, and `face_follow_*` config keys now that `Legacy20.dll` / `Legacy20_x64.dll` handle native head-UV face framing directly.

### Tracking Engine Phase 5 — Async Stereo SGBM, Real Palm Roll/`HandState`, Universal Phase-Lead, Anti-Ghost & Room Memory
- **Async Stereo SGBM Worker (`sensor/stereo_matcher.py`):** Offloaded steady-state `160×100` `Depth-Gated Silhouette` SGBM refreshes onto a dedicated latest-only daemon worker thread (`< 0.1 ms` on the 60 FPS main loop) with clean teardown in `PoseTracker.close()`.
- **Durango `JDB2` Real Palm Roll & `HandState` (`sensor/player_slot.py`):** Computed true 3D palm normals from `(WRIST, INDEX, PINKY)` for `Wrist`/`Hand`/`HandTip` quaternions and populated `HandState` (`Open=2`, `Closed=3`, `Lasso=4`, `Unknown=0`) + confidence directly in `JDB2`.
- **Universal `capture_ts` Phase-Lead (`sensor/pose_tracker.py`, `player_slot.py`, `pose_filters.py`):** Propagated measured capture-to-pose latency (`pipeline_latency_ms`) to enable conservative, jerk- & coherence-gated XY phase-lead at 30 FPS (Webcams & Phone Camera) and latency-adapted lead at 60 FPS without reversal overshoot.
- **Anti-Reflection / Anti-TV Static Ghost Filter (`sensor/player_reid.py`, `pose_tracker.py`):** Added `StaticBackgroundRejector` to suppress frozen secondary background ghosts (TV/mirror/poster) and optional normalized `exclusion_zones` while strictly preserving a solo stationary P1 in menus.
- **Fixed Room Calibration Memory (`config_manager.py`, `calibration.py`, `body_cache.py`, `tracking_session.py`):** Persists converged `camera_pitch_deg` and `floor_y_norm` per camera (`room_calibration_cache`) so subsequent sessions start calibrated on frame 1, with automatic drift re-adaptation if the camera is physically moved.
- **Offline Kinematic Regression Suite (`sensor/telemetry_benchmark.py`, `tools/replay_kinematics.py`):** Added deterministic 4-scenario canonical regression benchmark (30/60 FPS) and real `session_telemetry.csv` kinematic health replay CLI, plus `tests/test_tracking_phase5.py`.

### Unified Kinect v2 (`Legacy20`) Architecture, CI Hardening & Docs Sanitation
- **100% `Legacy20` Unification (32-bit + 64-bit):**
  - Dropped legacy Kinect v1 proxy DLLs (`tools/Legacy10.dll`, `tools/Legacy10_x64.dll`, `tools/legacy10_x64_src/`).
  - Unified both 32-bit (`tools/Legacy20.dll` for `Legacy.exe` / Just Dance Legacy 2018 Offline) and 64-bit (`tools/Legacy20_x64.dll` for `Legacy Lab.exe` / `LegacyLab_Offline.exe`) onto a single open-source C++ Kinect v2 / Durango COM codebase under `tools/legacy20_src/` (`legacy20.cpp`, `kinect20_abi.h`, `legacy20.def`).
  - Added reproducible cross-target C++ build & PE export verification script (`tools/build_dlls.py`) supporting `--check` for CI without mutating tracked binaries.
  - Updated `sensor/kinect_emulator.py` to hook `Kinect20.dll` (both standard IAT and Delay-Import IAT) on 32-bit and 64-bit targets, removing hardcoded legacy `0x9CD250` fallback RVAs.
- **CI/CD & Testing:**
  - Added `pyproject.toml` with `ruff` critical bug rules (`E9`, `F63`, `F7`, `F82`) wired into `.github/workflows/ci.yml` alongside `python tools/build_dlls.py --check`.
  - Pinned `pyinstaller==6.13.0` in `.github/workflows/release.yml` and updated bundled DLL verification to `Legacy20.dll` + `Legacy20_x64.dll`.
  - Added `tests/test_session_and_ps4_backend.py` covering `tracking_session.run_tracking_session` lifecycle, `PS4FirmwareManager`, `PS4DriverInstaller`, and PE/export validation for all 4 proxy DLLs.
- **Documentation:**
  - Extracted chronological history into `CHANGELOG.md`, slimmed `docs/FEATURES.md` into a concise current-state catalog, and synced `README.md` and `docs/*` to the unified `Legacy20` architecture.

### 60 FPS Pipeline Optimization, Calibration Split & UI Theme Consistency
- **60 FPS Hot-Loop Optimizations:** Pre-allocated reusable buffers (`_work_bgr_buf`, `_infer_bgr`, `_infer_rgb`, `_hd_flip_buf`, `_ui_canvas_buf`) and module-level joint extractors in `tracking_session.py`, `pose_tracker.py`, and `player_slot.py` to minimize per-frame allocations.
- **Modular Calibration Split:** Extracted `SkeletonCalibrator`, `CameraSpaceXTracker`, `CameraSpaceYTracker`, `FaceFollowPTZ`, and `apply_slot_snap` into `sensor/calibration.py` with full backwards-compatible re-exports in `sensor/pose_filters.py`.
- **UI Palette & Seasonal Theme:** Unified Qt 6 colors in `ui/theme.py` / `ui/styles.py` and added startup-only festive sidebar accent detection (`30/11`–`02/01`) evaluated cleanly during boot.
- **Durango Native Face Framing:** Anchored Kinect v2 face framing directly to the skeleton head UV packed in `Body25Header` with `FACE_ZOOM_OUT_SCALE = 1.375f` (+37.5% natural framing margin).

---

## v0.13.0 (Alpha)
- **Tracking & Pipeline Stabilization (Phases 1 & 2):**
  - Hardened `AdaptiveSmoother` (One-Euro 3D continuous-time filter with decoupled XY/Z damping, 1-frame monocular Z-flip suppression, and physical acceleration limiting for Legacy Lab `CurrentEnergyFactor`).
  - Hardened `config_manager.py` with atomic writes and schema sanitization.
  - Hardened Phone Camera HTTPS/WSS server (`sensor/phone_camera.py`, `sensor/tls_manager.py`) and DS4 overlapped HID I/O (`sensor/ds4_controller.py`).
  - Hardened C++ proxy DLLs (`Legacy20_x64.dll` COM `QueryInterface`, `LegacyMove*.dll` IAT hooks) and Qt 6 UI responsiveness.
- **DualShock 4 Native PlayStation Move (ZCM2) Emulation:**
  - Introduced `tools/LegacyMove.dll` (x86) & `tools/LegacyMove_x64.dll` (x64) + `Local\LegacyPSMoveState` (`PSM1` 128B) with vertical thumbs-up grip rotation, 100 Hz overlapped ZCM2 reports, and live sphere RGB Light Bar & rumble sync.
  - Permanently removed the obsolete Virtual Phone (`/smartphone`) subsystem and related config/UI code.
- **Post-MediaPipe Arm Surgery & Camera Upgrades:**
  - Added `sensor/arm_surgery.py` (`WristOpticalFlowTracker` with forward-backward `PyrLK` + `ArmTwoBoneIKSolver`).
  - Added `SessionBodyCache` A-Pose auto-lock (`sensor/body_cache.py`), HSV skin/shirt separation, Floor-Plane Lock, 360° Spin Continuity, ROI low-light gamma calibration, and PS4 Camera Fast-Shutter ISP + Depth-Gated Silhouette + Dual-Eye Occluded Arm Rescue.

---

## v0.11.0 – v0.12.x (Alpha)
- **64-bit Legacy Lab & Legacy Lab Offline Support:**
  - Added 64-bit in-memory DLL injection, Delay-Import Table patching, `SeDebugPrivilege` elevation diagnostics, and zombie PID filtering in `sensor/kinect_emulator.py`.
  - Introduced Kinect v2 / Durango 25-joint + bone quaternion IPC channel (`Local\LegacyWebcamKinectBody25`, `JDB2` 1680B) and `Legacy20_x64.dll`.
- **Tracking Quality Presets & Modularization:**
  - Redesigned the Tracking tab into a 2×2 hardware preset grid (**Performance**, **Balanced [RECOMMENDED]**, **High**, **Custom**) with manual controls (`AI Model`, `Inference Quality`, `Silhouette Cutout`, `Player Lock`).
  - Modularized monoliths into `ui/pages/`, `ui/mixins/`, `ui/controllers/`, `sensor/camera_win32.py`, `sensor/camera_capture.py`, `sensor/framebus_reader.py`, `sensor/body_mask.py`, and `sensor/player_reid.py`.
  - Added zero-freeze asynchronous camera pre-warming and standby cancellation.

---

## v0.10.0 – v0.10.1 (Alpha)
- **Windows 11 Anti-Throttling & Full Neural Silhouette:**
  - Added `set_realtime_process_qos` (`HIGH_PRIORITY_CLASS` + disabling `ProcessPowerThrottling` EcoQoS) to prevent Windows 11 from demoting the sensor to E-cores when Just Dance is fullscreen.
  - Added Picture-in-Picture Always-On-Top mode (`[P]`) and enabled PS4 Camera Stereo Vision by default.
- **Android Thermal Stability & Wi-Fi Resilience (Phone Camera):**
  - Added **Cool Mode** (auto-dim after 15 s, adaptive FPS thermal governor, cold camera standby after 25 s idle) and `requestVideoFrameCallback` streaming.
  - Added Win32 physical LAN adapter prioritization, multi-IP SAN TLS certificates (per-installation RSA-2048 key), and one-click `Allow Firewall` rule helper.
- **2-Player Stability:**
  - Added Pose NMS duplicate suppression (`suppress_duplicate_poses`), multi-candidate spatial inertia association, 650 ms crowd coasting, and anti-swallow silhouette isolation.

---

## v0.8.0 – v0.9.5 (Alpha)
- **2-Player Duo Mode (`v0.9.0`):** Simultaneous 2-dancer tracking with `JDP2` (664B), `JMI2` indexed silhouette mask (`1` = P1, `2` = P2), anti-swap appearance/trajectory memory, and P1 Blue / P2 Orange rendering.
- **Phone Camera via Wi-Fi WebApp (`v0.8.5`):** Pure-Python QR Code pairing and self-signed HTTPS/WSS mobile browser streaming (iOS & Android, zero app install).
- **Person Lock-In & Session Logger (`v0.8.1` – `v0.8.2`):** Modular `InertialCoastingFilter`, `DancerIdentityLock`, Smart PTZ Auto-Framing, rotating `session.log`, and asynchronous CSV telemetry.
- **HUD Modernization & Reactive Start Button (`v0.9.1` – `v0.9.5`):** Translucent glass pills, neon silhouette glow, radial arm-raise `[ENTER]` progress ring, and contextual device readiness checks.

---

## v0.2.4 – v0.5.4 (Alpha)
- **Qt 6 PlayStation-Inspired UI (`v0.2.4` – `v0.2.8`):** Unified interface on PySide6 / Qt 6 with `SlidingStackedWidget`, responsive `QScrollArea`, Camera Orientation (`0°/90°/180°/270°`), and Experimental tab.
- **DualShock 4 HID Driver (`v0.3.0` – `v0.5.x`):** Native Windows USB/Bluetooth HID support for official Sony DS4, licensed third-party controllers (Hori, Nacon, Razer, Astro, Scuf), and clones (ShanWan, DragonRise) with IMU frozen `0G` diagnostic.
- **Core Sensor Foundation:** Native PS4 Camera WinUSB user-space backend (`sensor/ps4_backend/`), MediaPipe Lite & Full model management, `HandAnchorFilter`, multi-tier `SkeletonCalibrator`, and zero-file-replacement in-memory emulation.
