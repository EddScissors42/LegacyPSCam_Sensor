"""
High-Performance Isochronous Frame Streamer and Stereo Eye Demultiplexer
for the PlayStation 4 Camera (OV580 + Dual OV9713 Sensors).

Features:
- Asynchronous 8-URB Overlapped Isochronous Ring via WinUsb_ReadIsochPipeAsap.
- Zero-copy C memmove depacketizer stripping 12-byte UVC / 4-byte continuation headers.
- Simultaneous extraction of Left Eye and Right Eye YUY2 planes with hardware PTS timestamps.
- Default Right Eye output ("right") with live switching to Left Eye ("left") or Side-by-Side ("sbs").
- Automatic USB disconnect detection and hot-plug recovery (including automatic firmware re-upload).
"""
import ctypes
from ctypes import wintypes
import struct
import threading
import time
from typing import Optional
import cv2
import numpy as np

from .constants import (
    ISO_ENDPOINT_IN,
    ISO_PACKETS_PER_TRANSFER,
    ISO_NUM_TRANSFERS,
    EYE_RIGHT,
    EYE_LEFT,
    EYE_BOTH_SBS,
    DEFAULT_EYE,
    IspGeometry,
    DEFAULT_ISP_GEOMETRY,
)
from .diag import ps4_log
from .winusb_bindings import (
    ERROR_IO_PENDING,
    WAIT_OBJECT_0,
    USBD_ISO_PACKET_DESCRIPTOR,
    OVERLAPPED,
    get_winusb_api,
)
from .usb_device import PS4UsbDevice


def depacketize_uvc_packet(packet_bytes: bytes) -> tuple[Optional[int], Optional[int], bytes]:
    """
    Parses a single raw isochronous packet from the OV580 endpoint 0x81.
    Returns (fid, pts, video_payload):
      - If packet starts with 0x0C and has PTS+SCR bits ((b1 & 0x0C) == 0x0C):
        strips 12-byte UVC header and returns (fid_bit, pts_uint32, payload).
      - Otherwise:
        strips 4-byte continuation header and returns (None, None, payload).
    """
    length = len(packet_bytes)
    if length <= 4:
        return None, None, b""

    b0 = packet_bytes[0]
    b1 = packet_bytes[1]
    hdr12 = (b0 == 0x0C) and (length >= 12) and ((b1 & 0x0C) == 0x0C)
    if hdr12:
        fid = b1 & 0x01
        pts = struct.unpack_from("<I", packet_bytes, 2)[0]
        return fid, pts, packet_bytes[12:]
    return None, None, packet_bytes[4:]


def demux_stereo_frame_yuy2(
    raw_frame_buffer: np.ndarray,
    geom: IspGeometry = DEFAULT_ISP_GEOMETRY,
    dst_left: Optional[np.ndarray] = None,
    dst_right: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Demultiplexes a complete OV580 raw ISP frame into independent Left and Right YUY2 planes.
    Each row of `raw_frame_buffer` has shape:
        [32B header][64B audio][Left Eye (eye_w * 2B)][Right Eye (eye_w * 2B)][trailer]
    Returns (left_yuy2, right_yuy2), each of shape (eye_h, eye_w, 2) with dtype=uint8.
    When `dst_left` and `dst_right` are supplied with shape `(eye_h, eye_w, 2)` and dtype `uint8`,
    copies directly into them with zero heap allocation.

    Eye names follow the PS4 Camera labels, not the stereo-geometry convention. For stereo
    the RIGHT plane is the geometric LEFT camera of the pair (the scene appears ~d px further
    right in it). Disparity d = u_right - u_left >= 0 and depth Z = f * B / d.
    """
    image_bytes = geom.eye_h * geom.row_bytes
    if raw_frame_buffer.size < image_bytes:
        raise ValueError(
            f"Raw frame buffer size ({raw_frame_buffer.size}) is smaller than required image bytes ({image_bytes})."
        )

    flat_view = raw_frame_buffer.reshape(-1)[:image_bytes]
    rows_2d = flat_view.reshape((geom.eye_h, geom.row_bytes))

    l_start = geom.left_offset
    l_end = l_start + geom.band_bytes
    r_start = geom.right_offset
    r_end = r_start + geom.band_bytes

    target_shape = (geom.eye_h, geom.eye_w, 2)
    if (
        dst_left is not None
        and dst_left.shape == target_shape
        and dst_left.dtype == np.uint8
        and dst_left.flags["C_CONTIGUOUS"]
    ):
        np.copyto(dst_left.reshape((geom.eye_h, geom.band_bytes)), rows_2d[:, l_start:l_end])
        left_yuy2 = dst_left
    else:
        left_yuy2 = np.ascontiguousarray(rows_2d[:, l_start:l_end]).reshape(target_shape)

    if (
        dst_right is not None
        and dst_right.shape == target_shape
        and dst_right.dtype == np.uint8
        and dst_right.flags["C_CONTIGUOUS"]
    ):
        np.copyto(dst_right.reshape((geom.eye_h, geom.band_bytes)), rows_2d[:, r_start:r_end])
        right_yuy2 = dst_right
    else:
        right_yuy2 = np.ascontiguousarray(rows_2d[:, r_start:r_end]).reshape(target_shape)

    return left_yuy2, right_yuy2


def yuy2_to_bgr(yuy2_plane: np.ndarray, dst: Optional[np.ndarray] = None) -> np.ndarray:
    """Converts a (H, W, 2) YUY2 array into a (H, W, 3) BGR image for OpenCV / MediaPipe."""
    h, w = yuy2_plane.shape[:2]
    if (
        dst is not None
        and dst.shape == (h, w, 3)
        and dst.dtype == np.uint8
        and dst.flags["C_CONTIGUOUS"]
    ):
        return cv2.cvtColor(yuy2_plane, cv2.COLOR_YUV2BGR_YUY2, dst=dst)
    return cv2.cvtColor(yuy2_plane, cv2.COLOR_YUV2BGR_YUY2)


_PICTURE_RING = 6


class PS4CameraBackend:
    """
    Native User-Space Streaming Engine for PlayStation 4 Camera Slim.
    Delivers low-latency BGR frames for the selected eye (Right Eye by default)
    while retaining both Left and Right sensor streams in memory for stereo consumers.
    """

    def __init__(
        self,
        target_w: int = 1280,
        target_h: int = 800,
        target_fps: int = 60,
        eye: str = DEFAULT_EYE,
        auto_reconnect: bool = True,
        anti_motion_blur: bool = True,
    ):
        self.api = get_winusb_api()
        self.usb_dev = PS4UsbDevice()
        self.target_w = int(target_w)
        self.target_h = int(target_h)
        self.target_fps = int(target_fps)
        self.eye = self._normalize_eye(eye)
        self.auto_reconnect = bool(auto_reconnect)
        self.anti_motion_blur = bool(anti_motion_blur)

        self.running = False
        self.thread: Optional[threading.Thread] = None
        self._old_thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        self.reconnect_failures = 0   # consecutive restarts that produced no frame (read by diagnostics)
        self._new_frame_event = threading.Event()

        # Dual-sensor synchronized frame latch (triple-buffered raw ring + lazy demux/BGR conversion:
        # the 60 Hz USB thread never wastes CPU converting overwritten frames that MediaPipe skips)
        self._raw_slots: list[Optional[np.ndarray]] = [None, None, None]
        self._latest_raw_slot: Optional[int] = None
        self._slot_readers: list[int] = [0, 0, 0]
        self._latest_geom: Optional[IspGeometry] = None
        self._left_yuy2: Optional[np.ndarray] = None
        self._right_yuy2: Optional[np.ndarray] = None
        self._selected_bgr: Optional[np.ndarray] = None
        # Pre-allocated zero-copy buffers (eliminates ~491 MB/s of NumPy churn at 60 FPS)
        self._left_yuy2_buf: Optional[np.ndarray] = None
        self._right_yuy2_buf: Optional[np.ndarray] = None
        # A picture is still being read by the pose relay up to three camera frames after it was handed out
        self._bgr_ring: list[Optional[np.ndarray]] = [None] * _PICTURE_RING
        self._bgr_ring_idx: int = 0
        self._secondary_mono_ring: list[Optional[np.ndarray]] = [None] * _PICTURE_RING
        self._secondary_mono_ring_idx: int = 0
        self._demuxed_seq: int = 0
        self._demuxed_pts: int = 0
        self._demuxed_ts_ms: int = 0
        self._demuxed_perf: float = 0.0
        self._bgr_seq: int = 0
        self._bgr_eye: str = self.eye
        self._frame_seq: int = 0
        self._last_consumed_seq: int = 0
        self._hardware_pts: int = 0
        self._timestamp_ms: int = 0
        self._last_frame_perf: float = 0.0

        # FPS telemetry
        self._fps_counter: int = 0
        self._fps_t0: float = time.perf_counter()
        self.measured_fps: float = float(target_fps)

    @staticmethod
    def _normalize_eye(eye: str) -> str:
        val = str(eye or DEFAULT_EYE).strip().lower()
        if val in (EYE_LEFT, "esquerdo", "left_eye", "l"):
            return EYE_LEFT
        if val in (EYE_BOTH_SBS, "side_by_side", "stereo"):
            return EYE_BOTH_SBS
        return EYE_RIGHT

    def set_eye(self, eye: str) -> None:
        """
        Switches the active output eye ("right", "left", or "sbs") live without interrupting the USB stream.
        """
        norm = self._normalize_eye(eye)
        with self.lock:
            if norm == self.eye:
                return
            self.eye = norm
            # Invalidate cached BGR so next read_frame() converts lazily for the new eye
            self._bgr_seq = 0
            self._bgr_eye = norm

    def _compose_selected_bgr_unlocked(
        self, left_yuy2: np.ndarray, right_yuy2: np.ndarray, eye: str
    ) -> np.ndarray:
        if eye == EYE_BOTH_SBS:
            sbs_yuy2 = np.hstack((left_yuy2, right_yuy2))
            return yuy2_to_bgr(sbs_yuy2)
        src = left_yuy2 if eye == EYE_LEFT else right_yuy2
        h, w = src.shape[:2]
        ring = getattr(self, "_bgr_ring", None)
        if ring is None:
            ring = [None] * _PICTURE_RING
            self._bgr_ring = ring
            self._bgr_ring_idx = 0
        slot = int(getattr(self, "_bgr_ring_idx", 0))
        self._bgr_ring_idx = (slot + 1) % len(ring)
        dst = ring[slot]
        if dst is None or dst.shape != (h, w, 3) or dst.dtype != np.uint8:
            dst = np.empty((h, w, 3), dtype=np.uint8)
            ring[slot] = dst
        return yuy2_to_bgr(src, dst=dst)

    @property
    def is_connected(self) -> bool:
        return self.running and self.usb_dev.is_open

    @property
    def actual_width(self) -> int:
        g = self.usb_dev.geometry
        return g.eye_w * 2 if self.eye == EYE_BOTH_SBS else g.eye_w

    @property
    def actual_height(self) -> int:
        return self.usb_dev.geometry.eye_h

    @property
    def actual_fps(self) -> int:
        return self.usb_dev.geometry.fps

    def start(self) -> bool:
        """
        Opens the PlayStation 4 Camera USB device (uploading firmware if in bootloader mode)
        and starts the background isochronous capture thread.
        """
        if self.running:
            return True
        # A stream thread that stop() could not wait for (it was uploading the firmware) still owns the camera handle
        old, self._old_thread = self._old_thread, None
        if old is not None and old.is_alive():
            old.join(timeout=10.0)
            if old.is_alive():
                self._old_thread = old
                return False

        if not self._open_device():
            return False

        self.running = True
        self.thread = threading.Thread(
            target=self._iso_stream_loop,
            daemon=True,
            name="PS4IsochStreamThread",
        )
        self.thread.start()
        return True

    def _open_device(self) -> bool:
        """Opens the camera with the settings of this backend (also after every reconnection)."""
        if not self.usb_dev.open(self.target_w, self.target_h, self.target_fps):
            return False
        try:
            self.usb_dev.set_anti_motion_blur(self.anti_motion_blur)
        except Exception:
            pass
        return True

    def stop(self) -> None:
        """
        Stops the isochronous capture loop and releases all WinUSB handles and buffers.
        Cancels any pending overlapped WinUSB I/O before joining so handles are never
        closed underneath an active kernel URB.
        """
        self.running = False
        self._new_frame_event.set()
        th = self.thread
        if th and th.is_alive():
            h_file = getattr(self.usb_dev, "h_file", None)
            if h_file and self.api.available:
                try:
                    self.api.kernel32.CancelIoEx(h_file, None)
                except Exception:
                    pass
            th.join(timeout=2.5)
        self.thread = None
        if th is None or not th.is_alive():
            self.usb_dev.close()
        else:
            self._old_thread = th

    def _ensure_demuxed(self) -> bool:
        """
        Lazily demuxes the latest raw ISP frame into synchronized Left/Right YUY2 planes
        strictly when a consumer reads a frame (zero wasted demux on skipped 60 Hz USB frames).
        """
        with self.lock:
            seq = self._frame_seq
            if seq == 0:
                return False
            if self._demuxed_seq == seq and self._left_yuy2 is not None and self._right_yuy2 is not None:
                return True
            slot_idx = self._latest_raw_slot
            geom = self._latest_geom
            if slot_idx is None or geom is None or self._raw_slots[slot_idx] is None:
                return self._left_yuy2 is not None and self._right_yuy2 is not None
            self._slot_readers[slot_idx] += 1
            raw_buf = self._raw_slots[slot_idx]
            frame_pts = self._hardware_pts
            frame_ts_ms = self._timestamp_ms
            frame_perf = self._last_frame_perf

        try:
            target_shape = (geom.eye_h, geom.eye_w, 2)
            l_buf = getattr(self, "_left_yuy2_buf", None)
            if l_buf is None or l_buf.shape != target_shape:
                l_buf = np.empty(target_shape, dtype=np.uint8)
                self._left_yuy2_buf = l_buf
            r_buf = getattr(self, "_right_yuy2_buf", None)
            if r_buf is None or r_buf.shape != target_shape:
                r_buf = np.empty(target_shape, dtype=np.uint8)
                self._right_yuy2_buf = r_buf
            left_yuy2, right_yuy2 = demux_stereo_frame_yuy2(
                raw_buf, geom, dst_left=l_buf, dst_right=r_buf
            )
        finally:
            with self.lock:
                self._slot_readers[slot_idx] = max(0, self._slot_readers[slot_idx] - 1)

        with self.lock:
            if seq >= self._demuxed_seq:
                self._left_yuy2 = left_yuy2
                self._right_yuy2 = right_yuy2
                self._demuxed_seq = seq
                self._demuxed_pts = frame_pts
                self._demuxed_ts_ms = frame_ts_ms
                self._demuxed_perf = frame_perf
        return True

    def read_frame(self, only_new: bool = False) -> Optional[np.ndarray]:
        """
        Returns the latest BGR frame for the selected eye (Right Eye by default),
        converting from YUY2 lazily on consumption.
        If `only_new=True`, returns None when no new hardware frame has arrived since the last call.
        """
        with self.lock:
            if self._frame_seq == 0:
                return None
            if only_new and self._frame_seq == self._last_consumed_seq:
                return None

        if not self._ensure_demuxed():
            return None

        with self.lock:
            dseq = self._demuxed_seq
            active_eye = self.eye
            if (
                self._bgr_seq == dseq
                and self._bgr_eye == active_eye
                and self._selected_bgr is not None
            ):
                self._last_consumed_seq = dseq
                return self._selected_bgr
            left_yuy2 = self._left_yuy2
            right_yuy2 = self._right_yuy2
            if left_yuy2 is None or right_yuy2 is None:
                return None

        selected_bgr = self._compose_selected_bgr_unlocked(left_yuy2, right_yuy2, active_eye)

        with self.lock:
            if dseq >= self._bgr_seq or self._bgr_eye != active_eye:
                self._selected_bgr = selected_bgr
                self._bgr_seq = dseq
                self._bgr_eye = active_eye
            self._last_consumed_seq = dseq
            return selected_bgr

    def wait_for_new_frame(self, timeout: float = 0.015) -> bool:
        """
        Event-driven wakeup for LatestFrameCamera: returns immediately if an unconsumed
        hardware frame is already latched, otherwise blocks on `_new_frame_event`.
        """
        with self.lock:
            if not self.running:
                return False
            if self._frame_seq > 0 and self._frame_seq != self._last_consumed_seq:
                return True
            self._new_frame_event.clear()
        return bool(self._new_frame_event.wait(timeout=max(0.001, float(timeout))))

    def read_synced_pair(
        self, only_new: bool = False
    ) -> Optional[tuple[np.ndarray, Optional[np.ndarray], int, int, float]]:
        """
        Atomically returns (primary_bgr, secondary_mono, hardware_pts, seq, capture_perf)
        extracted from the EXACT same demuxed dual-sensor hardware frame (`_demuxed_seq`).
        Eliminates 1-frame (16.6 ms @ 60 FPS) stereo eye temporal desynchronization.
        """
        with self.lock:
            if self._frame_seq == 0:
                return None
            if only_new and self._frame_seq == self._last_consumed_seq:
                return None

        if not self._ensure_demuxed():
            return None

        with self.lock:
            dseq = self._demuxed_seq
            active_eye = self.eye
            left_yuy2 = self._left_yuy2
            right_yuy2 = self._right_yuy2
            if left_yuy2 is None or right_yuy2 is None:
                return None
            pts = self._demuxed_pts
            cap_perf = self._demuxed_perf
            if active_eye in (EYE_LEFT, EYE_RIGHT):
                sec_plane = right_yuy2[:, :, 0] if active_eye == EYE_LEFT else left_yuy2[:, :, 0]
                m_ring = getattr(self, "_secondary_mono_ring", None)
                if m_ring is None:
                    m_ring = [None] * _PICTURE_RING
                    self._secondary_mono_ring = m_ring
                    self._secondary_mono_ring_idx = 0
                m_slot = int(getattr(self, "_secondary_mono_ring_idx", 0))
                self._secondary_mono_ring_idx = (m_slot + 1) % len(m_ring)
                dst_mono = m_ring[m_slot]
                if dst_mono is None or dst_mono.shape != sec_plane.shape or dst_mono.dtype != np.uint8:
                    dst_mono = np.empty(sec_plane.shape, dtype=np.uint8)
                    m_ring[m_slot] = dst_mono
                np.copyto(dst_mono, sec_plane)
                secondary_mono = dst_mono
            else:
                secondary_mono = None
            cached_bgr = (
                self._selected_bgr
                if (self._bgr_seq == dseq and self._bgr_eye == active_eye and self._selected_bgr is not None)
                else None
            )
            if cached_bgr is not None:
                self._last_consumed_seq = dseq
                return cached_bgr, secondary_mono, pts, dseq, cap_perf

        selected_bgr = self._compose_selected_bgr_unlocked(left_yuy2, right_yuy2, active_eye)

        with self.lock:
            if dseq >= self._bgr_seq or self._bgr_eye != active_eye:
                self._selected_bgr = selected_bgr
                self._bgr_seq = dseq
                self._bgr_eye = active_eye
            self._last_consumed_seq = dseq
            return selected_bgr, secondary_mono, pts, dseq, cap_perf

    def read_left_mono(self) -> Optional[np.ndarray]:
        """
        Returns the latest synchronized Left Eye single-channel 8-bit luminance plane (H, W)
        directly from the raw YUY2 buffer without converting to 3-channel BGR.
        Ultra-fast (<0.08 ms), eliminates redundant YUY2->BGR color conversion overhead.
        """
        if not self._ensure_demuxed():
            return None
        with self.lock:
            if self._left_yuy2 is None:
                return None
            return np.ascontiguousarray(self._left_yuy2[:, :, 0])

    def read_right_mono(self) -> Optional[np.ndarray]:
        """
        Returns the latest synchronized Right Eye single-channel 8-bit luminance plane (H, W)
        directly from the raw YUY2 buffer without converting to 3-channel BGR.
        Used by Stereo Vision when the Left Eye is selected as the primary tracking lens.
        """
        if not self._ensure_demuxed():
            return None
        with self.lock:
            if self._right_yuy2 is None:
                return None
            return np.ascontiguousarray(self._right_yuy2[:, :, 0])

    def read_left_frame(self, mono: bool = False) -> Optional[np.ndarray]:
        """
        Returns the latest synchronized Left Eye BGR (or 8-bit luminance if mono=True) frame
        without re-converting the Right Eye.
        Used by Stereo Vision when the Right Eye was already read via `read_frame()`.
        """
        if mono:
            return self.read_left_mono()
        if not self._ensure_demuxed():
            return None
        with self.lock:
            if self._left_yuy2 is None:
                return None
            if (
                self.eye == EYE_LEFT
                and self._bgr_seq == self._demuxed_seq
                and self._bgr_eye == EYE_LEFT
                and self._selected_bgr is not None
            ):
                return self._selected_bgr
            left_copy = self._left_yuy2.copy()
        return yuy2_to_bgr(left_copy)

    def read_stereo_frames(self, only_new: bool = False) -> Optional[dict]:
        """
        Returns both Left and Right sensor frames along with hardware PTS and host timestamp
        for dual-sensor / 3D stereo processing modules:
            {
                "right_bgr": np.ndarray,
                "left_bgr": np.ndarray,
                "right_yuy2": np.ndarray,
                "left_yuy2": np.ndarray,
                "pts": int,
                "timestamp_ms": int,
                "seq": int,
            }
        Reuses the pre-converted `_selected_bgr` buffer for the active eye when fresh.
        """
        with self.lock:
            if self._frame_seq == 0:
                return None
            if only_new and self._frame_seq == self._last_consumed_seq:
                return None

        if not self._ensure_demuxed():
            return None

        with self.lock:
            if self._left_yuy2 is None or self._right_yuy2 is None:
                return None
            dseq = self._demuxed_seq
            self._last_consumed_seq = dseq
            left_copy = self._left_yuy2.copy()
            right_copy = self._right_yuy2.copy()
            active_eye = self.eye
            cached_bgr = (
                self._selected_bgr
                if (self._bgr_seq == dseq and self._bgr_eye == active_eye)
                else None
            )
            pts = self._demuxed_pts
            ts_ms = self._demuxed_ts_ms
            seq = dseq

        if active_eye == EYE_RIGHT and cached_bgr is not None:
            right_bgr = cached_bgr
            left_bgr = yuy2_to_bgr(left_copy)
        elif active_eye == EYE_LEFT and cached_bgr is not None:
            left_bgr = cached_bgr
            right_bgr = yuy2_to_bgr(right_copy)
        else:
            right_bgr = yuy2_to_bgr(right_copy)
            left_bgr = yuy2_to_bgr(left_copy)

        return {
            "right_bgr": right_bgr,
            "left_bgr": left_bgr,
            "right_yuy2": right_copy,
            "left_yuy2": left_copy,
            "pts": pts,
            "timestamp_ms": ts_ms,
            "seq": seq,
        }

    def _publish_raw_frame(self, accum_np: np.ndarray, geom: IspGeometry, pts: int) -> None:
        """
        Latches a completed raw ISP frame into the triple-buffered raw ring with zero demux
        or YUY2->BGR conversion on the 60 Hz USB capture thread (converted lazily on read).
        """
        now_perf = time.perf_counter()
        now_ms = int(time.time() * 1000)
        nbytes = int(geom.frame_bytes)

        with self.lock:
            write_slot = None
            for cand in (0, 1, 2):
                if cand != self._latest_raw_slot and self._slot_readers[cand] == 0:
                    write_slot = cand
                    break
            if write_slot is None:
                # All 3 slots currently held by concurrent readers; skip latch rather than corrupting in-flight read
                return
            buf = self._raw_slots[write_slot]
            if buf is None or buf.size != nbytes:
                buf = np.empty(nbytes, dtype=np.uint8)
                self._raw_slots[write_slot] = buf

        np.copyto(buf, accum_np[:nbytes])

        with self.lock:
            self._latest_raw_slot = write_slot
            self._latest_geom = geom
            self._hardware_pts = int(pts)
            self._timestamp_ms = max(now_ms, self._timestamp_ms + 1)
            self._last_frame_perf = now_perf
            self._frame_seq += 1
            self._new_frame_event.set()

            self._fps_counter += 1
            elapsed = now_perf - self._fps_t0
            if elapsed >= 0.5:
                self.measured_fps = self._fps_counter / elapsed
                self._fps_counter = 0
                self._fps_t0 = now_perf

    def _iso_stream_loop(self) -> None:
        """
        Main background loop managing the 8-URB Overlapped Isochronous Ring
        and automatic hot-plug reconnection.
        """
        try:
            while self.running:
                if not self.usb_dev.is_open:
                    if not self.auto_reconnect:
                        break
                    if not self._open_device():
                        self._note_reconnect_failure("open")
                        self._sleep_while_running(self._reconnect_delay_s())
                        continue

                seq_before = self._frame_seq
                self._run_single_session()

                if self.running and not self.auto_reconnect:
                    ps4_log("WARN", "[PS4-STREAM] USB stream interrupted (auto_reconnect is off).", key="reconnect")
                    break
                if self.running:
                    if self._frame_seq != seq_before:
                        self.reconnect_failures = 0   # it streamed: a fresh drop, not a failing setup
                    else:
                        self._note_reconnect_failure("stream setup")
                    ps4_log("WARN", "[PS4-STREAM] USB stream interrupted; attempting automatic reconnection...", key="reconnect")
                    self.usb_dev.close()
                    self._sleep_while_running(self._reconnect_delay_s())
        finally:
            # stop() gives up waiting after 2.5 s (a firmware upload inside open() can take ~20 s) and then
            # leaves the handle to this thread: close it here, or WinUSB keeps the camera locked for the
            # next session. Skip it if a newer start() already owns the device.
            if not self.auto_reconnect and self.thread is threading.current_thread():
                self.running = False   # is_connected tells the app
                self._new_frame_event.set()
            if not self.running and self.thread in (None, threading.current_thread()):
                self.usb_dev.close()

    RECONNECT_BASE_S = 0.4
    RECONNECT_MAX_S = 5.0

    def _reconnect_delay_s(self) -> float:
        """0.4 s after a drop, doubling with each consecutive failed attempt up to 5 s."""
        return min(self.RECONNECT_MAX_S, self.RECONNECT_BASE_S * (2 ** min(self.reconnect_failures, 8)))

    def _note_reconnect_failure(self, stage: str) -> None:
        self.reconnect_failures += 1
        if self.reconnect_failures in (3, 10) or self.reconnect_failures % 50 == 0:
            ps4_log(
                "ERROR",
                f"[PS4-STREAM] Camera keeps failing to restart ({stage}, {self.reconnect_failures} attempts in a row); "
                f"retrying every {self._reconnect_delay_s():.1f} s. Try another USB 3.0 port or replug the camera.",
            )

    def _sleep_while_running(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while self.running and time.monotonic() < deadline:
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

    def _run_single_session(self) -> None:
        api = self.api
        h_vs = self.usb_dev.h_vs
        if not h_vs:
            return

        geom = self.usb_dev.geometry
        pkt_size = self.usb_dev.max_bytes_per_interval
        num_pkts = ISO_PACKETS_PER_TRANSFER
        num_urb = ISO_NUM_TRANSFERS
        urb_len = num_pkts * pkt_size
        total_buf_size = num_urb * urb_len

        iso_buf = (ctypes.c_uint8 * total_buf_size)()
        iso_buf_addr = ctypes.addressof(iso_buf)

        h_isoch = wintypes.HANDLE()
        if not api.winusb.WinUsb_RegisterIsochBuffer(
            h_vs, ISO_ENDPOINT_IN, iso_buf, total_buf_size, ctypes.byref(h_isoch)
        ):
            err = api.get_last_error()
            ps4_log("ERROR", f"[PS4-STREAM] WinUsb_RegisterIsochBuffer failed (err={err})", key="isoch_register")
            return

        events = [api.kernel32.CreateEventW(None, True, False, None) for _ in range(num_urb)]
        ovs = [OVERLAPPED() for _ in range(num_urb)]
        descs = [(USBD_ISO_PACKET_DESCRIPTOR * num_pkts)() for _ in range(num_urb)]

        frame_bytes = geom.frame_bytes
        max_accum = frame_bytes * 2
        accum_buf = (ctypes.c_uint8 * max_accum)()
        accum_addr = ctypes.addressof(accum_buf)
        accum_np = np.ctypeslib.as_array(accum_buf)

        write_pos = 0
        last_fid = -1
        frame_pts = 0
        frame_done = False  # the frame in progress was published
        whole_t = time.perf_counter()  # last whole frame
        consecutive_timeouts = 0
        consecutive_gen_errors = 0
        urb_submitted = [False] * num_urb

        try:
            # Submit initial isochronous ring
            for i in range(num_urb):
                ovs[i].hEvent = events[i]
                res = api.winusb.WinUsb_ReadIsochPipeAsap(
                    h_isoch,
                    i * urb_len,
                    urb_len,
                    False if i == 0 else True,
                    num_pkts,
                    descs[i],
                    ctypes.byref(ovs[i]),
                )
                if res or api.get_last_error() == ERROR_IO_PENDING:
                    urb_submitted[i] = True
                else:
                    res2 = api.winusb.WinUsb_ReadIsochPipeAsap(
                        h_isoch,
                        i * urb_len,
                        urb_len,
                        False,
                        num_pkts,
                        descs[i],
                        ctypes.byref(ovs[i]),
                    )
                    if res2 or api.get_last_error() == ERROR_IO_PENDING:
                        urb_submitted[i] = True

            if not any(urb_submitted):
                ps4_log("ERROR", "[PS4-STREAM] Failed to submit any initial isochronous URBs.", key="urb_submit")
                return

            urb_idx = 0
            while self.running and self.usb_dev.is_open:
                if not urb_submitted[urb_idx]:
                    api.kernel32.ResetEvent(events[urb_idx])
                    res_retry = api.winusb.WinUsb_ReadIsochPipeAsap(
                        h_isoch,
                        urb_idx * urb_len,
                        urb_len,
                        False,
                        num_pkts,
                        descs[urb_idx],
                        ctypes.byref(ovs[urb_idx]),
                    )
                    if res_retry or api.get_last_error() == ERROR_IO_PENDING:
                        urb_submitted[urb_idx] = True
                    urb_idx = (urb_idx + 1) % num_urb
                    if not any(urb_submitted):
                        break
                    continue

                wait_res = api.kernel32.WaitForSingleObject(events[urb_idx], 500)
                if wait_res != WAIT_OBJECT_0:
                    consecutive_timeouts += 1
                    if consecutive_timeouts >= 4:
                        ps4_log("WARN", "[PS4-STREAM] Isochronous transfer timeout (device unplugged or stalled).", key="isoch_timeout")
                        break
                    continue

                consecutive_timeouts = 0
                got_bytes = wintypes.ULONG(0)
                ok_ov = api.winusb.WinUsb_GetOverlappedResult(
                    h_vs, ctypes.byref(ovs[urb_idx]), ctypes.byref(got_bytes), False
                )
                urb_submitted[urb_idx] = False
                resync_asap = False
                if not ok_ov:
                    err = api.get_last_error()
                    # ERROR_DEVICE_NOT_CONNECTED (1167) or ERROR_BAD_COMMAND (22): truly unplugged/gone.
                    if err in (1167, 22):
                        break
                    # ERROR_GEN_FAILURE (31) on a single xHCI isochronous URB can occur transiently under
                    # CPU/USB bus load without the camera dropping; only reconnect if a full ring fails.
                    if err == 31:
                        consecutive_gen_errors += 1
                        resync_asap = True
                        if consecutive_gen_errors >= num_urb:
                            break
                else:
                    consecutive_gen_errors = 0
                    base_off = urb_idx * urb_len
                    urb_descs = descs[urb_idx]

                    for p in range(num_pkts):
                        length = urb_descs[p].Length
                        if urb_descs[p].Status != 0 or length <= 4:
                            continue

                        pkt_off = urb_descs[p].Offset
                        off = base_off + pkt_off
                        if off < 0 or off + length > total_buf_size:
                            continue

                        b0 = iso_buf[off]
                        b1 = iso_buf[off + 1]
                        hdr12 = (b0 == 0x0C) and (length >= 12) and ((b1 & 0x0C) == 0x0C)
                        strip = 12 if hdr12 else 4

                        if hdr12:
                            fid = b1 & 0x01
                            pts = (
                                iso_buf[off + 2]
                                | (iso_buf[off + 3] << 8)
                                | (iso_buf[off + 4] << 16)
                                | (iso_buf[off + 5] << 24)
                            )
                            # Every packet of a frame has the same camera counter (150 MHz). Another one under the same
                            # FID (more than 1 ms away) means a stretch with two FID changes was lost: another frame.
                            if last_fid >= 0 and (
                                fid != last_fid or 150_000 < ((pts - frame_pts) & 0xFFFFFFFF) < 0x1_0000_0000 - 150_000
                            ):
                                write_pos = 0
                                frame_done = False
                            last_fid = fid
                            frame_pts = pts

                        plen = length - strip
                        if 0 < plen <= max_accum and (off + strip + plen) <= total_buf_size:
                            if write_pos + plen > max_accum:
                                write_pos = 0
                            ctypes.memmove(accum_addr + write_pos, iso_buf_addr + off + strip, plen)
                            write_pos += plen
                            # Published with its last byte, not when the next frame starts (up to 4 ms later)
                            if not frame_done and write_pos >= frame_bytes and last_fid >= 0:
                                frame_done = True
                                whole_t = time.perf_counter()
                                try:
                                    self._publish_raw_frame(accum_np, geom, frame_pts)
                                except Exception as e:
                                    ps4_log("ERROR", f"[PS4-STREAM] Frame latch error: {e}", key="frame_latch")

                # Transfers that complete without ever making a frame look healthy one by one: open the camera again
                if time.perf_counter() - whole_t > 3.0:
                    ps4_log("WARN", "[PS4-STREAM] No whole frame for 3 s: opening the camera again.", key="no_frame")
                    break

                # Re-submit this URB to keep the ring full
                api.kernel32.ResetEvent(events[urb_idx])
                res = api.winusb.WinUsb_ReadIsochPipeAsap(
                    h_isoch,
                    base_off if ok_ov else (urb_idx * urb_len),
                    urb_len,
                    False if resync_asap else True,
                    num_pkts,
                    descs[urb_idx],
                    ctypes.byref(ovs[urb_idx]),
                )
                if res or api.get_last_error() == ERROR_IO_PENDING:
                    urb_submitted[urb_idx] = True
                else:
                    res2 = api.winusb.WinUsb_ReadIsochPipeAsap(
                        h_isoch,
                        urb_idx * urb_len,
                        urb_len,
                        False,
                        num_pkts,
                        descs[urb_idx],
                        ctypes.byref(ovs[urb_idx]),
                    )
                    if res2 or api.get_last_error() == ERROR_IO_PENDING:
                        urb_submitted[urb_idx] = True
                    else:
                        break

                urb_idx = (urb_idx + 1) % num_urb

        finally:
            if self.usb_dev.h_file:
                try:
                    api.kernel32.CancelIoEx(self.usb_dev.h_file, None)
                except Exception:
                    pass
            # Drain all pending overlapped URBs with bounded wait (never hang indefinitely on USB stall)
            dummy_bytes = wintypes.ULONG(0)
            for i in range(num_urb):
                if urb_submitted[i]:
                    try:
                        if events[i]:
                            api.kernel32.WaitForSingleObject(events[i], 300)
                        api.winusb.WinUsb_GetOverlappedResult(
                            h_vs, ctypes.byref(ovs[i]), ctypes.byref(dummy_bytes), False
                        )
                    except Exception:
                        pass
            try:
                api.winusb.WinUsb_UnregisterIsochBuffer(h_isoch)
            except Exception:
                pass
            for ev in events:
                if ev:
                    try:
                        api.kernel32.CloseHandle(ev)
                    except Exception:
                        pass
