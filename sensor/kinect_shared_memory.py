"""
Shared Memory IPC Bridge for Just Dance PC (Legacy Offline 2018).
Provides atomic seqlock buffers consumed by tools/Legacy20.dll / Legacy20_x64.dll (JDB2 + JMI1/JMI2):
1. Pose Bridge V1: Local\\LegacyWebcamKinectPose (344 bytes, JDP1)
2. Pose Bridge V2: Local\\LegacyWebcamKinectPoseV2 (664 bytes, JDP2, 1-2 Players)
3. Image & Mask Bridge V1 & V2: Local\\LegacyWebcamKinectImage & V2 (1,305,632 bytes, JMI1 & JMI2)
4. Coach X Bridge: Local\\LegacyWebcamKinectCoachX (28 bytes, JXC1)
"""
import mmap
import struct
import threading
import time
from typing import Optional
import cv2
import numpy as np

from .ipc_names import ipc_name

# --- 1. Pose Bridge Constants (344 bytes) ---
JOINT_COUNT = 20
HEADER_FMT = '<IIIIQ'
JOINT_FMT = '<ffff'
MAGIC = 0x3150444A  # 'JDP1'
VERSION = 1
SHARED_NAME = r'Local\LegacyWebcamKinectPose'
SHARED_SIZE = struct.calcsize(HEADER_FMT) + JOINT_COUNT * struct.calcsize(JOINT_FMT)  # 344 bytes

JOINT_NAMES = [
    "HipCenter",       # 0
    "Spine",           # 1
    "ShoulderCenter",  # 2
    "Head",            # 3
    "ShoulderLeft",    # 4
    "ElbowLeft",       # 5
    "WristLeft",       # 6
    "HandLeft",        # 7
    "ShoulderRight",   # 8
    "ElbowRight",      # 9
    "WristRight",      # 10
    "HandRight",       # 11
    "HipLeft",         # 12
    "KneeLeft",        # 13
    "AnkleLeft",       # 14
    "FootLeft",        # 15
    "HipRight",        # 16
    "KneeRight",       # 17
    "AnkleRight",      # 18
    "FootRight"        # 19
]

# Neutral standing pose fallback (in Kinect coordinates: X, Y, Z, Conf)
NEUTRAL_POSE = [
    (0.00,  0.00, 2.0, 1.0),  # 0 HipCenter
    (0.00,  0.25, 2.0, 1.0),  # 1 Spine
    (0.00,  0.50, 2.0, 1.0),  # 2 ShoulderCenter
    (0.00,  0.70, 2.0, 1.0),  # 3 Head
    (-0.20, 0.45, 2.0, 1.0),  # 4 ShoulderLeft
    (-0.25, 0.20, 2.0, 1.0),  # 5 ElbowLeft
    (-0.27, 0.00, 2.0, 1.0),  # 6 WristLeft
    (-0.28,-0.07, 2.0, 1.0),  # 7 HandLeft
    (0.20,  0.45, 2.0, 1.0),  # 8 ShoulderRight
    (0.25,  0.20, 2.0, 1.0),  # 9 ElbowRight
    (0.27,  0.00, 2.0, 1.0),  # 10 WristRight
    (0.28, -0.07, 2.0, 1.0),  # 11 HandRight
    (-0.10,-0.05, 2.0, 1.0),  # 12 HipLeft
    (-0.10,-0.50, 2.0, 1.0),  # 13 KneeLeft
    (-0.10,-0.90, 2.0, 1.0),  # 14 AnkleLeft
    (-0.10,-0.95, 2.0, 1.0),  # 15 FootLeft
    (0.10, -0.05, 2.0, 1.0),  # 16 HipRight
    (0.10, -0.50, 2.0, 1.0),  # 17 KneeRight
    (0.10, -0.90, 2.0, 1.0),  # 18 AnkleRight
    (0.10, -0.95, 2.0, 1.0),  # 19 FootRight
]

FULL_JOINTS_FMT = '<' + 'ffff' * JOINT_COUNT
ZERO_JOINTS_BYTES = struct.pack(FULL_JOINTS_FMT, *([0.0] * (JOINT_COUNT * 4)))

# --- 1.1 Multi-Pose Bridge Constants (664 bytes, JDP2) ---
MAX_PLAYERS = 2
MULTI_MAGIC = 0x3250444A  # 'JDP2'
MULTI_VERSION = 2
MULTI_SHARED_NAME = r'Local\LegacyWebcamKinectPoseV2'
MULTI_SHARED_SIZE = struct.calcsize(HEADER_FMT) + (JOINT_COUNT * struct.calcsize(JOINT_FMT) * MAX_PLAYERS)  # 664 bytes

# --- 1.2 Kinect v2 / Durango 25-Joint Body Bridge Constants (4,976 bytes, JDB2 v2, 6 slots) ---
BODY25_MAX_PLAYERS = 6
BODY25_JOINT_COUNT = 25
BODY25_MAGIC = 0x3242444A  # 'JDB2'
BODY25_VERSION = 2
BODY25_SHARED_NAME = r'Local\LegacyWebcamKinectBody25'
BODY25_HEADER_FMT = '<IIIIQfI'  # magic, version, seq, tracked_mask, timestamp_ms, floor_y, head_uv_packed (32 bytes)
BODY25_JOINTS_FMT = '<' + 'ffff' * BODY25_JOINT_COUNT  # 400 bytes
BODY25_ORIENTS_FMT = '<' + 'ffff' * BODY25_JOINT_COUNT  # 400 bytes (qx, qy, qz, qw)
BODY25_META_FMT = '<ffIIII'  # lean_x, lean_y, hand_l_state, hand_r_state, hand_l_conf, hand_r_conf (24 bytes)
BODY25_SLOT_SIZE = (
    struct.calcsize(BODY25_JOINTS_FMT)
    + struct.calcsize(BODY25_ORIENTS_FMT)
    + struct.calcsize(BODY25_META_FMT)
)  # 824 bytes
BODY25_SHARED_SIZE = struct.calcsize(BODY25_HEADER_FMT) + (BODY25_SLOT_SIZE * BODY25_MAX_PLAYERS)  # 4,976 bytes
ZERO_BODY25_SLOT_BYTES = b'\x00' * BODY25_SLOT_SIZE
ZERO_BODY25_ALL_SLOTS_BYTES = ZERO_BODY25_SLOT_BYTES * BODY25_MAX_PLAYERS
IDENTITY_ORIENTS_25 = [(0.0, 0.0, 0.0, 1.0)] * BODY25_JOINT_COUNT

BODY25_JOINT_NAMES = [
    "SpineBase",      # 0
    "SpineMid",       # 1
    "Neck",           # 2
    "Head",           # 3
    "ShoulderLeft",   # 4
    "ElbowLeft",      # 5
    "WristLeft",      # 6
    "HandLeft",       # 7
    "ShoulderRight",  # 8
    "ElbowRight",     # 9
    "WristRight",     # 10
    "HandRight",      # 11
    "HipLeft",        # 12
    "KneeLeft",       # 13
    "AnkleLeft",      # 14
    "FootLeft",       # 15
    "HipRight",       # 16
    "KneeRight",      # 17
    "AnkleRight",     # 18
    "FootRight",      # 19
    "SpineShoulder",  # 20
    "HandTipLeft",    # 21
    "ThumbLeft",      # 22
    "HandTipRight",   # 23
    "ThumbRight",     # 24
]

# --- 2. Image & Mask Bridge Constants (1,305,632 bytes) ---
IMAGE_SHARED_NAME = r'Local\LegacyWebcamKinectImage'
IMAGE_MAGIC = 0x31494D4A   # 'JMI1'
IMAGE_VERSION = 1
IMAGE_W = 640
IMAGE_H = 480
MASK_W = 320
MASK_H = 240
IMAGE_HEADER_FMT = '<IIIIIIQ'  # magic, version, seq, tracked, width, height, timestamp_ms (32 bytes)
IMAGE_HEADER_SIZE = struct.calcsize(IMAGE_HEADER_FMT)
IMAGE_BGRA_SIZE = IMAGE_W * IMAGE_H * 4    # 1,228,800 bytes
IMAGE_MASK_SIZE = MASK_W * MASK_H          # 76,800 bytes
IMAGE_SHARED_SIZE = IMAGE_HEADER_SIZE + IMAGE_BGRA_SIZE + IMAGE_MASK_SIZE  # 1,305,632 bytes

MULTI_IMAGE_SHARED_NAME = r'Local\LegacyWebcamKinectImageV2'
MULTI_IMAGE_MAGIC = 0x32494D4A   # 'JMI2'
MULTI_IMAGE_VERSION = 2

ZERO_BGRA_BYTES = b'\x00' * IMAGE_BGRA_SIZE
ZERO_MASK_BYTES = b'\x00' * IMAGE_MASK_SIZE

# --- 3. Coach X Bridge Constants (28 bytes) ---
COACHX_SHARED_NAME = r'Local\LegacyWebcamKinectCoachX'
COACHX_MAGIC = 0x3143584A  # 'JXC1'
COACHX_VERSION = 1
COACHX_HEADER_FMT = '<IIIIfQ'  # magic, version, seq, enabled, coachX, timestamp_ms (28 bytes)
COACHX_SHARED_SIZE = struct.calcsize(COACHX_HEADER_FMT)


class KinectSharedMemory:
    """
    Manages the 344-byte skeleton tracking memory buffer (JDP1).
    """
    def __init__(self, tagname=SHARED_NAME):
        self.tagname = tagname
        self.mm = None
        self.seq = 0
        self.is_connected = False
        self._lock = threading.RLock()
        self._init_shared_memory()

    def _init_shared_memory(self):
        with self._lock:
            try:
                self.mm = mmap.mmap(-1, SHARED_SIZE, tagname=ipc_name(self.tagname))
                self.is_connected = True
                self.write_empty()
                print(f"[OK] Shared Memory Pose: {self.tagname} ({SHARED_SIZE} bytes)")
            except Exception as e:
                self.is_connected = False
                print(f"[ERROR] Failed to initialize pose shared memory {self.tagname}: {e}")

    def write_pose(self, joints, tracked=True):
        with self._lock:
            if not self.is_connected or self.mm is None:
                return False

            odd_written = False
            try:
                ts_ms = int(time.time() * 1000)
                tracked_val = 1 if tracked and joints else 0

                # Pack payload BEFORE opening odd seqlock window (sub-microsecond contention)
                if joints and tracked_val == 1:
                    flat_floats = []
                    count = min(len(joints), JOINT_COUNT)
                    for i in range(count):
                        x, y, z, conf = joints[i]
                        flat_floats.extend((float(x), float(y), float(z), float(conf)))
                    if count < JOINT_COUNT:
                        flat_floats.extend([0.0] * ((JOINT_COUNT - count) * 4))
                    payload_bytes = struct.pack(FULL_JOINTS_FMT, *flat_floats)
                else:
                    payload_bytes = ZERO_JOINTS_BYTES

                self.seq = ((self.seq + 2) | 1) & 0xFFFFFFFF
                hdr_bytes = struct.pack(HEADER_FMT, MAGIC, VERSION, self.seq, tracked_val, ts_ms)

                # Publish odd seq at offset 8 FIRST so readers never observe torn payload
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = True

                self.mm.seek(0)
                self.mm.write(hdr_bytes + payload_bytes)

                self.seq = (self.seq + 1) & 0xFFFFFFFF
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = False
                return True
            except Exception as e:
                if odd_written and self.mm is not None:
                    try:
                        self.seq = (self.seq + 1) & 0xFFFFFFFF
                        self.mm.seek(8)
                        self.mm.write(struct.pack('<II', self.seq, 0))
                    except Exception:
                        pass
                print(f"[WARN] Error writing pose: {e}")
                return False

    def write_empty(self):
        return self.write_pose(None, tracked=False)

    def close(self):
        with self._lock:
            if self.mm is not None:
                try:
                    self.write_empty()
                    self.mm.close()
                except Exception:
                    pass
                self.mm = None
                self.is_connected = False


class KinectMultiPoseSharedMemory:
    """
    Manages the 664-byte dual skeleton tracking memory buffer (JDP2).
    Consumed preferentially by Legacy10.dll / Kinect10.dll.
    Preserves absolute metric camera-space coordinates without auto-centering,
    enabling dancer slot selection and 2-player tracking in Just Dance PC.
    """
    def __init__(self, tagname=MULTI_SHARED_NAME):
        self.tagname = tagname
        self.mm = None
        self.seq = 0
        self.is_connected = False
        self._lock = threading.RLock()
        self._init_shared_memory()

    def _init_shared_memory(self):
        with self._lock:
            try:
                self.mm = mmap.mmap(-1, MULTI_SHARED_SIZE, tagname=ipc_name(self.tagname))
                self.is_connected = True
                self.write_empty()
                print(f"[OK] Shared Memory Pose V2: {self.tagname} ({MULTI_SHARED_SIZE} bytes)")
            except Exception as e:
                self.is_connected = False
                print(f"[ERROR] Failed to initialize pose V2 shared memory {self.tagname}: {e}")

    def write_poses(self, players, tracked=True):
        with self._lock:
            if not self.is_connected or self.mm is None:
                return False

            odd_written = False
            try:
                if not players or not tracked:
                    return self.write_empty()

                if isinstance(players[0], (tuple, list)) and len(players[0]) == 4 and isinstance(players[0][0], (int, float)):
                    bodies = [players, None]
                else:
                    bodies = list(players[:MAX_PLAYERS])
                    while len(bodies) < MAX_PLAYERS:
                        bodies.append(None)

                tracked_mask = sum(1 << i for i, b in enumerate(bodies) if b is not None and len(b) > 0 and tracked)
                if tracked_mask == 0:
                    return self.write_empty()

                ts_ms = int(time.time() * 1000)

                # Pack all slot bytes BEFORE opening odd seqlock window
                slot_chunks = []
                for body in bodies:
                    if body and tracked_mask > 0:
                        flat_floats = []
                        count = min(len(body), JOINT_COUNT)
                        for i in range(count):
                            x, y, z, conf = body[i]
                            flat_floats.extend((float(x), float(y), float(z), float(conf)))
                        if count < JOINT_COUNT:
                            flat_floats.extend([0.0] * ((JOINT_COUNT - count) * 4))
                        slot_chunks.append(struct.pack(FULL_JOINTS_FMT, *flat_floats))
                    else:
                        slot_chunks.append(ZERO_JOINTS_BYTES)

                self.seq = ((self.seq + 2) | 1) & 0xFFFFFFFF
                hdr_bytes = struct.pack(HEADER_FMT, MULTI_MAGIC, MULTI_VERSION, self.seq, tracked_mask, ts_ms)

                # Publish odd seq at offset 8 FIRST before overwriting header + slots
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = True

                self.mm.seek(0)
                self.mm.write(hdr_bytes + b"".join(slot_chunks))

                self.seq = (self.seq + 1) & 0xFFFFFFFF
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = False
                return True
            except Exception as e:
                if odd_written and self.mm is not None:
                    try:
                        self.seq = (self.seq + 1) & 0xFFFFFFFF
                        self.mm.seek(8)
                        self.mm.write(struct.pack('<II', self.seq, 0))
                    except Exception:
                        pass
                print(f"[WARN] Error writing pose V2 to shared memory: {e}")
                return False

    def write_empty(self):
        with self._lock:
            if not self.is_connected or self.mm is None:
                return False
            odd_written = False
            try:
                self.seq = ((self.seq + 2) | 1) & 0xFFFFFFFF
                ts_ms = int(time.time() * 1000)
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = True
                self.mm.seek(0)
                self.mm.write(struct.pack(HEADER_FMT, MULTI_MAGIC, MULTI_VERSION, self.seq, 0, ts_ms))
                self.mm.write(ZERO_JOINTS_BYTES)
                self.mm.write(ZERO_JOINTS_BYTES)
                self.seq = (self.seq + 1) & 0xFFFFFFFF
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = False
                return True
            except Exception:
                if odd_written and self.mm is not None:
                    try:
                        self.seq = (self.seq + 1) & 0xFFFFFFFF
                        self.mm.seek(8)
                        self.mm.write(struct.pack('<II', self.seq, 0))
                    except Exception:
                        pass
                return False

    def close(self):
        with self._lock:
            if self.mm is not None:
                try:
                    self.write_empty()
                    self.mm.close()
                except Exception:
                    pass
                self.mm = None
                self.is_connected = False


def expand_joints20_to_body25(joints_20):
    """
    Promotes a 20-joint Kinect v1 skeleton to a 25-joint Kinect v2 (Durango) dictionary
    so fallback/legacy callers seamlessly populate JDB2 with Neck, SpineShoulder, HandTip and Thumb.
    """
    if not joints_20 or len(joints_20) < 20:
        return None
    j20 = list(joints_20[:20])
    spine_sh = j20[2]
    head = j20[3]
    neck = (
        spine_sh[0] + 0.52 * (head[0] - spine_sh[0]),
        spine_sh[1] + 0.52 * (head[1] - spine_sh[1]),
        spine_sh[2] + 0.52 * (head[2] - spine_sh[2]),
        min(spine_sh[3], head[3]),
    )

    def _extrap_tip_thumb(wrist, hand, side_sign):
        dx, dy, dz = hand[0] - wrist[0], hand[1] - wrist[1], hand[2] - wrist[2]
        n = (dx * dx + dy * dy + dz * dz) ** 0.5
        if n > 1e-4:
            ux, uy, uz = dx / n, dy / n, dz / n
        else:
            ux, uy, uz = 0.0, -1.0, 0.0
        tip = (hand[0] + ux * 0.075, hand[1] + uy * 0.075, hand[2] + uz * 0.075, hand[3])
        # Thumb sits slightly medial/anterior to palm center
        thumb = (
            wrist[0] + dx * 0.65 + side_sign * 0.032,
            wrist[1] + dy * 0.65 + 0.015,
            wrist[2] + dz * 0.65 - 0.015,
            hand[3],
        )
        return tip, thumb

    tip_l, thumb_l = _extrap_tip_thumb(j20[6], j20[7], 1.0)
    tip_r, thumb_r = _extrap_tip_thumb(j20[10], j20[11], -1.0)

    j25 = list(j20)
    j25[2] = neck
    j25.extend([spine_sh, tip_l, thumb_l, tip_r, thumb_r])

    hip = j20[0]
    lean_x = max(-1.0, min(1.0, (spine_sh[0] - hip[0]) / 0.35))
    lean_y = max(-1.0, min(1.0, (hip[2] - spine_sh[2]) / 0.35))
    return {
        "joints": j25,
        "orientations": IDENTITY_ORIENTS_25,
        "lean": (lean_x, lean_y),
        "hand_left_state": 2,   # HandState_Open
        "hand_right_state": 2,  # HandState_Open
        "hand_left_conf": 1,    # TrackingConfidence_High
        "hand_right_conf": 1,   # TrackingConfidence_High
    }


class KinectBody25SharedMemory:
    """
    Manages the 4,976-byte Kinect v2 / Durango 25-joint body memory buffer (JDB2 v2, 6 slots)
    consumed directly by tools/Legacy20_x64.dll (Kinect20.dll COM proxy).
    """
    def __init__(self, tagname=BODY25_SHARED_NAME):
        self.tagname = tagname
        self.mm = None
        self.seq = 0
        self.is_connected = False
        self._lock = threading.RLock()
        self._init_shared_memory()

    def _init_shared_memory(self):
        with self._lock:
            try:
                self.mm = mmap.mmap(-1, BODY25_SHARED_SIZE, tagname=ipc_name(self.tagname))
                self.is_connected = True
                self.write_empty()
                print(f"[OK] Shared Memory Body25 (Durango): {self.tagname} ({BODY25_SHARED_SIZE} bytes)")
            except Exception as e:
                self.is_connected = False
                print(f"[ERROR] Failed to initialize Body25 shared memory {self.tagname}: {e}")

    @staticmethod
    def _pack_head_uv(head_uv) -> int:
        """Packs normalized (u, v) in [0..1] into uint32 (v_q16 << 16) | u_q16; 0 means unset."""
        if not head_uv or len(head_uv) < 2:
            return 0
        try:
            u = float(head_uv[0])
            v = float(head_uv[1])
            if u != u or v != v:  # NaN guard
                return 0
            u_q16 = max(1, min(65535, int(round(max(0.0, min(1.0, u)) * 65535.0))))
            v_q16 = max(1, min(65535, int(round(max(0.0, min(1.0, v)) * 65535.0))))
            return (v_q16 << 16) | u_q16
        except (TypeError, ValueError):
            return 0

    def write_bodies(self, bodies, tracked=True, floor_y: float = 0.90, head_uv=None):
        """
        Writes 1..6 Kinect v2 body dictionaries (each with 'joints'[25], 'orientations'[25],
        'lean'(x,y), and hand states) atomically under seqlock.
        """
        with self._lock:
            if not self.is_connected or self.mm is None:
                return False

            odd_written = False
            try:
                if not tracked or not bodies:
                    return self.write_empty()

                if isinstance(bodies, dict):
                    slots = [bodies] + [None] * (BODY25_MAX_PLAYERS - 1)
                else:
                    slots = list(bodies[:BODY25_MAX_PLAYERS])
                    while len(slots) < BODY25_MAX_PLAYERS:
                        slots.append(None)

                tracked_mask = sum(
                    1 << i for i, b in enumerate(slots)
                    if b is not None and b.get("joints") and len(b["joints"]) >= BODY25_JOINT_COUNT
                )
                if tracked_mask == 0:
                    return self.write_empty()

                ts_ms = int(time.time() * 1000)
                head_uv_packed = self._pack_head_uv(head_uv)

                # Pack all 25-joint slot payloads BEFORE opening odd seqlock window
                slot_chunks = []
                for slot in slots:
                    if slot is not None and slot.get("joints") and len(slot["joints"]) >= BODY25_JOINT_COUNT:
                        j_flat = []
                        for x, y, z, conf in slot["joints"][:BODY25_JOINT_COUNT]:
                            j_flat.extend((float(x), float(y), float(z), float(conf)))
                        orients = slot.get("orientations") or IDENTITY_ORIENTS_25
                        o_flat = []
                        for idx in range(BODY25_JOINT_COUNT):
                            if idx < len(orients):
                                qx, qy, qz, qw = orients[idx]
                                o_flat.extend((float(qx), float(qy), float(qz), float(qw)))
                            else:
                                o_flat.extend((0.0, 0.0, 0.0, 1.0))
                        lx, ly = slot.get("lean", (0.0, 0.0))
                        slot_chunks.append(
                            struct.pack(BODY25_JOINTS_FMT, *j_flat)
                            + struct.pack(BODY25_ORIENTS_FMT, *o_flat)
                            + struct.pack(
                                BODY25_META_FMT,
                                float(lx),
                                float(ly),
                                int(slot.get("hand_left_state", 2)),
                                int(slot.get("hand_right_state", 2)),
                                int(slot.get("hand_left_conf", 1)),
                                int(slot.get("hand_right_conf", 1)),
                            )
                        )
                    else:
                        slot_chunks.append(ZERO_BODY25_SLOT_BYTES)

                self.seq = ((self.seq + 2) | 1) & 0xFFFFFFFF
                hdr_bytes = struct.pack(
                    BODY25_HEADER_FMT,
                    BODY25_MAGIC,
                    BODY25_VERSION,
                    self.seq,
                    tracked_mask,
                    ts_ms,
                    float(floor_y),
                    head_uv_packed,
                )

                # Publish odd seq at offset 8 FIRST before overwriting header + Body25 slots
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = True

                self.mm.seek(0)
                self.mm.write(hdr_bytes + b"".join(slot_chunks))

                self.seq = (self.seq + 1) & 0xFFFFFFFF
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = False
                return True
            except Exception as e:
                if odd_written and self.mm is not None:
                    try:
                        self.seq = (self.seq + 1) & 0xFFFFFFFF
                        self.mm.seek(8)
                        self.mm.write(struct.pack('<II', self.seq, 0))
                    except Exception:
                        pass
                print(f"[WARN] Error writing Body25 to shared memory: {e}")
                return False

    def write_empty(self):
        with self._lock:
            if not self.is_connected or self.mm is None:
                return False
            odd_written = False
            try:
                self.seq = ((self.seq + 2) | 1) & 0xFFFFFFFF
                ts_ms = int(time.time() * 1000)
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = True
                self.mm.seek(0)
                self.mm.write(struct.pack(
                    BODY25_HEADER_FMT, BODY25_MAGIC, BODY25_VERSION, self.seq, 0, ts_ms, 0.90, 0
                ))
                self.mm.write(ZERO_BODY25_ALL_SLOTS_BYTES)
                self.seq = (self.seq + 1) & 0xFFFFFFFF
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = False
                return True
            except Exception:
                if odd_written and self.mm is not None:
                    try:
                        self.seq = (self.seq + 1) & 0xFFFFFFFF
                        self.mm.seek(8)
                        self.mm.write(struct.pack('<II', self.seq, 0))
                    except Exception:
                        pass
                return False

    def close(self):
        with self._lock:
            if self.mm is not None:
                try:
                    self.write_empty()
                    self.mm.close()
                except Exception:
                    pass
                self.mm = None
                self.is_connected = False


class KinectImageSharedMemory:
    """
    Manages the 1,305,632-byte image and player segmentation mask buffer.
    Populates both:
      - Local\\LegacyWebcamKinectImage (JMI1, version 1, mask with 255 for any active player)
      - Local\\LegacyWebcamKinectImageV2 (JMI2, version 2, player index mask with 1 for Player 1 and 2 for Player 2)
    Ensures 100% binary compatibility with Legacy10.dll / Kinect10.dll.
    """
    def __init__(self, tagname=IMAGE_SHARED_NAME, tagname_v2=None):
        self.tagname = tagname
        if tagname_v2 is not None:
            self.tagname_v2 = tagname_v2
        elif tagname == IMAGE_SHARED_NAME:
            self.tagname_v2 = MULTI_IMAGE_SHARED_NAME
        else:
            self.tagname_v2 = f"{tagname}V2"
        self.mm_v1 = None
        self.mm_v2 = None
        self.mm = None  # Alias for mm_v1 (backwards compatibility with tests)
        self.seq_v1 = 0
        self.seq_v2 = 0
        self.seq = 0
        self.is_connected = False
        self._has_bgra_written = False
        self._lock = threading.RLock()

        # Pre-allocated reusable buffers & zero-copy memoryviews to eliminate
        # ~150 MB/s of per-frame heap allocations and .tobytes() copies at 60 FPS
        self._resized_bgr = np.empty((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
        self._bgra_buf = np.empty((IMAGE_H, IMAGE_W, 4), dtype=np.uint8)
        self._small_mask = np.empty((MASK_H, MASK_W), dtype=np.uint8)
        self._v1_mask = np.empty((MASK_H, MASK_W), dtype=np.uint8)
        self._v2_mask = np.empty((MASK_H, MASK_W), dtype=np.uint8)

        self._bgra_view = memoryview(self._bgra_buf)
        self._v1_mask_view = memoryview(self._v1_mask)
        self._v2_mask_view = memoryview(self._v2_mask)

        self._init_shared_memory()

    def _init_shared_memory(self):
        with self._lock:
            try:
                self.mm_v1 = mmap.mmap(-1, IMAGE_SHARED_SIZE, tagname=ipc_name(self.tagname))
                self.mm = self.mm_v1
                print(f"[OK] Shared Memory Image/Mask V1: {self.tagname} ({IMAGE_SHARED_SIZE} bytes)")
            except Exception as e:
                print(f"[ERROR] Failed to initialize image memory V1 ({self.tagname}): {e}")

            try:
                self.mm_v2 = mmap.mmap(-1, IMAGE_SHARED_SIZE, tagname=ipc_name(self.tagname_v2))
                print(f"[OK] Shared Memory Image/Mask V2: {self.tagname_v2} ({IMAGE_SHARED_SIZE} bytes)")
            except Exception as e:
                print(f"[WARN] Failed to initialize image memory V2 ({self.tagname_v2}): {e}")

            self.is_connected = (self.mm_v1 is not None or self.mm_v2 is not None)
            if self.is_connected:
                self.write_empty()

    def write_image_and_mask(
        self,
        frame_bgr,
        mask_binary,
        tracked=True,
        tracked_mask: Optional[int] = None,
        is_player_index_mask: bool = False,
        skip_bgra: bool = False,
        precomputed_bgra: Optional[np.ndarray] = None,
    ):
        """
        Writes 640x480 BGRA camera frame and 320x240 player index mask to both JMI1 and JMI2 channels
        using pre-allocated buffers and zero-copy memoryviews.
        - In JMI1, player pixels must be >= 64 (0x40 in Legacy10.dll) -> written as 255.
        - In JMI2, player pixels correspond to player index -> 1 (Player 1), 2 (Player 2), 0 (Background).
        - When `skip_bgra=True` and a valid BGRA frame is already in shared memory, skips BGRA
          conversion and preserves the existing 1.23 MB color payload while updating header + 76 KB mask.
        """
        with self._lock:
            if not self.is_connected:
                return False

            v1_odd = False
            v2_odd = False
            try:
                ts_ms = int(time.time() * 1000)
                if tracked_mask is not None:
                    v2_tracked_mask = int(tracked_mask) if tracked else 0
                    v1_tracked_val = 1 if v2_tracked_mask > 0 else 0
                else:
                    v1_tracked_val = 1 if tracked else 0
                    v2_tracked_mask = 1 if tracked else 0

                has_valid_precomp = (
                    precomputed_bgra is not None
                    and precomputed_bgra.shape == (IMAGE_H, IMAGE_W, 4)
                    and precomputed_bgra.dtype == np.uint8
                )
                # Preserve existing BGRA in shared memory when skip_bgra is requested OR when a tracked
                # update supplies mask-only (frame_bgr=None & precomputed_bgra=None) after BGRA was written.
                # Prevents black-frame camera flicker in background/minimized mode while keeping silhouette live.
                do_skip_bgra = bool(
                    self._has_bgra_written
                    and (skip_bgra or (tracked and frame_bgr is None and not has_valid_precomp))
                )

                # 1. Prepare 640x480 BGRA buffer in-place (or consume GPU-prepared BGRA zero-convert)
                bgra_payload = None
                if not do_skip_bgra:
                    if has_valid_precomp:
                        bgra_src = precomputed_bgra if precomputed_bgra.flags["C_CONTIGUOUS"] else np.ascontiguousarray(precomputed_bgra)
                        bgra_payload = memoryview(bgra_src)
                    elif frame_bgr is not None:
                        if frame_bgr.shape[0] != IMAGE_H or frame_bgr.shape[1] != IMAGE_W:
                            cv2.resize(frame_bgr, (IMAGE_W, IMAGE_H), dst=self._resized_bgr, interpolation=cv2.INTER_LINEAR)
                            src_bgr = self._resized_bgr
                        else:
                            src_bgr = frame_bgr
                        cv2.cvtColor(src_bgr, cv2.COLOR_BGR2BGRA, dst=self._bgra_buf)
                        bgra_payload = self._bgra_view
                    else:
                        bgra_payload = ZERO_BGRA_BYTES

                # 2. Prepare 320x240 masks for both V1 and V2 in-place (SIMD threshold, zero allocation)
                if mask_binary is not None and v1_tracked_val == 1:
                    if mask_binary.shape[0] != MASK_H or mask_binary.shape[1] != MASK_W:
                        cv2.resize(mask_binary, (MASK_W, MASK_H), dst=self._small_mask, interpolation=cv2.INTER_NEAREST)
                        src_mask = self._small_mask
                    else:
                        src_mask = mask_binary

                    if is_player_index_mask:
                        # src_mask already holds player indices (0=bg, 1=P1, 2=P2)
                        cv2.threshold(src_mask, 0, 255, cv2.THRESH_BINARY, dst=self._v1_mask)
                        np.clip(src_mask, 0, 6, out=self._v2_mask)
                    else:
                        # Legacy binary mask where player pixels are >= 64 (255)
                        cv2.threshold(src_mask, 64, 255, cv2.THRESH_BINARY, dst=self._v1_mask)
                        cv2.threshold(src_mask, 64, 1, cv2.THRESH_BINARY, dst=self._v2_mask)

                    v1_mask_payload = self._v1_mask_view
                    v2_mask_payload = self._v2_mask_view
                else:
                    v1_mask_payload = ZERO_MASK_BYTES
                    v2_mask_payload = ZERO_MASK_BYTES

                # 3. Write JMI1 channel
                if self.mm_v1 is not None:
                    self.seq_v1 = ((self.seq_v1 + 2) | 1) & 0xFFFFFFFF
                    self.mm_v1.seek(8)
                    self.mm_v1.write(struct.pack('<I', self.seq_v1))
                    v1_odd = True
                    self.mm_v1.seek(0)
                    self.mm_v1.write(struct.pack(
                        IMAGE_HEADER_FMT,
                        IMAGE_MAGIC,
                        IMAGE_VERSION,
                        self.seq_v1,
                        v1_tracked_val,
                        IMAGE_W,
                        IMAGE_H,
                        ts_ms
                    ))
                    if do_skip_bgra:
                        self.mm_v1.seek(IMAGE_HEADER_SIZE + IMAGE_BGRA_SIZE)
                    else:
                        self.mm_v1.write(bgra_payload)
                    self.mm_v1.write(v1_mask_payload)
                    self.seq_v1 = (self.seq_v1 + 1) & 0xFFFFFFFF
                    self.mm_v1.seek(8)
                    self.mm_v1.write(struct.pack('<I', self.seq_v1))
                    v1_odd = False
                    self.seq = self.seq_v1

                # 4. Write JMI2 channel
                if self.mm_v2 is not None:
                    self.seq_v2 = ((self.seq_v2 + 2) | 1) & 0xFFFFFFFF
                    self.mm_v2.seek(8)
                    self.mm_v2.write(struct.pack('<I', self.seq_v2))
                    v2_odd = True
                    self.mm_v2.seek(0)
                    self.mm_v2.write(struct.pack(
                        IMAGE_HEADER_FMT,
                        MULTI_IMAGE_MAGIC,
                        MULTI_IMAGE_VERSION,
                        self.seq_v2,
                        v2_tracked_mask,  # bit 0 = Player 1, bit 1 = Player 2
                        IMAGE_W,
                        IMAGE_H,
                        ts_ms
                    ))
                    if do_skip_bgra:
                        self.mm_v2.seek(IMAGE_HEADER_SIZE + IMAGE_BGRA_SIZE)
                    else:
                        self.mm_v2.write(bgra_payload)
                    self.mm_v2.write(v2_mask_payload)
                    self.seq_v2 = (self.seq_v2 + 1) & 0xFFFFFFFF
                    self.mm_v2.seek(8)
                    self.mm_v2.write(struct.pack('<I', self.seq_v2))
                    v2_odd = False

                if not do_skip_bgra:
                    self._has_bgra_written = bool(has_valid_precomp or frame_bgr is not None)
                return True
            except Exception as e:
                if v1_odd and self.mm_v1 is not None:
                    try:
                        self.seq_v1 = (self.seq_v1 + 1) & 0xFFFFFFFF
                        self.mm_v1.seek(8)
                        self.mm_v1.write(struct.pack('<II', self.seq_v1, 0))
                        self.seq = self.seq_v1
                    except Exception:
                        pass
                if v2_odd and self.mm_v2 is not None:
                    try:
                        self.seq_v2 = (self.seq_v2 + 1) & 0xFFFFFFFF
                        self.mm_v2.seek(8)
                        self.mm_v2.write(struct.pack('<II', self.seq_v2, 0))
                    except Exception:
                        pass
                print(f"[WARN] Error writing image to shared memory: {e}")
                return False

    def write_empty(self):
        return self.write_image_and_mask(None, None, tracked=False)

    def close(self):
        with self._lock:
            self.write_empty()
            if self.mm_v1 is not None:
                try:
                    self.mm_v1.close()
                except Exception:
                    pass
                self.mm_v1 = None
            if self.mm_v2 is not None:
                try:
                    self.mm_v2.close()
                except Exception:
                    pass
                self.mm_v2 = None
            self.mm = None
            self.is_connected = False


class KinectCoachXSharedMemory:
    """
    Manages the 28-byte Coach X position buffer (JXC1).
    Allows setting a manual coach selection offset if enabled.
    """
    def __init__(self, tagname=COACHX_SHARED_NAME):
        self.tagname = tagname
        self.mm = None
        self.seq = 0
        self.is_connected = False
        self._lock = threading.RLock()
        self._init_shared_memory()

    def _init_shared_memory(self):
        with self._lock:
            try:
                self.mm = mmap.mmap(-1, COACHX_SHARED_SIZE, tagname=ipc_name(self.tagname))
                self.is_connected = True
                self.seq = 0
                self.write_coach_x(coach_x=0.0, enabled=False)
                print(f"[OK] Shared Memory CoachX: {self.tagname} ({COACHX_SHARED_SIZE} bytes)")
            except Exception as e:
                self.is_connected = False
                print(f"[ERROR] Failed to initialize CoachX {self.tagname}: {e}")

    def write_coach_x(self, coach_x=0.0, enabled=False):
        with self._lock:
            if not self.is_connected or self.mm is None:
                return False
            odd_written = False
            try:
                self.seq = ((self.seq + 2) | 1) & 0xFFFFFFFF
                ts_ms = int(time.time() * 1000)
                en_val = 1 if enabled else 0
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = True
                self.mm.seek(0)
                self.mm.write(struct.pack(
                    COACHX_HEADER_FMT,
                    COACHX_MAGIC,
                    COACHX_VERSION,
                    self.seq,
                    en_val,
                    float(coach_x),
                    ts_ms
                ))
                self.seq = (self.seq + 1) & 0xFFFFFFFF
                self.mm.seek(8)
                self.mm.write(struct.pack('<I', self.seq))
                odd_written = False
                return True
            except Exception as e:
                if odd_written and self.mm is not None:
                    try:
                        self.seq = (self.seq + 1) & 0xFFFFFFFF
                        self.mm.seek(8)
                        self.mm.write(struct.pack('<II', self.seq, 0))
                    except Exception:
                        pass
                print(f"[WARN] Error writing CoachX to shared memory: {e}")
                return False

    def close(self):
        with self._lock:
            if self.mm is not None:
                try:
                    self.mm.close()
                except Exception:
                    pass
                self.mm = None
                self.is_connected = False


class KinectBridge:
    r"""
    Unified manager handling all shared memory channels for Just Dance PC:
    - Pose V1: Local\LegacyWebcamKinectPose (344 bytes, JDP1)
    - Pose V2: Local\LegacyWebcamKinectPoseV2 (664 bytes, JDP2, 1-2 Players)
    - Image V1 & V2: Local\LegacyWebcamKinectImage & V2 (1.3MB, JMI1 & JMI2)
    - CoachX: Local\LegacyWebcamKinectCoachX (28 bytes, JXC1)
    """
    def __init__(self):
        self._lock = threading.RLock()
        self._pose_lock = threading.RLock()
        self._image_lock = threading.RLock()
        self.pose = KinectSharedMemory()
        self.pose_v2 = KinectMultiPoseSharedMemory()
        self.body25 = KinectBody25SharedMemory()
        self.image = KinectImageSharedMemory()
        self.coach_x = KinectCoachXSharedMemory()

    @property
    def is_connected(self):
        with self._lock:
            return (
                self.pose.is_connected
                and self.pose_v2.is_connected
                and self.body25.is_connected
                and self.image.is_connected
            )

    def write(self, joints, frame_bgr, mask_binary, tracked=True, body25=None, floor_y: float = 0.90):
        with self._lock:
            p1_ok = self.pose.write_pose(joints, tracked=tracked)
            p2_ok = self.pose_v2.write_poses(joints, tracked=tracked)
            b25_payload = body25 if body25 is not None else (expand_joints20_to_body25(joints) if tracked else None)
            b25_ok = self.body25.write_bodies(b25_payload, tracked=tracked, floor_y=floor_y)
            i_ok = self.image.write_image_and_mask(frame_bgr, mask_binary, tracked=tracked)
            self.coach_x.write_coach_x(coach_x=0.0, enabled=False)
            return p1_ok and p2_ok and b25_ok and i_ok

    def write_pose_only(
        self,
        players_joints,
        tracked_mask: Optional[int] = None,
        players_body25=None,
        floor_y: float = 0.90,
        head_uv=None,
    ) -> bool:
        """
        Lock-isolated fast path (< 0.1 ms) writing ONLY the lightweight skeleton channels
        (JDP1 344B, JDP2 664B, JDB2 4976B, JXC1 28B) without waiting on the 1.23 MB BGRA image write.
        """
        with self._pose_lock:
            bodies = list(players_joints[:BODY25_MAX_PLAYERS]) if players_joints else []
            while len(bodies) < BODY25_MAX_PLAYERS:
                bodies.append(None)

            if tracked_mask is None:
                tracked_mask = sum(1 << i for i, b in enumerate(bodies) if b is not None and len(b) > 0)

            any_tracked = (tracked_mask > 0)
            primary_joints = None
            for idx in range(BODY25_MAX_PLAYERS):
                if bodies[idx] is not None and (tracked_mask & (1 << idx)):
                    primary_joints = bodies[idx]
                    break

            if players_body25 is not None:
                b25_slots = list(players_body25[:BODY25_MAX_PLAYERS])
                while len(b25_slots) < BODY25_MAX_PLAYERS:
                    b25_slots.append(None)
                for idx in range(BODY25_MAX_PLAYERS):
                    if b25_slots[idx] is None and bodies[idx] is not None and (tracked_mask & (1 << idx)):
                        b25_slots[idx] = expand_joints20_to_body25(bodies[idx])
            else:
                b25_slots = [
                    expand_joints20_to_body25(bodies[idx]) if (bodies[idx] is not None and (tracked_mask & (1 << idx))) else None
                    for idx in range(BODY25_MAX_PLAYERS)
                ]

            p1_ok = self.pose.write_pose(primary_joints, tracked=bool(primary_joints is not None))
            p2_ok = self.pose_v2.write_poses(bodies[:MAX_PLAYERS], tracked=bool(tracked_mask & 0b11))
            b25_ok = self.body25.write_bodies(b25_slots, tracked=any_tracked, floor_y=floor_y, head_uv=head_uv)
            self.coach_x.write_coach_x(coach_x=0.0, enabled=False)
            return p1_ok and p2_ok and b25_ok

    def write_image_only(
        self,
        frame_bgr,
        player_index_mask,
        tracked: bool = True,
        tracked_mask: Optional[int] = None,
        is_player_index_mask: bool = True,
        skip_bgra: bool = False,
        precomputed_bgra: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Lock-isolated image/silhouette writer (JMI1/JMI2 1.3 MB) safe to invoke concurrently
        on a dedicated worker thread while `write_pose_only()` runs on the pose thread.
        """
        with self._image_lock:
            return self.image.write_image_and_mask(
                frame_bgr,
                player_index_mask,
                tracked=tracked,
                tracked_mask=tracked_mask,
                is_player_index_mask=is_player_index_mask,
                skip_bgra=skip_bgra,
                precomputed_bgra=precomputed_bgra,
            )

    def write_multi(
        self,
        players_joints,
        frame_bgr,
        player_index_mask,
        tracked_mask: Optional[int] = None,
        skip_bgra: bool = False,
        players_body25=None,
        floor_y: float = 0.90,
        head_uv=None,
    ):
        """
        Writes 1 or 2 player skeletons (legacy 20-joint + native Kinect v2 25-joint Durango)
        and their combined player_index_mask (0=bg, 1=P1, 2=P2) to all shared memory channels.
        """
        if tracked_mask is None:
            bodies = list(players_joints[:MAX_PLAYERS]) if players_joints else []
            tracked_mask = sum(1 << i for i, b in enumerate(bodies) if b is not None and len(b) > 0)
        any_tracked = (tracked_mask > 0)
        pose_ok = self.write_pose_only(
            players_joints,
            tracked_mask=tracked_mask,
            players_body25=players_body25,
            floor_y=floor_y,
            head_uv=head_uv,
        )
        img_ok = self.write_image_only(
            frame_bgr,
            player_index_mask,
            tracked=any_tracked,
            tracked_mask=tracked_mask,
            is_player_index_mask=True,
            skip_bgra=skip_bgra,
        )
        return pose_ok and img_ok

    def write_empty(self):
        with self._pose_lock:
            with self._image_lock:
                p1_ok = self.pose.write_empty()
                p2_ok = self.pose_v2.write_empty()
                b25_ok = self.body25.write_empty()
                i_ok = self.image.write_empty()
                self.coach_x.write_coach_x(coach_x=0.0, enabled=False)
                return p1_ok and p2_ok and b25_ok and i_ok

    def close(self):
        with self._pose_lock:
            with self._image_lock:
                self.pose.close()
                self.pose_v2.close()
                self.body25.close()
                self.image.close()
                self.coach_x.close()
                print("[INFO] All IPC shared memory channels closed.")


_bridge_singleton: Optional[KinectBridge] = None
_bridge_lock = threading.Lock()


def get_kinect_bridge() -> KinectBridge:
    """Returns the process-wide singleton KinectBridge instance so seq numbers remain strictly monotonic."""
    global _bridge_singleton
    with _bridge_lock:
        if _bridge_singleton is None or not _bridge_singleton.is_connected:
            if _bridge_singleton is not None:
                try:
                    _bridge_singleton.close()
                except Exception:
                    pass
            _bridge_singleton = KinectBridge()
        return _bridge_singleton


def close_kinect_bridge() -> None:
    """Closes and resets the singleton KinectBridge instance."""
    global _bridge_singleton
    with _bridge_lock:
        if _bridge_singleton is not None:
            _bridge_singleton.close()
            _bridge_singleton = None
