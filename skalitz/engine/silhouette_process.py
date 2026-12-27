"""
Builds the 320x240 neural ("accurate") player silhouettes in a child process.

Inside the app process, a silhouette is ~3 ms of Python per player that holds the GIL, and the
pose thread waits for it: with two players at 30 Hz the pose post-processing went from 11.0 to
14.2 ms per frame, against 12.0 ms when the same work ran in another process.

The parent copies each player's 320x240 probability map (and the stereo background mask) into
shared memory and sends the landmarks through a pipe. The child runs the same
`SilhouetteMaskBuilder.build_exact` code (skalitz.vision.body_mask) the slots use, with its own
per-slot temporal state, and writes the masks back to shared memory. While the child starts, after
a timeout, or if it dies, the caller builds the silhouette in its own thread as before.
"""
from __future__ import annotations

import multiprocessing as mp
import threading
from collections import OrderedDict
from multiprocessing import shared_memory
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

MASK_W = 320
MASK_H = 240
_PLANE = MASK_W * MASK_H

# One slot: float32 probability map + uint8 stereo background mask + uint8 output mask
_SLOT_BYTES = _PLANE * 4 + _PLANE + _PLANE


def _slot_views(buf: Any, max_slots: int) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    probs, bgs, outs = [], [], []
    for k in range(max_slots):
        base = k * _SLOT_BYTES
        probs.append(np.ndarray((MASK_H, MASK_W), np.float32, buffer=buf, offset=base))
        bgs.append(np.ndarray((MASK_H, MASK_W), np.uint8, buffer=buf, offset=base + _PLANE * 4))
        outs.append(np.ndarray((MASK_H, MASK_W), np.uint8, buffer=buf, offset=base + _PLANE * 5))
    return probs, bgs, outs


def _pack_landmarks(lms: Any) -> Optional[List[Tuple[float, float, float, float, float]]]:
    if lms is None:
        return None
    return [
        (
            float(lm.x),
            float(lm.y),
            float(getattr(lm, "z", 0.0)),
            float(getattr(lm, "visibility", 1.0)),
            float(getattr(lm, "presence", 1.0)),
        )
        for lm in lms
    ]


class _Landmark:
    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x: float, y: float, z: float, visibility: float, presence: float) -> None:
        self.x, self.y, self.z, self.visibility, self.presence = x, y, z, visibility, presence


class _ProbView:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def numpy_view(self) -> np.ndarray:
        return self._arr


def _builder_for(builders: "OrderedDict[int, Any]", state_key: int, keep: int, factory: Any) -> Any:
    """The child's builder for `state_key` (made on first use), dropping the least recently used beyond `keep`."""
    builder = builders.get(state_key)
    if builder is None:
        builder = builders[state_key] = factory()
        while len(builders) > keep:
            builders.popitem(last=False)
    else:
        builders.move_to_end(state_key)
    return builder


def _child_main(conn: Any, shm_name: str, max_slots: int) -> None:
    """Child process: waits for jobs, builds the masks with the app's own code, replies."""
    from skalitz.vision.body_mask import SilhouetteMaskBuilder, build_body_mask

    try:
        shm = shared_memory.SharedMemory(name=shm_name)
    except FileNotFoundError:
        return  # the parent closed before this process started: nothing to serve
    probs = bgs = outs = None
    try:
        probs, bgs, outs = _slot_views(shm.buf, max_slots)
        # one builder per state key (see SilhouetteProcess.build); a reset slot sends a new key, so the
        # least recently used builders beyond twice the slot count are dropped
        builders: "OrderedDict[int, Any]" = OrderedDict()
        conn.send(("ready",))
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            if msg is None:
                break
            seq, items = msg
            done: List[bool] = []
            for k, state_key, has_seg, has_bg, lms, others, crowded in items:
                builder = _builder_for(builders, state_key, 2 * max_slots, SilhouetteMaskBuilder)
                norm_lm = [_Landmark(*p) for p in lms] if lms is not None else None
                other_list = [[_Landmark(*p) for p in o] for o in others] if others else None
                try:
                    mask = builder.build_exact(
                        seg_mask_obj=_ProbView(probs[k]) if has_seg else None,
                        norm_lm=norm_lm,
                        mw=MASK_W,
                        mh=MASK_H,
                        build_body_mask_fn=build_body_mask,
                        other_norm_lm=other_list,
                        is_crowded=bool(crowded),
                        stereo_bg_mask=bgs[k] if has_bg else None,
                    )
                except Exception:
                    mask = None
                if mask is not None and mask.shape == (MASK_H, MASK_W):
                    np.copyto(outs[k], mask)
                    done.append(True)
                else:
                    done.append(False)
            conn.send((seq, done))
    finally:
        probs = bgs = outs = None  # drop the views so the mapping can close
        try:
            shm.close()
        except Exception:
            pass


class SilhouetteProcess:
    """Parent side: a child process that builds "accurate" silhouettes. Call `build` from one thread."""

    REPLY_TIMEOUT_S = 0.5

    def __init__(self, max_slots: int = 2) -> None:
        self.max_slots = max(1, min(4, int(max_slots)))
        self._lock = threading.Lock()
        self._proc: Any = None
        self._conn: Any = None
        self._shm: Optional[shared_memory.SharedMemory] = None
        self._views: Optional[Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]] = None
        self._ready = False
        self._failed = False
        self._closed = False
        self._seq = 0
        self._starter: Optional[threading.Thread] = None
        self.jobs_done = 0
        self.fallbacks = 0

    @property
    def ready(self) -> bool:
        return self._ready and not self._failed

    def start_async(self) -> None:
        """Starts the child on a helper thread: spawning and importing takes about a second."""
        with self._lock:
            if self._starter is not None or self._failed or self._closed:
                return
            self._starter = threading.Thread(target=self._start, daemon=True, name="SilhouetteProcessStart")
        self._starter.start()

    def _start(self) -> None:
        # Each resource is handed to `self` under the lock only while the object is not closed, so
        # close() (from the owner, at any point of the start) stops whatever was already made, and
        # this thread stops whatever close() could not see yet.
        parent_conn: Any = None
        try:
            with self._lock:
                if self._closed:
                    return
                self._shm = shared_memory.SharedMemory(create=True, size=_SLOT_BYTES * self.max_slots)
                self._views = _slot_views(self._shm.buf, self.max_slots)
                shm_name = self._shm.name
            ctx = mp.get_context("spawn")
            parent_conn, child_conn = ctx.Pipe(duplex=True)
            proc = ctx.Process(
                target=_child_main,
                args=(child_conn, shm_name, self.max_slots),
                daemon=True,
                name="LegacySilhouette",
            )
            proc.start()
            child_conn.close()
            with self._lock:
                closed = self._closed
                if not closed:
                    self._proc = proc
            if closed:
                _stop_child(proc, None)
                return
            if not parent_conn.poll(30.0) or parent_conn.recv() != ("ready",):
                raise RuntimeError("silhouette process did not start")
            with self._lock:
                if self._closed or self._proc is not proc:
                    return  # closed while starting: close() has already stopped the child
                self._conn, parent_conn = parent_conn, None
                self._ready = not self._failed
            if self._failed:
                self.close()
        except Exception:
            self._failed = True
            self.close()
        finally:
            if parent_conn is not None:
                try:
                    parent_conn.close()
                except Exception:
                    pass

    def build(self, items: Sequence[Tuple[Any, ...]]) -> Optional[List[Optional[np.ndarray]]]:
        """
        `items`: `(slot_index, seg_view, norm_lm, other_lms, is_crowded, stereo_bg_mask[, state_key])` per
        player, `seg_view` a 2-D float probability map of any size or None. The child keeps one temporal
        state per `state_key` (default: the slot index). Returns one 320x240 uint8 mask (or None) per item,
        or None when the process is not available and the caller must build them itself.
        """
        if not self.ready or not items or len(items) > self.max_slots:
            return None
        with self._lock:
            if not self.ready or self._views is None:
                return None
            probs, bgs, outs = self._views
            msg_items = []
            for k, item in enumerate(items):
                slot_idx, seg_view, norm_lm, other_lms, crowded, bg = item[:6]
                state_key = item[6] if len(item) > 6 else slot_idx
                has_seg = seg_view is not None
                if has_seg:
                    if seg_view.shape == (MASK_H, MASK_W):
                        np.copyto(probs[k], seg_view, casting="unsafe")
                    else:
                        cv2.resize(seg_view.astype(np.float32, copy=False), (MASK_W, MASK_H), dst=probs[k], interpolation=cv2.INTER_LINEAR)
                has_bg = bg is not None
                if has_bg:
                    if bg.shape == (MASK_H, MASK_W):
                        np.copyto(bgs[k], bg, casting="unsafe")
                    else:
                        cv2.resize(bg, (MASK_W, MASK_H), dst=bgs[k], interpolation=cv2.INTER_LINEAR)
                others = [p for p in (_pack_landmarks(o) for o in (other_lms or [])) if p is not None]
                msg_items.append((k, int(state_key), has_seg, has_bg, _pack_landmarks(norm_lm), others, bool(crowded)))
            self._seq += 1
            seq = self._seq
            try:
                self._conn.send((seq, msg_items))
                while True:
                    if not self._conn.poll(self.REPLY_TIMEOUT_S):
                        raise TimeoutError("silhouette process did not answer")
                    r_seq, done = self._conn.recv()
                    if r_seq == seq:
                        break
            except Exception:
                self._failed = True
                self.fallbacks += 1
                threading.Thread(target=self.close, daemon=True).start()
                return None
            self.jobs_done += 1
            return [outs[k].copy() if ok else None for k, ok in enumerate(done)]

    def close(self) -> None:
        """Stops the child (also one still starting) and frees the shared memory. Final: no restart."""
        with self._lock:
            self._closed = True
            self._ready = False
            conn, proc = self._conn, self._proc
            self._conn = self._proc = None
            views, self._views = self._views, None
            shm, self._shm = self._shm, None
        if proc is not None:
            _stop_child(proc, conn)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        del views
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass


def _stop_child(proc: Any, conn: Any) -> None:
    """Asks a ready child (`conn` given) to exit, then terminates it; a child still starting is terminated."""
    if conn is not None:
        try:
            conn.send(None)
        except Exception:
            pass
        proc.join(timeout=2.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)


__all__ = ["SilhouetteProcess", "MASK_W", "MASK_H"]
