"""
Windows Thread Priority Hierarchy & Hybrid-Aware CPU Core Partitioning for Legacy PSCam Sensor.

Prevents CPU contention between Legacy PSCam Sensor and Just Dance PC (Legacy 2018 / Legacy Lab)
strictly by managing Legacy PSCam's OWN threads (never touching the game process):
  1. Process QoS: Uses ABOVE_NORMAL_PRIORITY_CLASS + Windows 11 EcoQoS opt-out so tracking
     never gets throttled to E-cores when the game runs fullscreen, without letting background
     threads starve Just Dance's audio or render loop.
  2. Hybrid Topology Detection: Queries Windows `GetSystemCpuSetInformation` to identify
     P-cores vs E-cores (`EfficiencyClass`) on Intel 12th-14th gen hybrid CPUs, falling back
     cleanly to symmetric upper-core partitioning on non-hybrid CPUs.
  3. Per-Thread Hierarchy:
     - `capture`, `pose`, `relay_a`, `relay_b`: THREAD_PRIORITY_ABOVE_NORMAL + distinct
       `SetThreadIdealProcessor` hints away from Core 0/1 (leaving primary P-core free for
       Just Dance while letting Windows Thread Director burst MediaPipe onto any free core).
     - `ipc_image`, `gpu_aux`: THREAD_PRIORITY_NORMAL + affinity to upper/efficiency cores.
     - `preview`, `telemetry`: THREAD_PRIORITY_BELOW_NORMAL + affinity to upper/efficiency cores.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import os
import time
from typing import Dict, List, Optional, Tuple


# Win32 Process Priority Classes
ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
NORMAL_PRIORITY_CLASS = 0x00000020

# Win32 Thread Priorities
THREAD_PRIORITY_BELOW_NORMAL = -1
THREAD_PRIORITY_NORMAL = 0
THREAD_PRIORITY_ABOVE_NORMAL = 1


class _PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version", wintypes.DWORD),
        ("ControlMask", wintypes.DWORD),
        ("StateMask", wintypes.DWORD),
    ]


class _CPU_SET_UNION_STRUCT(ctypes.Structure):
    _fields_ = [
        ("Id", wintypes.DWORD),
        ("Group", wintypes.WORD),
        ("LogicalProcessorIndex", ctypes.c_ubyte),
        ("CoreIndex", ctypes.c_ubyte),
        ("LastLevelCacheIndex", ctypes.c_ubyte),
        ("NumaNodeIndex", ctypes.c_ubyte),
        ("EfficiencyClass", ctypes.c_ubyte),
        ("AllFlags", ctypes.c_ubyte),
        ("Reserved", wintypes.DWORD),
        ("AllocationTag", ctypes.c_uint64),
    ]


class _SYSTEM_CPU_SET_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("Size", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("CpuSet", _CPU_SET_UNION_STRUCT),
    ]


@dataclass
class CpuPartitionPlan:
    """Computed per-role thread priority & core placement plan for the host CPU."""

    logical_cores: int
    is_hybrid: bool = False
    p_cores: List[int] = field(default_factory=list)
    e_cores: List[int] = field(default_factory=list)
    process_mask: int = 0
    aux_affinity_mask: int = 0
    aux_cores: List[int] = field(default_factory=list)
    ideal_cores: Dict[str, int] = field(default_factory=dict)
    low_core_guard: bool = False

    def summary(self) -> str:
        topo = (
            f"hybrid(P={len(self.p_cores)},E={len(self.e_cores)})"
            if self.is_hybrid
            else f"symmetric({self.logical_cores}T)"
        )
        aux_str = ",".join(str(c) for c in self.aux_cores) if self.aux_cores else "unpinned"
        ideal_str = ",".join(f"{k}:{v}" for k, v in sorted(self.ideal_cores.items())) if self.ideal_cores else "os"
        guard_str = "ON" if self.low_core_guard else "OFF"
        return (
            f"cores={self.logical_cores} ({topo}) | aux_cores=[{aux_str}] | "
            f"ideal=[{ideal_str}] | low_core_guard={guard_str}"
        )


def _query_process_affinity_mask() -> int:
    if os.name != "nt":
        return 0
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.GetProcessAffinityMask.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        k32.GetProcessAffinityMask.restype = wintypes.BOOL
        proc_mask = ctypes.c_size_t(0)
        sys_mask = ctypes.c_size_t(0)
        if k32.GetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.byref(proc_mask), ctypes.byref(sys_mask)):
            return int(proc_mask.value)
    except Exception:
        pass
    return 0


def _query_windows_cpu_sets() -> List[Tuple[int, int]]:
    """
    Returns `[(logical_processor_index, efficiency_class), ...]` for Group 0 CPUs via
    `GetSystemCpuSetInformation`. Returns empty list if unavailable.
    """
    if os.name != "nt":
        return []
    try:
        k32 = ctypes.windll.kernel32
        if not hasattr(k32, "GetSystemCpuSetInformation"):
            return []
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.GetSystemCpuSetInformation.argtypes = [
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG),
            wintypes.HANDLE,
            wintypes.ULONG,
        ]
        k32.GetSystemCpuSetInformation.restype = wintypes.BOOL

        req_len = wintypes.ULONG(0)
        hproc = k32.GetCurrentProcess()
        k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(req_len), hproc, 0)
        if req_len.value <= 0 or req_len.value > 65536:
            return []

        buf = (ctypes.c_ubyte * req_len.value)()
        out_len = wintypes.ULONG(0)
        ok = k32.GetSystemCpuSetInformation(buf, req_len.value, ctypes.byref(out_len), hproc, 0)
        if not ok or out_len.value <= 0:
            return []

        entries: List[Tuple[int, int]] = []
        offset = 0
        min_size = ctypes.sizeof(_SYSTEM_CPU_SET_INFORMATION)
        while offset + min_size <= out_len.value:
            info = _SYSTEM_CPU_SET_INFORMATION.from_buffer(buf, offset)
            sz = int(info.Size)
            if sz < min_size:
                break
            if int(info.Type) == 0 and int(info.CpuSet.Group) == 0:
                lp = int(info.CpuSet.LogicalProcessorIndex)
                eff = int(info.CpuSet.EfficiencyClass)
                entries.append((lp, eff))
            offset += sz
        return entries
    except Exception:
        return []


def build_cpu_partition_plan(
    logical_cores: Optional[int] = None,
    cpu_sets: Optional[List[Tuple[int, int]]] = None,
    process_mask: Optional[int] = None,
    low_end_mode: bool = False,
) -> CpuPartitionPlan:
    """Computes a safe, non-contending CPU core partition plan for Legacy PSCam threads."""
    n_cores = max(1, int(logical_cores if logical_cores is not None else (os.cpu_count() or 4)))
    pmask = int(process_mask if process_mask is not None else _query_process_affinity_mask())
    if pmask <= 0:
        pmask = (1 << min(n_cores, 64)) - 1

    allowed = [i for i in range(min(n_cores, 64)) if (pmask & (1 << i))]
    if not allowed:
        allowed = list(range(min(n_cores, 64)))

    sets = cpu_sets if cpu_sets is not None else _query_windows_cpu_sets()
    eff_by_lp = {lp: eff for lp, eff in sets if lp in allowed}

    is_hybrid = False
    p_cores: List[int] = []
    e_cores: List[int] = []
    if len(eff_by_lp) >= 4:
        unique_eff = sorted(set(eff_by_lp.values()))
        if len(unique_eff) >= 2:
            max_eff = unique_eff[-1]
            is_hybrid = True
            p_cores = sorted(lp for lp, eff in eff_by_lp.items() if eff == max_eff)
            e_cores = sorted(lp for lp, eff in eff_by_lp.items() if eff < max_eff)

    aux_cores: List[int] = []
    aux_mask = 0
    ideal_cores: Dict[str, int] = {}

    if len(allowed) >= 8:
        if is_hybrid and len(e_cores) >= 4:
            # Pin background/auxiliary threads to the upper half of E-cores so P-cores
            # remain free for Just Dance (Core 0/1) and MediaPipe bursts.
            aux_cores = e_cores[len(e_cores) // 2 :]
            # Pick distinct ideal processors away from Core 0/1 for capture & relay workers
            upper_p = [c for c in p_cores if c >= 2]
            lower_e = e_cores[: max(2, len(e_cores) // 2)]
            relay_candidates = upper_p + lower_e
            if len(relay_candidates) >= 2:
                ideal_cores["relay_a"] = relay_candidates[0]
                ideal_cores["relay_b"] = relay_candidates[1] if len(relay_candidates) > 1 else relay_candidates[0]
                ideal_cores["pose"] = relay_candidates[min(2, len(relay_candidates) - 1)]
                ideal_cores["capture"] = lower_e[0] if lower_e else relay_candidates[-1]
        else:
            # Symmetric >=8-thread CPU: reserve lower cores (0..3) for Just Dance,
            # pin auxiliary threads to the top quarter of logical cores, and spread
            # relay/pose workers across middle-upper cores.
            aux_count = max(2, len(allowed) // 4)
            aux_cores = allowed[-aux_count:]
            mid = allowed[max(2, len(allowed) // 2 - 2) : len(allowed) - aux_count]
            if len(mid) < 2:
                mid = allowed[2:]
            ideal_cores["relay_a"] = mid[0]
            ideal_cores["relay_b"] = mid[1] if len(mid) > 1 else mid[0]
            ideal_cores["pose"] = mid[min(2, len(mid) - 1)]
            ideal_cores["capture"] = aux_cores[0]

        for c in aux_cores:
            aux_mask |= (1 << c)
        aux_mask &= pmask
    elif len(allowed) >= 6:
        # 6-thread CPU: keep affinity flexible, only set soft ideal-processor hints away from Core 0/1
        ideal_cores["relay_a"] = allowed[2]
        ideal_cores["relay_b"] = allowed[4]
        ideal_cores["pose"] = allowed[3]
        ideal_cores["capture"] = allowed[5]

    return CpuPartitionPlan(
        logical_cores=n_cores,
        is_hybrid=is_hybrid,
        p_cores=p_cores,
        e_cores=e_cores,
        process_mask=pmask,
        aux_affinity_mask=aux_mask,
        aux_cores=aux_cores,
        ideal_cores=ideal_cores,
        low_core_guard=(n_cores <= 4 or bool(low_end_mode)),
    )


class CpuScheduler:
    """Applies structured Windows process QoS, thread priority hierarchy, and core partitioning."""

    ROLE_PRIORITIES: Dict[str, int] = {
        "capture": THREAD_PRIORITY_ABOVE_NORMAL,
        "pose": THREAD_PRIORITY_ABOVE_NORMAL,
        "relay_a": THREAD_PRIORITY_ABOVE_NORMAL,
        "relay_b": THREAD_PRIORITY_ABOVE_NORMAL,
        "ipc_image": THREAD_PRIORITY_NORMAL,
        "gpu_aux": THREAD_PRIORITY_NORMAL,
        "preview": THREAD_PRIORITY_BELOW_NORMAL,
        "telemetry": THREAD_PRIORITY_BELOW_NORMAL,
    }

    # On <= 4-thread CPUs (or Low-End Mode), keep tracking at NORMAL and aux/preview at
    # BELOW_NORMAL so MediaPipe never starves Just Dance's audio or video render loop.
    ROLE_PRIORITIES_LOW_CORE: Dict[str, int] = {
        "capture": THREAD_PRIORITY_NORMAL,
        "pose": THREAD_PRIORITY_NORMAL,
        "relay_a": THREAD_PRIORITY_NORMAL,
        "relay_b": THREAD_PRIORITY_NORMAL,
        "ipc_image": THREAD_PRIORITY_BELOW_NORMAL,
        "gpu_aux": THREAD_PRIORITY_BELOW_NORMAL,
        "preview": THREAD_PRIORITY_BELOW_NORMAL,
        "telemetry": THREAD_PRIORITY_BELOW_NORMAL,
    }

    # The silhouette writer (`ipc_image`) is not pinned: on hybrid CPUs the upper E-cores made each
    # silhouette take ~22 ms in game, capping silhouette and pose at ~31/s. Windows places it freely.
    AUX_AFFINITY_ROLES = frozenset(("gpu_aux", "preview", "telemetry"))

    def __init__(self, plan: Optional[CpuPartitionPlan] = None) -> None:
        self.plan: CpuPartitionPlan = plan if plan is not None else build_cpu_partition_plan()

    def get_topology_summary(self) -> str:
        return self.plan.summary()

    @staticmethod
    def configure_process_qos(enable: bool = True, low_core_guard: bool = False) -> None:
        """
        Raises process priority to ABOVE_NORMAL_PRIORITY_CLASS and opts out of Windows 11
        EcoQoS throttling during active tracking, cleanly restoring NORMAL_PRIORITY_CLASS on stop.
        When `low_core_guard=True` (<= 4-thread CPUs or Low-End Mode), stays at
        NORMAL_PRIORITY_CLASS to prevent starving Just Dance's audio/video threads.
        """
        if os.name != "nt":
            return
        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            hproc = k32.GetCurrentProcess()

            k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.SetPriorityClass.restype = wintypes.BOOL
            target_prio_class = (
                ABOVE_NORMAL_PRIORITY_CLASS if (enable and not low_core_guard) else NORMAL_PRIORITY_CLASS
            )
            k32.SetPriorityClass(hproc, target_prio_class)

            if hasattr(k32, "SetProcessInformation"):
                k32.SetProcessInformation.argtypes = [
                    wintypes.HANDLE,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    wintypes.DWORD,
                ]
                k32.SetProcessInformation.restype = wintypes.BOOL
                state = _PROCESS_POWER_THROTTLING_STATE(
                    Version=1,
                    ControlMask=1 if enable else 0,
                    StateMask=0,
                )
                k32.SetProcessInformation(hproc, 4, ctypes.byref(state), ctypes.sizeof(state))

            k32.SetThreadExecutionState.argtypes = [wintypes.DWORD]
            k32.SetThreadExecutionState.restype = wintypes.DWORD
            k32.SetThreadExecutionState(0x80000001 if enable else 0x80000000)
        except Exception:
            pass

    def get_role_priority(self, role: str) -> int:
        role_key = str(role or "").strip().lower()
        table = self.ROLE_PRIORITIES_LOW_CORE if self.plan.low_core_guard else self.ROLE_PRIORITIES
        return table.get(role_key, THREAD_PRIORITY_NORMAL)

    def configure_current_thread(self, role: str) -> bool:
        """Applies priority + ideal processor or auxiliary affinity mask to the calling thread."""
        if os.name != "nt":
            return False
        role_key = str(role or "").strip().lower()
        prio = self.get_role_priority(role_key)
        applied = False
        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentThread.restype = wintypes.HANDLE
            hthr = k32.GetCurrentThread()

            k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
            k32.SetThreadPriority.restype = wintypes.BOOL
            if k32.SetThreadPriority(hthr, int(prio)):
                applied = True

            if role_key in self.AUX_AFFINITY_ROLES and self.plan.aux_affinity_mask > 0:
                k32.SetThreadAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
                k32.SetThreadAffinityMask.restype = ctypes.c_size_t
                k32.SetThreadAffinityMask(hthr, ctypes.c_size_t(self.plan.aux_affinity_mask))
            elif role_key in self.plan.ideal_cores:
                ideal_cpu = int(self.plan.ideal_cores[role_key])
                k32.SetThreadIdealProcessor.argtypes = [wintypes.HANDLE, wintypes.DWORD]
                k32.SetThreadIdealProcessor.restype = wintypes.DWORD
                k32.SetThreadIdealProcessor(hthr, wintypes.DWORD(ideal_cpu))
        except Exception:
            return applied
        return applied

    def restore_current_thread(self) -> None:
        """Restores the calling thread to NORMAL priority and full process affinity mask."""
        if os.name != "nt":
            return
        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentThread.restype = wintypes.HANDLE
            hthr = k32.GetCurrentThread()

            k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
            k32.SetThreadPriority.restype = wintypes.BOOL
            k32.SetThreadPriority(hthr, THREAD_PRIORITY_NORMAL)

            if self.plan.process_mask > 0:
                k32.SetThreadAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
                k32.SetThreadAffinityMask.restype = ctypes.c_size_t
                k32.SetThreadAffinityMask(hthr, ctypes.c_size_t(self.plan.process_mask))
        except Exception:
            pass


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class ProcessResourceMonitor:
    """
    Zero-dependency, low-overhead (< 0.03 ms) process CPU% and RAM (MB) monitor
    for the tracking debug overlay. Uses Win32 `GetProcessTimes` + `GetProcessMemoryInfo`
    throttled to `sample_interval_s` (default 0.5 s) so it adds zero overhead to 60 FPS tracking.
    """

    def __init__(self, sample_interval_s: float = 0.5) -> None:
        self.sample_interval_s: float = max(0.1, float(sample_interval_s))
        self._cpu_count: int = max(1, int(os.cpu_count() or 1))
        self._last_sample_ts: float = 0.0
        self._last_proc_cpu_s: Optional[float] = None
        self._last_wall_ts: Optional[float] = None
        self.cpu_pct: float = 0.0
        self.ram_mb: float = 0.0
        self._k32 = None
        self._psapi = None
        self._hproc = None
        self._init_win32()

    def _init_win32(self) -> None:
        if os.name != "nt":
            return
        try:
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.argtypes = []
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.GetProcessTimes.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
            ]
            k32.GetProcessTimes.restype = wintypes.BOOL

            psapi = ctypes.WinDLL("psapi")
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            self._k32 = k32
            self._psapi = psapi
            self._hproc = k32.GetCurrentProcess()
        except Exception:
            self._k32 = None
            self._psapi = None
            self._hproc = None

    @staticmethod
    def _filetime_to_seconds(ft: wintypes.FILETIME) -> float:
        ticks_100ns = (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)
        return float(ticks_100ns) * 1e-7

    def sample(self, force: bool = False) -> Tuple[float, float]:
        """Returns cached `(cpu_pct, ram_mb)`, refreshing at most once per `sample_interval_s`."""
        now = time.perf_counter()
        if not force and self._last_sample_ts > 0.0 and (now - self._last_sample_ts) < self.sample_interval_s:
            return self.cpu_pct, self.ram_mb
        self._last_sample_ts = now

        if os.name != "nt" or self._k32 is None or self._psapi is None or not self._hproc:
            return self.cpu_pct, self.ram_mb

        try:
            ft_create = wintypes.FILETIME()
            ft_exit = wintypes.FILETIME()
            ft_kernel = wintypes.FILETIME()
            ft_user = wintypes.FILETIME()
            if self._k32.GetProcessTimes(
                self._hproc,
                ctypes.byref(ft_create),
                ctypes.byref(ft_exit),
                ctypes.byref(ft_kernel),
                ctypes.byref(ft_user),
            ):
                proc_s = self._filetime_to_seconds(ft_kernel) + self._filetime_to_seconds(ft_user)
                if self._last_proc_cpu_s is not None and self._last_wall_ts is not None:
                    dt_wall = now - self._last_wall_ts
                    if dt_wall > 1e-4:
                        raw_pct = ((proc_s - self._last_proc_cpu_s) / (dt_wall * float(self._cpu_count))) * 100.0
                        clamped = max(0.0, min(100.0, raw_pct))
                        self.cpu_pct = clamped if self.cpu_pct <= 0.0 else (0.45 * self.cpu_pct + 0.55 * clamped)
                self._last_proc_cpu_s = proc_s
                self._last_wall_ts = now

            pmc = _PROCESS_MEMORY_COUNTERS_EX()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
            if self._psapi.GetProcessMemoryInfo(self._hproc, ctypes.byref(pmc), pmc.cb):
                ws_bytes = int(pmc.WorkingSetSize)
                if ws_bytes > 0:
                    self.ram_mb = float(ws_bytes) / (1024.0 * 1024.0)
        except Exception:
            pass

        return self.cpu_pct, self.ram_mb


__all__ = [
    "CpuPartitionPlan",
    "CpuScheduler",
    "ProcessResourceMonitor",
    "build_cpu_partition_plan",
]
