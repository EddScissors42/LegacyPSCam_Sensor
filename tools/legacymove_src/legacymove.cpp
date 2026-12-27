/*
 * LegacyMove.dll (32-bit) / LegacyMove_x64.dll (64-bit)
 * In-Memory Virtual PlayStation Move (ZCM2 — VID 0x054C / PID 0x0C5E) HID Proxy
 * for Just Dance PC (Legacy.exe x86, Legacy Lab.exe x64, LegacyLab_Offline.exe x64).
 *
 * Bridges Legacy PSCam Sensor's lockless seqlock shared memory channel:
 *   - Local\LegacyPSMoveState (128 bytes, magic 'PSM1')
 *
 * How it works:
 *   1. Patches the host game's PE Import Address Table (IAT) purely in RAM for:
 *      - SETUPAPI.dll: SetupDiGetClassDevsW, SetupDiEnumDeviceInterfaces,
 *                      SetupDiGetDeviceInterfaceDetailW, SetupDiDestroyDeviceInfoList
 *      - HID.DLL:      HidD_GetHidGuid, HidD_GetAttributes, HidD_GetPreparsedData,
 *                      HidP_GetCaps, HidD_FreePreparsedData, HidD_SetNumInputBuffers,
 *                      HidD_GetSerialNumberString, HidD_GetFeature
 *      - KERNEL32.dll: CreateFileW, ReadFile, WriteFile, GetOverlappedResult,
 *                      CancelIoEx, CloseHandle
 *   2. Passes 100% of real HID devices and handles through untouched.
 *   3. When Local\LegacyPSMoveState->active == 1 (DualShock 4 mode active), appends
 *      a single virtual PS Move ZCM2 HID device to SetupAPI HID enumeration.
 *      When active == 0 (Camera mode or disconnected), remains completely invisible.
 *   4. Delivers 49-byte ZCM2 Input Reports (Report ID 0x01) over native overlapped
 *      ReadFile at ~100 Hz (4400 counts/G, 1015 counts/(rad/s)), and writes incoming
 *      sphere RGB + rumble output reports (0x06 / 0x02) back to shared memory for
 *      DualShock 4 Light Bar and rumble synchronization.
 *
 * Build (zero external runtime DLLs):
 *   x86: python -m ziglang c++ -target x86-windows-gnu -shared -O2 -fno-exceptions -fno-rtti \
 *            legacymove.cpp -o ../LegacyMove.dll -lwinmm
 *   x64: python -m ziglang c++ -target x86_64-windows-gnu -shared -O2 -fno-exceptions -fno-rtti \
 *            legacymove.cpp -o ../LegacyMove_x64.dll -lwinmm
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mmsystem.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

// ============================================================================
// Shared Memory Contract — 4 Independent Slots (128 bytes fixed each, 'PSM1')
//   Slot 0 (P1 / DS4): Local\LegacyPSMoveState
//   Slot 1 (P2):       Local\LegacyPSMoveState_1
//   Slot 2 (P3):       Local\LegacyPSMoveState_2
//   Slot 3 (P4):       Local\LegacyPSMoveState_3
// ============================================================================

static constexpr int kMaxMoveSlots = 4;
// The shipped DLLs always use the contract names. tests/test_legacymove_dll.py compiles this file
// with LEGACYMOVE_SHM_BASE_NAME set to a private name, so its tests never touch a running app or game.
#ifndef LEGACYMOVE_SHM_BASE_NAME
#define LEGACYMOVE_SHM_BASE_NAME L"Local\\LegacyPSMoveState"
#endif
static constexpr const wchar_t* kSharedMemNames[kMaxMoveSlots] = {
    LEGACYMOVE_SHM_BASE_NAME,
    LEGACYMOVE_SHM_BASE_NAME L"_1",
    LEGACYMOVE_SHM_BASE_NAME L"_2",
    LEGACYMOVE_SHM_BASE_NAME L"_3",
};
static constexpr uint32_t kSharedMagic         = 0x314D5350u; // 'PSM1'
static constexpr uint32_t kSharedVersion       = 1u;

#pragma pack(push, 1)
struct PSMoveSharedState {
    // --- Sensor -> Game (64 bytes, seqlock guarded by `seq`) ---
    uint32_t magic;            // 0x314D5350 ('PSM1')
    uint32_t version;          // 1
    uint32_t seq;              // Seqlock: odd during write, even when consistent
    uint32_t active;           // 1 = virtual PS Move present & streaming, 0 = hidden
    uint64_t timestamp_ms;     // Monotonic / wall timestamp in ms
    uint32_t buttons_mask;     // Packed bytes[1..4] button flags (little-endian)
    uint8_t  trigger_analog;   // 0..255 analog trigger
    uint8_t  battery_code;     // 0..5 bars, 0xEE charging, 0xEF full
    uint16_t flags;            // Bit 0 (0x0001): hide physical DS4 from game DirectInput/HID
    int16_t  accel_x;          // ZCM2 raw counts (4400 = 1.0 G)
    int16_t  accel_y;
    int16_t  accel_z;
    int16_t  gyro_x;           // ZCM2 raw counts (1015 = 1.0 rad/s)
    int16_t  gyro_y;
    int16_t  gyro_z;
    uint16_t hide_vid;         // Connected physical DS4 VID to hide when flags & 0x0001
    uint16_t hide_pid;         // Connected physical DS4 PID to hide when flags & 0x0001
    uint8_t  reserved1[16];    // Pad Sensor->Game section to 64 bytes

    // --- Game -> Sensor Feedback (64 bytes, written exclusively by LegacyMove) ---
    uint32_t fb_seq;           // Incremented on output report / connect / disconnect
    uint32_t game_connected;   // 1 = game has open streaming handle, 0 = closed
    uint8_t  led_r;            // Sphere R (0..255)
    uint8_t  led_g;            // Sphere G (0..255)
    uint8_t  led_b;            // Sphere B (0..255)
    uint8_t  rumble;           // Rumble intensity (0..255)
    uint32_t game_pid;         // GetCurrentProcessId()
    uint32_t input_reports;    // Total 0x01 input reports delivered
    uint32_t output_reports;   // Total 0x06/0x02 output reports received
    uint8_t  reserved2[40];    // Pad total struct to 128 bytes
};
#pragma pack(pop)

static_assert(sizeof(PSMoveSharedState) == 128, "PSMoveSharedState must be exactly 128 bytes");
static_assert(offsetof(PSMoveSharedState, fb_seq) == 64, "Feedback block must start at offset 64");

// ============================================================================
// Win32 SetupAPI & HID ABI Definitions (exact x86 & x64 parity)
// ============================================================================

#ifndef DIGCF_DEVICEINTERFACE
#define DIGCF_DEVICEINTERFACE 0x00000010u
#endif

#ifndef SPINT_ACTIVE
#define SPINT_ACTIVE 0x00000001u
#endif

#ifndef ERROR_NO_MORE_ITEMS
#define ERROR_NO_MORE_ITEMS 259L
#endif

#ifndef ERROR_INSUFFICIENT_BUFFER
#define ERROR_INSUFFICIENT_BUFFER 122L
#endif

#ifndef ERROR_IO_PENDING
#define ERROR_IO_PENDING 997L
#endif

#ifndef ERROR_IO_INCOMPLETE
#define ERROR_IO_INCOMPLETE 996L
#endif

#ifndef ERROR_OPERATION_ABORTED
#define ERROR_OPERATION_ABORTED 995L
#endif

#ifndef ERROR_DEVICE_NOT_CONNECTED
#define ERROR_DEVICE_NOT_CONNECTED 1167L
#endif

#ifndef STATUS_PENDING
#define STATUS_PENDING ((ULONG_PTR)0x00000103u)
#endif

#ifndef ERROR_INVALID_USER_BUFFER
#define ERROR_INVALID_USER_BUFFER 1784L
#endif

// Final NTSTATUS stored in OVERLAPPED::Internal, as the I/O manager does for a real HID read
static constexpr ULONG_PTR kNtStatusSuccess            = (ULONG_PTR)0x00000000u;
static constexpr ULONG_PTR kNtStatusCancelled          = (ULONG_PTR)0xC0000120u; // ERROR_OPERATION_ABORTED
static constexpr ULONG_PTR kNtStatusDeviceNotConnected = (ULONG_PTR)0xC000009Du; // ERROR_DEVICE_NOT_CONNECTED

static constexpr LONG kHidpStatusSuccess = 0x00110000L;

static const GUID kHidClassGuid = {
    0x4D1E55B2u, 0xF16Fu, 0x11CFu,
    { 0x88u, 0xCBu, 0x00u, 0x11u, 0x11u, 0x00u, 0x00u, 0x30u }
};

#if defined(_WIN64)
#pragma pack(push, 8)
#else
#pragma pack(push, 1)
#endif
struct LM_SP_DEVINFO_DATA {
    DWORD     cbSize;
    GUID      ClassGuid;
    DWORD     DevInst;
    ULONG_PTR Reserved;
};

struct LM_SP_DEVICE_INTERFACE_DATA {
    DWORD     cbSize;
    GUID      InterfaceClassGuid;
    DWORD     Flags;
    ULONG_PTR Reserved;
};

struct LM_SP_DEVICE_INTERFACE_DETAIL_DATA_W {
    DWORD cbSize;
    WCHAR DevicePath[1];
};
#pragma pack(pop)

struct LM_HIDD_ATTRIBUTES {
    ULONG  Size;
    USHORT VendorID;
    USHORT ProductID;
    USHORT VersionNumber;
};

struct LM_HIDP_CAPS {
    USHORT Usage;
    USHORT UsagePage;
    USHORT InputReportByteLength;
    USHORT OutputReportByteLength;
    USHORT FeatureReportByteLength;
    USHORT Reserved[17];
    USHORT NumberLinkCollectionNodes;
    USHORT NumberInputButtonCaps;
    USHORT NumberInputValueCaps;
    USHORT NumberInputDataIndices;
    USHORT NumberOutputButtonCaps;
    USHORT NumberOutputValueCaps;
    USHORT NumberOutputDataIndices;
    USHORT NumberFeatureButtonCaps;
    USHORT NumberFeatureValueCaps;
    USHORT NumberFeatureDataIndices;
};

// Virtual PS Move identity constants (matches Sony PS Move ZCM2 PS4 Bluetooth)
static constexpr USHORT kSonyVid   = 0x054Cu;
static constexpr USHORT kMoveZcm2  = 0x0C5Eu;
static constexpr USHORT kMoveVer   = 0x0100u;
static constexpr USHORT kReportLen = 49u;

static constexpr const wchar_t* kVirtDevicePaths[kMaxMoveSlots] = {
    L"\\\\?\\hid#vid_054c&pid_0c5e&col01#legacypscam_vpmove_0#{4d1e55b2-f16f-11cf-88cb-001111000030}",
    L"\\\\?\\hid#vid_054c&pid_0c5e&col01#legacypscam_vpmove_1#{4d1e55b2-f16f-11cf-88cb-001111000030}",
    L"\\\\?\\hid#vid_054c&pid_0c5e&col01#legacypscam_vpmove_2#{4d1e55b2-f16f-11cf-88cb-001111000030}",
    L"\\\\?\\hid#vid_054c&pid_0c5e&col01#legacypscam_vpmove_3#{4d1e55b2-f16f-11cf-88cb-001111000030}",
};
static constexpr const wchar_t* kVirtSerials[kMaxMoveSlots] = {
    L"LEGACYDS4P1",
    L"LEGACYPSMOVE2",
    L"LEGACYPSMOVE3",
    L"LEGACYPSMOVE4",
};

static constexpr ULONG_PTR kVirtualInterfaceTagBase = (ULONG_PTR)0x4C4D5630u; // 'LMV0'..'LMV3'
static constexpr ULONG_PTR kVirtualPreparsedTag     = (ULONG_PTR)0x4C4D5050u; // 'LMPP'

// ============================================================================
// Original Win32 Function Pointer Types
// ============================================================================

using Fn_SetupDiGetClassDevsW = HANDLE(WINAPI*)(const GUID*, PCWSTR, HWND, DWORD);
using Fn_SetupDiEnumDeviceInterfaces = BOOL(WINAPI*)(HANDLE, LM_SP_DEVINFO_DATA*, const GUID*, DWORD, LM_SP_DEVICE_INTERFACE_DATA*);
using Fn_SetupDiGetDeviceInterfaceDetailW = BOOL(WINAPI*)(HANDLE, LM_SP_DEVICE_INTERFACE_DATA*, LM_SP_DEVICE_INTERFACE_DETAIL_DATA_W*, DWORD, DWORD*, LM_SP_DEVINFO_DATA*);
using Fn_SetupDiDestroyDeviceInfoList = BOOL(WINAPI*)(HANDLE);

using Fn_HidD_GetHidGuid = void(WINAPI*)(GUID*);
using Fn_HidD_GetAttributes = BOOLEAN(WINAPI*)(HANDLE, LM_HIDD_ATTRIBUTES*);
using Fn_HidD_GetPreparsedData = BOOLEAN(WINAPI*)(HANDLE, void**);
using Fn_HidP_GetCaps = LONG(WINAPI*)(void*, LM_HIDP_CAPS*);
using Fn_HidD_FreePreparsedData = BOOLEAN(WINAPI*)(void*);
using Fn_HidD_SetNumInputBuffers = BOOLEAN(WINAPI*)(HANDLE, ULONG);
using Fn_HidD_GetSerialNumberString = BOOLEAN(WINAPI*)(HANDLE, void*, ULONG);
using Fn_HidD_GetFeature = BOOLEAN(WINAPI*)(HANDLE, void*, ULONG);

static constexpr uint16_t kFlagHidePhysicalDs4 = 0x0001u;
static constexpr USHORT kDs4PidV1     = 0x05C4u;
static constexpr USHORT kDs4PidV2     = 0x09CCu;
static constexpr USHORT kDs4PidDongle = 0x0BA0u;

using Fn_CreateFileW = HANDLE(WINAPI*)(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
using Fn_ReadFile = BOOL(WINAPI*)(HANDLE, LPVOID, DWORD, LPDWORD, LPOVERLAPPED);
using Fn_WriteFile = BOOL(WINAPI*)(HANDLE, LPCVOID, DWORD, LPDWORD, LPOVERLAPPED);
using Fn_GetOverlappedResult = BOOL(WINAPI*)(HANDLE, LPOVERLAPPED, LPDWORD, BOOL);
using Fn_CancelIoEx = BOOL(WINAPI*)(HANDLE, LPOVERLAPPED);
using Fn_CloseHandle = BOOL(WINAPI*)(HANDLE);
using Fn_DirectInput8Create = HRESULT(WINAPI*)(HINSTANCE, DWORD, const GUID&, LPVOID*, LPVOID);
using Fn_Di8EnumCallback = BOOL(CALLBACK*)(const void*, LPVOID);
using Fn_Di8EnumDevices = HRESULT(STDMETHODCALLTYPE*)(void*, DWORD, Fn_Di8EnumCallback, LPVOID, DWORD);

static Fn_SetupDiGetClassDevsW             g_origSetupDiGetClassDevsW = nullptr;
static Fn_SetupDiEnumDeviceInterfaces      g_origSetupDiEnumDeviceInterfaces = nullptr;
static Fn_SetupDiGetDeviceInterfaceDetailW g_origSetupDiGetDeviceInterfaceDetailW = nullptr;
static Fn_SetupDiDestroyDeviceInfoList     g_origSetupDiDestroyDeviceInfoList = nullptr;

static Fn_HidD_GetHidGuid                  g_origHidD_GetHidGuid = nullptr;
static Fn_HidD_GetAttributes               g_origHidD_GetAttributes = nullptr;
static Fn_HidD_GetPreparsedData            g_origHidD_GetPreparsedData = nullptr;
static Fn_HidP_GetCaps                     g_origHidP_GetCaps = nullptr;
static Fn_HidD_FreePreparsedData           g_origHidD_FreePreparsedData = nullptr;
static Fn_HidD_SetNumInputBuffers          g_origHidD_SetNumInputBuffers = nullptr;
static Fn_HidD_GetSerialNumberString       g_origHidD_GetSerialNumberString = nullptr;
static Fn_HidD_GetFeature                  g_origHidD_GetFeature = nullptr;

static Fn_CreateFileW                      g_origCreateFileW = nullptr;
static Fn_ReadFile                         g_origReadFile = nullptr;
static Fn_WriteFile                        g_origWriteFile = nullptr;
static Fn_GetOverlappedResult              g_origGetOverlappedResult = nullptr;
static Fn_CancelIoEx                       g_origCancelIoEx = nullptr;
static Fn_CloseHandle                      g_origCloseHandle = nullptr;
static Fn_DirectInput8Create               g_origDirectInput8Create = nullptr;
static Fn_Di8EnumDevices                   g_origDi8EnumDevices = nullptr;

// ============================================================================
// Global State & Shared Memory Access
// ============================================================================

static CRITICAL_SECTION g_lock;
static bool             g_lockReady = false;
static LONG             g_hookedCount = 0;

struct SlotShmContext {
    HANDLE             shmHandle;
    PSMoveSharedState* shmView;
    DWORD              lastProbeTick;
    PSMoveSharedState  lastGoodSnap;
    bool               hasGoodSnap;
    ULONGLONG          lastGoodSnapTick;
    // Writer liveness: the app writes at least every 45 ms (phone keepalive) or 500 Hz (DS4)
    // while a Move is active, so an unchanged seq for this long means it crashed or hung.
    uint32_t           lastSeq;
    ULONGLONG          lastSeqChangeTick;
    bool               seqSeen;
};

static constexpr ULONGLONG kWriterStaleMs = 2000ULL;

static SlotShmContext g_slots[kMaxMoveSlots] = {};

static inline BOOL SafeCloseHandle(HANDLE h) {
    return g_origCloseHandle ? g_origCloseHandle(h) : CloseHandle(h);
}

struct TrackedDevInfo {
    HANDLE hDevInfo;
    DWORD  realCount;
    bool   inUse;
    bool   virtSnapTaken;
    int    activeSlots[kMaxMoveSlots];
    DWORD  activeSlotCount;
};

static constexpr int kMaxDevInfo = 32;
static TrackedDevInfo g_devInfos[kMaxDevInfo] = {};

struct PendingRead {
    uint8_t*     buf;
    DWORD        bufLen;
    LPOVERLAPPED ov;
};

// A real HID handle accepts several overlapped reads at once and completes them in order, one per report
static constexpr int kMaxPendingReads = 16;

struct VirtualHandleSlot {
    bool         inUse;
    bool         closing;       // True while Hook_CloseHandle is draining PacerThreadProc
    int          playerSlot;    // 0..3 (P1..P4)
    HANDLE       hToken;        // Real OS event handle used as collision-free token
    bool         isStreaming;   // Opened with GENERIC_READ
    bool         isOverlapped;

    // Pending overlapped reads, oldest first (protected by g_lock). Each read completes through its own
    // OVERLAPPED: final NTSTATUS in Internal, byte count in InternalHigh.
    PendingRead  pending[kMaxPendingReads];
    int          pendingCount;

    // Report sequencing & QPC drift-free 100.0 Hz (10.000 ms) pacing
    uint8_t      seq4;
    uint16_t     ts16;
    LONGLONG     qpcFreq;
    LONGLONG     periodQpc;
    LONGLONG     startQpc;
    LONGLONG     nextReportQpc;

    // 100 Hz pacer thread (active only while streaming handle is open)
    HANDLE       hStopEvent;
    HANDLE       hPacerThread;
};

static inline LONGLONG QueryQpcNow() {
    LARGE_INTEGER li = {};
    QueryPerformanceCounter(&li);
    return li.QuadPart;
}

static inline LONGLONG QueryQpcFreq() {
    LARGE_INTEGER li = {};
    QueryPerformanceFrequency(&li);
    return (li.QuadPart > 0) ? li.QuadPart : 10000000LL;
}

static inline uint16_t ComputeZcm2Ts16(LONGLONG nowQpc, LONGLONG startQpc, LONGLONG qpcFreq) {
    LONGLONG elapsed = nowQpc - startQpc;
    if (elapsed < 0) elapsed = 0;
    uint64_t ms = (uint64_t)((elapsed * 1000LL) / qpcFreq);
    return (uint16_t)(ms & 0xFFFFu);
}

static constexpr int kMaxVirtHandles = 16;
static VirtualHandleSlot g_virtHandles[kMaxVirtHandles] = {};

static bool IsSameWStrIgnoreCase(const wchar_t* a, const wchar_t* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        wchar_t ca = (*a >= L'A' && *a <= L'Z') ? (wchar_t)(*a + 32) : *a;
        wchar_t cb = (*b >= L'A' && *b <= L'Z') ? (wchar_t)(*b + 32) : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == 0 && *b == 0;
}

static bool IsSameAsciiIgnoreCase(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        char ca = (*a >= 'A' && *a <= 'Z') ? (char)(*a + 32) : *a;
        char cb = (*b >= 'A' && *b <= 'Z') ? (char)(*b + 32) : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == 0 && *b == 0;
}

static PSMoveSharedState* EnsureSharedMemoryLocked(int playerSlot) {
    if (playerSlot < 0 || playerSlot >= kMaxMoveSlots) return nullptr;
    SlotShmContext& ctx = g_slots[playerSlot];
    if (ctx.shmView != nullptr) {
        return ctx.shmView;
    }
    DWORD now = GetTickCount();
    if (ctx.lastProbeTick != 0 && (now - ctx.lastProbeTick) < 200u) {
        return nullptr;
    }
    ctx.lastProbeTick = now;

    HANDLE hMap = OpenFileMappingW(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, kSharedMemNames[playerSlot]);
    if (!hMap) {
        return nullptr;
    }
    void* view = MapViewOfFile(hMap, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, sizeof(PSMoveSharedState));
    if (!view) {
        if (g_origCloseHandle) g_origCloseHandle(hMap);
        else CloseHandle(hMap);
        return nullptr;
    }
    ctx.shmHandle = hMap;
    ctx.shmView = reinterpret_cast<PSMoveSharedState*>(view);
    return ctx.shmView;
}

static bool ReadSharedSnapshot(int playerSlot, PSMoveSharedState* outSnap) {
    if (!outSnap || playerSlot < 0 || playerSlot >= kMaxMoveSlots) return false;
    EnterCriticalSection(&g_lock);
    SlotShmContext& ctx = g_slots[playerSlot];
    PSMoveSharedState* shm = EnsureSharedMemoryLocked(playerSlot);
    if (!shm) {
        LeaveCriticalSection(&g_lock);
        return false;
    }

    for (int attempt = 0; attempt < 64; ++attempt) {
        uint32_t s1 = *(volatile uint32_t*)&shm->seq;
        MemoryBarrier();
        if (s1 & 1u) {
            if (attempt >= 16) {
                LeaveCriticalSection(&g_lock);
                SwitchToThread();
                EnterCriticalSection(&g_lock);
                shm = g_slots[playerSlot].shmView;
                if (!shm) {
                    LeaveCriticalSection(&g_lock);
                    return false;
                }
            } else {
                YieldProcessor();
            }
            continue;
        }
        PSMoveSharedState tmp = {};
        memcpy(&tmp, shm, 64);
        MemoryBarrier();
        uint32_t s2 = *(volatile uint32_t*)&shm->seq;
        if (s1 == s2) {
            bool valid = (tmp.magic == kSharedMagic && tmp.version == kSharedVersion);
            if (valid) {
                ULONGLONG nowTick = GetTickCount64();
                if (!ctx.seqSeen || s1 != ctx.lastSeq) {
                    ctx.seqSeen = true;
                    ctx.lastSeq = s1;
                    ctx.lastSeqChangeTick = nowTick;
                } else if ((nowTick - ctx.lastSeqChangeTick) > kWriterStaleMs) {
                    // The app stopped writing with the Move left active: release the virtual Move
                    // and stop hiding the physical DS4 instead of freezing them forever.
                    tmp.active = 0u;
                    tmp.flags = 0u;
                    tmp.gyro_x = tmp.gyro_y = tmp.gyro_z = 0;
                }
                ctx.lastGoodSnap = tmp;
                ctx.hasGoodSnap = true;
                ctx.lastGoodSnapTick = GetTickCount64();
                *outSnap = tmp;
            }
            LeaveCriticalSection(&g_lock);
            return valid;
        }
    }

    // Transient seqlock contention under heavy 500 Hz writes must NEVER be mistaken
    // for a disconnect: fall back to the last verified clean snapshot briefly (< 2s),
    // but expire if the producer crashed leaving seq odd indefinitely.
    if (ctx.hasGoodSnap && (GetTickCount64() - ctx.lastGoodSnapTick) <= 2000ULL) {
        *outSnap = ctx.lastGoodSnap;
        LeaveCriticalSection(&g_lock);
        return true;
    }
    ctx.hasGoodSnap = false;
    LeaveCriticalSection(&g_lock);
    return false;
}

static bool IsVirtualMoveActive(int playerSlot) {
    PSMoveSharedState snap = {};
    if (!ReadSharedSnapshot(playerSlot, &snap)) return false;
    return snap.active != 0u;
}

static bool ShouldHidePhysicalDs4(uint16_t vid, uint16_t pid) {
    PSMoveSharedState snap = {};
    if (!ReadSharedSnapshot(0, &snap)) return false;
    if (snap.active == 0u || (snap.flags & kFlagHidePhysicalDs4) == 0u) return false;
    if (vid == kSonyVid && (pid == kDs4PidV1 || pid == kDs4PidV2 || pid == kDs4PidDongle)) {
        return true;
    }
    if (snap.hide_vid != 0u && snap.hide_pid != 0u && vid == snap.hide_vid && pid == snap.hide_pid) {
        return true;
    }
    return false;
}

static bool ParseHex4(const wchar_t* s, uint16_t* outVal) {
    if (!s || !outVal) return false;
    uint16_t v = 0;
    for (int i = 0; i < 4; ++i) {
        wchar_t c = s[i];
        uint16_t d = 0;
        if (c >= L'0' && c <= L'9') d = (uint16_t)(c - L'0');
        else if (c >= L'a' && c <= L'f') d = (uint16_t)(c - L'a' + 10);
        else if (c >= L'A' && c <= L'F') d = (uint16_t)(c - L'A' + 10);
        else return false;
        v = (uint16_t)((v << 4) | d);
    }
    *outVal = v;
    return true;
}

static bool ExtractVidPidFromHidPath(const wchar_t* path, uint16_t* outVid, uint16_t* outPid) {
    if (!path || !outVid || !outPid) return false;
    bool gotVid = false, gotPid = false;
    uint16_t vid = 0, pid = 0;
    for (const wchar_t* p = path; *p != 0; ++p) {
        wchar_t c0 = (p[0] >= L'A' && p[0] <= L'Z') ? (wchar_t)(p[0] + 32) : p[0];
        wchar_t c1 = (p[1] >= L'A' && p[1] <= L'Z') ? (wchar_t)(p[1] + 32) : p[1];
        wchar_t c2 = (p[2] >= L'A' && p[2] <= L'Z') ? (wchar_t)(p[2] + 32) : p[2];
        if (!gotVid && c0 == L'v' && c1 == L'i' && c2 == L'd' && (p[3] == L'_' || p[3] == L'&')) {
            const wchar_t* q = p + 4;
            // Bluetooth HID paths sometimes format VID as vid&0002054c
            if (q[0] == L'0' && q[1] == L'0' && q[2] == L'0' && q[3] == L'2') {
                uint16_t tmp = 0;
                if (ParseHex4(q + 4, &tmp)) {
                    vid = tmp;
                    gotVid = true;
                }
            }
            if (!gotVid && ParseHex4(q, &vid)) {
                gotVid = true;
            }
        } else if (!gotPid && c0 == L'p' && c1 == L'i' && c2 == L'd' && (p[3] == L'_' || p[3] == L'&')) {
            if (ParseHex4(p + 4, &pid)) {
                gotPid = true;
            }
        }
        if (gotVid && gotPid) {
            *outVid = vid;
            *outPid = pid;
            return true;
        }
    }
    return false;
}

struct Di8EnumFilterCtx {
    Fn_Di8EnumCallback origCb;
    LPVOID             origRef;
};

static BOOL CALLBACK Hook_Di8_EnumCallback(const void* lpddi, LPVOID pvRef) {
    auto* ctx = reinterpret_cast<Di8EnumFilterCtx*>(pvRef);
    if (!ctx || !ctx->origCb) return 0;
    if (lpddi != nullptr) {
        // DIDEVICEINSTANCEA/W: offset 20 is guidProduct.Data1 == (PID << 16) | VID
        uint32_t data1 = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(lpddi) + 20);
        uint16_t vid = (uint16_t)(data1 & 0xFFFFu);
        uint16_t pid = (uint16_t)((data1 >> 16) & 0xFFFFu);
        if (ShouldHidePhysicalDs4(vid, pid)) {
            return 1; // DIENUM_CONTINUE — skip physical DS4 so game sees only virtual PS Move
        }
    }
    return ctx->origCb(lpddi, ctx->origRef);
}

struct Di8VtableHookEntry {
    void**            vtable;
    Fn_Di8EnumDevices origFn;
};
static constexpr int kMaxDi8Vtables = 4;
static Di8VtableHookEntry g_di8Vtables[kMaxDi8Vtables] = {};
static int g_di8VtableCount = 0;

static Fn_Di8EnumDevices ResolveOrigDi8EnumDevices(void* pThis) {
    void** vt = pThis ? *reinterpret_cast<void***>(pThis) : nullptr;
    EnterCriticalSection(&g_lock);
    Fn_Di8EnumDevices found = nullptr;
    for (int i = 0; i < g_di8VtableCount; ++i) {
        if (g_di8Vtables[i].vtable == vt) {
            found = g_di8Vtables[i].origFn;
            break;
        }
    }
    if (!found) {
        found = g_origDi8EnumDevices;
    }
    LeaveCriticalSection(&g_lock);
    return found;
}

static HRESULT STDMETHODCALLTYPE Hook_Di8_EnumDevices(
    void* pThis,
    DWORD dwDevType,
    Fn_Di8EnumCallback lpCallback,
    LPVOID pvRef,
    DWORD dwFlags
) {
    Fn_Di8EnumDevices origFn = ResolveOrigDi8EnumDevices(pThis);
    if (!origFn || origFn == &Hook_Di8_EnumDevices) return E_FAIL;
    if (!lpCallback) {
        return origFn(pThis, dwDevType, lpCallback, pvRef, dwFlags);
    }
    Di8EnumFilterCtx ctx = { lpCallback, pvRef };
    return origFn(pThis, dwDevType, &Hook_Di8_EnumCallback, &ctx, dwFlags);
}

static HRESULT WINAPI Hook_DirectInput8Create(
    HINSTANCE hinst,
    DWORD dwVersion,
    const GUID& riidltf,
    LPVOID* ppvOut,
    LPVOID punkOuter
) {
    if (!g_origDirectInput8Create) return E_FAIL;
    HRESULT hr = g_origDirectInput8Create(hinst, dwVersion, riidltf, ppvOut, punkOuter);
    if (SUCCEEDED(hr) && ppvOut != nullptr && *ppvOut != nullptr) {
        // Patch IDirectInput8::EnumDevices (vtable index 4) under g_lock, keeping per-vtable
        // originals so IDirectInput8A and IDirectInput8W can coexist safely without racing.
        void** vtable = *reinterpret_cast<void***>(*ppvOut);
        if (vtable != nullptr) {
            EnterCriticalSection(&g_lock);
            bool alreadyPatched = false;
            for (int i = 0; i < g_di8VtableCount; ++i) {
                if (g_di8Vtables[i].vtable == vtable) {
                    alreadyPatched = true;
                    break;
                }
            }
            if (!alreadyPatched && vtable[4] != reinterpret_cast<void*>(&Hook_Di8_EnumDevices)) {
                DWORD oldProt = 0;
                if (VirtualProtect(&vtable[4], sizeof(void*), PAGE_READWRITE, &oldProt)) {
                    Fn_Di8EnumDevices origFn = reinterpret_cast<Fn_Di8EnumDevices>(vtable[4]);
                    if (g_di8VtableCount < kMaxDi8Vtables) {
                        g_di8Vtables[g_di8VtableCount++] = { vtable, origFn };
                    }
                    if (!g_origDi8EnumDevices) {
                        g_origDi8EnumDevices = origFn;
                    }
                    MemoryBarrier();
                    InterlockedExchangePointer(&vtable[4], reinterpret_cast<void*>(&Hook_Di8_EnumDevices));
                    VirtualProtect(&vtable[4], sizeof(void*), oldProt, &oldProt);
                }
            }
            LeaveCriticalSection(&g_lock);
        }
    }
    return hr;
}

static volatile LONG g_activeVirtCount = 0;

static void WriteFeedbackConnected(int playerSlot, bool connected) {
    if (playerSlot < 0 || playerSlot >= kMaxMoveSlots) return;
    EnterCriticalSection(&g_lock);
    PSMoveSharedState* shm = EnsureSharedMemoryLocked(playerSlot);
    if (shm && shm->magic == kSharedMagic) {
        uint32_t seqOdd = (shm->fb_seq + 1u) | 1u;
        shm->fb_seq = seqOdd;
        MemoryBarrier();
        shm->game_connected = connected ? 1u : 0u;
        shm->game_pid = GetCurrentProcessId();
        if (!connected) {
            shm->rumble = 0;
        }
        MemoryBarrier();
        shm->fb_seq = seqOdd + 1u;
    }
    LeaveCriticalSection(&g_lock);
}

static void WriteFeedbackOutputReport(int playerSlot, uint8_t r, uint8_t g, uint8_t b, uint8_t rumble) {
    if (playerSlot < 0 || playerSlot >= kMaxMoveSlots) return;
    EnterCriticalSection(&g_lock);
    PSMoveSharedState* shm = EnsureSharedMemoryLocked(playerSlot);
    if (shm && shm->magic == kSharedMagic) {
        uint32_t seqOdd = (shm->fb_seq + 1u) | 1u;
        shm->fb_seq = seqOdd;
        MemoryBarrier();
        shm->game_connected = 1u;
        shm->game_pid = GetCurrentProcessId();
        shm->led_r = r;
        shm->led_g = g;
        shm->led_b = b;
        shm->rumble = rumble;
        shm->output_reports = shm->output_reports + 1u;
        MemoryBarrier();
        shm->fb_seq = seqOdd + 1u;
    }
    LeaveCriticalSection(&g_lock);
}

static void BumpInputReportCounter(int playerSlot) {
    if (playerSlot < 0 || playerSlot >= kMaxMoveSlots) return;
    EnterCriticalSection(&g_lock);
    PSMoveSharedState* shm = EnsureSharedMemoryLocked(playerSlot);
    if (shm && shm->magic == kSharedMagic) {
        shm->input_reports = shm->input_reports + 1u;
    }
    LeaveCriticalSection(&g_lock);
}

// ============================================================================
// ZCM2 49-Byte Input Report Builder (Report ID 0x01)
// ============================================================================

static void PackZcm2InputReport(uint8_t* dst, DWORD dstLen, const PSMoveSharedState& snap, uint8_t seq4, uint16_t ts16) {
    if (!dst || dstLen < kReportLen) return;
    memset(dst, 0, dstLen);

    dst[0] = 0x01u; // Report ID

    // Buttons bytes 1..4 (LE mask from Python) + 4-bit rolling sequence in low nibble of byte 4
    uint32_t btns = snap.buttons_mask;
    dst[1] = (uint8_t)(btns & 0xFFu);
    dst[2] = (uint8_t)((btns >> 8) & 0xFFu);
    dst[3] = (uint8_t)((btns >> 16) & 0xFFu);
    dst[4] = (uint8_t)(((btns >> 24) & 0xF0u) | (seq4 & 0x0Fu));

    // Analog trigger (ZCM2 reads byte 5)
    dst[5] = snap.trigger_analog;

    // 16-bit timestamp (high at byte 11, low at byte 43)
    dst[11] = (uint8_t)((ts16 >> 8) & 0xFFu);
    dst[43] = (uint8_t)(ts16 & 0xFFu);

    // Battery code (0..5, 0xEE charging, 0xEF full)
    dst[12] = snap.battery_code;

    // Signed 16-bit LE accelerometer (4400 counts/G)
    int16_t ax = snap.accel_x;
    int16_t ay = snap.accel_y;
    int16_t az = snap.accel_z;
    dst[13] = (uint8_t)((uint16_t)ax & 0xFFu);
    dst[14] = (uint8_t)(((uint16_t)ax >> 8) & 0xFFu);
    dst[15] = (uint8_t)((uint16_t)ay & 0xFFu);
    dst[16] = (uint8_t)(((uint16_t)ay >> 8) & 0xFFu);
    dst[17] = (uint8_t)((uint16_t)az & 0xFFu);
    dst[18] = (uint8_t)(((uint16_t)az >> 8) & 0xFFu);

    // Signed 16-bit LE gyroscope (1015 counts/(rad/s))
    int16_t gx = snap.gyro_x;
    int16_t gy = snap.gyro_y;
    int16_t gz = snap.gyro_z;
    dst[25] = (uint8_t)((uint16_t)gx & 0xFFu);
    dst[26] = (uint8_t)(((uint16_t)gx >> 8) & 0xFFu);
    dst[27] = (uint8_t)((uint16_t)gy & 0xFFu);
    dst[28] = (uint8_t)(((uint16_t)gy >> 8) & 0xFFu);
    dst[29] = (uint8_t)((uint16_t)gz & 0xFFu);
    dst[30] = (uint8_t)(((uint16_t)gz >> 8) & 0xFFu);
}

// ============================================================================
// Virtual Handle Helpers & 100 Hz Overlapped Pacer Thread
// ============================================================================

static VirtualHandleSlot* FindVirtHandleLocked(HANDLE h) {
    if (!h || h == INVALID_HANDLE_VALUE) return nullptr;
    for (int i = 0; i < kMaxVirtHandles; ++i) {
        if (g_virtHandles[i].inUse && !g_virtHandles[i].closing && g_virtHandles[i].hToken == h) {
            return &g_virtHandles[i];
        }
    }
    return nullptr;
}

static int FindPendingReadLocked(const VirtualHandleSlot& slot, LPOVERLAPPED ov) {
    if (!ov) return -1;
    for (int i = 0; i < slot.pendingCount; ++i) {
        if (slot.pending[i].ov == ov) return i;
    }
    return -1;
}

static void RemovePendingReadLocked(VirtualHandleSlot& slot, int idx) {
    if (idx < 0 || idx >= slot.pendingCount) return;
    for (int i = idx + 1; i < slot.pendingCount; ++i) {
        slot.pending[i - 1] = slot.pending[i];
    }
    --slot.pendingCount;
    memset(&slot.pending[slot.pendingCount], 0, sizeof(PendingRead));
}

// Stores the final status of a read in its OVERLAPPED; returns its event, to be set after g_lock is released.
static HANDLE FinishOverlappedLocked(LPOVERLAPPED ov, ULONG_PTR status, DWORD bytes) {
    ov->InternalHigh = bytes;
    ov->Internal = status;
    return ov->hEvent;
}

// Fails every pending read of the slot with `status` (cancel, close, device gone).
static int FailAllPendingReadsLocked(VirtualHandleSlot& slot, ULONG_PTR status, HANDLE* outEvents) {
    int n = 0;
    for (int i = 0; i < slot.pendingCount; ++i) {
        HANDLE ev = FinishOverlappedLocked(slot.pending[i].ov, status, 0);
        if (ev) outEvents[n++] = ev;
    }
    memset(slot.pending, 0, sizeof(slot.pending));
    slot.pendingCount = 0;
    return n;
}

// Like a real file handle, the virtual handle (hToken, a manual-reset event) is reset when an overlapped
// read starts and signaled when a read completes, so a read issued with hEvent == NULL can be waited on
// through the handle itself. Called under g_lock: hToken is only closed after the slot is marked closing.
static void SignalFileHandleLocked(const VirtualHandleSlot& slot) {
    if (slot.hToken) SetEvent(slot.hToken);
}

static void SetEvents(HANDLE* events, int count) {
    for (int i = 0; i < count; ++i) {
        SetEvent(events[i]);
    }
}

static DWORD Win32ErrorFromStatus(ULONG_PTR status) {
    if (status == kNtStatusCancelled) return ERROR_OPERATION_ABORTED;
    if (status == kNtStatusDeviceNotConnected) return ERROR_DEVICE_NOT_CONNECTED;
    return ERROR_GEN_FAILURE;
}

static DWORD WINAPI PacerThreadProc(LPVOID param) {
    int slotIdx = (int)(intptr_t)param;
    timeBeginPeriod(1);

    for (;;) {
        HANDLE hStop = nullptr;
        DWORD waitMs = 10u;
        LONGLONG nowQpc = QueryQpcNow();
        EnterCriticalSection(&g_lock);
        if (slotIdx < 0 || slotIdx >= kMaxVirtHandles ||
            !g_virtHandles[slotIdx].inUse || g_virtHandles[slotIdx].closing) {
            LeaveCriticalSection(&g_lock);
            break;
        }
        {
            VirtualHandleSlot& slotCheck = g_virtHandles[slotIdx];
            hStop = slotCheck.hStopEvent;
            if (slotCheck.pendingCount > 0) {
                LONGLONG rem = slotCheck.nextReportQpc - nowQpc;
                if (rem <= 0) {
                    waitMs = 0u;
                } else {
                    LONGLONG ms = (rem * 1000LL) / (slotCheck.qpcFreq > 0 ? slotCheck.qpcFreq : 1000LL);
                    waitMs = (ms < 1LL) ? 1u : (ms > 10LL ? 10u : (DWORD)ms);
                }
            } else {
                waitMs = 5u;
            }
        }
        LeaveCriticalSection(&g_lock);

        if (!hStop || WaitForSingleObject(hStop, waitMs) == WAIT_OBJECT_0) {
            break;
        }

        nowQpc = QueryQpcNow();
        bool needService = false;
        int playerSlot = 0;
        EnterCriticalSection(&g_lock);
        if (slotIdx < 0 || slotIdx >= kMaxVirtHandles ||
            !g_virtHandles[slotIdx].inUse || g_virtHandles[slotIdx].closing) {
            LeaveCriticalSection(&g_lock);
            break;
        }
        {
            VirtualHandleSlot& slotCheck = g_virtHandles[slotIdx];
            playerSlot = slotCheck.playerSlot;
            if (slotCheck.pendingCount > 0 && nowQpc >= slotCheck.nextReportQpc) {
                needService = true;
            }
        }
        LeaveCriticalSection(&g_lock);

        if (!needService) {
            continue;
        }

        PSMoveSharedState snap = {};
        bool okSnap = ReadSharedSnapshot(playerSlot, &snap);
        bool active = okSnap && (snap.active != 0u);

        HANDLE eventsToSignal[kMaxPendingReads] = {};
        int eventCount = 0;
        bool delivered = false;

        EnterCriticalSection(&g_lock);
        VirtualHandleSlot& slot = g_virtHandles[slotIdx];
        if (!slot.inUse || slot.closing) {
            LeaveCriticalSection(&g_lock);
            break;
        }
        if (slot.pendingCount > 0) {
            if (!active) {
                eventCount = FailAllPendingReadsLocked(slot, kNtStatusDeviceNotConnected, eventsToSignal);
            } else {
                // One report per period completes the oldest pending read
                PendingRead head = slot.pending[0];
                RemovePendingReadLocked(slot, 0);
                LONGLONG deliverQpc = QueryQpcNow();
                slot.nextReportQpc += slot.periodQpc;
                // Guard against burst catch-up if game stalled > 50 ms
                if (deliverQpc - slot.nextReportQpc > slot.periodQpc * 5LL) {
                    slot.nextReportQpc = deliverQpc + slot.periodQpc;
                }
                slot.seq4 = (uint8_t)((slot.seq4 + 1u) & 0x0Fu);
                slot.ts16 = ComputeZcm2Ts16(deliverQpc, slot.startQpc, slot.qpcFreq);
                PackZcm2InputReport(head.buf, head.bufLen, snap, slot.seq4, slot.ts16);
                const DWORD bytes = (head.bufLen >= kReportLen) ? kReportLen : head.bufLen;
                HANDLE ev = FinishOverlappedLocked(head.ov, kNtStatusSuccess, bytes);
                if (ev) eventsToSignal[eventCount++] = ev;
                delivered = true;
            }
            SignalFileHandleLocked(slot);
        }
        LeaveCriticalSection(&g_lock);

        if (delivered) {
            BumpInputReportCounter(playerSlot);
        }
        SetEvents(eventsToSignal, eventCount);
    }

    timeEndPeriod(1);
    return 0;
}

// ============================================================================
// SetupAPI Hooks
// ============================================================================

static HANDLE WINAPI Hook_SetupDiGetClassDevsW(const GUID* ClassGuid, PCWSTR Enumerator, HWND hwndParent, DWORD Flags) {
    HANDLE h = g_origSetupDiGetClassDevsW(ClassGuid, Enumerator, hwndParent, Flags);
    if (h && h != INVALID_HANDLE_VALUE && ClassGuid != nullptr && (Flags & DIGCF_DEVICEINTERFACE)) {
        if (memcmp(ClassGuid, &kHidClassGuid, sizeof(GUID)) == 0) {
            EnterCriticalSection(&g_lock);
            for (int i = 0; i < kMaxDevInfo; ++i) {
                if (!g_devInfos[i].inUse) {
                    g_devInfos[i].inUse = true;
                    g_devInfos[i].hDevInfo = h;
                    g_devInfos[i].realCount = 0;
                    g_devInfos[i].virtSnapTaken = false;
                    g_devInfos[i].activeSlotCount = 0;
                    break;
                }
            }
            LeaveCriticalSection(&g_lock);
        }
    }
    return h;
}

static BOOL WINAPI Hook_SetupDiEnumDeviceInterfaces(
    HANDLE DeviceInfoSet,
    LM_SP_DEVINFO_DATA* DeviceInfoData,
    const GUID* InterfaceClassGuid,
    DWORD MemberIndex,
    LM_SP_DEVICE_INTERFACE_DATA* DeviceInterfaceData
) {
    BOOL res = g_origSetupDiEnumDeviceInterfaces(
        DeviceInfoSet, DeviceInfoData, InterfaceClassGuid, MemberIndex, DeviceInterfaceData
    );

    if (res) {
        EnterCriticalSection(&g_lock);
        for (int i = 0; i < kMaxDevInfo; ++i) {
            if (g_devInfos[i].inUse && g_devInfos[i].hDevInfo == DeviceInfoSet) {
                if (MemberIndex + 1u > g_devInfos[i].realCount) {
                    g_devInfos[i].realCount = MemberIndex + 1u;
                }
                break;
            }
        }
        LeaveCriticalSection(&g_lock);
        return TRUE;
    }

    DWORD err = GetLastError();
    if (err == ERROR_NO_MORE_ITEMS && DeviceInterfaceData != nullptr && InterfaceClassGuid != nullptr &&
        memcmp(InterfaceClassGuid, &kHidClassGuid, sizeof(GUID)) == 0) {
        bool needSnapshot = false;
        int matchedPlayerSlot = -1;

        EnterCriticalSection(&g_lock);
        for (int i = 0; i < kMaxDevInfo; ++i) {
            if (g_devInfos[i].inUse && g_devInfos[i].hDevInfo == DeviceInfoSet) {
                if (MemberIndex >= g_devInfos[i].realCount) {
                    if (!g_devInfos[i].virtSnapTaken) {
                        needSnapshot = true;
                    } else {
                        DWORD virtOffset = MemberIndex - g_devInfos[i].realCount;
                        if (virtOffset < g_devInfos[i].activeSlotCount) {
                            matchedPlayerSlot = g_devInfos[i].activeSlots[virtOffset];
                        }
                    }
                }
                break;
            }
        }
        LeaveCriticalSection(&g_lock);

        if (needSnapshot) {
            int activeList[kMaxMoveSlots] = {};
            DWORD activeCnt = 0;
            for (int s = 0; s < kMaxMoveSlots; ++s) {
                if (IsVirtualMoveActive(s)) {
                    activeList[activeCnt++] = s;
                }
            }
            EnterCriticalSection(&g_lock);
            for (int i = 0; i < kMaxDevInfo; ++i) {
                if (g_devInfos[i].inUse && g_devInfos[i].hDevInfo == DeviceInfoSet) {
                    if (!g_devInfos[i].virtSnapTaken) {
                        g_devInfos[i].virtSnapTaken = true;
                        g_devInfos[i].activeSlotCount = activeCnt;
                        for (DWORD k = 0; k < activeCnt; ++k) {
                            g_devInfos[i].activeSlots[k] = activeList[k];
                        }
                    }
                    if (MemberIndex >= g_devInfos[i].realCount) {
                        DWORD virtOffset = MemberIndex - g_devInfos[i].realCount;
                        if (virtOffset < g_devInfos[i].activeSlotCount) {
                            matchedPlayerSlot = g_devInfos[i].activeSlots[virtOffset];
                        }
                    }
                    break;
                }
            }
            LeaveCriticalSection(&g_lock);
        }

        if (matchedPlayerSlot >= 0 && matchedPlayerSlot < kMaxMoveSlots) {
            DeviceInterfaceData->InterfaceClassGuid = kHidClassGuid;
            DeviceInterfaceData->Flags = SPINT_ACTIVE;
            DeviceInterfaceData->Reserved = kVirtualInterfaceTagBase + (ULONG_PTR)matchedPlayerSlot;
            SetLastError(ERROR_SUCCESS);
            return TRUE;
        }
    }

    SetLastError(err);
    return FALSE;
}

static BOOL WINAPI Hook_SetupDiGetDeviceInterfaceDetailW(
    HANDLE DeviceInfoSet,
    LM_SP_DEVICE_INTERFACE_DATA* DeviceInterfaceData,
    LM_SP_DEVICE_INTERFACE_DETAIL_DATA_W* DeviceInterfaceDetailData,
    DWORD DeviceInterfaceDetailDataSize,
    DWORD* RequiredSize,
    LM_SP_DEVINFO_DATA* DeviceInfoData
) {
    if (DeviceInterfaceData != nullptr &&
        DeviceInterfaceData->Reserved >= kVirtualInterfaceTagBase &&
        DeviceInterfaceData->Reserved < kVirtualInterfaceTagBase + (ULONG_PTR)kMaxMoveSlots) {
        int slotIdx = (int)(DeviceInterfaceData->Reserved - kVirtualInterfaceTagBase);
        const wchar_t* devPath = kVirtDevicePaths[slotIdx];
        const size_t pathChars = wcslen(devPath) + 1u;
        const DWORD reqBytes = (DWORD)(4u + pathChars * sizeof(WCHAR));
        if (RequiredSize != nullptr) {
            *RequiredSize = reqBytes;
        }
        if (DeviceInterfaceDetailData == nullptr || DeviceInterfaceDetailDataSize < reqBytes) {
            SetLastError(ERROR_INSUFFICIENT_BUFFER);
            return FALSE;
        }
        // DevicePath always begins at byte offset +4 in both x86 and x64
        memcpy(reinterpret_cast<uint8_t*>(DeviceInterfaceDetailData) + 4, devPath, pathChars * sizeof(WCHAR));
        if (DeviceInfoData != nullptr) {
            memset(&DeviceInfoData->ClassGuid, 0, sizeof(GUID));
            DeviceInfoData->DevInst = 0;
            DeviceInfoData->Reserved = 0;
        }
        SetLastError(ERROR_SUCCESS);
        return TRUE;
    }

    return g_origSetupDiGetDeviceInterfaceDetailW(
        DeviceInfoSet, DeviceInterfaceData, DeviceInterfaceDetailData,
        DeviceInterfaceDetailDataSize, RequiredSize, DeviceInfoData
    );
}

static BOOL WINAPI Hook_SetupDiDestroyDeviceInfoList(HANDLE DeviceInfoSet) {
    EnterCriticalSection(&g_lock);
    for (int i = 0; i < kMaxDevInfo; ++i) {
        if (g_devInfos[i].inUse && g_devInfos[i].hDevInfo == DeviceInfoSet) {
            g_devInfos[i].inUse = false;
            g_devInfos[i].hDevInfo = nullptr;
            g_devInfos[i].realCount = 0;
            break;
        }
    }
    LeaveCriticalSection(&g_lock);
    return g_origSetupDiDestroyDeviceInfoList(DeviceInfoSet);
}

// ============================================================================
// HID.DLL Hooks
// ============================================================================

static void WINAPI Hook_HidD_GetHidGuid(GUID* HidGuid) {
    if (g_origHidD_GetHidGuid) {
        g_origHidD_GetHidGuid(HidGuid);
    } else if (HidGuid) {
        *HidGuid = kHidClassGuid;
    }
}

static BOOLEAN WINAPI Hook_HidD_GetAttributes(HANDLE HidDeviceObject, LM_HIDD_ATTRIBUTES* Attributes) {
    EnterCriticalSection(&g_lock);
    bool isVirt = (FindVirtHandleLocked(HidDeviceObject) != nullptr);
    LeaveCriticalSection(&g_lock);

    if (isVirt) {
        if (!Attributes) return 0;
        Attributes->Size = sizeof(LM_HIDD_ATTRIBUTES);
        Attributes->VendorID = kSonyVid;
        Attributes->ProductID = kMoveZcm2;
        Attributes->VersionNumber = kMoveVer;
        return 1;
    }
    return g_origHidD_GetAttributes(HidDeviceObject, Attributes);
}

static BOOLEAN WINAPI Hook_HidD_GetPreparsedData(HANDLE HidDeviceObject, void** PreparsedData) {
    EnterCriticalSection(&g_lock);
    bool isVirt = (FindVirtHandleLocked(HidDeviceObject) != nullptr);
    LeaveCriticalSection(&g_lock);

    if (isVirt) {
        if (!PreparsedData) return 0;
        *PreparsedData = reinterpret_cast<void*>(kVirtualPreparsedTag);
        return 1;
    }
    return g_origHidD_GetPreparsedData(HidDeviceObject, PreparsedData);
}

static LONG WINAPI Hook_HidP_GetCaps(void* PreparsedData, LM_HIDP_CAPS* Capabilities) {
    if (PreparsedData == reinterpret_cast<void*>(kVirtualPreparsedTag)) {
        if (!Capabilities) return 0;
        memset(Capabilities, 0, sizeof(LM_HIDP_CAPS));
        Capabilities->Usage = 0x04u;                   // Joystick
        Capabilities->UsagePage = 0x01u;               // Generic Desktop
        Capabilities->InputReportByteLength = kReportLen;  // 49 bytes (>= 0x25)
        Capabilities->OutputReportByteLength = kReportLen; // 49 bytes (>= 9)
        Capabilities->FeatureReportByteLength = 0u;    // Skip feature 0x10 -> exact 4400/G & 1015/(rad/s)
        return kHidpStatusSuccess;
    }
    return g_origHidP_GetCaps(PreparsedData, Capabilities);
}

static BOOLEAN WINAPI Hook_HidD_FreePreparsedData(void* PreparsedData) {
    if (PreparsedData == reinterpret_cast<void*>(kVirtualPreparsedTag)) {
        return 1;
    }
    return g_origHidD_FreePreparsedData(PreparsedData);
}

static BOOLEAN WINAPI Hook_HidD_SetNumInputBuffers(HANDLE HidDeviceObject, ULONG NumberBuffers) {
    EnterCriticalSection(&g_lock);
    bool isVirt = (FindVirtHandleLocked(HidDeviceObject) != nullptr);
    LeaveCriticalSection(&g_lock);

    if (isVirt) {
        return 1;
    }
    return g_origHidD_SetNumInputBuffers(HidDeviceObject, NumberBuffers);
}

static BOOLEAN WINAPI Hook_HidD_GetSerialNumberString(HANDLE HidDeviceObject, void* Buffer, ULONG BufferLength) {
    int playerSlot = -1;
    EnterCriticalSection(&g_lock);
    VirtualHandleSlot* vslot = FindVirtHandleLocked(HidDeviceObject);
    if (vslot) playerSlot = vslot->playerSlot;
    LeaveCriticalSection(&g_lock);

    if (playerSlot >= 0 && playerSlot < kMaxMoveSlots) {
        if (!Buffer || BufferLength < 4u) return 0;
        const wchar_t* serial = kVirtSerials[playerSlot];
        const size_t chars = wcslen(serial) + 1u;
        const size_t bytesNeeded = chars * sizeof(WCHAR);
        if (bytesNeeded > BufferLength) {
            size_t maxChars = (BufferLength / sizeof(WCHAR)) - 1u;
            memcpy(Buffer, serial, maxChars * sizeof(WCHAR));
            reinterpret_cast<WCHAR*>(Buffer)[maxChars] = 0;
        } else {
            memcpy(Buffer, serial, bytesNeeded);
        }
        return 1;
    }
    return g_origHidD_GetSerialNumberString(HidDeviceObject, Buffer, BufferLength);
}

static BOOLEAN WINAPI Hook_HidD_GetFeature(HANDLE HidDeviceObject, void* ReportBuffer, ULONG ReportBufferLength) {
    EnterCriticalSection(&g_lock);
    bool isVirt = (FindVirtHandleLocked(HidDeviceObject) != nullptr);
    LeaveCriticalSection(&g_lock);

    if (isVirt) {
        SetLastError(ERROR_NOT_SUPPORTED);
        return 0;
    }
    return g_origHidD_GetFeature ? g_origHidD_GetFeature(HidDeviceObject, ReportBuffer, ReportBufferLength) : 0;
}

// ============================================================================
// KERNEL32.dll File I/O Hooks (Virtual Handle Interception)
// ============================================================================

static HANDLE WINAPI Hook_CreateFileW(
    LPCWSTR lpFileName,
    DWORD dwDesiredAccess,
    DWORD dwShareMode,
    LPSECURITY_ATTRIBUTES lpSecurityAttributes,
    DWORD dwCreationDisposition,
    DWORD dwFlagsAndAttributes,
    HANDLE hTemplateFile
) {
    int matchedSlot = -1;
    if (lpFileName != nullptr) {
        for (int s = 0; s < kMaxMoveSlots; ++s) {
            if (IsSameWStrIgnoreCase(lpFileName, kVirtDevicePaths[s])) {
                matchedSlot = s;
                break;
            }
        }
    }
    if (matchedSlot >= 0) {
        if (!IsVirtualMoveActive(matchedSlot)) {
            SetLastError(ERROR_FILE_NOT_FOUND);
            return INVALID_HANDLE_VALUE;
        }

        HANDLE hToken = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!hToken) {
            return INVALID_HANDLE_VALUE;
        }

        const bool isStreaming = (dwDesiredAccess & GENERIC_READ) != 0u;
        const bool isOverlapped = (dwFlagsAndAttributes & FILE_FLAG_OVERLAPPED) != 0u;
        HANDLE hStop = isStreaming ? CreateEventW(nullptr, TRUE, FALSE, nullptr) : nullptr;
        if (isStreaming && !hStop) {
            SafeCloseHandle(hToken);
            SetLastError(ERROR_NOT_ENOUGH_MEMORY);
            return INVALID_HANDLE_VALUE;
        }

        int chosenIdx = -1;
        EnterCriticalSection(&g_lock);
        for (int i = 0; i < kMaxVirtHandles; ++i) {
            if (!g_virtHandles[i].inUse) {
                chosenIdx = i;
                VirtualHandleSlot& slot = g_virtHandles[i];
                memset(&slot, 0, sizeof(slot));
                slot.inUse = true;
                slot.closing = false;
                slot.playerSlot = matchedSlot;
                slot.hToken = hToken;
                slot.isStreaming = isStreaming;
                slot.isOverlapped = isOverlapped;
                slot.qpcFreq = QueryQpcFreq();
                slot.periodQpc = slot.qpcFreq / 100LL; // Exact 10.000 ms (100.0 Hz)
                if (slot.periodQpc < 1LL) slot.periodQpc = 1LL;
                slot.startQpc = QueryQpcNow();
                slot.nextReportQpc = slot.startQpc; // First report ready immediately
                slot.hStopEvent = hStop;
                InterlockedIncrement(&g_activeVirtCount);
                break;
            }
        }
        LeaveCriticalSection(&g_lock);

        if (chosenIdx < 0) {
            if (hStop) SafeCloseHandle(hStop);
            SafeCloseHandle(hToken);
            SetLastError(ERROR_TOO_MANY_OPEN_FILES);
            return INVALID_HANDLE_VALUE;
        }

        if (isStreaming) {
            HANDLE hThread = CreateThread(
                nullptr, 0, PacerThreadProc, (LPVOID)(intptr_t)chosenIdx, CREATE_SUSPENDED, nullptr
            );
            if (!hThread) {
                EnterCriticalSection(&g_lock);
                g_virtHandles[chosenIdx].inUse = false;
                g_virtHandles[chosenIdx].hToken = nullptr;
                g_virtHandles[chosenIdx].hStopEvent = nullptr;
                InterlockedDecrement(&g_activeVirtCount);
                LeaveCriticalSection(&g_lock);
                SafeCloseHandle(hStop);
                SafeCloseHandle(hToken);
                SetLastError(ERROR_NOT_ENOUGH_MEMORY);
                return INVALID_HANDLE_VALUE;
            }
            EnterCriticalSection(&g_lock);
            g_virtHandles[chosenIdx].hPacerThread = hThread;
            LeaveCriticalSection(&g_lock);
            ResumeThread(hThread);
            WriteFeedbackConnected(matchedSlot, true);
        }

        SetLastError(ERROR_SUCCESS);
        return hToken;
    }

    // When DS4-as-PSMove mode requests hiding the physical DS4, block direct HID opens too
    if (lpFileName != nullptr) {
        uint16_t fVid = 0, fPid = 0;
        if (ExtractVidPidFromHidPath(lpFileName, &fVid, &fPid) && ShouldHidePhysicalDs4(fVid, fPid)) {
            SetLastError(ERROR_ACCESS_DENIED);
            return INVALID_HANDLE_VALUE;
        }
    }

    return g_origCreateFileW(
        lpFileName, dwDesiredAccess, dwShareMode, lpSecurityAttributes,
        dwCreationDisposition, dwFlagsAndAttributes, hTemplateFile
    );
}

static BOOL WINAPI Hook_ReadFile(
    HANDLE hFile,
    LPVOID lpBuffer,
    DWORD nNumberOfBytesToRead,
    LPDWORD lpNumberOfBytesRead,
    LPOVERLAPPED lpOverlapped
) {
    if (InterlockedCompareExchange(&g_activeVirtCount, 0, 0) == 0) {
        return g_origReadFile(hFile, lpBuffer, nNumberOfBytesToRead, lpNumberOfBytesRead, lpOverlapped);
    }
    EnterCriticalSection(&g_lock);
    VirtualHandleSlot* slot = FindVirtHandleLocked(hFile);
    if (!slot) {
        LeaveCriticalSection(&g_lock);
        return g_origReadFile(hFile, lpBuffer, nNumberOfBytesToRead, lpNumberOfBytesRead, lpOverlapped);
    }

    int playerSlot = slot->playerSlot;
    if (lpOverlapped != nullptr && lpOverlapped->hEvent != nullptr) {
        ResetEvent(lpOverlapped->hEvent);
    }
    if (lpOverlapped != nullptr && slot->hToken != nullptr) {
        ResetEvent(slot->hToken); // The file handle is nonsignaled while an overlapped read is in progress
    }
    LeaveCriticalSection(&g_lock);

    PSMoveSharedState snap = {};
    if (!ReadSharedSnapshot(playerSlot, &snap) || snap.active == 0u) {
        SetLastError(ERROR_DEVICE_NOT_CONNECTED);
        return FALSE;
    }

    LONGLONG nowQpc = QueryQpcNow();
    EnterCriticalSection(&g_lock);
    slot = FindVirtHandleLocked(hFile);
    if (!slot) {
        LeaveCriticalSection(&g_lock);
        SetLastError(ERROR_INVALID_HANDLE);
        return FALSE;
    }

    if (lpBuffer == nullptr || nNumberOfBytesToRead < kReportLen) {
        LeaveCriticalSection(&g_lock);
        SetLastError(ERROR_INSUFFICIENT_BUFFER);
        return FALSE;
    }

    // Re-issuing an OVERLAPPED that is still pending replaces its own earlier request
    RemovePendingReadLocked(*slot, FindPendingReadLocked(*slot, lpOverlapped));

    // Immediate completion if >= 10.000 ms QPC schedule reached (or synchronous read). An overlapped
    // read never overtakes reads already pending: those get the next reports first.
    if (lpOverlapped == nullptr || (slot->pendingCount == 0 && nowQpc >= slot->nextReportQpc)) {
        slot->nextReportQpc += slot->periodQpc;
        if (nowQpc - slot->nextReportQpc > slot->periodQpc * 5LL) {
            slot->nextReportQpc = nowQpc + slot->periodQpc;
        }
        slot->seq4 = (uint8_t)((slot->seq4 + 1u) & 0x0Fu);
        slot->ts16 = ComputeZcm2Ts16(nowQpc, slot->startQpc, slot->qpcFreq);
        PackZcm2InputReport(reinterpret_cast<uint8_t*>(lpBuffer), nNumberOfBytesToRead, snap, slot->seq4, slot->ts16);
        if (lpNumberOfBytesRead != nullptr) {
            *lpNumberOfBytesRead = kReportLen;
        }
        HANDLE ev = nullptr;
        if (lpOverlapped != nullptr) {
            ev = FinishOverlappedLocked(lpOverlapped, kNtStatusSuccess, kReportLen);
        }
        SignalFileHandleLocked(*slot);
        LeaveCriticalSection(&g_lock);
        BumpInputReportCounter(playerSlot);
        if (ev != nullptr) SetEvent(ev);
        SetLastError(ERROR_SUCCESS);
        return TRUE;
    }

    if (slot->pendingCount >= kMaxPendingReads) {
        LeaveCriticalSection(&g_lock);
        SetLastError(ERROR_INVALID_USER_BUFFER); // Too many outstanding asynchronous reads
        return FALSE;
    }

    // Otherwise queue it; the 100 Hz pacer thread completes pending reads in order & signals hEvent
    PendingRead& pend = slot->pending[slot->pendingCount++];
    pend.buf = reinterpret_cast<uint8_t*>(lpBuffer);
    pend.bufLen = nNumberOfBytesToRead;
    pend.ov = lpOverlapped;
    lpOverlapped->Internal = STATUS_PENDING;
    lpOverlapped->InternalHigh = 0;
    LeaveCriticalSection(&g_lock);

    SetLastError(ERROR_IO_PENDING);
    return FALSE;
}

static BOOL WINAPI Hook_WriteFile(
    HANDLE hFile,
    LPCVOID lpBuffer,
    DWORD nNumberOfBytesToWrite,
    LPDWORD lpNumberOfBytesWritten,
    LPOVERLAPPED lpOverlapped
) {
    if (InterlockedCompareExchange(&g_activeVirtCount, 0, 0) == 0) {
        return g_origWriteFile(hFile, lpBuffer, nNumberOfBytesToWrite, lpNumberOfBytesWritten, lpOverlapped);
    }
    int playerSlot = -1;
    EnterCriticalSection(&g_lock);
    VirtualHandleSlot* vslot = FindVirtHandleLocked(hFile);
    if (vslot) playerSlot = vslot->playerSlot;
    LeaveCriticalSection(&g_lock);

    if (playerSlot < 0) {
        return g_origWriteFile(hFile, lpBuffer, nNumberOfBytesToWrite, lpNumberOfBytesWritten, lpOverlapped);
    }

    if (lpBuffer != nullptr && nNumberOfBytesToWrite >= 7u) {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(lpBuffer);
        uint8_t repId = bytes[0];
        if (repId == 0x06u || repId == 0x02u) {
            uint8_t r = bytes[2];
            uint8_t g = bytes[3];
            uint8_t b = bytes[4];
            uint8_t rumble = bytes[6];
            WriteFeedbackOutputReport(playerSlot, r, g, b, rumble);
        }
    }

    if (lpNumberOfBytesWritten != nullptr) {
        *lpNumberOfBytesWritten = nNumberOfBytesToWrite;
    }
    if (lpOverlapped != nullptr) {
        lpOverlapped->Internal = 0;
        lpOverlapped->InternalHigh = nNumberOfBytesToWrite;
        if (lpOverlapped->hEvent != nullptr) {
            SetEvent(lpOverlapped->hEvent);
        }
    }
    SetLastError(ERROR_SUCCESS);
    return TRUE;
}

static BOOL WINAPI Hook_GetOverlappedResult(
    HANDLE hFile,
    LPOVERLAPPED lpOverlapped,
    LPDWORD lpNumberOfBytesTransferred,
    BOOL bWait
) {
    if (InterlockedCompareExchange(&g_activeVirtCount, 0, 0) == 0) {
        return g_origGetOverlappedResult(hFile, lpOverlapped, lpNumberOfBytesTransferred, bWait);
    }
    EnterCriticalSection(&g_lock);
    VirtualHandleSlot* slot = FindVirtHandleLocked(hFile);
    if (!slot) {
        LeaveCriticalSection(&g_lock);
        return g_origGetOverlappedResult(hFile, lpOverlapped, lpNumberOfBytesTransferred, bWait);
    }

    if (lpOverlapped == nullptr) {
        LeaveCriticalSection(&g_lock);
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }

    if (FindPendingReadLocked(*slot, lpOverlapped) >= 0) {
        if (!bWait) {
            LeaveCriticalSection(&g_lock);
            SetLastError(ERROR_IO_INCOMPLETE);
            return FALSE;
        }
        // Win32: wait on hEvent, or on the file handle itself when the read was issued without an event
        HANDLE waitOn = (lpOverlapped->hEvent != nullptr) ? lpOverlapped->hEvent : slot->hToken;
        LeaveCriticalSection(&g_lock);
        const ULONGLONG deadline = GetTickCount64() + 500ULL;
        bool stillPending = true;
        for (;;) {
            const ULONGLONG now = GetTickCount64();
            const DWORD w = (now < deadline) ? WaitForSingleObject(waitOn, (DWORD)(deadline - now)) : WAIT_TIMEOUT;
            EnterCriticalSection(&g_lock);
            slot = FindVirtHandleLocked(hFile);
            stillPending = (slot != nullptr && FindPendingReadLocked(*slot, lpOverlapped) >= 0);
            if (!stillPending || w != WAIT_OBJECT_0) break;
            // The handle was signaled by another read of the same handle: keep waiting for this one
            LeaveCriticalSection(&g_lock);
            Sleep(1);
        }
        if (stillPending) {
            LeaveCriticalSection(&g_lock);
            if (lpNumberOfBytesTransferred != nullptr) *lpNumberOfBytesTransferred = 0;
            SetLastError(ERROR_IO_INCOMPLETE);
            return FALSE;
        }
        // Completed (or aborted by CancelIoEx / CloseHandle) while waiting: report its own status
    }

    // Reads and writes both leave their final status in the OVERLAPPED (writes complete inside Hook_WriteFile)
    const ULONG_PTR status = lpOverlapped->Internal;
    const DWORD bytes = (DWORD)lpOverlapped->InternalHigh;
    LeaveCriticalSection(&g_lock);

    if (status == STATUS_PENDING) {
        if (lpNumberOfBytesTransferred != nullptr) *lpNumberOfBytesTransferred = 0;
        SetLastError(ERROR_IO_INCOMPLETE);
        return FALSE;
    }
    if (status != kNtStatusSuccess) {
        if (lpNumberOfBytesTransferred != nullptr) *lpNumberOfBytesTransferred = 0;
        SetLastError(Win32ErrorFromStatus(status));
        return FALSE;
    }
    if (lpNumberOfBytesTransferred != nullptr) {
        *lpNumberOfBytesTransferred = bytes;
    }
    SetLastError(ERROR_SUCCESS);
    return TRUE;
}

static BOOL WINAPI Hook_CancelIoEx(HANDLE hFile, LPOVERLAPPED lpOverlapped) {
    if (InterlockedCompareExchange(&g_activeVirtCount, 0, 0) == 0) {
        return g_origCancelIoEx ? g_origCancelIoEx(hFile, lpOverlapped) : FALSE;
    }
    EnterCriticalSection(&g_lock);
    VirtualHandleSlot* slot = FindVirtHandleLocked(hFile);
    if (!slot) {
        LeaveCriticalSection(&g_lock);
        return g_origCancelIoEx ? g_origCancelIoEx(hFile, lpOverlapped) : FALSE;
    }

    // lpOverlapped == nullptr cancels every pending read of the handle, otherwise only that one
    HANDLE eventsToSignal[kMaxPendingReads] = {};
    int eventCount = 0;
    const int pendingBefore = slot->pendingCount;
    if (lpOverlapped == nullptr) {
        eventCount = FailAllPendingReadsLocked(*slot, kNtStatusCancelled, eventsToSignal);
    } else {
        int idx = FindPendingReadLocked(*slot, lpOverlapped);
        if (idx >= 0) {
            HANDLE ev = FinishOverlappedLocked(lpOverlapped, kNtStatusCancelled, 0);
            RemovePendingReadLocked(*slot, idx);
            if (ev) eventsToSignal[eventCount++] = ev;
        }
    }
    if (slot->pendingCount < pendingBefore) {
        SignalFileHandleLocked(*slot);
    }
    LeaveCriticalSection(&g_lock);

    SetEvents(eventsToSignal, eventCount);
    SetLastError(ERROR_SUCCESS);
    return TRUE;
}

static BOOL WINAPI Hook_CloseHandle(HANDLE hObject) {
    if (InterlockedCompareExchange(&g_activeVirtCount, 0, 0) == 0) {
        return SafeCloseHandle(hObject);
    }
    HANDLE hStop = nullptr;
    HANDLE hThread = nullptr;
    int closingSlotIdx = -1;
    int closingPlayerSlot = -1;
    bool wasStreaming = false;
    bool isVirt = false;
    HANDLE abortedEvents[kMaxPendingReads] = {};
    int abortedCount = 0;

    EnterCriticalSection(&g_lock);
    VirtualHandleSlot* slot = FindVirtHandleLocked(hObject);
    if (slot) {
        isVirt = true;
        closingSlotIdx = (int)(slot - g_virtHandles);
        closingPlayerSlot = slot->playerSlot;
        wasStreaming = slot->isStreaming;
        hStop = slot->hStopEvent;
        hThread = slot->hPacerThread;
        // Closing a handle aborts all of its pending reads
        abortedCount = FailAllPendingReadsLocked(*slot, kNtStatusCancelled, abortedEvents);
        SignalFileHandleLocked(*slot); // Wakes a GetOverlappedResult waiting on this handle
        // Keep inUse=true while draining PacerThreadProc so Hook_CreateFileW cannot
        // reuse/memset this slot underneath the exiting thread.
        slot->closing = true;
        slot->hToken = nullptr;
    }
    LeaveCriticalSection(&g_lock);

    if (!isVirt) {
        return SafeCloseHandle(hObject);
    }

    SetEvents(abortedEvents, abortedCount);
    if (hStop != nullptr) {
        SetEvent(hStop);
    }
    bool threadStopped = true;
    if (hThread != nullptr) {
        threadStopped = (WaitForSingleObject(hThread, 1500) == WAIT_OBJECT_0);
        SafeCloseHandle(hThread);
    }
    if (threadStopped && hStop != nullptr) {
        SafeCloseHandle(hStop);
    }

    bool stillStreamingSamePlayer = false;
    if (closingSlotIdx >= 0 && closingSlotIdx < kMaxVirtHandles) {
        EnterCriticalSection(&g_lock);
        if (threadStopped) {
            g_virtHandles[closingSlotIdx].hStopEvent = nullptr;
            g_virtHandles[closingSlotIdx].hPacerThread = nullptr;
            g_virtHandles[closingSlotIdx].closing = false;
            g_virtHandles[closingSlotIdx].inUse = false;
            InterlockedDecrement(&g_activeVirtCount);
        } else {
            // Keep slot pinned (closing=true, inUse=true) so Hook_CreateFileW cannot UAF it
            g_virtHandles[closingSlotIdx].hPacerThread = nullptr;
        }
        for (int i = 0; i < kMaxVirtHandles; ++i) {
            if (g_virtHandles[i].inUse && !g_virtHandles[i].closing &&
                g_virtHandles[i].isStreaming && g_virtHandles[i].playerSlot == closingPlayerSlot) {
                stillStreamingSamePlayer = true;
                break;
            }
        }
        LeaveCriticalSection(&g_lock);
    }

    if (wasStreaming && !stillStreamingSamePlayer && closingPlayerSlot >= 0) {
        WriteFeedbackConnected(closingPlayerSlot, false);
    }
    return SafeCloseHandle(hObject);
}

// ============================================================================
// In-Process PE Import Address Table (IAT) Patcher (x86 & x64)
// ============================================================================

struct IatHookEntry {
    const char* dllName;
    const char* funcName;
    void*       hookFn;
    void**      origSlot;
};

static IatHookEntry g_hooks[] = {
    { "setupapi.dll", "SetupDiGetClassDevsW",             (void*)&Hook_SetupDiGetClassDevsW,             (void**)&g_origSetupDiGetClassDevsW },
    { "setupapi.dll", "SetupDiEnumDeviceInterfaces",      (void*)&Hook_SetupDiEnumDeviceInterfaces,      (void**)&g_origSetupDiEnumDeviceInterfaces },
    { "setupapi.dll", "SetupDiGetDeviceInterfaceDetailW", (void*)&Hook_SetupDiGetDeviceInterfaceDetailW, (void**)&g_origSetupDiGetDeviceInterfaceDetailW },
    { "setupapi.dll", "SetupDiDestroyDeviceInfoList",     (void*)&Hook_SetupDiDestroyDeviceInfoList,     (void**)&g_origSetupDiDestroyDeviceInfoList },

    { "hid.dll",      "HidD_GetHidGuid",                  (void*)&Hook_HidD_GetHidGuid,                  (void**)&g_origHidD_GetHidGuid },
    { "hid.dll",      "HidD_GetAttributes",               (void*)&Hook_HidD_GetAttributes,               (void**)&g_origHidD_GetAttributes },
    { "hid.dll",      "HidD_GetPreparsedData",            (void*)&Hook_HidD_GetPreparsedData,            (void**)&g_origHidD_GetPreparsedData },
    { "hid.dll",      "HidP_GetCaps",                     (void*)&Hook_HidP_GetCaps,                     (void**)&g_origHidP_GetCaps },
    { "hid.dll",      "HidD_FreePreparsedData",           (void*)&Hook_HidD_FreePreparsedData,           (void**)&g_origHidD_FreePreparsedData },
    { "hid.dll",      "HidD_SetNumInputBuffers",          (void*)&Hook_HidD_SetNumInputBuffers,          (void**)&g_origHidD_SetNumInputBuffers },
    { "hid.dll",      "HidD_GetSerialNumberString",       (void*)&Hook_HidD_GetSerialNumberString,       (void**)&g_origHidD_GetSerialNumberString },
    { "hid.dll",      "HidD_GetFeature",                  (void*)&Hook_HidD_GetFeature,                  (void**)&g_origHidD_GetFeature },

    { "kernel32.dll", "CreateFileW",                      (void*)&Hook_CreateFileW,                      (void**)&g_origCreateFileW },
    { "kernel32.dll", "ReadFile",                         (void*)&Hook_ReadFile,                         (void**)&g_origReadFile },
    { "kernel32.dll", "WriteFile",                        (void*)&Hook_WriteFile,                        (void**)&g_origWriteFile },
    { "kernel32.dll", "GetOverlappedResult",              (void*)&Hook_GetOverlappedResult,              (void**)&g_origGetOverlappedResult },
    { "kernel32.dll", "CancelIoEx",                       (void*)&Hook_CancelIoEx,                       (void**)&g_origCancelIoEx },
    { "kernel32.dll", "CloseHandle",                      (void*)&Hook_CloseHandle,                      (void**)&g_origCloseHandle },
    { "dinput8.dll",  "DirectInput8Create",               (void*)&Hook_DirectInput8Create,               (void**)&g_origDirectInput8Create },
};

static LONG InstallHostIatHooks() {
    HMODULE hExe = GetModuleHandleW(nullptr);
    if (!hExe) return 0;

    uint8_t* base = reinterpret_cast<uint8_t*>(hExe);
    auto* dos = reinterpret_cast<IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return 0;

    auto* nt = reinterpret_cast<IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return 0;

    IMAGE_DATA_DIRECTORY impDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (impDir.VirtualAddress == 0 || impDir.Size == 0) return 0;

    auto* desc = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + impDir.VirtualAddress);
    LONG patched = 0;

    for (; desc->Name != 0; ++desc) {
        const char* dllName = reinterpret_cast<const char*>(base + desc->Name);
        if (!dllName) continue;

        bool relevantDll = false;
        for (size_t h = 0; h < sizeof(g_hooks) / sizeof(g_hooks[0]); ++h) {
            if (IsSameAsciiIgnoreCase(dllName, g_hooks[h].dllName)) {
                relevantDll = true;
                break;
            }
        }
        if (!relevantDll) continue;

        if (desc->OriginalFirstThunk == 0 || desc->FirstThunk == 0) {
            continue; // Cannot safely resolve import names without an Import Lookup Table (ILT)
        }
        auto* origThunk = reinterpret_cast<IMAGE_THUNK_DATA*>(base + desc->OriginalFirstThunk);
        auto* iatThunk = reinterpret_cast<IMAGE_THUNK_DATA*>(base + desc->FirstThunk);

        for (; origThunk->u1.AddressOfData != 0; ++origThunk, ++iatThunk) {
            if (IMAGE_SNAP_BY_ORDINAL(origThunk->u1.Ordinal)) continue;
            auto* byName = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + origThunk->u1.AddressOfData);
            const char* fnName = reinterpret_cast<const char*>(byName->Name);

            for (size_t h = 0; h < sizeof(g_hooks) / sizeof(g_hooks[0]); ++h) {
                if (IsSameAsciiIgnoreCase(dllName, g_hooks[h].dllName) &&
                    strcmp(fnName, g_hooks[h].funcName) == 0) {
                    void** slotPtr = reinterpret_cast<void**>(&iatThunk->u1.Function);
                    if (*slotPtr == g_hooks[h].hookFn) {
                        break; // Already hooked
                    }
                    DWORD oldProt = 0;
                    if (VirtualProtect(slotPtr, sizeof(void*), PAGE_READWRITE, &oldProt)) {
                        *g_hooks[h].origSlot = *slotPtr;
                        MemoryBarrier();
                        InterlockedExchangePointer(slotPtr, g_hooks[h].hookFn);
                        VirtualProtect(slotPtr, sizeof(void*), oldProt, &oldProt);
                        ++patched;
                    }
                    break;
                }
            }
        }
    }

    return patched;
}

extern "C" __declspec(dllexport) int WINAPI LegacyMove_GetHookCount() {
    return (int)g_hookedCount;
}

BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
    if (fdwReason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinstDLL);
        // Pin DLL in host process while IAT hooks point into this module (prevents unload UAF)
        HMODULE hPinned = nullptr;
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            reinterpret_cast<LPCWSTR>(&DllMain),
            &hPinned
        );
        if (!g_lockReady) {
            InitializeCriticalSection(&g_lock);
            g_lockReady = true;
        }
        g_hookedCount = InstallHostIatHooks();
    } else if (fdwReason == DLL_PROCESS_DETACH) {
        // On process termination (lpvReserved != nullptr), never acquire/delete critical
        // sections or unmap views under OS Loader Lock — the OS cleans everything safely.
        if (lpvReserved != nullptr) {
            return TRUE;
        }
        if (g_lockReady) {
            // Signal any active pacer threads non-blockingly; never unmap g_shmView while
            // pacer threads may still be reading it.
            for (int i = 0; i < kMaxVirtHandles; ++i) {
                if (g_virtHandles[i].inUse) {
                    g_virtHandles[i].closing = true;
                    if (g_virtHandles[i].hStopEvent) {
                        SetEvent(g_virtHandles[i].hStopEvent);
                    }
                }
            }
            if (InterlockedCompareExchange(&g_activeVirtCount, 0, 0) == 0) {
                for (int s = 0; s < kMaxMoveSlots; ++s) {
                    if (g_slots[s].shmView) {
                        UnmapViewOfFile(g_slots[s].shmView);
                        g_slots[s].shmView = nullptr;
                    }
                    if (g_slots[s].shmHandle) {
                        SafeCloseHandle(g_slots[s].shmHandle);
                        g_slots[s].shmHandle = nullptr;
                    }
                }
            }
        }
    }
    return TRUE;
}
