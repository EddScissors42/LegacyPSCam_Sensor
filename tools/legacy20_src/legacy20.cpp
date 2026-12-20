/*
 * Legacy20.dll (32-bit x86) / Legacy20_x64.dll (64-bit x64)
 * Native Kinect v2 / Xbox One "Durango" COM Proxy
 *
 * Bridges Legacy PSCam Sensor's lockless seqlock shared-memory channels:
 *   - Local\LegacyWebcamKinectBody25  (JDB2 v2, 4,976 bytes, 6 slots x 25 Joints + 25 Orientations, Head UV in header)
 *   - Local\LegacyWebcamKinectImageV2 (JMI2, 1,305,632 bytes, 640x480 BGRA + 320x240 Player Index Mask)
 *   - Local\LegacyWebcamKinectImage   (JMI1, 1,305,632 bytes, 640x480 BGRA + 320x240 Binary Mask)
 *
 * Implements the official Microsoft Kinect for Windows SDK v2.0 (Kinect20.dll) COM ABI
 * for both 32-bit (Just Dance Legacy Offline 2018) and 64-bit (Legacy Lab / Offline) UbiArt titles.
 *
 * Build both x86 & x64 (zero external runtime DLLs):
 *   python tools/build_dlls.py
 */

#include "kinect20_abi.h"
#include <mmsystem.h>
#include <objbase.h>
#include <cmath>
#include <cstring>

// ============================================================================
// Shared Memory IPC Layout (exact match with sensor/kinect_shared_memory.py)
// ============================================================================

static constexpr uint32_t MAGIC_JDB2 = 0x3242444Au; // 'JDB2'
static constexpr uint32_t MAGIC_JMI2 = 0x32494D4Au; // 'JMI2'
static constexpr uint32_t MAGIC_JMI1 = 0x31494D4Au; // 'JMI1'

static constexpr int IPC_COLOR_W     = 640;
static constexpr int IPC_COLOR_H     = 480;
static constexpr int IPC_MASK_W      = 320;
static constexpr int IPC_MASK_H      = 240;
static constexpr int IPC_BGRA_BYTES  = IPC_COLOR_W * IPC_COLOR_H * 4;
static constexpr int IPC_MASK_BYTES  = IPC_MASK_W * IPC_MASK_H;

// Native Kinect v2 Depth / BodyIndex dimensions
static constexpr int K2_DEPTH_W      = 512;
static constexpr int K2_DEPTH_H      = 424;
static constexpr int K2_DEPTH_PIXELS = K2_DEPTH_W * K2_DEPTH_H;

// Native Kinect v2 Color dimensions (strict 1920x1080 as expected by Legacy Lab UbiArt ColorFrame)
static constexpr int K2_COLOR_W          = 1920;
static constexpr int K2_COLOR_H          = 1080;
static constexpr int K2_COLOR_PIXELS     = K2_COLOR_W * K2_COLOR_H;
static constexpr int K2_COLOR_BGRA_BYTES = K2_COLOR_PIXELS * 4;

// Canonical Kinect v2 camera-space vertical origin offset relative to Kinect v1 floor-based hip_height=1.0m
static constexpr float K2_Y_ORIGIN_OFFSET = 1.0f;

#pragma pack(push, 1)
struct SharedJoint {
    float x, y, z, conf;
};

struct SharedQuat {
    float x, y, z, w;
};

struct Body25Header {
    uint32_t magic;
    uint32_t version;
    uint32_t seq;
    uint32_t tracked_mask;
    uint64_t timestamp_ms;
    float    floor_y;
    uint32_t head_uv_packed;
};

struct Body25Slot {
    SharedJoint joints[25];
    SharedQuat  orientations[25];
    float       lean_x;
    float       lean_y;
    uint32_t    hand_l_state;
    uint32_t    hand_r_state;
    uint32_t    hand_l_conf;
    uint32_t    hand_r_conf;
};

struct Body25Buffer {
    Body25Header hdr;
    Body25Slot   slots[BODY_COUNT];
};

struct ImageHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t seq;
    uint32_t tracked;
    uint32_t width;
    uint32_t height;
    uint64_t timestamp_ms;
};
#pragma pack(pop)

static_assert(sizeof(Body25Header) == 32, "Body25Header must be 32 bytes");
static_assert(sizeof(Body25Slot) == 824, "Body25Slot must be 824 bytes");
static_assert(sizeof(Body25Buffer) == 4976, "Body25Buffer must be 4,976 bytes (6 slots)");
static_assert(sizeof(ImageHeader) == 32, "ImageHeader must be 32 bytes");

static inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline TrackingState confToTrackingState(float conf) {
    if (conf >= 0.38f) return TrackingState_Tracked;
    if (conf >= 0.15f) return TrackingState_Inferred;
    return TrackingState_NotTracked;
}

// ============================================================================
// Shared Memory Seqlock Channel Helper
// ============================================================================

// Detects a writer that stopped (app crashed, killed or hung) while the mapping stays open:
// the seqlock keeps reading the last frame as valid forever unless the sequence number is watched.
// The app reports "untracked" itself within 0.75 s when the camera stalls, so a live session never
// leaves seq unchanged this long.
static constexpr ULONGLONG WRITER_STALE_MS = 1500u;

struct WriterWatch {
    uint32_t  lastSeq = 0;
    ULONGLONG lastChangeMs = 0;
    bool      seen = false;

    // Returns true when `seq` has not changed for longer than WRITER_STALE_MS.
    bool stale(uint32_t seq, ULONGLONG now) {
        if (!seen || seq != lastSeq) {
            seen = true;
            lastSeq = seq;
            lastChangeMs = now;
            return false;
        }
        return (now - lastChangeMs) > WRITER_STALE_MS;
    }
};

struct ShmChannel {
    const wchar_t* name;
    size_t         size;
    HANDLE         hMap = nullptr;
    void*          view = nullptr;
    ULONGLONG      lastRetryMs = 0;

    void* ensureMapped() {
        if (view) return view;
        ULONGLONG now = GetTickCount64();
        if (lastRetryMs != 0 && (now - lastRetryMs) < 150u) {
            return nullptr;
        }
        lastRetryMs = now;
        HANDLE h = OpenFileMappingW(FILE_MAP_READ, FALSE, name);
        if (!h) return nullptr;
        void* p = MapViewOfFile(h, FILE_MAP_READ, 0, 0, size);
        if (!p) {
            CloseHandle(h);
            return nullptr;
        }
        hMap = h;
        view = p;
        return view;
    }

    void close() {
        if (view) { UnmapViewOfFile(view); view = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = nullptr; }
        lastRetryMs = 0;
    }
};

template <typename T>
static bool readSeqlock(ShmChannel& ch, uint32_t expectedMagic, T& out) {
    const volatile uint8_t* base = static_cast<const volatile uint8_t*>(ch.ensureMapped());
    if (!base) return false;
    const volatile uint32_t* magicPtr = reinterpret_cast<const volatile uint32_t*>(base);
    const volatile uint32_t* seqPtr   = reinterpret_cast<const volatile uint32_t*>(base + 8);
    for (int attempt = 0; attempt < 16; ++attempt) {
        uint32_t s1 = __atomic_load_n(seqPtr, __ATOMIC_ACQUIRE);
        if (s1 & 1u) { SwitchToThread(); continue; }
        if (__atomic_load_n(magicPtr, __ATOMIC_RELAXED) != expectedMagic) return false;
        memcpy(&out, const_cast<const void*>(static_cast<const volatile void*>(base)), sizeof(T));
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (s1 == __atomic_load_n(seqPtr, __ATOMIC_ACQUIRE)) return true;
    }
    return false;
}

static bool readImageChannelSeqlock(
    ShmChannel& ch, uint32_t expectedMagic, ImageHeader& outHdr, uint8_t* outBgra, uint8_t* outMask
) {
    const volatile uint8_t* base = static_cast<const volatile uint8_t*>(ch.ensureMapped());
    if (!base) return false;
    const volatile uint32_t* magicPtr = reinterpret_cast<const volatile uint32_t*>(base);
    const volatile uint32_t* seqPtr   = reinterpret_cast<const volatile uint32_t*>(base + 8);
    for (int attempt = 0; attempt < 16; ++attempt) {
        uint32_t s1 = __atomic_load_n(seqPtr, __ATOMIC_ACQUIRE);
        if (s1 & 1u) { SwitchToThread(); continue; }
        if (__atomic_load_n(magicPtr, __ATOMIC_RELAXED) != expectedMagic) return false;
        const uint8_t* src = const_cast<const uint8_t*>(base);
        memcpy(&outHdr, src, sizeof(ImageHeader));
        if (outBgra) memcpy(outBgra, src + sizeof(ImageHeader), IPC_BGRA_BYTES);
        if (outMask) memcpy(outMask, src + sizeof(ImageHeader) + IPC_BGRA_BYTES, IPC_MASK_BYTES);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (s1 == __atomic_load_n(seqPtr, __ATOMIC_ACQUIRE)) return true;
    }
    return false;
}

// ============================================================================
// Helper COM Base Template
// ============================================================================

// Official Microsoft Kinect SDK v2.0 IKinectSensor IID {3C6EBA94-0DE1-4360-B6D4-653A10794C8B}
static const GUID kIID_IKinectSensor = {
    0x3C6EBA94u, 0x0DE1u, 0x4360u, {0xB6, 0xD4, 0x65, 0x3A, 0x10, 0x79, 0x4C, 0x8B}
};

template <typename Iface, const GUID* ExpectedIID = nullptr>
class ComBase : public Iface {
public:
    ComBase() : m_ref(1) {}
    virtual ~ComBase() = default;

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (IsEqualGUID(riid, IID_IUnknown)) {
            *ppv = static_cast<IUnknown*>(this);
            AddRef();
            return S_OK;
        }
        if (ExpectedIID != nullptr && IsEqualGUID(riid, *ExpectedIID)) {
            *ppv = static_cast<Iface*>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override {
        return static_cast<ULONG>(InterlockedIncrement(&m_ref));
    }

    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = static_cast<ULONG>(InterlockedDecrement(&m_ref));
        if (r == 0) delete this;
        return r;
    }

protected:
    volatile LONG m_ref;
};

// ============================================================================
// Event Hub for Waitable Handles (thread-safe 30 Hz notifications)
// ============================================================================

struct EventSlotList {
    static constexpr int MAX_EVENTS = 16;
    HANDLE events[MAX_EVENTS] = {};

    WAITABLE_HANDLE subscribe(CRITICAL_SECTION* cs) {
        HANDLE ev = CreateEventW(nullptr, FALSE, TRUE, nullptr);
        if (!ev) return 0;
        EnterCriticalSection(cs);
        bool added = false;
        for (int i = 0; i < MAX_EVENTS; ++i) {
            if (!events[i]) { events[i] = ev; added = true; break; }
        }
        LeaveCriticalSection(cs);
        if (!added) { CloseHandle(ev); return 0; }
        return reinterpret_cast<WAITABLE_HANDLE>(ev);
    }

    void unsubscribe(CRITICAL_SECTION* cs, WAITABLE_HANDLE h) {
        HANDLE ev = reinterpret_cast<HANDLE>(h);
        if (!ev) return;
        bool removed = false;
        EnterCriticalSection(cs);
        for (int i = 0; i < MAX_EVENTS; ++i) {
            if (events[i] == ev) { events[i] = nullptr; removed = true; break; }
        }
        LeaveCriticalSection(cs);
        if (removed) CloseHandle(ev);
    }

    void signalAll(CRITICAL_SECTION* cs) {
        EnterCriticalSection(cs);
        for (int i = 0; i < MAX_EVENTS; ++i) {
            if (events[i]) SetEvent(events[i]);
        }
        LeaveCriticalSection(cs);
    }

    void closeAll(CRITICAL_SECTION* cs) {
        EnterCriticalSection(cs);
        for (int i = 0; i < MAX_EVENTS; ++i) {
            if (events[i]) { CloseHandle(events[i]); events[i] = nullptr; }
        }
        LeaveCriticalSection(cs);
    }
};

// ============================================================================
// Forward Declaration of Sensor Singleton
// ============================================================================

class LegacyKinectV2Sensor;

// ============================================================================
// IFrameDescription, IIsAvailableChangedEventArgs, IColorCameraSettings
// ============================================================================

class LegacyFrameDescription final : public ComBase<IFrameDescription> {
public:
    LegacyFrameDescription(int w, int h, float hfov, float vfov, unsigned int bpp)
        : m_w(w), m_h(h), m_hfov(hfov), m_vfov(vfov), m_bpp(bpp) {}

    HRESULT STDMETHODCALLTYPE get_Width(int* width) override {
        if (!width) return E_POINTER; *width = m_w; return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_Height(int* height) override {
        if (!height) return E_POINTER; *height = m_h; return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_HorizontalFieldOfView(float* v) override {
        if (!v) return E_POINTER; *v = m_hfov; return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_VerticalFieldOfView(float* v) override {
        if (!v) return E_POINTER; *v = m_vfov; return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_DiagonalFieldOfView(float* v) override {
        if (!v) return E_POINTER; *v = sqrtf(m_hfov * m_hfov + m_vfov * m_vfov); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_LengthInPixels(unsigned int* len) override {
        if (!len) return E_POINTER; *len = static_cast<unsigned int>(m_w * m_h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_BytesPerPixel(unsigned int* bpp) override {
        if (!bpp) return E_POINTER; *bpp = m_bpp; return S_OK;
    }
private:
    int m_w, m_h;
    float m_hfov, m_vfov;
    unsigned int m_bpp;
};

class LegacyIsAvailableChangedEventArgs final : public ComBase<IIsAvailableChangedEventArgs> {
public:
    explicit LegacyIsAvailableChangedEventArgs(BOOLEAN avail) : m_avail(avail) {}
    HRESULT STDMETHODCALLTYPE get_IsAvailable(BOOLEAN* isAvailable) override {
        if (!isAvailable) return E_POINTER; *isAvailable = m_avail; return S_OK;
    }
private:
    BOOLEAN m_avail;
};

class LegacyColorCameraSettings final : public ComBase<IColorCameraSettings> {
public:
    HRESULT STDMETHODCALLTYPE get_ExposureTime(TIMESPAN* v) override { if (!v) return E_POINTER; *v = 166667; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_FrameInterval(TIMESPAN* v) override { if (!v) return E_POINTER; *v = 333333; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_Gain(float* v) override { if (!v) return E_POINTER; *v = 1.0f; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_Gamma(float* v) override { if (!v) return E_POINTER; *v = 2.2f; return S_OK; }
};

// ============================================================================
// IBody (25 Joints + 25 JointOrientations + HandState + Lean)
// ============================================================================

class LegacyBody final : public ComBase<IBody> {
public:
    LegacyBody() { clear(); }

    void clear() {
        m_tracked = FALSE;
        m_trackingId = 0;
        m_handL = HandState_Unknown;
        m_handR = HandState_Unknown;
        m_handLConf = TrackingConfidence_Low;
        m_handRConf = TrackingConfidence_Low;
        m_lean = {0.0f, 0.0f};
        for (int j = 0; j < JointType_Count; ++j) {
            m_joints[j].JointType = static_cast<JointType>(j);
            m_joints[j].Position = {0.0f, 0.0f, 0.0f};
            m_joints[j].TrackingState = TrackingState_NotTracked;
            m_orients[j].JointType = static_cast<JointType>(j);
            m_orients[j].Orientation = {0.0f, 0.0f, 0.0f, 1.0f};
        }
    }

    void populate(UINT64 trackingId, const Body25Slot& slot) {
        m_tracked = TRUE;
        m_trackingId = trackingId;
        m_handL = static_cast<HandState>(slot.hand_l_state);
        m_handR = static_cast<HandState>(slot.hand_r_state);
        m_handLConf = static_cast<TrackingConfidence>(slot.hand_l_conf);
        m_handRConf = static_cast<TrackingConfidence>(slot.hand_r_conf);
        m_lean = {slot.lean_x, slot.lean_y};
        float baseZ = (slot.joints[0].z > 0.2f) ? slot.joints[0].z : 2.0f;
        for (int j = 0; j < JointType_Count; ++j) {
            m_joints[j].JointType = static_cast<JointType>(j);
            float z = (slot.joints[j].z > 0.2f) ? slot.joints[j].z : baseZ;
            // Convert floor-anchored Kinect v1 Y (Hip=+1.0m, Head=+1.75m) to canonical Kinect v2
            // camera-centered Y (Hip=0.0m, Head=+0.75m, Foot=-0.90m) so CoordinateMapper & FloorClipPlane align 1:1.
            m_joints[j].Position = {slot.joints[j].x, slot.joints[j].y - K2_Y_ORIGIN_OFFSET, z};
            m_joints[j].TrackingState = confToTrackingState(slot.joints[j].conf);
            m_orients[j].JointType = static_cast<JointType>(j);
            m_orients[j].Orientation = {
                slot.orientations[j].x, slot.orientations[j].y,
                slot.orientations[j].z, slot.orientations[j].w
            };
        }
    }

    HRESULT STDMETHODCALLTYPE GetJoints(UINT capacity, Joint* joints) override {
        if (!joints) return E_POINTER;
        if (capacity < JointType_Count) return E_INVALIDARG;
        memcpy(joints, m_joints, sizeof(m_joints));
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetJointOrientations(UINT capacity, JointOrientation* jointOrientations) override {
        if (!jointOrientations) return E_POINTER;
        if (capacity < JointType_Count) return E_INVALIDARG;
        memcpy(jointOrientations, m_orients, sizeof(m_orients));
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE get_Engaged(DetectionResult* r) override {
        if (!r) return E_POINTER; *r = m_tracked ? DetectionResult_Yes : DetectionResult_No; return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetExpressionDetectionResults(UINT cap, DetectionResult* r) override {
        if (!r) return E_POINTER;
        for (UINT i = 0; i < cap && i < Expression_Count; ++i) r[i] = DetectionResult_Unknown;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetActivityDetectionResults(UINT cap, DetectionResult* r) override {
        if (!r) return E_POINTER;
        for (UINT i = 0; i < cap && i < Activity_Count; ++i) r[i] = DetectionResult_Unknown;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetAppearanceDetectionResults(UINT cap, DetectionResult* r) override {
        if (!r) return E_POINTER;
        for (UINT i = 0; i < cap && i < Appearance_Count; ++i) r[i] = DetectionResult_Unknown;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_HandLeftState(HandState* s) override { if (!s) return E_POINTER; *s = m_handL; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_HandLeftConfidence(TrackingConfidence* c) override { if (!c) return E_POINTER; *c = m_handLConf; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_HandRightState(HandState* s) override { if (!s) return E_POINTER; *s = m_handR; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_HandRightConfidence(TrackingConfidence* c) override { if (!c) return E_POINTER; *c = m_handRConf; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_ClippedEdges(DWORD* e) override { if (!e) return E_POINTER; *e = FrameEdge_None; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_TrackingId(UINT64* id) override { if (!id) return E_POINTER; *id = m_trackingId; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_IsTracked(BOOLEAN* t) override { if (!t) return E_POINTER; *t = m_tracked; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_IsRestricted(BOOLEAN* r) override { if (!r) return E_POINTER; *r = FALSE; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_Lean(PointF* a) override { if (!a) return E_POINTER; *a = m_lean; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_LeanTrackingState(TrackingState* s) override {
        if (!s) return E_POINTER; *s = m_tracked ? TrackingState_Tracked : TrackingState_NotTracked; return S_OK;
    }

private:
    BOOLEAN            m_tracked;
    UINT64             m_trackingId;
    HandState          m_handL, m_handR;
    TrackingConfidence m_handLConf, m_handRConf;
    PointF             m_lean;
    Joint              m_joints[JointType_Count];
    JointOrientation   m_orients[JointType_Count];
};

// ============================================================================
// ICoordinateMapper (Exact Kinect v2 Pinhole Intrinsics)
// ============================================================================

class LegacyCoordinateMapper final : public ComBase<ICoordinateMapper> {
public:
    static constexpr float DEPTH_FX = 365.456f;
    static constexpr float DEPTH_FY = 365.456f;
    static constexpr float DEPTH_CX = 256.0f;
    static constexpr float DEPTH_CY = 212.0f;

    // Kinect v2 1920x1080 RGB intrinsics with +37.5% wider crop box (25% + 10% extra face zoom-out)
    // and dynamic head-point anchoring so MapCameraPointToColorSpace(Head) lands 1:1 on the skeleton face joint.
    static constexpr float FACE_ZOOM_OUT_SCALE = 1.375f;
    static constexpr float COLOR_FX = 1081.37f * FACE_ZOOM_OUT_SCALE;
    static constexpr float COLOR_FY = 900.00f  * FACE_ZOOM_OUT_SCALE;
    static constexpr float COLOR_CX = 1050.0f;
    static constexpr float COLOR_CY = 605.0f;

    LegacyCoordinateMapper() {
        InitializeCriticalSection(&m_anchorCs);
    }
    ~LegacyCoordinateMapper() override {
        DeleteCriticalSection(&m_anchorCs);
    }

    void updateHeadAnchor(const CameraSpacePoint& head3d, float targetColorX, float targetColorY, bool valid) {
        EnterCriticalSection(&m_anchorCs);
        if (valid && head3d.Z > 0.15f) {
            m_effCx = targetColorX - (head3d.X / head3d.Z) * COLOR_FX;
            m_effCy = targetColorY + (head3d.Y / head3d.Z) * COLOR_FY;
            m_hasAnchor = true;
        } else {
            m_hasAnchor = false;
        }
        LeaveCriticalSection(&m_anchorCs);
    }

    HRESULT STDMETHODCALLTYPE SubscribeCoordinateMappingChanged(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = reinterpret_cast<WAITABLE_HANDLE>(CreateEventW(nullptr, FALSE, FALSE, nullptr)); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeCoordinateMappingChanged(WAITABLE_HANDLE h) override {
        if (h) CloseHandle(reinterpret_cast<HANDLE>(h)); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetCoordinateMappingChangedEventData(WAITABLE_HANDLE, ICoordinateMappingChangedEventArgs** e) override {
        if (!e) return E_POINTER; *e = nullptr; return E_PENDING;
    }

    HRESULT STDMETHODCALLTYPE MapCameraPointToDepthSpace(CameraSpacePoint cp, DepthSpacePoint* dp) override {
        if (!dp) return E_POINTER;
        if (cp.Z <= 0.05f) { dp->X = -1e9f; dp->Y = -1e9f; return S_OK; }
        dp->X = DEPTH_CX + (cp.X / cp.Z) * DEPTH_FX;
        dp->Y = DEPTH_CY - (cp.Y / cp.Z) * DEPTH_FY;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE MapCameraPointToColorSpace(CameraSpacePoint cp, ColorSpacePoint* clp) override {
        if (!clp) return E_POINTER;
        if (cp.Z <= 0.05f) { clp->X = -1e9f; clp->Y = -1e9f; return S_OK; }
        float cx = COLOR_CX;
        float cy = COLOR_CY;
        EnterCriticalSection(&m_anchorCs);
        if (m_hasAnchor) {
            cx = m_effCx;
            cy = m_effCy;
        }
        LeaveCriticalSection(&m_anchorCs);
        clp->X = cx + (cp.X / cp.Z) * COLOR_FX;
        clp->Y = cy - (cp.Y / cp.Z) * COLOR_FY;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE MapDepthPointToCameraSpace(DepthSpacePoint dp, UINT16 depth, CameraSpacePoint* cp) override {
        if (!cp) return E_POINTER;
        float z = static_cast<float>(depth) * 0.001f;
        cp->Z = z;
        cp->X = (dp.X - DEPTH_CX) * z / DEPTH_FX;
        cp->Y = (DEPTH_CY - dp.Y) * z / DEPTH_FY;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE MapDepthPointToColorSpace(DepthSpacePoint dp, UINT16 depth, ColorSpacePoint* clp) override {
        if (!clp) return E_POINTER;
        CameraSpacePoint cp{};
        MapDepthPointToCameraSpace(dp, depth, &cp);
        return MapCameraPointToColorSpace(cp, clp);
    }

    HRESULT STDMETHODCALLTYPE MapCameraPointsToDepthSpace(UINT nC, const CameraSpacePoint* cPts, UINT nD, DepthSpacePoint* dPts) override {
        if (!cPts || !dPts) return E_POINTER;
        UINT n = (nC < nD) ? nC : nD;
        for (UINT i = 0; i < n; ++i) MapCameraPointToDepthSpace(cPts[i], &dPts[i]);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE MapCameraPointsToColorSpace(UINT nC, const CameraSpacePoint* cPts, UINT nCol, ColorSpacePoint* colPts) override {
        if (!cPts || !colPts) return E_POINTER;
        UINT n = (nC < nCol) ? nC : nCol;
        for (UINT i = 0; i < n; ++i) MapCameraPointToColorSpace(cPts[i], &colPts[i]);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE MapDepthPointsToCameraSpace(UINT nD, const DepthSpacePoint* dPts, UINT nDep, const UINT16* depths, UINT nC, CameraSpacePoint* cPts) override {
        if (!dPts || !depths || !cPts) return E_POINTER;
        UINT n = nD; if (nDep < n) n = nDep; if (nC < n) n = nC;
        for (UINT i = 0; i < n; ++i) MapDepthPointToCameraSpace(dPts[i], depths[i], &cPts[i]);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE MapDepthPointsToColorSpace(UINT nD, const DepthSpacePoint* dPts, UINT nDep, const UINT16* depths, UINT nCol, ColorSpacePoint* colPts) override {
        if (!dPts || !depths || !colPts) return E_POINTER;
        UINT n = nD; if (nDep < n) n = nDep; if (nCol < n) n = nCol;
        for (UINT i = 0; i < n; ++i) MapDepthPointToColorSpace(dPts[i], depths[i], &colPts[i]);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE MapDepthFrameToCameraSpace(UINT nD, const UINT16* depthData, UINT nC, CameraSpacePoint* cPts) override {
        if (!depthData || !cPts) return E_POINTER;
        UINT n = (nD < nC) ? nD : nC;
        for (UINT i = 0; i < n; ++i) {
            float x = static_cast<float>(i % K2_DEPTH_W);
            float y = static_cast<float>(i / K2_DEPTH_W);
            MapDepthPointToCameraSpace({x, y}, depthData[i], &cPts[i]);
        }
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE MapDepthFrameToColorSpace(UINT nD, const UINT16* depthData, UINT nCol, ColorSpacePoint* colPts) override {
        if (!depthData || !colPts) return E_POINTER;
        UINT n = (nD < nCol) ? nD : nCol;
        for (UINT i = 0; i < n; ++i) {
            float x = static_cast<float>(i % K2_DEPTH_W);
            float y = static_cast<float>(i / K2_DEPTH_W);
            MapDepthPointToColorSpace({x, y}, depthData[i], &colPts[i]);
        }
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE MapColorFrameToDepthSpace(UINT /*nDep*/, const UINT16* /*depthData*/, UINT nCol, DepthSpacePoint* dPts) override {
        if (!dPts) return E_POINTER;
        for (UINT i = 0; i < nCol; ++i) {
            float cx = static_cast<float>(i % K2_COLOR_W);
            float cy = static_cast<float>(i / K2_COLOR_W);
            dPts[i] = {cx * (static_cast<float>(K2_DEPTH_W) / K2_COLOR_W), cy * (static_cast<float>(K2_DEPTH_H) / K2_COLOR_H)};
        }
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE MapColorFrameToCameraSpace(UINT /*nDep*/, const UINT16* /*depthData*/, UINT nCol, CameraSpacePoint* cPts) override {
        if (!cPts) return E_POINTER;
        for (UINT i = 0; i < nCol; ++i) {
            float cx = static_cast<float>(i % K2_COLOR_W);
            float cy = static_cast<float>(i / K2_COLOR_W);
            cPts[i] = {(cx - COLOR_CX) * 2.0f / COLOR_FX, (COLOR_CY - cy) * 2.0f / COLOR_FY, 2.0f};
        }
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetDepthFrameToCameraSpaceTable(UINT32* cnt, PointF** entries) override {
        if (!cnt || !entries) return E_POINTER;
        PointF* tbl = static_cast<PointF*>(CoTaskMemAlloc(sizeof(PointF) * K2_DEPTH_PIXELS));
        if (!tbl) return E_OUTOFMEMORY;
        for (int y = 0; y < K2_DEPTH_H; ++y) {
            for (int x = 0; x < K2_DEPTH_W; ++x) {
                tbl[y * K2_DEPTH_W + x] = {
                    (static_cast<float>(x) - DEPTH_CX) / DEPTH_FX,
                    (DEPTH_CY - static_cast<float>(y)) / DEPTH_FY
                };
            }
        }
        *cnt = K2_DEPTH_PIXELS;
        *entries = tbl;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetDepthCameraIntrinsics(CameraIntrinsics* ci) override {
        if (!ci) return E_POINTER;
        ci->FocalLengthX = DEPTH_FX;
        ci->FocalLengthY = DEPTH_FY;
        ci->PrincipalPointX = DEPTH_CX;
        ci->PrincipalPointY = DEPTH_CY;
        ci->RadialDistortionSecondOrder = 0.0f;
        ci->RadialDistortionFourthOrder = 0.0f;
        ci->RadialDistortionSixthOrder = 0.0f;
        return S_OK;
    }

private:
    CRITICAL_SECTION m_anchorCs{};
    bool             m_hasAnchor = false;
    float            m_effCx     = COLOR_CX;
    float            m_effCy     = COLOR_CY;
};

// ============================================================================
// Frame Objects (Body, BodyIndex, Depth, Color, MultiSource)
// ============================================================================

class LegacyBodyFrame final : public ComBase<IBodyFrame> {
public:
    LegacyBodyFrame(IBodyFrameSource* src, TIMESPAN relTime, float floorY, const Body25Slot slots[BODY_COUNT], uint32_t trackedMask)
        : m_src(src), m_relTime(relTime), m_floorY(floorY), m_trackedMask(trackedMask) {
        if (m_src) m_src->AddRef();
        memcpy(m_slots, slots, sizeof(m_slots));
    }
    ~LegacyBodyFrame() override { if (m_src) m_src->Release(); }

    HRESULT STDMETHODCALLTYPE GetAndRefreshBodyData(UINT capacity, IBody** bodies) override {
        if (!bodies) return E_POINTER;
        UINT n = (capacity < BODY_COUNT) ? capacity : BODY_COUNT;
        for (UINT i = 0; i < n; ++i) {
            LegacyBody* b = nullptr;
            if (bodies[i] == nullptr) {
                b = new LegacyBody();
                bodies[i] = b;
            } else {
                b = static_cast<LegacyBody*>(bodies[i]);
            }
            if (i < BODY_COUNT && (m_trackedMask & (1u << i))) {
                b->populate(static_cast<UINT64>(1001u + i), m_slots[i]);
            } else {
                b->clear();
            }
        }
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE get_FloorClipPlane(Vector4* p) override {
        if (!p) return E_POINTER;
        // Canonical Kinect v2 floor plane: 0*x + 1*y + 0*z + D = 0 => floor at y = -D (~-1.05m below camera center)
        float d = (m_floorY >= 0.50f && m_floorY <= 1.60f) ? (m_floorY + 0.15f) : 1.05f;
        *p = {0.0f, 1.0f, 0.0f, d};
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE get_RelativeTime(TIMESPAN* t) override {
        if (!t) return E_POINTER; *t = m_relTime; return S_OK;
    }

    HRESULT STDMETHODCALLTYPE get_BodyFrameSource(IBodyFrameSource** s) override {
        if (!s) return E_POINTER; *s = m_src; if (m_src) m_src->AddRef(); return S_OK;
    }

private:
    IBodyFrameSource* m_src;
    TIMESPAN          m_relTime;
    float             m_floorY;
    uint32_t          m_trackedMask;
    Body25Slot        m_slots[BODY_COUNT];
};

class LegacyBodyIndexFrame final : public ComBase<IBodyIndexFrame> {
public:
    LegacyBodyIndexFrame(
        IBodyIndexFrameSource* src, TIMESPAN relTime, const uint8_t* mask320x240,
        bool isV2, bool tracked, BYTE* pooledBuf = nullptr, volatile LONG* poolInUseFlag = nullptr
    ) : m_src(src), m_relTime(relTime), m_poolInUseFlag(poolInUseFlag) {
        if (m_src) m_src->AddRef();
        if (pooledBuf) {
            m_buf = pooledBuf;
            m_ownsBuf = false;
        } else {
            m_poolInUseFlag = nullptr;
            m_buf = static_cast<BYTE*>(VirtualAlloc(nullptr, K2_DEPTH_PIXELS, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            m_ownsBuf = (m_buf != nullptr);
        }
        if (m_buf) {
            if (!tracked || !mask320x240) {
                memset(m_buf, 0xFF, K2_DEPTH_PIXELS);
            } else {
                for (int y = 0; y < K2_DEPTH_H; ++y) {
                    int sy = (y * IPC_MASK_H) / K2_DEPTH_H;
                    const uint8_t* srow = mask320x240 + sy * IPC_MASK_W;
                    BYTE* drow = m_buf + y * K2_DEPTH_W;
                    for (int x = 0; x < K2_DEPTH_W; ++x) {
                        int sx = (x * IPC_MASK_W) / K2_DEPTH_W;
                        uint8_t m = srow[sx];
                        if (isV2) {
                            drow[x] = (m >= 1 && m <= 6) ? static_cast<BYTE>(m - 1) : 0xFFu;
                        } else {
                            drow[x] = (m >= 0x40) ? 0u : 0xFFu;
                        }
                    }
                }
            }
        }
    }
    ~LegacyBodyIndexFrame() override {
        if (m_ownsBuf && m_buf) VirtualFree(m_buf, 0, MEM_RELEASE);
        if (m_poolInUseFlag) InterlockedExchange(m_poolInUseFlag, 0);
        if (m_src) m_src->Release();
    }

    HRESULT STDMETHODCALLTYPE CopyFrameDataToArray(UINT cap, BYTE* dst) override {
        if (!dst) return E_POINTER;
        if (!m_buf || cap < static_cast<UINT>(K2_DEPTH_PIXELS)) return E_INVALIDARG;
        memcpy(dst, m_buf, K2_DEPTH_PIXELS);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE AccessUnderlyingBuffer(UINT* cap, BYTE** buf) override {
        if (!cap || !buf) return E_POINTER;
        *cap = K2_DEPTH_PIXELS; *buf = m_buf;
        return m_buf ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE get_FrameDescription(IFrameDescription** fd) override {
        if (!fd) return E_POINTER;
        *fd = new LegacyFrameDescription(K2_DEPTH_W, K2_DEPTH_H, 70.6f, 60.0f, 1);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_RelativeTime(TIMESPAN* t) override { if (!t) return E_POINTER; *t = m_relTime; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_BodyIndexFrameSource(IBodyIndexFrameSource** s) override {
        if (!s) return E_POINTER; *s = m_src; if (m_src) m_src->AddRef(); return S_OK;
    }

private:
    IBodyIndexFrameSource* m_src;
    TIMESPAN               m_relTime;
    BYTE*                  m_buf = nullptr;
    volatile LONG*         m_poolInUseFlag = nullptr;
    bool                   m_ownsBuf = false;
};

class LegacyDepthFrame final : public ComBase<IDepthFrame> {
public:
    LegacyDepthFrame(
        IDepthFrameSource* src, TIMESPAN relTime, const uint8_t* mask320x240,
        bool isV2, bool tracked, const UINT16 slotDepthsMm[BODY_COUNT], UINT16 fallbackDepthMm,
        UINT16* pooledBuf = nullptr, volatile LONG* poolInUseFlag = nullptr
    ) : m_src(src), m_relTime(relTime), m_poolInUseFlag(poolInUseFlag) {
        if (m_src) m_src->AddRef();
        if (pooledBuf) {
            m_buf = pooledBuf;
            m_ownsBuf = false;
        } else {
            m_poolInUseFlag = nullptr;
            m_buf = static_cast<UINT16*>(VirtualAlloc(nullptr, K2_DEPTH_PIXELS * sizeof(UINT16), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            m_ownsBuf = (m_buf != nullptr);
        }
        if (m_buf) {
            if (!tracked || !mask320x240) {
                memset(m_buf, 0, K2_DEPTH_PIXELS * sizeof(UINT16));
            } else {
                for (int y = 0; y < K2_DEPTH_H; ++y) {
                    int sy = (y * IPC_MASK_H) / K2_DEPTH_H;
                    const uint8_t* srow = mask320x240 + sy * IPC_MASK_W;
                    UINT16* drow = m_buf + y * K2_DEPTH_W;
                    for (int x = 0; x < K2_DEPTH_W; ++x) {
                        int sx = (x * IPC_MASK_W) / K2_DEPTH_W;
                        uint8_t m = srow[sx];
                        if (isV2) {
                            drow[x] = (m >= 1 && m <= BODY_COUNT) ? slotDepthsMm[m - 1] : 4000u;
                        } else {
                            drow[x] = (m >= 0x40) ? fallbackDepthMm : 4000u;
                        }
                    }
                }
            }
        }
    }
    ~LegacyDepthFrame() override {
        if (m_ownsBuf && m_buf) VirtualFree(m_buf, 0, MEM_RELEASE);
        if (m_poolInUseFlag) InterlockedExchange(m_poolInUseFlag, 0);
        if (m_src) m_src->Release();
    }

    HRESULT STDMETHODCALLTYPE CopyFrameDataToArray(UINT cap, UINT16* dst) override {
        if (!dst) return E_POINTER;
        if (!m_buf || cap < static_cast<UINT>(K2_DEPTH_PIXELS)) return E_INVALIDARG;
        memcpy(dst, m_buf, K2_DEPTH_PIXELS * sizeof(UINT16));
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE AccessUnderlyingBuffer(UINT* cap, UINT16** buf) override {
        if (!cap || !buf) return E_POINTER;
        *cap = K2_DEPTH_PIXELS; *buf = m_buf;
        return m_buf ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE get_FrameDescription(IFrameDescription** fd) override {
        if (!fd) return E_POINTER;
        *fd = new LegacyFrameDescription(K2_DEPTH_W, K2_DEPTH_H, 70.6f, 60.0f, 2);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_RelativeTime(TIMESPAN* t) override { if (!t) return E_POINTER; *t = m_relTime; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_DepthFrameSource(IDepthFrameSource** s) override {
        if (!s) return E_POINTER; *s = m_src; if (m_src) m_src->AddRef(); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_DepthMinReliableDistance(USHORT* v) override { if (!v) return E_POINTER; *v = 500; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_DepthMaxReliableDistance(USHORT* v) override { if (!v) return E_POINTER; *v = 4500; return S_OK; }

private:
    IDepthFrameSource* m_src;
    TIMESPAN           m_relTime;
    UINT16*            m_buf = nullptr;
    volatile LONG*     m_poolInUseFlag = nullptr;
    bool               m_ownsBuf = false;
};

class LegacyInfraredFrame final : public ComBase<IInfraredFrame> {
public:
    LegacyInfraredFrame(
        IInfraredFrameSource* src, TIMESPAN relTime,
        const uint8_t* bgra640x480, const uint8_t* mask320x240, bool isV2, bool tracked,
        UINT16* pooledBuf = nullptr, volatile LONG* poolInUseFlag = nullptr
    ) : m_src(src), m_relTime(relTime), m_poolInUseFlag(poolInUseFlag) {
        if (m_src) m_src->AddRef();
        if (pooledBuf) {
            m_buf = pooledBuf;
            m_ownsBuf = false;
        } else {
            m_poolInUseFlag = nullptr;
            m_buf = static_cast<UINT16*>(VirtualAlloc(nullptr, K2_DEPTH_PIXELS * sizeof(UINT16), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            m_ownsBuf = (m_buf != nullptr);
        }
        if (m_buf) {
            if (!tracked || !mask320x240) {
                memset(m_buf, 0, K2_DEPTH_PIXELS * sizeof(UINT16));
            } else {
                for (int y = 0; y < K2_DEPTH_H; ++y) {
                    int my = (y * IPC_MASK_H) / K2_DEPTH_H;
                    const uint8_t* mrow = mask320x240 + my * IPC_MASK_W;
                    const uint8_t* crow = bgra640x480 ? (bgra640x480 + ((y * IPC_COLOR_H) / K2_DEPTH_H) * IPC_COLOR_W * 4) : nullptr;
                    UINT16* drow = m_buf + y * K2_DEPTH_W;
                    for (int x = 0; x < K2_DEPTH_W; ++x) {
                        int mx = (x * IPC_MASK_W) / K2_DEPTH_W;
                        uint8_t m = mrow[mx];
                        bool fg = isV2 ? (m >= 1 && m <= 6) : (m >= 0x40);
                        if (fg) {
                            unsigned int luma = 180u;
                            if (crow) {
                                int cx = ((x * IPC_COLOR_W) / K2_DEPTH_W) * 4;
                                luma = (29u * crow[cx + 0] + 150u * crow[cx + 1] + 77u * crow[cx + 2]) >> 8;
                            }
                            // Bright Kinect v2 16-bit IR luminance (28,000..64,975) so ps_mumo_silhouette glows crisply
                            drow[x] = static_cast<UINT16>(28000u + luma * 145u);
                        } else {
                            drow[x] = 0u;
                        }
                    }
                }
            }
        }
    }
    ~LegacyInfraredFrame() override {
        if (m_ownsBuf && m_buf) VirtualFree(m_buf, 0, MEM_RELEASE);
        if (m_poolInUseFlag) InterlockedExchange(m_poolInUseFlag, 0);
        if (m_src) m_src->Release();
    }

    HRESULT STDMETHODCALLTYPE CopyFrameDataToArray(UINT cap, UINT16* dst) override {
        if (!dst) return E_POINTER;
        if (!m_buf || cap < static_cast<UINT>(K2_DEPTH_PIXELS)) return E_INVALIDARG;
        memcpy(dst, m_buf, K2_DEPTH_PIXELS * sizeof(UINT16));
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE AccessUnderlyingBuffer(UINT* cap, UINT16** buf) override {
        if (!cap || !buf) return E_POINTER;
        *cap = K2_DEPTH_PIXELS; *buf = m_buf;
        return m_buf ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE get_FrameDescription(IFrameDescription** fd) override {
        if (!fd) return E_POINTER;
        *fd = new LegacyFrameDescription(K2_DEPTH_W, K2_DEPTH_H, 70.6f, 60.0f, 2);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_RelativeTime(TIMESPAN* t) override { if (!t) return E_POINTER; *t = m_relTime; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_InfraredFrameSource(IInfraredFrameSource** s) override {
        if (!s) return E_POINTER; *s = m_src; if (m_src) m_src->AddRef(); return S_OK;
    }

private:
    IInfraredFrameSource* m_src;
    TIMESPAN              m_relTime;
    UINT16*               m_buf = nullptr;
    volatile LONG*        m_poolInUseFlag = nullptr;
    bool                  m_ownsBuf = false;
};

class LegacyColorFrame final : public ComBase<IColorFrame> {
public:
    LegacyColorFrame(
        IColorFrameSource* src, TIMESPAN relTime, const uint8_t* bgra640x480,
        BYTE* pooledBuf = nullptr, BYTE* pooledFullBuf = nullptr, volatile LONG* poolInUseFlag = nullptr
    ) : m_src(src), m_relTime(relTime), m_pooledFullBuf(pooledFullBuf), m_poolInUseFlag(poolInUseFlag) {
        if (m_src) m_src->AddRef();
        if (pooledBuf) {
            m_buf = pooledBuf;
            m_ownsBuf = false;
        } else {
            m_pooledFullBuf = nullptr;
            m_poolInUseFlag = nullptr;
            m_buf = static_cast<BYTE*>(VirtualAlloc(nullptr, IPC_BGRA_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            m_ownsBuf = (m_buf != nullptr);
        }
        if (m_buf) {
            if (bgra640x480) memcpy(m_buf, bgra640x480, IPC_BGRA_BYTES);
            else memset(m_buf, 0, IPC_BGRA_BYTES);
        }
    }
    ~LegacyColorFrame() override {
        if (m_ownsFullBuf && m_fullBuf) VirtualFree(m_fullBuf, 0, MEM_RELEASE);
        if (m_ownsBuf && m_buf) VirtualFree(m_buf, 0, MEM_RELEASE);
        if (m_poolInUseFlag) InterlockedExchange(m_poolInUseFlag, 0);
        if (m_src) m_src->Release();
    }

    HRESULT STDMETHODCALLTYPE get_RawColorImageFormat(ColorImageFormat* fmt) override {
        if (!fmt) return E_POINTER; *fmt = ColorImageFormat_Bgra; return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_FrameDescription(IFrameDescription** fd) override {
        if (!fd) return E_POINTER;
        *fd = new LegacyFrameDescription(K2_COLOR_W, K2_COLOR_H, 84.1f, 53.8f, 4);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE CopyRawFrameDataToArray(UINT cap, BYTE* dst) override {
        if (!dst || !m_buf) return E_POINTER;
        if (cap >= static_cast<UINT>(K2_COLOR_BGRA_BYTES)) {
            upscaleBgra640x480To1920x1080(m_buf, dst);
            return S_OK;
        }
        if (cap >= static_cast<UINT>(IPC_BGRA_BYTES)) {
            memcpy(dst, m_buf, IPC_BGRA_BYTES);
            return S_OK;
        }
        return E_INVALIDARG;
    }
    HRESULT STDMETHODCALLTYPE AccessRawUnderlyingBuffer(UINT* cap, BYTE** buf) override {
        if (!cap || !buf) return E_POINTER;
        if (!ensureFullBuf()) return E_OUTOFMEMORY;
        *cap = K2_COLOR_BGRA_BYTES;
        *buf = m_fullBuf;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE CopyConvertedFrameDataToArray(UINT cap, BYTE* dst, ColorImageFormat fmt) override {
        if (!dst || !m_buf) return E_POINTER;
        if (fmt == ColorImageFormat_Bgra) {
            if (cap >= static_cast<UINT>(K2_COLOR_BGRA_BYTES)) {
                upscaleBgra640x480To1920x1080(m_buf, dst);
                return S_OK;
            }
            if (cap >= static_cast<UINT>(IPC_BGRA_BYTES)) {
                memcpy(dst, m_buf, IPC_BGRA_BYTES);
                return S_OK;
            }
            return E_INVALIDARG;
        }
        if (fmt == ColorImageFormat_Rgba) {
            if (cap >= static_cast<UINT>(K2_COLOR_BGRA_BYTES)) {
                upscaleBgra640x480ToRgba1920x1080(m_buf, dst);
                return S_OK;
            }
            if (cap >= static_cast<UINT>(IPC_BGRA_BYTES)) {
                for (int i = 0; i < IPC_BGRA_BYTES; i += 4) {
                    dst[i + 0] = m_buf[i + 2];
                    dst[i + 1] = m_buf[i + 1];
                    dst[i + 2] = m_buf[i + 0];
                    dst[i + 3] = m_buf[i + 3];
                }
                return S_OK;
            }
            return E_INVALIDARG;
        }
        if (fmt == ColorImageFormat_Yuy2) {
            UINT needFull = static_cast<UINT>(K2_COLOR_PIXELS) * 2u;
            if (cap >= needFull) {
                if (!ensureFullBuf()) return E_OUTOFMEMORY;
                convertBgraToYuy2(m_fullBuf, dst, K2_COLOR_PIXELS);
                return S_OK;
            }
            UINT needSmall = static_cast<UINT>(IPC_COLOR_W * IPC_COLOR_H) * 2u;
            if (cap >= needSmall) {
                convertBgraToYuy2(m_buf, dst, IPC_COLOR_W * IPC_COLOR_H);
                return S_OK;
            }
            return E_INVALIDARG;
        }
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE CreateFrameDescription(ColorImageFormat fmt, IFrameDescription** fd) override {
        if (!fd) return E_POINTER;
        unsigned int bpp = (fmt == ColorImageFormat_Yuy2) ? 2u : 4u;
        *fd = new LegacyFrameDescription(K2_COLOR_W, K2_COLOR_H, 84.1f, 53.8f, bpp);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_ColorCameraSettings(IColorCameraSettings** s) override {
        if (!s) return E_POINTER; *s = new LegacyColorCameraSettings(); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_RelativeTime(TIMESPAN* t) override { if (!t) return E_POINTER; *t = m_relTime; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_ColorFrameSource(IColorFrameSource** s) override {
        if (!s) return E_POINTER; *s = m_src; if (m_src) m_src->AddRef(); return S_OK;
    }

private:
    static void upscaleBgra640x480To1920x1080(const uint8_t* src640, uint8_t* dst1920) {
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src640);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst1920);
        int lastSy = -1;
        const uint32_t* lastRow = nullptr;
        for (int dy = 0; dy < K2_COLOR_H; ++dy) {
            int sy = (dy * IPC_COLOR_H) / K2_COLOR_H;
            uint32_t* drow = d32 + dy * K2_COLOR_W;
            if (sy == lastSy && lastRow) {
                memcpy(drow, lastRow, K2_COLOR_W * 4);
                continue;
            }
            const uint32_t* srow = s32 + sy * IPC_COLOR_W;
            for (int sx = 0; sx < IPC_COLOR_W; ++sx) {
                uint32_t px = srow[sx];
                int dx = sx * 3;
                drow[dx + 0] = px;
                drow[dx + 1] = px;
                drow[dx + 2] = px;
            }
            lastSy = sy;
            lastRow = drow;
        }
    }

    static void upscaleBgra640x480ToRgba1920x1080(const uint8_t* src640, uint8_t* dst1920) {
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst1920);
        int lastSy = -1;
        const uint32_t* lastRow = nullptr;
        for (int dy = 0; dy < K2_COLOR_H; ++dy) {
            int sy = (dy * IPC_COLOR_H) / K2_COLOR_H;
            uint32_t* drow = d32 + dy * K2_COLOR_W;
            if (sy == lastSy && lastRow) {
                memcpy(drow, lastRow, K2_COLOR_W * 4);
                continue;
            }
            const uint8_t* srow = src640 + sy * IPC_COLOR_W * 4;
            for (int sx = 0; sx < IPC_COLOR_W; ++sx) {
                uint32_t b = srow[sx * 4 + 0];
                uint32_t g = srow[sx * 4 + 1];
                uint32_t r = srow[sx * 4 + 2];
                uint32_t a = srow[sx * 4 + 3];
                uint32_t px = r | (g << 8) | (b << 16) | (a << 24);
                int dx = sx * 3;
                drow[dx + 0] = px;
                drow[dx + 1] = px;
                drow[dx + 2] = px;
            }
            lastSy = sy;
            lastRow = drow;
        }
    }

    static void convertBgraToYuy2(const uint8_t* bgra, uint8_t* dst, int pixels) {
        for (int i = 0; i < pixels; i += 2) {
            int b0 = bgra[i * 4 + 0], g0 = bgra[i * 4 + 1], r0 = bgra[i * 4 + 2];
            int b1 = bgra[i * 4 + 4], g1 = bgra[i * 4 + 5], r1 = bgra[i * 4 + 6];
            int y0 = ((66 * r0 + 129 * g0 + 25 * b0 + 128) >> 8) + 16;
            int y1 = ((66 * r1 + 129 * g1 + 25 * b1 + 128) >> 8) + 16;
            int r = (r0 + r1) >> 1, g = (g0 + g1) >> 1, b = (b0 + b1) >> 1;
            int u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
            int v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
            dst[i * 2 + 0] = static_cast<BYTE>(y0 < 0 ? 0 : (y0 > 255 ? 255 : y0));
            dst[i * 2 + 1] = static_cast<BYTE>(u  < 0 ? 0 : (u  > 255 ? 255 : u));
            dst[i * 2 + 2] = static_cast<BYTE>(y1 < 0 ? 0 : (y1 > 255 ? 255 : y1));
            dst[i * 2 + 3] = static_cast<BYTE>(v  < 0 ? 0 : (v  > 255 ? 255 : v));
        }
    }

    bool ensureFullBuf() {
        if (m_fullBuf) return true;
        if (!m_buf) return false;
        if (m_pooledFullBuf) {
            m_fullBuf = m_pooledFullBuf;
            m_ownsFullBuf = false;
        } else {
            m_fullBuf = static_cast<BYTE*>(VirtualAlloc(nullptr, K2_COLOR_BGRA_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            if (!m_fullBuf) return false;
            m_ownsFullBuf = true;
        }
        upscaleBgra640x480To1920x1080(m_buf, m_fullBuf);
        return true;
    }

    IColorFrameSource* m_src;
    TIMESPAN           m_relTime;
    BYTE*              m_buf = nullptr;
    BYTE*              m_fullBuf = nullptr;
    BYTE*              m_pooledFullBuf = nullptr;
    volatile LONG*     m_poolInUseFlag = nullptr;
    bool               m_ownsBuf = false;
    bool               m_ownsFullBuf = false;
};

// ============================================================================
// Frame References & EventArgs Templates
// ============================================================================

template <typename IRef, typename IFrame>
class SimpleFrameRef final : public ComBase<IRef> {
public:
    SimpleFrameRef(IFrame* f, TIMESPAN t) : m_frame(f), m_time(t) { if (m_frame) m_frame->AddRef(); }
    ~SimpleFrameRef() override { if (m_frame) m_frame->Release(); }
    HRESULT STDMETHODCALLTYPE AcquireFrame(IFrame** out) override {
        if (!out) return E_POINTER;
        if (!m_frame) { *out = nullptr; return E_PENDING; }
        *out = m_frame; m_frame->AddRef(); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_RelativeTime(TIMESPAN* t) override {
        if (!t) return E_POINTER; *t = m_time; return S_OK;
    }
private:
    IFrame*  m_frame;
    TIMESPAN m_time;
};

template <typename IArgs, typename IRef>
class SimpleArrivedArgs final : public ComBase<IArgs> {
public:
    explicit SimpleArrivedArgs(IRef* r) : m_refObj(r) { if (m_refObj) m_refObj->AddRef(); }
    ~SimpleArrivedArgs() override { if (m_refObj) m_refObj->Release(); }
    HRESULT STDMETHODCALLTYPE get_FrameReference(IRef** out) override {
        if (!out) return E_POINTER;
        *out = m_refObj; if (m_refObj) m_refObj->AddRef(); return S_OK;
    }
private:
    IRef* m_refObj;
};

class LegacyMultiSourceFrame final : public ComBase<IMultiSourceFrame> {
public:
    LegacyMultiSourceFrame(IColorFrame* cf, IDepthFrame* df, IBodyFrame* bf, IBodyIndexFrame* bif, IInfraredFrame* irf, TIMESPAN t)
        : m_cf(cf), m_df(df), m_bf(bf), m_bif(bif), m_irf(irf), m_time(t) {
        if (m_cf) m_cf->AddRef();
        if (m_df) m_df->AddRef();
        if (m_bf) m_bf->AddRef();
        if (m_bif) m_bif->AddRef();
        if (m_irf) m_irf->AddRef();
    }
    ~LegacyMultiSourceFrame() override {
        if (m_cf) m_cf->Release();
        if (m_df) m_df->Release();
        if (m_bf) m_bf->Release();
        if (m_bif) m_bif->Release();
        if (m_irf) m_irf->Release();
    }
    HRESULT STDMETHODCALLTYPE get_ColorFrameReference(IColorFrameReference** out) override {
        if (!out) return E_POINTER;
        *out = new SimpleFrameRef<IColorFrameReference, IColorFrame>(m_cf, m_time);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_DepthFrameReference(IDepthFrameReference** out) override {
        if (!out) return E_POINTER;
        *out = new SimpleFrameRef<IDepthFrameReference, IDepthFrame>(m_df, m_time);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_BodyFrameReference(IBodyFrameReference** out) override {
        if (!out) return E_POINTER;
        *out = new SimpleFrameRef<IBodyFrameReference, IBodyFrame>(m_bf, m_time);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_BodyIndexFrameReference(IBodyIndexFrameReference** out) override {
        if (!out) return E_POINTER;
        *out = new SimpleFrameRef<IBodyIndexFrameReference, IBodyIndexFrame>(m_bif, m_time);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_InfraredFrameReference(IInfraredFrameReference** out) override {
        if (!out) return E_POINTER;
        *out = new SimpleFrameRef<IInfraredFrameReference, IInfraredFrame>(m_irf, m_time);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_LongExposureInfraredFrameReference(ILongExposureInfraredFrameReference** out) override {
        if (!out) return E_POINTER; *out = nullptr; return E_NOTIMPL;
    }
private:
    IColorFrame*     m_cf;
    IDepthFrame*     m_df;
    IBodyFrame*      m_bf;
    IBodyIndexFrame* m_bif;
    IInfraredFrame*  m_irf;
    TIMESPAN         m_time;
};

class LegacyMultiSourceFrameRef final : public ComBase<IMultiSourceFrameReference> {
public:
    explicit LegacyMultiSourceFrameRef(IMultiSourceFrame* f) : m_f(f) { if (m_f) m_f->AddRef(); }
    ~LegacyMultiSourceFrameRef() override { if (m_f) m_f->Release(); }
    HRESULT STDMETHODCALLTYPE AcquireFrame(IMultiSourceFrame** out) override {
        if (!out) return E_POINTER; *out = m_f; if (m_f) m_f->AddRef(); return S_OK;
    }
private:
    IMultiSourceFrame* m_f;
};

// ============================================================================
// Core Sensor Class (30.000 Hz Hardware Pacer + SHM Snapshot + All Sources)
// ============================================================================

class LegacyKinectV2Sensor final : public IKinectSensor {
public:
    LegacyKinectV2Sensor()
        : m_ref(1),
          m_shmBody25{L"Local\\LegacyWebcamKinectBody25", sizeof(Body25Buffer)},
          m_shmImgV2{L"Local\\LegacyWebcamKinectImageV2", sizeof(ImageHeader) + IPC_BGRA_BYTES + IPC_MASK_BYTES},
          m_shmImgV1{L"Local\\LegacyWebcamKinectImage", sizeof(ImageHeader) + IPC_BGRA_BYTES + IPC_MASK_BYTES} {
        InitializeCriticalSection(&m_cs);
        QueryPerformanceFrequency(&m_qpcFreq);
        QueryPerformanceCounter(&m_qpcStart);
        m_tmpBgra   = static_cast<uint8_t*>(VirtualAlloc(nullptr, IPC_BGRA_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        m_tmpMask   = static_cast<uint8_t*>(VirtualAlloc(nullptr, IPC_MASK_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        m_stageBgra = static_cast<uint8_t*>(VirtualAlloc(nullptr, IPC_BGRA_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        m_stageMask = static_cast<uint8_t*>(VirtualAlloc(nullptr, IPC_MASK_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        for (int i = 0; i < 2; ++i) {
            m_poolBodyIdx[i]   = static_cast<BYTE*>(VirtualAlloc(nullptr, K2_DEPTH_PIXELS, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            m_poolDepth[i]     = static_cast<UINT16*>(VirtualAlloc(nullptr, K2_DEPTH_PIXELS * sizeof(UINT16), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            m_poolIr[i]        = static_cast<UINT16*>(VirtualAlloc(nullptr, K2_DEPTH_PIXELS * sizeof(UINT16), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            m_poolColor[i]     = static_cast<BYTE*>(VirtualAlloc(nullptr, IPC_BGRA_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            m_poolColorFull[i] = static_cast<BYTE*>(VirtualAlloc(nullptr, K2_COLOR_BGRA_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        }
        m_mapper  = new LegacyCoordinateMapper();
    }

    ~LegacyKinectV2Sensor() {
        Close();
        if (m_mapper) { m_mapper->Release(); m_mapper = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (m_poolBodyIdx[i])   { VirtualFree(m_poolBodyIdx[i], 0, MEM_RELEASE);   m_poolBodyIdx[i] = nullptr; }
            if (m_poolDepth[i])     { VirtualFree(m_poolDepth[i], 0, MEM_RELEASE);     m_poolDepth[i] = nullptr; }
            if (m_poolIr[i])        { VirtualFree(m_poolIr[i], 0, MEM_RELEASE);        m_poolIr[i] = nullptr; }
            if (m_poolColor[i])     { VirtualFree(m_poolColor[i], 0, MEM_RELEASE);     m_poolColor[i] = nullptr; }
            if (m_poolColorFull[i]) { VirtualFree(m_poolColorFull[i], 0, MEM_RELEASE); m_poolColorFull[i] = nullptr; }
        }
        if (m_tmpBgra)   { VirtualFree(m_tmpBgra, 0, MEM_RELEASE);   m_tmpBgra = nullptr; }
        if (m_tmpMask)   { VirtualFree(m_tmpMask, 0, MEM_RELEASE);   m_tmpMask = nullptr; }
        if (m_stageBgra) { VirtualFree(m_stageBgra, 0, MEM_RELEASE); m_stageBgra = nullptr; }
        if (m_stageMask) { VirtualFree(m_stageMask, 0, MEM_RELEASE); m_stageMask = nullptr; }
        DeleteCriticalSection(&m_cs);
    }

    void signalStopNonBlocking() {
        m_pacerRunning = false;
        m_isOpen = false;
    }

    // IUnknown
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (IsEqualGUID(riid, IID_IUnknown)) {
            *ppv = static_cast<IUnknown*>(this);
            AddRef();
            return S_OK;
        }
        if (IsEqualGUID(riid, kIID_IKinectSensor)) {
            *ppv = static_cast<IKinectSensor*>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return static_cast<ULONG>(InterlockedIncrement(&m_ref)); }
    ULONG STDMETHODCALLTYPE Release() override {
        LONG cur = m_ref;
        while (cur > 1) {
            LONG prev = InterlockedCompareExchange(&m_ref, cur - 1, cur);
            if (prev == cur) return static_cast<ULONG>(cur - 1);
            cur = prev;
        }
        return 1u; // Singleton stays resident for process lifetime without ref underflow
    }

    // IKinectSensor
    HRESULT STDMETHODCALLTYPE SubscribeIsAvailableChanged(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER;
        *h = m_availEvents.subscribe(&m_cs);
        return (*h != 0) ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeIsAvailableChanged(WAITABLE_HANDLE h) override {
        m_availEvents.unsubscribe(&m_cs, h);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetIsAvailableChangedEventData(WAITABLE_HANDLE, IIsAvailableChangedEventArgs** e) override {
        if (!e) return E_POINTER;
        *e = new LegacyIsAvailableChangedEventArgs(TRUE);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Open() override {
        EnterCriticalSection(&m_cs);
        if (!m_isOpen) {
            m_isOpen = true;
            m_pacerRunning = true;
            m_pacerThread = CreateThread(nullptr, 0, &LegacyKinectV2Sensor::pacerThreadProc, this, 0, nullptr);
        }
        LeaveCriticalSection(&m_cs);
        m_availEvents.signalAll(&m_cs);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Close() override {
        HANDLE hThread = nullptr;
        EnterCriticalSection(&m_cs);
        m_pacerRunning = false;
        m_isOpen = false;
        hThread = m_pacerThread;
        m_pacerThread = nullptr;
        LeaveCriticalSection(&m_cs);

        bool threadStopped = true;
        if (hThread) {
            threadStopped = (WaitForSingleObject(hThread, 1500) == WAIT_OBJECT_0);
            CloseHandle(hThread);
        }
        if (threadStopped) {
            m_availEvents.closeAll(&m_cs);
            m_bodyEvents.closeAll(&m_cs);
            m_bodyIdxEvents.closeAll(&m_cs);
            m_depthEvents.closeAll(&m_cs);
            m_colorEvents.closeAll(&m_cs);
            m_irEvents.closeAll(&m_cs);
            m_multiEvents.closeAll(&m_cs);
        }

        EnterCriticalSection(&m_cs);
        m_shmBody25.close();
        m_shmImgV2.close();
        m_shmImgV1.close();
        m_hasPoseSeq = false;
        for (int p = 0; p < BODY_COUNT; ++p) {
            m_hasLastPose[p] = false;
            m_hasLastVel[p] = false;
        }
        m_lastGoodMask = 0;
        m_seqlockMissStreak = 0;
        LeaveCriticalSection(&m_cs);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE get_IsOpen(BOOLEAN* v) override { if (!v) return E_POINTER; *v = m_isOpen ? TRUE : FALSE; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_IsAvailable(BOOLEAN* v) override { if (!v) return E_POINTER; *v = TRUE; return S_OK; }

    HRESULT STDMETHODCALLTYPE get_ColorFrameSource(IColorFrameSource** out) override;
    HRESULT STDMETHODCALLTYPE get_DepthFrameSource(IDepthFrameSource** out) override;
    HRESULT STDMETHODCALLTYPE get_BodyFrameSource(IBodyFrameSource** out) override;
    HRESULT STDMETHODCALLTYPE get_BodyIndexFrameSource(IBodyIndexFrameSource** out) override;
    HRESULT STDMETHODCALLTYPE get_InfraredFrameSource(IInfraredFrameSource** out) override;
    HRESULT STDMETHODCALLTYPE get_LongExposureInfraredFrameSource(ILongExposureInfraredFrameSource** out) override { if (out) *out = nullptr; return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE get_AudioSource(IAudioSource** out) override { if (out) *out = nullptr; return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE OpenMultiSourceFrameReader(DWORD types, IMultiSourceFrameReader** out) override;

    HRESULT STDMETHODCALLTYPE get_CoordinateMapper(ICoordinateMapper** out) override {
        if (!out) return E_POINTER;
        *out = m_mapper;
        if (m_mapper) m_mapper->AddRef();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_UniqueKinectId(UINT cap, WCHAR* buf) override {
        if (!buf || cap == 0) return E_INVALIDARG;
        static constexpr wchar_t kId[] = L"LEGACY-PSCAM-DURANGO-V2";
        UINT n = static_cast<UINT>(wcslen(kId));
        if (n + 1 > cap) return E_INVALIDARG;
        memcpy(buf, kId, (n + 1) * sizeof(wchar_t));
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_KinectCapabilities(DWORD* caps) override {
        if (!caps) return E_POINTER;
        *caps = KinectCapabilities_Vision;
        return S_OK;
    }

    // Internal helpers for Sources & Readers
    LONG currentTick() const { return InterlockedCompareExchange(const_cast<volatile LONG*>(&m_tickCount), 0, 0); }
    TIMESPAN tickToRelativeTime(LONG tick) const { return static_cast<TIMESPAN>(tick) * 333333LL; } // Exact 30.000 Hz in 100ns units

    IBodyFrame* acquireBodyFrame(IBodyFrameSource* src, LONG tick) {
        Body25Buffer buf{};
        Body25Slot resolved[BODY_COUNT] = {};
        uint32_t mask = 0;
        float floorY = 0.90f;

        EnterCriticalSection(&m_cs);
        bool bodyRead = readSeqlock(m_shmBody25, MAGIC_JDB2, buf);
        if (bodyRead && m_bodyWriter.stale(buf.hdr.seq, GetTickCount64())) {
            // The app stopped writing: drop the frozen pose instead of serving it as Tracked forever
            bodyRead = false;
            m_seqlockMissStreak = 6;
        }
        if (bodyRead) {
            mask = buf.hdr.tracked_mask;
            floorY = buf.hdr.floor_y;
            resolveCoherentBody25(buf.hdr.seq, buf.hdr.timestamp_ms, mask, buf.slots, resolved);
            m_seqlockMissStreak = 0;
            m_lastGoodMask = mask;
            m_lastGoodFloorY = floorY;
            int firstTracked = -1;
            for (int p = 0; p < BODY_COUNT; ++p) {
                m_lastGoodSlots[p] = resolved[p];
                if (mask & (1u << p)) {
                    if (firstTracked < 0) firstTracked = p;
                    float minZ = 10.0f, maxZ = 0.0f;
                    for (int j = 0; j < 25; ++j) {
                        float z = resolved[p].joints[j].z;
                        if (z > 0.3f && z < 6.0f) {
                            if (z < minZ) minZ = z;
                            if (z > maxZ) maxZ = z;
                        }
                    }
                    float midZ = (maxZ >= minZ) ? (0.5f * (minZ + maxZ)) : resolved[p].joints[0].z;
                    if (midZ > 0.3f) {
                        m_slotDepthsMm[p] = static_cast<UINT16>(clampf(midZ * 1000.0f, 600.0f, 4200.0f));
                        if (p == firstTracked) {
                            m_lastDepthMm = m_slotDepthsMm[p];
                        }
                    }
                }
            }
            if (firstTracked >= 0 && m_mapper) {
                uint32_t packed = buf.hdr.head_uv_packed;
                if (packed != 0u) {
                    const Body25Slot& priSlot = resolved[firstTracked];
                    float baseZ = (priSlot.joints[0].z > 0.2f) ? priSlot.joints[0].z : 2.0f;
                    float hz = (priSlot.joints[3].z > 0.2f) ? priSlot.joints[3].z : baseZ;
                    CameraSpacePoint head3d = {
                        priSlot.joints[3].x,
                        priSlot.joints[3].y - K2_Y_ORIGIN_OFFSET,
                        hz
                    };
                    float u = static_cast<float>(packed & 0xFFFFu) / 65535.0f;
                    float v = static_cast<float>((packed >> 16) & 0xFFFFu) / 65535.0f;
                    m_mapper->updateHeadAnchor(head3d, u * static_cast<float>(K2_COLOR_W), v * static_cast<float>(K2_COLOR_H), true);
                } else {
                    CameraSpacePoint zeroPt = {0.0f, 0.0f, 0.0f};
                    m_mapper->updateHeadAnchor(zeroPt, 0.0f, 0.0f, false);
                }
            } else if (m_mapper) {
                CameraSpacePoint zeroPt = {0.0f, 0.0f, 0.0f};
                m_mapper->updateHeadAnchor(zeroPt, 0.0f, 0.0f, false);
            }
        } else if (m_seqlockMissStreak < 6 && m_lastGoodMask != 0u) {
            // Brief seqlock contention (< 200ms): hold last coherent Body25 frame instead of dropping players
            m_seqlockMissStreak++;
            mask = m_lastGoodMask;
            floorY = m_lastGoodFloorY;
            for (int p = 0; p < BODY_COUNT; ++p) {
                resolved[p] = m_lastGoodSlots[p];
            }
        } else {
            m_seqlockMissStreak = 6;
            m_lastGoodMask = 0u;
            for (int p = 0; p < BODY_COUNT; ++p) {
                m_hasLastPose[p] = false;
                m_hasLastVel[p] = false;
            }
            if (m_mapper) {
                CameraSpacePoint zeroPt = {0.0f, 0.0f, 0.0f};
                m_mapper->updateHeadAnchor(zeroPt, 0.0f, 0.0f, false);
            }
        }
        LeaveCriticalSection(&m_cs);
        return new LegacyBodyFrame(src, tickToRelativeTime(tick), floorY, resolved, mask);
    }

    bool ensureImageSnapshotLocked(LONG tick, bool needBgra, bool needMask) {
        if (m_cachedImgTick == tick &&
            (!needBgra || m_cachedHasBgra) &&
            (!needMask || m_cachedHasMask)) {
            return m_cachedImgOk;
        }
        const bool newTick = (m_cachedImgTick != tick);
        if (newTick) {
            m_cachedHasBgra = false;
            m_cachedHasMask = false;
        }
        // Stage into dedicated buffers so transient seqlock contention never corrupts m_tmpBgra/m_tmpMask
        uint8_t* dstBgra = (needBgra && !m_cachedHasBgra) ? m_stageBgra : nullptr;
        uint8_t* dstMask = (needMask && !m_cachedHasMask) ? m_stageMask : nullptr;
        ImageHeader hdr{};
        bool isV2 = false;
        bool ok = false;
        if (dstBgra || dstMask) {
            ok = readImageChannelSeqlock(m_shmImgV2, MAGIC_JMI2, hdr, dstBgra, dstMask);
            if (ok) isV2 = true;
            else ok = readImageChannelSeqlock(m_shmImgV1, MAGIC_JMI1, hdr, dstBgra, dstMask);
        }
        m_cachedImgTick = tick;
        if (ok) {
            if (dstBgra) {
                uint8_t* prev = m_tmpBgra;
                m_tmpBgra = m_stageBgra;
                m_stageBgra = prev;
                m_cachedHasBgra = true;
            }
            if (dstMask) {
                uint8_t* prev = m_tmpMask;
                m_tmpMask = m_stageMask;
                m_stageMask = prev;
                m_cachedHasMask = true;
            }
            if (m_imageWriter.stale(hdr.seq, GetTickCount64())) {
                hdr.tracked = 0;  // the app stopped writing: never show a frozen silhouette
            }
            m_cachedImgHdr  = hdr;
            m_cachedImgIsV2 = isV2;
            m_cachedImgOk   = true;
            m_hasValidImg   = true;
        } else if (m_hasValidImg) {
            // Preserve last coherent image/mask snapshot untouched during transient seqlock contention
            m_cachedImgOk = true;
        } else {
            m_cachedImgOk = false;
        }
        return m_cachedImgOk;
    }

    static int tryClaimPoolSlot(volatile LONG flags[2], int preferred) {
        if (InterlockedCompareExchange(&flags[preferred], 1, 0) == 0) return preferred;
        int alt = 1 - preferred;
        if (InterlockedCompareExchange(&flags[alt], 1, 0) == 0) return alt;
        return -1; // Both pooled slots are still live -> frame falls back to dedicated VirtualAlloc
    }

    IBodyIndexFrame* acquireBodyIndexFrame(IBodyIndexFrameSource* src, LONG tick) {
        EnterCriticalSection(&m_cs);
        bool ok = ensureImageSnapshotLocked(tick, false, true);
        int slot = tryClaimPoolSlot(m_poolBodyIdxInUse, static_cast<int>(tick & 1));
        IBodyIndexFrame* f = new LegacyBodyIndexFrame(
            src, tickToRelativeTime(tick),
            ok ? m_tmpMask : nullptr, m_cachedImgIsV2, ok && m_cachedImgHdr.tracked != 0,
            slot >= 0 ? m_poolBodyIdx[slot] : nullptr,
            slot >= 0 ? &m_poolBodyIdxInUse[slot] : nullptr
        );
        LeaveCriticalSection(&m_cs);
        return f;
    }

    IDepthFrame* acquireDepthFrame(IDepthFrameSource* src, LONG tick) {
        EnterCriticalSection(&m_cs);
        bool ok = ensureImageSnapshotLocked(tick, false, true);
        int slot = tryClaimPoolSlot(m_poolDepthInUse, static_cast<int>(tick & 1));
        IDepthFrame* f = new LegacyDepthFrame(
            src, tickToRelativeTime(tick),
            ok ? m_tmpMask : nullptr, m_cachedImgIsV2, ok && m_cachedImgHdr.tracked != 0,
            m_slotDepthsMm, m_lastDepthMm,
            slot >= 0 ? m_poolDepth[slot] : nullptr,
            slot >= 0 ? &m_poolDepthInUse[slot] : nullptr
        );
        LeaveCriticalSection(&m_cs);
        return f;
    }

    IColorFrame* acquireColorFrame(IColorFrameSource* src, LONG tick) {
        EnterCriticalSection(&m_cs);
        bool ok = ensureImageSnapshotLocked(tick, true, false);
        int slot = tryClaimPoolSlot(m_poolColorInUse, static_cast<int>(tick & 1));
        IColorFrame* f = new LegacyColorFrame(
            src, tickToRelativeTime(tick), ok ? m_tmpBgra : nullptr,
            slot >= 0 ? m_poolColor[slot] : nullptr,
            slot >= 0 ? m_poolColorFull[slot] : nullptr,
            slot >= 0 ? &m_poolColorInUse[slot] : nullptr
        );
        LeaveCriticalSection(&m_cs);
        return f;
    }

    IInfraredFrame* acquireInfraredFrame(IInfraredFrameSource* src, LONG tick) {
        EnterCriticalSection(&m_cs);
        bool ok = ensureImageSnapshotLocked(tick, true, true);
        int slot = tryClaimPoolSlot(m_poolIrInUse, static_cast<int>(tick & 1));
        IInfraredFrame* f = new LegacyInfraredFrame(
            src, tickToRelativeTime(tick),
            ok ? m_tmpBgra : nullptr, ok ? m_tmpMask : nullptr,
            m_cachedImgIsV2, ok && m_cachedImgHdr.tracked != 0,
            slot >= 0 ? m_poolIr[slot] : nullptr,
            slot >= 0 ? &m_poolIrInUse[slot] : nullptr
        );
        LeaveCriticalSection(&m_cs);
        return f;
    }

    CRITICAL_SECTION* cs() { return &m_cs; }
    EventSlotList m_availEvents;
    EventSlotList m_bodyEvents;
    EventSlotList m_bodyIdxEvents;
    EventSlotList m_depthEvents;
    EventSlotList m_colorEvents;
    EventSlotList m_irEvents;
    EventSlotList m_multiEvents;

private:
    static inline bool isLimb25(int j) {
        return (j >= 5 && j <= 7) || (j >= 9 && j <= 11) || (j >= 13 && j <= 19) || (j >= 21 && j <= 24);
    }

    // Preserves anatomical segment lengths (+/-10% of last observed raw bone) during repeat-tick extrapolation.
    static void enforceBoneTether25(const SharedJoint rawRef[25], SharedJoint outJ[25], SharedJoint delivered[25]) {
        static const int kPairs[14][2] = {
            {4, 5}, {5, 6}, {6, 7}, {7, 21}, {7, 22},
            {8, 9}, {9, 10}, {10, 11}, {11, 23}, {11, 24},
            {12, 13}, {13, 14},
            {16, 17}, {17, 18},
        };
        for (int k = 0; k < 14; ++k) {
            int pa = kPairs[k][0];
            int ch = kPairs[k][1];
            float rx = rawRef[ch].x - rawRef[pa].x;
            float ry = rawRef[ch].y - rawRef[pa].y;
            float rz = rawRef[ch].z - rawRef[pa].z;
            float refLen = sqrtf(rx * rx + ry * ry + rz * rz);
            if (refLen < 0.04f || refLen > 0.70f) continue;

            float cx = outJ[ch].x - outJ[pa].x;
            float cy = outJ[ch].y - outJ[pa].y;
            float cz = outJ[ch].z - outJ[pa].z;
            float curLen = sqrtf(cx * cx + cy * cy + cz * cz);
            if (curLen < 1e-4f) continue;

            float minLen = refLen * 0.90f;
            float maxLen = refLen * 1.10f;
            if (curLen < minLen || curLen > maxLen) {
                float targetLen = clampf(curLen, minLen, maxLen);
                float sc = targetLen / curLen;
                outJ[ch].x = outJ[pa].x + cx * sc;
                outJ[ch].y = outJ[pa].y + cy * sc;
                outJ[ch].z = outJ[pa].z + cz * sc;
                delivered[ch] = outJ[ch];
            }
        }
    }

    // Smooth, monotonic multi-tick bridge keeping TrackingState_Tracked:
    //   - Anti-spike velocity acceleration limiter + rest deadzone (zero drift when still)
    //   - Damped 3-tick extrapolation (rep 0..2) with anatomical bone-length tether
    //   - Soft 1-tick re-convergence blend on overshoot return (eliminates reverse snap on Just Dance energy)
    void resolveCoherentBody25(
        uint32_t seq, uint64_t prodTsMs, uint32_t trackedMask,
        const Body25Slot src[BODY_COUNT], Body25Slot dst[BODY_COUNT]
    ) {
        bool isNewSeq = (!m_hasPoseSeq || seq != m_lastPoseSeq);
        if (isNewSeq) {
            bool hadRepeat = (m_repeatTicks > 0);
            float dtS = 1.0f / 30.0f;
            if (m_hasPoseSeq && prodTsMs > m_lastProdTsMs && (prodTsMs - m_lastProdTsMs) <= 250u) {
                dtS = clampf(static_cast<float>(prodTsMs - m_lastProdTsMs) * 0.001f, 0.012f, 0.100f);
            }
            float invDt = 1.0f / dtS;
            float maxDvXy = 120.0f * dtS; // Physical accel clamp (~12.2g) prevents 1-frame velocity spikes
            float maxDvZ  =  55.0f * dtS;
            for (int p = 0; p < BODY_COUNT; ++p) {
                if (!(trackedMask & (1u << p))) {
                    m_hasLastPose[p] = false;
                    m_hasLastVel[p] = false;
                    continue;
                }
                dst[p] = src[p];
                for (int j = 0; j < 25; ++j) {
                    if (m_hasLastPose[p]) {
                        bool limb = isLimb25(j);
                        float maxVxy = limb ? 8.0f : 2.8f;
                        float maxVz  = limb ? 4.0f : 1.6f;
                        float vx = clampf((src[p].joints[j].x - m_lastRaw[p][j].x) * invDt, -maxVxy, maxVxy);
                        float vy = clampf((src[p].joints[j].y - m_lastRaw[p][j].y) * invDt, -maxVxy, maxVxy);
                        float vz = clampf((src[p].joints[j].z - m_lastRaw[p][j].z) * invDt, -maxVz,  maxVz);

                        // Re-convergence soft blend ONLY on the 1st fresh frame after repeat-tick extrapolation
                        // when overshoot or direction reversal would otherwise cause a reverse energy spike.
                        if (hadRepeat) {
                            float ex = src[p].joints[j].x - m_lastDelivered[p][j].x;
                            float ey = src[p].joints[j].y - m_lastDelivered[p][j].y;
                            float ez = src[p].joints[j].z - m_lastDelivered[p][j].z;
                            float errDist = sqrtf(ex * ex + ey * ey + ez * ez);
                            float dotVel = ex * m_lastVel[p][j].x + ey * m_lastVel[p][j].y + ez * m_lastVel[p][j].z;
                            if ((dotVel < 0.0f && errDist > 0.015f) || errDist > 0.060f) {
                                dst[p].joints[j].x = 0.70f * src[p].joints[j].x + 0.30f * m_lastDelivered[p][j].x;
                                dst[p].joints[j].y = 0.70f * src[p].joints[j].y + 0.30f * m_lastDelivered[p][j].y;
                                dst[p].joints[j].z = 0.70f * src[p].joints[j].z + 0.30f * m_lastDelivered[p][j].z;
                            }
                        }

                        if (m_hasLastVel[p]) {
                            vx = m_lastVel[p][j].x + clampf(vx - m_lastVel[p][j].x, -maxDvXy, maxDvXy);
                            vy = m_lastVel[p][j].y + clampf(vy - m_lastVel[p][j].y, -maxDvXy, maxDvXy);
                            vz = m_lastVel[p][j].z + clampf(vz - m_lastVel[p][j].z, -maxDvZ,  maxDvZ);
                        }
                        m_lastVel[p][j].x = 0.40f * m_lastVel[p][j].x + 0.60f * vx;
                        m_lastVel[p][j].y = 0.40f * m_lastVel[p][j].y + 0.60f * vy;
                        m_lastVel[p][j].z = 0.40f * m_lastVel[p][j].z + 0.60f * vz;
                    } else {
                        m_lastVel[p][j] = {0.0f, 0.0f, 0.0f, 0.0f};
                    }
                    m_lastRaw[p][j] = src[p].joints[j];
                    m_lastDelivered[p][j] = dst[p].joints[j];
                }
                if (m_hasLastPose[p]) {
                    m_hasLastVel[p] = true;
                }
                m_hasLastPose[p] = true;
            }
            m_lastPoseSeq = seq;
            m_lastProdTsMs = prodTsMs;
            m_hasPoseSeq = true;
            m_repeatTicks = 0;
        } else {
            int rep = m_repeatTicks;
            m_repeatTicks++;
            constexpr float kStepDt = 0.033333f;
            constexpr float kRestDeadzoneXy = 0.08f; // m/s: zero drift when dancer is stationary
            constexpr float kRestDeadzoneZ  = 0.15f; // m/s: strong Z rest clamp
            for (int p = 0; p < BODY_COUNT; ++p) {
                if (!(trackedMask & (1u << p))) continue;
                dst[p] = src[p];
                if (m_hasLastPose[p]) {
                    for (int j = 0; j < 25; ++j) {
                        // Start from last delivered position (NEVER snap backward to stale src[p]!)
                        SharedJoint cur = m_lastDelivered[p][j];
                        cur.conf = src[p].joints[j].conf;
                        float vx = m_lastVel[p][j].x;
                        float vy = m_lastVel[p][j].y;
                        float vz = m_lastVel[p][j].z;
                        if (sqrtf(vx * vx + vy * vy) < kRestDeadzoneXy) {
                            vx = 0.0f;
                            vy = 0.0f;
                        }
                        if (fabsf(vz) < kRestDeadzoneZ) {
                            vz = 0.0f;
                        }
                        bool limb = isLimb25(j);
                        if (rep == 0) {
                            float gXy = limb ? 0.62f : 0.38f;
                            float gZ  = limb ? 0.32f : 0.22f;
                            float cXy = limb ? 0.075f : 0.018f;
                            float cZ  = limb ? 0.022f : 0.008f;
                            cur.x += clampf(vx * kStepDt * gXy, -cXy, cXy);
                            cur.y += clampf(vy * kStepDt * gXy, -cXy, cXy);
                            cur.z += clampf(vz * kStepDt * gZ,  -cZ,  cZ);
                        } else if (rep == 1) {
                            float gXy = limb ? 0.26f : 0.14f;
                            float gZ  = limb ? 0.14f : 0.09f;
                            float cXy = limb ? 0.030f : 0.008f;
                            float cZ  = limb ? 0.009f : 0.004f;
                            cur.x += clampf(vx * kStepDt * gXy, -cXy, cXy);
                            cur.y += clampf(vy * kStepDt * gXy, -cXy, cXy);
                            cur.z += clampf(vz * kStepDt * gZ,  -cZ,  cZ);
                        } else if (rep == 2) {
                            float gXy = limb ? 0.10f : 0.05f;
                            float gZ  = limb ? 0.06f : 0.03f;
                            float cXy = limb ? 0.012f : 0.004f;
                            float cZ  = limb ? 0.005f : 0.002f;
                            cur.x += clampf(vx * kStepDt * gXy, -cXy, cXy);
                            cur.y += clampf(vy * kStepDt * gXy, -cXy, cXy);
                            cur.z += clampf(vz * kStepDt * gZ,  -cZ,  cZ);
                        }
                        dst[p].joints[j] = cur;
                        m_lastDelivered[p][j] = cur;
                    }
                    if (rep <= 2) {
                        enforceBoneTether25(m_lastRaw[p], dst[p].joints, m_lastDelivered[p]);
                    }
                }
            }
        }
    }

    static DWORD WINAPI pacerThreadProc(LPVOID param) {
        LegacyKinectV2Sensor* self = static_cast<LegacyKinectV2Sensor*>(param);
        timeBeginPeriod(1);
        LARGE_INTEGER freq = self->m_qpcFreq;
        const LONGLONG frameTicks = freq.QuadPart / 30LL;
        LARGE_INTEGER nextTick{};
        QueryPerformanceCounter(&nextTick);

        while (self->m_pacerRunning) {
            nextTick.QuadPart += frameTicks;
            LARGE_INTEGER now{};
            QueryPerformanceCounter(&now);
            LONGLONG rem = nextTick.QuadPart - now.QuadPart;
            if (rem > 0) {
                DWORD sleepMs = static_cast<DWORD>((rem * 1000LL) / freq.QuadPart);
                if (sleepMs > 1u) Sleep(sleepMs - 1u);
                while (self->m_pacerRunning) {
                    QueryPerformanceCounter(&now);
                    if (now.QuadPart >= nextTick.QuadPart) break;
                    SwitchToThread();
                }
            } else if (-rem > frameTicks * 3LL) {
                nextTick.QuadPart = now.QuadPart;
            }
            if (!self->m_pacerRunning) break;
            InterlockedIncrement(&self->m_tickCount);
            self->m_bodyEvents.signalAll(&self->m_cs);
            self->m_bodyIdxEvents.signalAll(&self->m_cs);
            self->m_depthEvents.signalAll(&self->m_cs);
            self->m_colorEvents.signalAll(&self->m_cs);
            self->m_irEvents.signalAll(&self->m_cs);
            self->m_multiEvents.signalAll(&self->m_cs);
        }
        timeEndPeriod(1);
        return 0;
    }

    volatile LONG          m_ref;
    CRITICAL_SECTION       m_cs;
    volatile bool          m_isOpen       = false;
    volatile bool          m_pacerRunning = false;
    HANDLE                 m_pacerThread  = nullptr;
    volatile LONG          m_tickCount    = 1;
    LARGE_INTEGER          m_qpcFreq      = {};
    LARGE_INTEGER          m_qpcStart     = {};
    UINT16                 m_lastDepthMm  = 2100;
    UINT16                 m_slotDepthsMm[BODY_COUNT] = {2100, 2100, 2100, 2100, 2100, 2100};

    bool                   m_hasPoseSeq     = false;
    uint32_t               m_lastPoseSeq    = 0;
    uint64_t               m_lastProdTsMs   = 0;
    int                    m_repeatTicks    = 0;
    bool                   m_hasLastPose[BODY_COUNT] = {};
    bool                   m_hasLastVel[BODY_COUNT]  = {};
    SharedJoint            m_lastRaw[BODY_COUNT][25] = {};
    SharedJoint            m_lastVel[BODY_COUNT][25] = {};
    SharedJoint            m_lastDelivered[BODY_COUNT][25] = {};
    Body25Slot             m_lastGoodSlots[BODY_COUNT] = {};
    uint32_t               m_lastGoodMask     = 0;
    float                  m_lastGoodFloorY   = 0.90f;
    int                    m_seqlockMissStreak = 0;
    WriterWatch            m_bodyWriter;
    WriterWatch            m_imageWriter;

    ShmChannel             m_shmBody25;
    ShmChannel             m_shmImgV2;
    ShmChannel             m_shmImgV1;
    uint8_t*               m_tmpBgra   = nullptr;
    uint8_t*               m_tmpMask   = nullptr;
    uint8_t*               m_stageBgra = nullptr;
    uint8_t*               m_stageMask = nullptr;
    LONG                   m_cachedImgTick = -1;
    ImageHeader            m_cachedImgHdr  = {};
    bool                   m_cachedImgIsV2 = false;
    bool                   m_cachedImgOk   = false;
    bool                   m_cachedHasBgra = false;
    bool                   m_cachedHasMask = false;
    bool                   m_hasValidImg   = false;
    BYTE*                  m_poolBodyIdx[2]   = {nullptr, nullptr};
    UINT16*                m_poolDepth[2]     = {nullptr, nullptr};
    UINT16*                m_poolIr[2]        = {nullptr, nullptr};
    BYTE*                  m_poolColor[2]     = {nullptr, nullptr};
    BYTE*                  m_poolColorFull[2] = {nullptr, nullptr};
    volatile LONG          m_poolBodyIdxInUse[2] = {0, 0};
    volatile LONG          m_poolDepthInUse[2]   = {0, 0};
    volatile LONG          m_poolIrInUse[2]      = {0, 0};
    volatile LONG          m_poolColorInUse[2]   = {0, 0};
    LegacyCoordinateMapper* m_mapper = nullptr;
};

// ============================================================================
// Readers & Sources (Body, BodyIndex, Depth, Color, MultiSource)
// ============================================================================

class LegacyBodyFrameReader final : public ComBase<IBodyFrameReader> {
public:
    LegacyBodyFrameReader(LegacyKinectV2Sensor* sensor, IBodyFrameSource* src)
        : m_sensor(sensor), m_src(src) {
        if (m_sensor) m_sensor->AddRef();
        if (m_src) m_src->AddRef();
    }
    ~LegacyBodyFrameReader() override {
        if (m_src) m_src->Release();
        if (m_sensor) m_sensor->Release();
    }
    HRESULT STDMETHODCALLTYPE SubscribeFrameArrived(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_bodyEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived(WAITABLE_HANDLE h) override {
        m_sensor->m_bodyEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData(WAITABLE_HANDLE, IBodyFrameArrivedEventArgs** out) override {
        if (!out) return E_POINTER;
        LONG tk = m_sensor->currentTick();
        IBodyFrame* bf = m_sensor->acquireBodyFrame(m_src, tk);
        auto* ref = new SimpleFrameRef<IBodyFrameReference, IBodyFrame>(bf, m_sensor->tickToRelativeTime(tk));
        bf->Release();
        *out = new SimpleArrivedArgs<IBodyFrameArrivedEventArgs, IBodyFrameReference>(ref);
        ref->Release();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE AcquireLatestFrame(IBodyFrame** out) override {
        if (!out) return E_POINTER;
        if (m_paused) { *out = nullptr; return E_PENDING; }
        LONG tk = m_sensor->currentTick();
        if (tk == m_lastTick) { *out = nullptr; return E_PENDING; }
        m_lastTick = tk;
        *out = m_sensor->acquireBodyFrame(m_src, tk);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_IsPaused(BOOLEAN* p) override { if (!p) return E_POINTER; *p = m_paused; return S_OK; }
    HRESULT STDMETHODCALLTYPE put_IsPaused(BOOLEAN p) override { m_paused = p; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_BodyFrameSource(IBodyFrameSource** s) override {
        if (!s) return E_POINTER; *s = m_src; if (m_src) m_src->AddRef(); return S_OK;
    }
private:
    LegacyKinectV2Sensor* m_sensor;
    IBodyFrameSource*     m_src;
    LONG                  m_lastTick = 0;
    BOOLEAN               m_paused = FALSE;
};

class LegacyBodyFrameSource final : public ComBase<IBodyFrameSource> {
public:
    explicit LegacyBodyFrameSource(LegacyKinectV2Sensor* s) : m_sensor(s) { if (m_sensor) m_sensor->AddRef(); }
    ~LegacyBodyFrameSource() override { if (m_sensor) m_sensor->Release(); }
    HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_bodyEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured(WAITABLE_HANDLE h) override {
        m_sensor->m_bodyEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData(WAITABLE_HANDLE, IFrameCapturedEventArgs** e) override {
        if (e) *e = nullptr; return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE get_IsActive(BOOLEAN* v) override { if (!v) return E_POINTER; *v = TRUE; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_BodyCount(INT32* c) override { if (!c) return E_POINTER; *c = BODY_COUNT; return S_OK; }
    HRESULT STDMETHODCALLTYPE OpenReader(IBodyFrameReader** out) override {
        if (!out) return E_POINTER; *out = new LegacyBodyFrameReader(m_sensor, this); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_KinectSensor(IKinectSensor** out) override {
        if (!out) return E_POINTER; *out = m_sensor; if (m_sensor) m_sensor->AddRef(); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE OverrideHandTracking(UINT64) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE OverrideAndReplaceHandTracking(UINT64, UINT64) override { return S_OK; }
private:
    LegacyKinectV2Sensor* m_sensor;
};

class LegacyBodyIndexFrameReader final : public ComBase<IBodyIndexFrameReader> {
public:
    LegacyBodyIndexFrameReader(LegacyKinectV2Sensor* sensor, IBodyIndexFrameSource* src) : m_sensor(sensor), m_src(src) {
        if (m_sensor) m_sensor->AddRef(); if (m_src) m_src->AddRef();
    }
    ~LegacyBodyIndexFrameReader() override { if (m_src) m_src->Release(); if (m_sensor) m_sensor->Release(); }
    HRESULT STDMETHODCALLTYPE SubscribeFrameArrived(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_bodyIdxEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived(WAITABLE_HANDLE h) override {
        m_sensor->m_bodyIdxEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData(WAITABLE_HANDLE, IBodyIndexFrameArrivedEventArgs** out) override {
        if (!out) return E_POINTER;
        LONG tk = m_sensor->currentTick();
        IBodyIndexFrame* f = m_sensor->acquireBodyIndexFrame(m_src, tk);
        auto* ref = new SimpleFrameRef<IBodyIndexFrameReference, IBodyIndexFrame>(f, m_sensor->tickToRelativeTime(tk));
        f->Release();
        *out = new SimpleArrivedArgs<IBodyIndexFrameArrivedEventArgs, IBodyIndexFrameReference>(ref);
        ref->Release();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE AcquireLatestFrame(IBodyIndexFrame** out) override {
        if (!out) return E_POINTER;
        if (m_paused) { *out = nullptr; return E_PENDING; }
        LONG tk = m_sensor->currentTick();
        if (tk == m_lastTick) { *out = nullptr; return E_PENDING; }
        m_lastTick = tk;
        *out = m_sensor->acquireBodyIndexFrame(m_src, tk);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_IsPaused(BOOLEAN* p) override { if (!p) return E_POINTER; *p = m_paused; return S_OK; }
    HRESULT STDMETHODCALLTYPE put_IsPaused(BOOLEAN p) override { m_paused = p; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_BodyIndexFrameSource(IBodyIndexFrameSource** s) override {
        if (!s) return E_POINTER; *s = m_src; if (m_src) m_src->AddRef(); return S_OK;
    }
private:
    LegacyKinectV2Sensor*  m_sensor;
    IBodyIndexFrameSource* m_src;
    LONG                   m_lastTick = 0;
    BOOLEAN                m_paused = FALSE;
};

class LegacyBodyIndexFrameSource final : public ComBase<IBodyIndexFrameSource> {
public:
    explicit LegacyBodyIndexFrameSource(LegacyKinectV2Sensor* s) : m_sensor(s) { if (m_sensor) m_sensor->AddRef(); }
    ~LegacyBodyIndexFrameSource() override { if (m_sensor) m_sensor->Release(); }
    HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_bodyIdxEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured(WAITABLE_HANDLE h) override {
        m_sensor->m_bodyIdxEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData(WAITABLE_HANDLE, IFrameCapturedEventArgs** e) override { if (e) *e = nullptr; return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE get_IsActive(BOOLEAN* v) override { if (!v) return E_POINTER; *v = TRUE; return S_OK; }
    HRESULT STDMETHODCALLTYPE OpenReader(IBodyIndexFrameReader** out) override {
        if (!out) return E_POINTER; *out = new LegacyBodyIndexFrameReader(m_sensor, this); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_FrameDescription(IFrameDescription** fd) override {
        if (!fd) return E_POINTER; *fd = new LegacyFrameDescription(K2_DEPTH_W, K2_DEPTH_H, 70.6f, 60.0f, 1); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_KinectSensor(IKinectSensor** out) override {
        if (!out) return E_POINTER; *out = m_sensor; if (m_sensor) m_sensor->AddRef(); return S_OK;
    }
private:
    LegacyKinectV2Sensor* m_sensor;
};

class LegacyDepthFrameReader final : public ComBase<IDepthFrameReader> {
public:
    LegacyDepthFrameReader(LegacyKinectV2Sensor* sensor, IDepthFrameSource* src) : m_sensor(sensor), m_src(src) {
        if (m_sensor) m_sensor->AddRef(); if (m_src) m_src->AddRef();
    }
    ~LegacyDepthFrameReader() override { if (m_src) m_src->Release(); if (m_sensor) m_sensor->Release(); }
    HRESULT STDMETHODCALLTYPE SubscribeFrameArrived(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_depthEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived(WAITABLE_HANDLE h) override {
        m_sensor->m_depthEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData(WAITABLE_HANDLE, IDepthFrameArrivedEventArgs** out) override {
        if (!out) return E_POINTER;
        LONG tk = m_sensor->currentTick();
        IDepthFrame* f = m_sensor->acquireDepthFrame(m_src, tk);
        auto* ref = new SimpleFrameRef<IDepthFrameReference, IDepthFrame>(f, m_sensor->tickToRelativeTime(tk));
        f->Release();
        *out = new SimpleArrivedArgs<IDepthFrameArrivedEventArgs, IDepthFrameReference>(ref);
        ref->Release();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE AcquireLatestFrame(IDepthFrame** out) override {
        if (!out) return E_POINTER;
        if (m_paused) { *out = nullptr; return E_PENDING; }
        LONG tk = m_sensor->currentTick();
        if (tk == m_lastTick) { *out = nullptr; return E_PENDING; }
        m_lastTick = tk;
        *out = m_sensor->acquireDepthFrame(m_src, tk);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_IsPaused(BOOLEAN* p) override { if (!p) return E_POINTER; *p = m_paused; return S_OK; }
    HRESULT STDMETHODCALLTYPE put_IsPaused(BOOLEAN p) override { m_paused = p; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_DepthFrameSource(IDepthFrameSource** s) override {
        if (!s) return E_POINTER; *s = m_src; if (m_src) m_src->AddRef(); return S_OK;
    }
private:
    LegacyKinectV2Sensor* m_sensor;
    IDepthFrameSource*    m_src;
    LONG                  m_lastTick = 0;
    BOOLEAN               m_paused = FALSE;
};

class LegacyDepthFrameSource final : public ComBase<IDepthFrameSource> {
public:
    explicit LegacyDepthFrameSource(LegacyKinectV2Sensor* s) : m_sensor(s) { if (m_sensor) m_sensor->AddRef(); }
    ~LegacyDepthFrameSource() override { if (m_sensor) m_sensor->Release(); }
    HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_depthEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured(WAITABLE_HANDLE h) override {
        m_sensor->m_depthEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData(WAITABLE_HANDLE, IFrameCapturedEventArgs** e) override { if (e) *e = nullptr; return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE get_IsActive(BOOLEAN* v) override { if (!v) return E_POINTER; *v = TRUE; return S_OK; }
    HRESULT STDMETHODCALLTYPE OpenReader(IDepthFrameReader** out) override {
        if (!out) return E_POINTER; *out = new LegacyDepthFrameReader(m_sensor, this); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_DepthMinReliableDistance(UINT16* v) override { if (!v) return E_POINTER; *v = 500; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_DepthMaxReliableDistance(UINT16* v) override { if (!v) return E_POINTER; *v = 4500; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_FrameDescription(IFrameDescription** fd) override {
        if (!fd) return E_POINTER; *fd = new LegacyFrameDescription(K2_DEPTH_W, K2_DEPTH_H, 70.6f, 60.0f, 2); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_KinectSensor(IKinectSensor** out) override {
        if (!out) return E_POINTER; *out = m_sensor; if (m_sensor) m_sensor->AddRef(); return S_OK;
    }
private:
    LegacyKinectV2Sensor* m_sensor;
};

class LegacyColorFrameReader final : public ComBase<IColorFrameReader> {
public:
    LegacyColorFrameReader(LegacyKinectV2Sensor* sensor, IColorFrameSource* src) : m_sensor(sensor), m_src(src) {
        if (m_sensor) m_sensor->AddRef(); if (m_src) m_src->AddRef();
    }
    ~LegacyColorFrameReader() override { if (m_src) m_src->Release(); if (m_sensor) m_sensor->Release(); }
    HRESULT STDMETHODCALLTYPE SubscribeFrameArrived(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_colorEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived(WAITABLE_HANDLE h) override {
        m_sensor->m_colorEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData(WAITABLE_HANDLE, IColorFrameArrivedEventArgs** out) override {
        if (!out) return E_POINTER;
        LONG tk = m_sensor->currentTick();
        IColorFrame* f = m_sensor->acquireColorFrame(m_src, tk);
        auto* ref = new SimpleFrameRef<IColorFrameReference, IColorFrame>(f, m_sensor->tickToRelativeTime(tk));
        f->Release();
        *out = new SimpleArrivedArgs<IColorFrameArrivedEventArgs, IColorFrameReference>(ref);
        ref->Release();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE AcquireLatestFrame(IColorFrame** out) override {
        if (!out) return E_POINTER;
        if (m_paused) { *out = nullptr; return E_PENDING; }
        LONG tk = m_sensor->currentTick();
        if (tk == m_lastTick) { *out = nullptr; return E_PENDING; }
        m_lastTick = tk;
        *out = m_sensor->acquireColorFrame(m_src, tk);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_IsPaused(BOOLEAN* p) override { if (!p) return E_POINTER; *p = m_paused; return S_OK; }
    HRESULT STDMETHODCALLTYPE put_IsPaused(BOOLEAN p) override { m_paused = p; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_ColorFrameSource(IColorFrameSource** s) override {
        if (!s) return E_POINTER; *s = m_src; if (m_src) m_src->AddRef(); return S_OK;
    }
private:
    LegacyKinectV2Sensor* m_sensor;
    IColorFrameSource*    m_src;
    LONG                  m_lastTick = 0;
    BOOLEAN               m_paused = FALSE;
};

class LegacyColorFrameSource final : public ComBase<IColorFrameSource> {
public:
    explicit LegacyColorFrameSource(LegacyKinectV2Sensor* s) : m_sensor(s) { if (m_sensor) m_sensor->AddRef(); }
    ~LegacyColorFrameSource() override { if (m_sensor) m_sensor->Release(); }
    HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_colorEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured(WAITABLE_HANDLE h) override {
        m_sensor->m_colorEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData(WAITABLE_HANDLE, IFrameCapturedEventArgs** e) override { if (e) *e = nullptr; return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE get_IsActive(BOOLEAN* v) override { if (!v) return E_POINTER; *v = TRUE; return S_OK; }
    HRESULT STDMETHODCALLTYPE OpenReader(IColorFrameReader** out) override {
        if (!out) return E_POINTER; *out = new LegacyColorFrameReader(m_sensor, this); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE CreateFrameDescription(ColorImageFormat fmt, IFrameDescription** fd) override {
        if (!fd) return E_POINTER;
        unsigned int bpp = (fmt == ColorImageFormat_Yuy2) ? 2u : 4u;
        *fd = new LegacyFrameDescription(K2_COLOR_W, K2_COLOR_H, 84.1f, 53.8f, bpp);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_FrameDescription(IFrameDescription** fd) override {
        if (!fd) return E_POINTER; *fd = new LegacyFrameDescription(K2_COLOR_W, K2_COLOR_H, 84.1f, 53.8f, 4); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_KinectSensor(IKinectSensor** out) override {
        if (!out) return E_POINTER; *out = m_sensor; if (m_sensor) m_sensor->AddRef(); return S_OK;
    }
private:
    LegacyKinectV2Sensor* m_sensor;
};

class LegacyInfraredFrameReader final : public ComBase<IInfraredFrameReader> {
public:
    LegacyInfraredFrameReader(LegacyKinectV2Sensor* sensor, IInfraredFrameSource* src) : m_sensor(sensor), m_src(src) {
        if (m_sensor) m_sensor->AddRef(); if (m_src) m_src->AddRef();
    }
    ~LegacyInfraredFrameReader() override { if (m_src) m_src->Release(); if (m_sensor) m_sensor->Release(); }
    HRESULT STDMETHODCALLTYPE SubscribeFrameArrived(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_irEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived(WAITABLE_HANDLE h) override {
        m_sensor->m_irEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData(WAITABLE_HANDLE, IInfraredFrameArrivedEventArgs** out) override {
        if (!out) return E_POINTER;
        LONG tk = m_sensor->currentTick();
        IInfraredFrame* f = m_sensor->acquireInfraredFrame(m_src, tk);
        auto* ref = new SimpleFrameRef<IInfraredFrameReference, IInfraredFrame>(f, m_sensor->tickToRelativeTime(tk));
        f->Release();
        *out = new SimpleArrivedArgs<IInfraredFrameArrivedEventArgs, IInfraredFrameReference>(ref);
        ref->Release();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE AcquireLatestFrame(IInfraredFrame** out) override {
        if (!out) return E_POINTER;
        if (m_paused) { *out = nullptr; return E_PENDING; }
        LONG tk = m_sensor->currentTick();
        if (tk == m_lastTick) { *out = nullptr; return E_PENDING; }
        m_lastTick = tk;
        *out = m_sensor->acquireInfraredFrame(m_src, tk);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_IsPaused(BOOLEAN* p) override { if (!p) return E_POINTER; *p = m_paused; return S_OK; }
    HRESULT STDMETHODCALLTYPE put_IsPaused(BOOLEAN p) override { m_paused = p; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_InfraredFrameSource(IInfraredFrameSource** s) override {
        if (!s) return E_POINTER; *s = m_src; if (m_src) m_src->AddRef(); return S_OK;
    }
private:
    LegacyKinectV2Sensor* m_sensor;
    IInfraredFrameSource* m_src;
    LONG                  m_lastTick = 0;
    BOOLEAN               m_paused = FALSE;
};

class LegacyInfraredFrameSource final : public ComBase<IInfraredFrameSource> {
public:
    explicit LegacyInfraredFrameSource(LegacyKinectV2Sensor* s) : m_sensor(s) { if (m_sensor) m_sensor->AddRef(); }
    ~LegacyInfraredFrameSource() override { if (m_sensor) m_sensor->Release(); }
    HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_irEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured(WAITABLE_HANDLE h) override {
        m_sensor->m_irEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData(WAITABLE_HANDLE, IFrameCapturedEventArgs** e) override { if (e) *e = nullptr; return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE get_IsActive(BOOLEAN* v) override { if (!v) return E_POINTER; *v = TRUE; return S_OK; }
    HRESULT STDMETHODCALLTYPE OpenReader(IInfraredFrameReader** out) override {
        if (!out) return E_POINTER; *out = new LegacyInfraredFrameReader(m_sensor, this); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_FrameDescription(IFrameDescription** fd) override {
        if (!fd) return E_POINTER; *fd = new LegacyFrameDescription(K2_DEPTH_W, K2_DEPTH_H, 70.6f, 60.0f, 2); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_KinectSensor(IKinectSensor** out) override {
        if (!out) return E_POINTER; *out = m_sensor; if (m_sensor) m_sensor->AddRef(); return S_OK;
    }
private:
    LegacyKinectV2Sensor* m_sensor;
};

class LegacyMultiSourceFrameReader final : public ComBase<IMultiSourceFrameReader> {
public:
    LegacyMultiSourceFrameReader(LegacyKinectV2Sensor* s, DWORD types) : m_sensor(s), m_types(types) {
        if (m_sensor) m_sensor->AddRef();
        m_colorSrc   = new LegacyColorFrameSource(s);
        m_depthSrc   = new LegacyDepthFrameSource(s);
        m_bodySrc    = new LegacyBodyFrameSource(s);
        m_bodyIdxSrc = new LegacyBodyIndexFrameSource(s);
        m_irSrc      = new LegacyInfraredFrameSource(s);
    }
    ~LegacyMultiSourceFrameReader() override {
        if (m_colorSrc) m_colorSrc->Release();
        if (m_depthSrc) m_depthSrc->Release();
        if (m_bodySrc) m_bodySrc->Release();
        if (m_bodyIdxSrc) m_bodyIdxSrc->Release();
        if (m_irSrc) m_irSrc->Release();
        if (m_sensor) m_sensor->Release();
    }

    HRESULT STDMETHODCALLTYPE SubscribeMultiSourceFrameArrived(WAITABLE_HANDLE* h) override {
        if (!h) return E_POINTER; *h = m_sensor->m_multiEvents.subscribe(m_sensor->cs()); return *h ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE UnsubscribeMultiSourceFrameArrived(WAITABLE_HANDLE h) override {
        m_sensor->m_multiEvents.unsubscribe(m_sensor->cs(), h); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetMultiSourceFrameArrivedEventData(WAITABLE_HANDLE, IMultiSourceFrameArrivedEventArgs** out) override {
        if (!out) return E_POINTER;
        IMultiSourceFrame* mf = buildMultiFrame(m_sensor->currentTick());
        auto* ref = new LegacyMultiSourceFrameRef(mf);
        mf->Release();
        *out = new SimpleArrivedArgs<IMultiSourceFrameArrivedEventArgs, IMultiSourceFrameReference>(ref);
        ref->Release();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE AcquireLatestFrame(IMultiSourceFrame** out) override {
        if (!out) return E_POINTER;
        if (m_paused) { *out = nullptr; return E_PENDING; }
        LONG tk = m_sensor->currentTick();
        if (tk == m_lastTick) { *out = nullptr; return E_PENDING; }
        m_lastTick = tk;
        *out = buildMultiFrame(tk);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_FrameSourceTypes(DWORD* t) override { if (!t) return E_POINTER; *t = m_types; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_IsPaused(BOOLEAN* p) override { if (!p) return E_POINTER; *p = m_paused; return S_OK; }
    HRESULT STDMETHODCALLTYPE put_IsPaused(BOOLEAN p) override { m_paused = p; return S_OK; }
    HRESULT STDMETHODCALLTYPE get_KinectSensor(IKinectSensor** s) override {
        if (!s) return E_POINTER; *s = m_sensor; if (m_sensor) m_sensor->AddRef(); return S_OK;
    }

private:
    IMultiSourceFrame* buildMultiFrame(LONG tk) {
        IColorFrame* cf     = (m_types & FrameSourceTypes_Color)     ? m_sensor->acquireColorFrame(m_colorSrc, tk) : nullptr;
        IDepthFrame* df     = (m_types & FrameSourceTypes_Depth)     ? m_sensor->acquireDepthFrame(m_depthSrc, tk) : nullptr;
        IBodyFrame* bf      = (m_types & FrameSourceTypes_Body)      ? m_sensor->acquireBodyFrame(m_bodySrc, tk) : nullptr;
        IBodyIndexFrame* bi = (m_types & FrameSourceTypes_BodyIndex) ? m_sensor->acquireBodyIndexFrame(m_bodyIdxSrc, tk) : nullptr;
        IInfraredFrame* irf = (m_types & FrameSourceTypes_Infrared)  ? m_sensor->acquireInfraredFrame(m_irSrc, tk) : nullptr;
        IMultiSourceFrame* mf = new LegacyMultiSourceFrame(cf, df, bf, bi, irf, m_sensor->tickToRelativeTime(tk));
        if (cf) cf->Release();
        if (df) df->Release();
        if (bf) bf->Release();
        if (bi) bi->Release();
        if (irf) irf->Release();
        return mf;
    }

    LegacyKinectV2Sensor*  m_sensor;
    DWORD                  m_types;
    IColorFrameSource*     m_colorSrc;
    IDepthFrameSource*     m_depthSrc;
    IBodyFrameSource*      m_bodySrc;
    IBodyIndexFrameSource* m_bodyIdxSrc;
    IInfraredFrameSource*  m_irSrc;
    LONG                   m_lastTick = 0;
    BOOLEAN                m_paused = FALSE;
};

HRESULT STDMETHODCALLTYPE LegacyKinectV2Sensor::get_ColorFrameSource(IColorFrameSource** out) {
    if (!out) return E_POINTER; *out = new LegacyColorFrameSource(this); return S_OK;
}
HRESULT STDMETHODCALLTYPE LegacyKinectV2Sensor::get_DepthFrameSource(IDepthFrameSource** out) {
    if (!out) return E_POINTER; *out = new LegacyDepthFrameSource(this); return S_OK;
}
HRESULT STDMETHODCALLTYPE LegacyKinectV2Sensor::get_BodyFrameSource(IBodyFrameSource** out) {
    if (!out) return E_POINTER; *out = new LegacyBodyFrameSource(this); return S_OK;
}
HRESULT STDMETHODCALLTYPE LegacyKinectV2Sensor::get_BodyIndexFrameSource(IBodyIndexFrameSource** out) {
    if (!out) return E_POINTER; *out = new LegacyBodyIndexFrameSource(this); return S_OK;
}
HRESULT STDMETHODCALLTYPE LegacyKinectV2Sensor::get_InfraredFrameSource(IInfraredFrameSource** out) {
    if (!out) return E_POINTER; *out = new LegacyInfraredFrameSource(this); return S_OK;
}
HRESULT STDMETHODCALLTYPE LegacyKinectV2Sensor::OpenMultiSourceFrameReader(DWORD types, IMultiSourceFrameReader** out) {
    if (!out) return E_POINTER; *out = new LegacyMultiSourceFrameReader(this, types); return S_OK;
}

// ============================================================================
// Global Singleton & Official Kinect20.dll Export
// ============================================================================

static CRITICAL_SECTION       g_globalCs;
static bool                   g_globalCsInit = false;
static LegacyKinectV2Sensor*  g_sensor = nullptr;
static HMODULE                g_selfModule = nullptr;

// =============================================================================
// Host KERNEL32 IAT Hook: Redirects LoadLibrary/GetModuleHandle("Kinect20.dll")
// directly to this module so Legacy Lab / Legacy 2018 unlock the Kinect option
// even on Windows PCs WITHOUT Microsoft Kinect SDK v2.0 installed.
// =============================================================================
typedef HMODULE (WINAPI *PFN_LoadLibraryW)(LPCWSTR);
typedef HMODULE (WINAPI *PFN_LoadLibraryA)(LPCSTR);
typedef HMODULE (WINAPI *PFN_LoadLibraryExW)(LPCWSTR, HANDLE, DWORD);
typedef HMODULE (WINAPI *PFN_LoadLibraryExA)(LPCSTR, HANDLE, DWORD);
typedef HMODULE (WINAPI *PFN_GetModuleHandleW)(LPCWSTR);
typedef HMODULE (WINAPI *PFN_GetModuleHandleA)(LPCSTR);
typedef BOOL    (WINAPI *PFN_FreeLibrary)(HMODULE);

static PFN_LoadLibraryW     g_origLoadLibraryW     = nullptr;
static PFN_LoadLibraryA     g_origLoadLibraryA     = nullptr;
static PFN_LoadLibraryExW   g_origLoadLibraryExW   = nullptr;
static PFN_LoadLibraryExA   g_origLoadLibraryExA   = nullptr;
static PFN_GetModuleHandleW g_origGetModuleHandleW = nullptr;
static PFN_GetModuleHandleA g_origGetModuleHandleA = nullptr;
static PFN_FreeLibrary      g_origFreeLibrary      = nullptr;

static inline char toLowerAscii(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
}

static bool isSameAsciiIgnoreCase(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (toLowerAscii(*a) != toLowerAscii(*b)) return false;
        ++a; ++b;
    }
    return (*a == '\0' && *b == '\0');
}

static bool isKinect20NameA(LPCSTR path) {
    if (!path || !*path) return false;
    const char* base = path;
    for (const char* p = path; *p; ++p) {
        if (*p == '\\' || *p == '/') base = p + 1;
    }
    return isSameAsciiIgnoreCase(base, "kinect20.dll") || isSameAsciiIgnoreCase(base, "kinect20");
}

static bool isKinect20NameW(LPCWSTR path) {
    if (!path || !*path) return false;
    const wchar_t* base = path;
    for (const wchar_t* p = path; *p; ++p) {
        if (*p == L'\\' || *p == L'/') base = p + 1;
    }
    char buf[32];
    int i = 0;
    while (base[i] && i < 31) {
        if (base[i] > 127) return false;
        buf[i] = static_cast<char>(base[i]);
        ++i;
    }
    if (base[i] != L'\0') return false;
    buf[i] = '\0';
    return isSameAsciiIgnoreCase(buf, "kinect20.dll") || isSameAsciiIgnoreCase(buf, "kinect20");
}

static HMODULE WINAPI Hook_LoadLibraryW(LPCWSTR lpLibFileName) {
    if (g_selfModule && isKinect20NameW(lpLibFileName)) return g_selfModule;
    return g_origLoadLibraryW ? g_origLoadLibraryW(lpLibFileName) : nullptr;
}

static HMODULE WINAPI Hook_LoadLibraryA(LPCSTR lpLibFileName) {
    if (g_selfModule && isKinect20NameA(lpLibFileName)) return g_selfModule;
    return g_origLoadLibraryA ? g_origLoadLibraryA(lpLibFileName) : nullptr;
}

static HMODULE WINAPI Hook_LoadLibraryExW(LPCWSTR lpLibFileName, HANDLE hFile, DWORD dwFlags) {
    if (g_selfModule && isKinect20NameW(lpLibFileName)) return g_selfModule;
    return g_origLoadLibraryExW ? g_origLoadLibraryExW(lpLibFileName, hFile, dwFlags) : nullptr;
}

static HMODULE WINAPI Hook_LoadLibraryExA(LPCSTR lpLibFileName, HANDLE hFile, DWORD dwFlags) {
    if (g_selfModule && isKinect20NameA(lpLibFileName)) return g_selfModule;
    return g_origLoadLibraryExA ? g_origLoadLibraryExA(lpLibFileName, hFile, dwFlags) : nullptr;
}

static HMODULE WINAPI Hook_GetModuleHandleW(LPCWSTR lpModuleName) {
    if (g_selfModule && isKinect20NameW(lpModuleName)) return g_selfModule;
    return g_origGetModuleHandleW ? g_origGetModuleHandleW(lpModuleName) : nullptr;
}

static HMODULE WINAPI Hook_GetModuleHandleA(LPCSTR lpModuleName) {
    if (g_selfModule && isKinect20NameA(lpModuleName)) return g_selfModule;
    return g_origGetModuleHandleA ? g_origGetModuleHandleA(lpModuleName) : nullptr;
}

static BOOL WINAPI Hook_FreeLibrary(HMODULE hLibModule) {
    if (g_selfModule && hLibModule == g_selfModule) return TRUE;
    return g_origFreeLibrary ? g_origFreeLibrary(hLibModule) : FALSE;
}

struct K2IatHookEntry {
    const char* funcName;
    void*       hookFn;
    void**      origSlot;
};

static K2IatHookEntry g_k2KernelHooks[] = {
    { "LoadLibraryW",     (void*)&Hook_LoadLibraryW,     (void**)&g_origLoadLibraryW },
    { "LoadLibraryA",     (void*)&Hook_LoadLibraryA,     (void**)&g_origLoadLibraryA },
    { "LoadLibraryExW",   (void*)&Hook_LoadLibraryExW,   (void**)&g_origLoadLibraryExW },
    { "LoadLibraryExA",   (void*)&Hook_LoadLibraryExA,   (void**)&g_origLoadLibraryExA },
    { "GetModuleHandleW", (void*)&Hook_GetModuleHandleW, (void**)&g_origGetModuleHandleW },
    { "GetModuleHandleA", (void*)&Hook_GetModuleHandleA, (void**)&g_origGetModuleHandleA },
    { "FreeLibrary",      (void*)&Hook_FreeLibrary,      (void**)&g_origFreeLibrary },
};

static LONG installHostKinect20LoaderHooks() {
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
        if (!dllName || !isSameAsciiIgnoreCase(dllName, "kernel32.dll")) continue;
        if (desc->OriginalFirstThunk == 0 || desc->FirstThunk == 0) continue;

        auto* origThunk = reinterpret_cast<IMAGE_THUNK_DATA*>(base + desc->OriginalFirstThunk);
        auto* iatThunk  = reinterpret_cast<IMAGE_THUNK_DATA*>(base + desc->FirstThunk);

        for (; origThunk->u1.AddressOfData != 0; ++origThunk, ++iatThunk) {
            if (IMAGE_SNAP_BY_ORDINAL(origThunk->u1.Ordinal)) continue;
            auto* byName = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + origThunk->u1.AddressOfData);
            const char* fnName = reinterpret_cast<const char*>(byName->Name);

            for (size_t h = 0; h < sizeof(g_k2KernelHooks) / sizeof(g_k2KernelHooks[0]); ++h) {
                if (strcmp(fnName, g_k2KernelHooks[h].funcName) == 0) {
                    void** slotPtr = reinterpret_cast<void**>(&iatThunk->u1.Function);
                    if (*slotPtr == g_k2KernelHooks[h].hookFn) break;
                    DWORD oldProt = 0;
                    if (VirtualProtect(slotPtr, sizeof(void*), PAGE_READWRITE, &oldProt)) {
                        *g_k2KernelHooks[h].origSlot = *slotPtr;
                        MemoryBarrier();
                        InterlockedExchangePointer(slotPtr, g_k2KernelHooks[h].hookFn);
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

static LegacyKinectV2Sensor* getSensorSingleton() {
    EnterCriticalSection(&g_globalCs);
    if (!g_sensor) {
        g_sensor = new LegacyKinectV2Sensor();
    }
    LegacyKinectV2Sensor* s = g_sensor;
    s->AddRef();
    LeaveCriticalSection(&g_globalCs);
    return s;
}

extern "C" __declspec(dllexport) HRESULT WINAPI GetDefaultKinectSensor(IKinectSensor** defaultKinectSensor) {
    if (!defaultKinectSensor) return E_POINTER;
    *defaultKinectSensor = getSensorSingleton();
    return (*defaultKinectSensor != nullptr) ? S_OK : E_OUTOFMEMORY;
}

BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
    if (fdwReason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinstDLL);
        g_selfModule = hinstDLL;
        if (!g_globalCsInit) {
            InitializeCriticalSection(&g_globalCs);
            g_globalCsInit = true;
        }
        // Redirect host KERNEL32 LoadLibrary/GetModuleHandle("Kinect20.dll") to this module
        // and pin this DLL while IAT hooks point into it (prevents unload UAF).
        if (installHostKinect20LoaderHooks() > 0) {
            HMODULE hPinned = nullptr;
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                reinterpret_cast<LPCWSTR>(&DllMain),
                &hPinned
            );
        }
    } else if (fdwReason == DLL_PROCESS_DETACH) {
        // Never acquire critical sections or wait on threads under OS Loader Lock
        if (lpvReserved != nullptr) {
            return TRUE;
        }
        if (g_sensor) {
            g_sensor->signalStopNonBlocking();
        }
    }
    return TRUE;
}
