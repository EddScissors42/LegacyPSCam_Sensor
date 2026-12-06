#pragma once
// Auto-extracted official Microsoft Kinect for Windows SDK v2.0 (1409) COM ABI
// Zero external SDK dependency — 100% vtable-exact for x64 Legacy20_x64.dll
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <unknwn.h>
#include <cstdint>

#ifndef _Outptr_result_buffer_
#define _Outptr_result_buffer_(x)
#endif
#ifndef _Pre_equal_to_
#define _Pre_equal_to_(x)
#endif

typedef INT64 TIMESPAN;
typedef INT_PTR WAITABLE_HANDLE;
typedef unsigned char BOOLEAN;
static constexpr int BODY_COUNT = 6;

struct IIsAvailableChangedEventArgs;
struct IFrameDescription;
struct IFrameCapturedEventArgs;
struct IColorCameraSettings;
struct IColorFrame;
struct IColorFrameReference;
struct IColorFrameArrivedEventArgs;
struct IColorFrameReader;
struct IColorFrameSource;
struct IDepthFrame;
struct IDepthFrameReference;
struct IDepthFrameArrivedEventArgs;
struct IDepthFrameReader;
struct IDepthFrameSource;
struct IBodyIndexFrame;
struct IBodyIndexFrameReference;
struct IBodyIndexFrameArrivedEventArgs;
struct IBodyIndexFrameReader;
struct IBodyIndexFrameSource;
struct IBody;
struct IBodyFrame;
struct IBodyFrameReference;
struct IBodyFrameArrivedEventArgs;
struct IBodyFrameReader;
struct IBodyFrameSource;
struct IInfraredFrame;
struct IInfraredFrameReference;
struct IInfraredFrameArrivedEventArgs;
struct IInfraredFrameReader;
struct IInfraredFrameSource;
struct ILongExposureInfraredFrame;
struct ILongExposureInfraredFrameReference;
struct ILongExposureInfraredFrameArrivedEventArgs;
struct ILongExposureInfraredFrameReader;
struct ILongExposureInfraredFrameSource;
struct IAudioBeamFrame;
struct IAudioBeamFrameReference;
struct IAudioSource;
struct IMultiSourceFrame;
struct IMultiSourceFrameReference;
struct IMultiSourceFrameArrivedEventArgs;
struct IMultiSourceFrameReader;
struct ICoordinateMappingChangedEventArgs;
struct ICoordinateMapper;
struct IKinectSensor;
struct IAudioBeamList;
struct IAudioBeamFrameReader;
struct IAudioBeamFrameList;
struct IAudioBeam;
struct IAudioBeamSubFrame;
struct IColorFrameSource;
enum KinectAudioCalibrationState : int {
    KinectAudioCalibrationState_Unknown = 0,
    KinectAudioCalibrationState_CalibrationRequired = 1,
    KinectAudioCalibrationState_Calibrated = 2
};


enum KinectCapabilities : DWORD {
    KinectCapabilities_None   = 0,
    KinectCapabilities_Vision = 0x1,
    KinectCapabilities_Audio  = 0x2,
    KinectCapabilities_Face   = 0x4,
    KinectCapabilities_Expressions = 0x8,
    KinectCapabilities_Gamechat = 0x10
};

enum FrameSourceTypes : DWORD {
    FrameSourceTypes_None                 = 0,
    FrameSourceTypes_Color                = 0x1,
    FrameSourceTypes_Infrared             = 0x2,
    FrameSourceTypes_LongExposureInfrared = 0x4,
    FrameSourceTypes_Depth                = 0x8,
    FrameSourceTypes_BodyIndex            = 0x10,
    FrameSourceTypes_Body                 = 0x20,
    FrameSourceTypes_Audio                = 0x40
};

enum ColorImageFormat : int {
    ColorImageFormat_None = 0,
    ColorImageFormat_Rgba = 1,
    ColorImageFormat_Yuv  = 2,
    ColorImageFormat_Bgra = 3,
    ColorImageFormat_Bayer = 4,
    ColorImageFormat_Yuy2 = 5
};

enum HandState : int {
    HandState_Unknown    = 0,
    HandState_NotTracked = 1,
    HandState_Open       = 2,
    HandState_Closed     = 3,
    HandState_Lasso      = 4
};

enum TrackingConfidence : int {
    TrackingConfidence_Low  = 0,
    TrackingConfidence_High = 1
};

enum TrackingState : int {
    TrackingState_NotTracked = 0,
    TrackingState_Inferred   = 1,
    TrackingState_Tracked    = 2
};

enum JointType : int {
    JointType_SpineBase     = 0,
    JointType_SpineMid      = 1,
    JointType_Neck          = 2,
    JointType_Head          = 3,
    JointType_ShoulderLeft  = 4,
    JointType_ElbowLeft     = 5,
    JointType_WristLeft     = 6,
    JointType_HandLeft      = 7,
    JointType_ShoulderRight = 8,
    JointType_ElbowRight    = 9,
    JointType_WristRight    = 10,
    JointType_HandRight     = 11,
    JointType_HipLeft       = 12,
    JointType_KneeLeft      = 13,
    JointType_AnkleLeft     = 14,
    JointType_FootLeft      = 15,
    JointType_HipRight      = 16,
    JointType_KneeRight     = 17,
    JointType_AnkleRight    = 18,
    JointType_FootRight     = 19,
    JointType_SpineShoulder = 20,
    JointType_HandTipLeft   = 21,
    JointType_ThumbLeft     = 22,
    JointType_HandTipRight  = 23,
    JointType_ThumbRight    = 24,
    JointType_Count         = 25
};

enum DetectionResult : int {
    DetectionResult_Unknown = 0,
    DetectionResult_No      = 1,
    DetectionResult_Maybe   = 2,
    DetectionResult_Yes     = 3
};

enum Activity : int {
    Activity_EyeLeftClosed = 0,
    Activity_EyeRightClosed = 1,
    Activity_MouthOpen = 2,
    Activity_MouthMoved = 3,
    Activity_LookingAway = 4,
    Activity_Count = 5
};

enum Appearance : int {
    Appearance_WearingGlasses = 0,
    Appearance_Count = 1
};

enum Expression : int {
    Expression_Neutral = 0,
    Expression_Happy = 1,
    Expression_Count = 2
};

enum FrameCapturedStatus : int {
    FrameCapturedStatus_Unknown = 0,
    FrameCapturedStatus_Queued  = 1,
    FrameCapturedStatus_Dropped = 2
};

enum FrameEdges : DWORD {
    FrameEdge_None   = 0,
    FrameEdge_Right  = 0x1,
    FrameEdge_Left   = 0x2,
    FrameEdge_Top    = 0x4,
    FrameEdge_Bottom = 0x8
};

struct Vector4 { float x, y, z, w; };
struct PointF { float X, Y; };
struct CameraSpacePoint { float X, Y, Z; };
struct DepthSpacePoint { float X, Y; };
struct ColorSpacePoint { float X, Y; };
struct CameraIntrinsics {
    float FocalLengthX;
    float FocalLengthY;
    float PrincipalPointX;
    float PrincipalPointY;
    float RadialDistortionSecondOrder;
    float RadialDistortionFourthOrder;
    float RadialDistortionSixthOrder;
};
struct Joint {
    JointType JointType;
    CameraSpacePoint Position;
    TrackingState TrackingState;
};
struct JointOrientation {
    JointType JointType;
    Vector4 Orientation;
};

static_assert(sizeof(Joint) == 20, "Kinect v2 Joint must be 20 bytes");
static_assert(sizeof(JointOrientation) == 20, "Kinect v2 JointOrientation must be 20 bytes");
static_assert(sizeof(Vector4) == 16, "Vector4 must be 16 bytes");
static_assert(sizeof(CameraSpacePoint) == 12, "CameraSpacePoint must be 12 bytes");
static_assert(sizeof(DepthSpacePoint) == 8, "DepthSpacePoint must be 8 bytes");
static_assert(sizeof(ColorSpacePoint) == 8, "ColorSpacePoint must be 8 bytes");

// {3A6DD52E-967F-4982-B3D9-74B9E1A044C9}
struct IIsAvailableChangedEventArgs : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_IsAvailable( BOOLEAN *isAvailable) = 0;
};

// {21F6EFB7-EB6D-48F4-9C08-181A87BF0C98}
struct IFrameDescription : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_Width( int *width) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Height( int *height) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_HorizontalFieldOfView( float *horizontalFieldOfView) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_VerticalFieldOfView( float *verticalFieldOfView) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_DiagonalFieldOfView( float *diagonalFieldOfView) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_LengthInPixels( unsigned int *lengthInPixels) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_BytesPerPixel( unsigned int *bytesPerPixel) = 0;
};

// {24CBAB8E-DF1A-4FA8-827E-C1B27A44A3A1}
struct IFrameCapturedEventArgs : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_FrameType( FrameSourceTypes *frameType) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameStatus( FrameCapturedStatus *frameStatus) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
};

// {DBF802AB-0ADF-485A-A844-CF1C7956D039}
struct IColorCameraSettings : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_ExposureTime( TIMESPAN *exposureTime) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameInterval( TIMESPAN *frameInterval) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Gain( float *gain) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Gamma( float *gamma) = 0;
};

// {39D05803-8803-4E86-AD9F-13F6954E4ACA}
struct IColorFrame : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_RawColorImageFormat( ColorImageFormat *rawColorImageFormat) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameDescription( IFrameDescription **rawFrameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE CopyRawFrameDataToArray( UINT capacity, BYTE *frameData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AccessRawUnderlyingBuffer( UINT *capacity, _Outptr_result_buffer_(*capacity) BYTE **buffer) = 0;
    virtual HRESULT STDMETHODCALLTYPE CopyConvertedFrameDataToArray( UINT capacity, BYTE *frameData, ColorImageFormat colorFormat) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateFrameDescription( ColorImageFormat format, IFrameDescription **frameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ColorCameraSettings( IColorCameraSettings **colorCameraSettings) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ColorFrameSource( IColorFrameSource **colorFrameSource) = 0;
};

// {5CC49E38-9BBD-48BE-A770-FD30EA405247}
struct IColorFrameReference : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE AcquireFrame( IColorFrame **colorFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
};

// {82A2E32F-4AE5-4614-88BB-DCC5AE0CEAED}
struct IColorFrameArrivedEventArgs : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_FrameReference( IColorFrameReference **colorFrameReference) = 0;
};

// {9BEA498C-C59C-4653-AAF9-D884BAB7C35B}
struct IColorFrameReader : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameArrived( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData( WAITABLE_HANDLE waitableHandle, IColorFrameArrivedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AcquireLatestFrame( IColorFrame **colorFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsPaused( BOOLEAN *isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsPaused( BOOLEAN isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ColorFrameSource( IColorFrameSource **colorFrameSource) = 0;
};

// {57621D82-D8EE-4783-B412-F7E019C96CFD}
struct IColorFrameSource : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData( WAITABLE_HANDLE waitableHandle, IFrameCapturedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsActive( BOOLEAN *isActive) = 0;
    virtual HRESULT STDMETHODCALLTYPE OpenReader( IColorFrameReader **reader) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateFrameDescription( ColorImageFormat format, IFrameDescription **frameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameDescription( IFrameDescription **rawFrameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_KinectSensor( IKinectSensor **sensor) = 0;
};

// {D8600853-8835-44F9-84A7-E617CDD7DFDD}
struct IDepthFrame : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CopyFrameDataToArray( UINT capacity, UINT16 *frameData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AccessUnderlyingBuffer( UINT *capacity, _Outptr_result_buffer_(*capacity) UINT16 **buffer) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameDescription( IFrameDescription **frameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_DepthFrameSource( IDepthFrameSource **depthFrameSource) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_DepthMinReliableDistance( USHORT *depthMinReliableDistance) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_DepthMaxReliableDistance( USHORT *depthMaxReliableDistance) = 0;
};

// {20621E5E-ABC9-4EBD-A7EE-4C77EDD0152A}
struct IDepthFrameReference : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE AcquireFrame( IDepthFrame **depthFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
};

// {2B01BCB8-29D7-4726-860C-6DA56664AA81}
struct IDepthFrameArrivedEventArgs : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_FrameReference( IDepthFrameReference **depthFrameReference) = 0;
};

// {81C0C0AB-6E6C-45CB-8625-A5F4D38759A4}
struct IDepthFrameReader : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameArrived( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData( WAITABLE_HANDLE waitableHandle, IDepthFrameArrivedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AcquireLatestFrame( IDepthFrame **depthFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsPaused( BOOLEAN *isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsPaused( BOOLEAN isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_DepthFrameSource( IDepthFrameSource **depthFrameSource) = 0;
};

// {C428D558-5E46-490A-B699-D1DDDAA24150}
struct IDepthFrameSource : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData( WAITABLE_HANDLE waitableHandle, IFrameCapturedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsActive( BOOLEAN *isActive) = 0;
    virtual HRESULT STDMETHODCALLTYPE OpenReader( IDepthFrameReader **reader) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_DepthMinReliableDistance( UINT16 *depthMinReliableDistance) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_DepthMaxReliableDistance( UINT16 *depthMaxReliableDistance) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameDescription( IFrameDescription **frameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_KinectSensor( IKinectSensor **sensor) = 0;
};

// {2CEA0C07-F90C-44DF-A18C-F4D18075EA6B}
struct IBodyIndexFrame : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CopyFrameDataToArray( UINT capacity, BYTE *frameData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AccessUnderlyingBuffer( UINT *capacity, _Outptr_result_buffer_(*capacity) BYTE **buffer) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameDescription( IFrameDescription **frameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_BodyIndexFrameSource( IBodyIndexFrameSource **bodyIndexFrameSource) = 0;
};

// {D0EA0519-F7E7-4B1E-B3D8-03B3C002795F}
struct IBodyIndexFrameReference : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE AcquireFrame( IBodyIndexFrame **bodyIndexFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
};

// {10B7E92E-B4F2-4A36-A459-06B2A4B249DF}
struct IBodyIndexFrameArrivedEventArgs : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_FrameReference( IBodyIndexFrameReference **bodyIndexFrameReference) = 0;
};

// {E9724AA1-EBFA-48F8-9044-E0BE33383B8B}
struct IBodyIndexFrameReader : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameArrived( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData( WAITABLE_HANDLE waitableHandle, IBodyIndexFrameArrivedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AcquireLatestFrame( IBodyIndexFrame **bodyIndexFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsPaused( BOOLEAN *isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsPaused( BOOLEAN isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_BodyIndexFrameSource( IBodyIndexFrameSource **bodyIndexFrameSource) = 0;
};

// {010F2A40-DC58-44A5-8E57-329A583FEC08}
struct IBodyIndexFrameSource : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData( WAITABLE_HANDLE waitableHandle, IFrameCapturedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsActive( BOOLEAN *isActive) = 0;
    virtual HRESULT STDMETHODCALLTYPE OpenReader( IBodyIndexFrameReader **reader) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameDescription( IFrameDescription **frameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_KinectSensor( IKinectSensor **sensor) = 0;
};

// {46AEF731-98B0-4D18-827B-933758678F4A}
struct IBody : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE GetJoints( _Pre_equal_to_(JointType_Count) UINT capacity, Joint *joints) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetJointOrientations( _Pre_equal_to_(JointType_Count) UINT capacity, JointOrientation *jointOrientations) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Engaged( DetectionResult *detectionResult) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetExpressionDetectionResults( _Pre_equal_to_(Expression_Count) UINT capacity, DetectionResult *detectionResults) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetActivityDetectionResults( _Pre_equal_to_(Activity_Count) UINT capacity, DetectionResult *detectionResults) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetAppearanceDetectionResults( _Pre_equal_to_(Appearance_Count) UINT capacity, DetectionResult *detectionResults) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_HandLeftState( HandState *handState) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_HandLeftConfidence( TrackingConfidence *confidence) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_HandRightState( HandState *handState) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_HandRightConfidence( TrackingConfidence *confidence) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ClippedEdges( DWORD *clippedEdges) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_TrackingId( UINT64 *trackingId) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsTracked( BOOLEAN *tracked) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsRestricted( BOOLEAN *isRestricted) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Lean( PointF *amount) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_LeanTrackingState( TrackingState *trackingState) = 0;
};

// {52884F1F-94D7-4B57-BF87-9226950980D5}
struct IBodyFrame : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE GetAndRefreshBodyData( UINT capacity, IBody **bodies) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FloorClipPlane( Vector4 *floorClipPlane) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_BodyFrameSource( IBodyFrameSource **bodyFrameSource) = 0;
};

// {C3A1733C-5F84-443B-9659-2F2BE250C97D}
struct IBodyFrameReference : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE AcquireFrame( IBodyFrame **bodyFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
};

// {BF5CCA0E-00C1-4D48-837F-AB921E6AEE01}
struct IBodyFrameArrivedEventArgs : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_FrameReference( IBodyFrameReference **bodyFrameReference) = 0;
};

// {45532DF5-A63C-418F-A39F-C567936BC051}
struct IBodyFrameReader : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameArrived( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData( WAITABLE_HANDLE waitableHandle, IBodyFrameArrivedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AcquireLatestFrame( IBodyFrame **bodyFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsPaused( BOOLEAN *isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsPaused( BOOLEAN isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_BodyFrameSource( IBodyFrameSource **bodyFrameSource) = 0;
};

// {BB94A78A-458C-4608-AC69-34FEAD1E3BAE}
struct IBodyFrameSource : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData( WAITABLE_HANDLE waitableHandle, IFrameCapturedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsActive( BOOLEAN *isActive) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_BodyCount( INT32 *bodyCount) = 0;
    virtual HRESULT STDMETHODCALLTYPE OpenReader( IBodyFrameReader **reader) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_KinectSensor( IKinectSensor **sensor) = 0;
    virtual HRESULT STDMETHODCALLTYPE OverrideHandTracking( UINT64 trackingId) = 0;
    virtual HRESULT STDMETHODCALLTYPE OverrideAndReplaceHandTracking( UINT64 oldTrackingId, UINT64 newTrackingId) = 0;
};

// {EA83823C-7613-4F29-BD51-4A9678A52C7E}
struct IInfraredFrame : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CopyFrameDataToArray( UINT capacity, UINT16 *frameData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AccessUnderlyingBuffer( UINT *capacity, _Outptr_result_buffer_(*capacity) UINT16 **buffer) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameDescription( IFrameDescription **frameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_InfraredFrameSource( IInfraredFrameSource **infraredFrameSource) = 0;
};

// {60183D5B-DED5-4D5C-AE59-64C7724FE5FE}
struct IInfraredFrameReference : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE AcquireFrame( IInfraredFrame **infraredFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
};

// {7E17F78E-D9D1-4448-90C2-4E50EC4ECEE9}
struct IInfraredFrameArrivedEventArgs : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_FrameReference( IInfraredFrameReference **infraredFrameReference) = 0;
};

// {059A049D-A0AC-481E-B342-483EE94A028B}
struct IInfraredFrameReader : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameArrived( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData( WAITABLE_HANDLE waitableHandle, IInfraredFrameArrivedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AcquireLatestFrame( IInfraredFrame **infraredFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsPaused( BOOLEAN *isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsPaused( BOOLEAN isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_InfraredFrameSource( IInfraredFrameSource **infraredFrameSource) = 0;
};

// {4C299EC6-CA45-4AFF-87AD-DF5762C49BE7}
struct IInfraredFrameSource : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData( WAITABLE_HANDLE waitableHandle, IFrameCapturedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsActive( BOOLEAN *isActive) = 0;
    virtual HRESULT STDMETHODCALLTYPE OpenReader( IInfraredFrameReader **reader) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameDescription( IFrameDescription **frameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_KinectSensor( IKinectSensor **sensor) = 0;
};

// {D1199394-9A42-4577-BE12-90A38B72282C}
struct ILongExposureInfraredFrame : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CopyFrameDataToArray( UINT capacity, UINT16 *frameData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AccessUnderlyingBuffer( UINT *capacity, _Outptr_result_buffer_(*capacity) UINT16 **buffer) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameDescription( IFrameDescription **frameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_LongExposureInfraredFrameSource( ILongExposureInfraredFrameSource **longExposureInfraredFrameSource) = 0;
};

// {10043A3E-0DAA-409C-9944-A6FC66C85AF7}
struct ILongExposureInfraredFrameReference : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE AcquireFrame( ILongExposureInfraredFrame **longExposureInfraredFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
};

// {D73D4B5E-E329-4F04-894C-0C97482690D4}
struct ILongExposureInfraredFrameArrivedEventArgs : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_FrameReference( ILongExposureInfraredFrameReference **longExposureInfraredFrameReference) = 0;
};

// {2AF23594-0115-417B-859F-A0E3FFB690D2}
struct ILongExposureInfraredFrameReader : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameArrived( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameArrived( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameArrivedEventData( WAITABLE_HANDLE waitableHandle, ILongExposureInfraredFrameArrivedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AcquireLatestFrame( ILongExposureInfraredFrame **longExposureInfraredFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsPaused( BOOLEAN *isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsPaused( BOOLEAN isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_LongExposureInfraredFrameSource( ILongExposureInfraredFrameSource **LongExposureInfraredFrameSource) = 0;
};

// {D7150EDA-EDA2-4673-B4F8-E3C76D1F402B}
struct ILongExposureInfraredFrameSource : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData( WAITABLE_HANDLE waitableHandle, IFrameCapturedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsActive( BOOLEAN *isActive) = 0;
    virtual HRESULT STDMETHODCALLTYPE OpenReader( ILongExposureInfraredFrameReader **reader) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameDescription( IFrameDescription **frameDescription) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_KinectSensor( IKinectSensor **sensor) = 0;
};

// {07AADCC8-EC4A-42F8-90A9-C72ECF0A1D06}
struct IAudioBeamFrame : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_AudioSource( IAudioSource **audioSource) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Duration( TIMESPAN *duration) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_AudioBeam( IAudioBeam **audioBeam) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_SubFrameCount( UINT32 *pSubFrameCount) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetSubFrame( UINT32 subFrameIndex, IAudioBeamSubFrame **audioBeamSubFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTimeStart( TIMESPAN *relativeTime) = 0;
};

// {1BD29D0E-6304-4AFB-9C85-77CFE3DC4FCE}
struct IAudioBeamFrameReference : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE AcquireBeamFrames( IAudioBeamFrameList **audioBeamFrameList) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_RelativeTime( TIMESPAN *relativeTime) = 0;
};

// {52D1D743-AED1-4E61-8AF8-19EF287A662C}
struct IAudioSource : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeFrameCaptured( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeFrameCaptured( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetFrameCapturedEventData( WAITABLE_HANDLE waitableHandle, IFrameCapturedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_KinectSensor( IKinectSensor **sensor) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsActive( BOOLEAN *isActive) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_SubFrameLengthInBytes( UINT *length) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_SubFrameDuration( TIMESPAN *duration) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_MaxSubFrameCount( UINT *count) = 0;
    virtual HRESULT STDMETHODCALLTYPE OpenReader( IAudioBeamFrameReader **reader) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_AudioBeams( IAudioBeamList **audioBeamList) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_AudioCalibrationState( KinectAudioCalibrationState *audioCalibrationState) = 0;
};

// {29A63AFB-76CE-4359-895A-997F1E094D1C}
struct IMultiSourceFrame : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_ColorFrameReference( IColorFrameReference **colorFrameReference) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_DepthFrameReference( IDepthFrameReference **depthFrameReference) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_BodyFrameReference( IBodyFrameReference **bodyFrameReference) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_BodyIndexFrameReference( IBodyIndexFrameReference **bodyIndexFrameReference) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_InfraredFrameReference( IInfraredFrameReference **infraredFrameReference) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_LongExposureInfraredFrameReference( ILongExposureInfraredFrameReference **longExposureInfraredFrameReference) = 0;
};

// {DD70E845-E283-4DD1-8DAF-FC259AC5F9E3}
struct IMultiSourceFrameReference : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE AcquireFrame( IMultiSourceFrame **frame) = 0;
};

// {3532F40B-D908-451D-BBF4-6CA73B782558}
struct IMultiSourceFrameArrivedEventArgs : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_FrameReference( IMultiSourceFrameReference **frames) = 0;
};

// {C0F6432B-9FFE-4AB3-A683-F37C72BBB158}
struct IMultiSourceFrameReader : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeMultiSourceFrameArrived( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeMultiSourceFrameArrived( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetMultiSourceFrameArrivedEventData( WAITABLE_HANDLE waitableHandle, IMultiSourceFrameArrivedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE AcquireLatestFrame( IMultiSourceFrame **multiSourceFrame) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_FrameSourceTypes( DWORD *enabledFrameSourceTypes) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsPaused( BOOLEAN *isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsPaused( BOOLEAN isPaused) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_KinectSensor( IKinectSensor **sensor) = 0;
};

// {E9A2A0BF-13BD-4A53-A157-91FC8BB41F85}
struct ICoordinateMappingChangedEventArgs : public IUnknown {
};

// {8784DF2D-16B0-481C-A11E-55E70BF25018}
struct ICoordinateMapper : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeCoordinateMappingChanged( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeCoordinateMappingChanged( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetCoordinateMappingChangedEventData( WAITABLE_HANDLE waitableHandle, ICoordinateMappingChangedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapCameraPointToDepthSpace( CameraSpacePoint cameraPoint, DepthSpacePoint *depthPoint) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapCameraPointToColorSpace( CameraSpacePoint cameraPoint, ColorSpacePoint *colorPoint) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapDepthPointToCameraSpace( DepthSpacePoint depthPoint, UINT16 depth, CameraSpacePoint *cameraPoint) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapDepthPointToColorSpace( DepthSpacePoint depthPoint, UINT16 depth, ColorSpacePoint *colorPoint) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapCameraPointsToDepthSpace( UINT cameraPointCount, const CameraSpacePoint *cameraPoints, UINT depthPointCount, DepthSpacePoint *depthPoints) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapCameraPointsToColorSpace( UINT cameraPointCount, const CameraSpacePoint *cameraPoints, UINT colorPointCount, ColorSpacePoint *colorPoints) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapDepthPointsToCameraSpace( UINT depthPointCount, const DepthSpacePoint *depthPoints, UINT depthCount, const UINT16 *depths, UINT cameraPointCount, CameraSpacePoint *cameraPoints) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapDepthPointsToColorSpace( UINT depthPointCount, const DepthSpacePoint *depthPoints, UINT depthCount, const UINT16 *depths, UINT colorPointCount, ColorSpacePoint *colorPoints) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapDepthFrameToCameraSpace( UINT depthPointCount, const UINT16 *depthFrameData, UINT cameraPointCount, CameraSpacePoint *cameraSpacePoints) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapDepthFrameToColorSpace( UINT depthPointCount, const UINT16 *depthFrameData, UINT colorPointCount, ColorSpacePoint *colorSpacePoints) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapColorFrameToDepthSpace( UINT depthDataPointCount, const UINT16 *depthFrameData, UINT depthPointCount, DepthSpacePoint *depthSpacePoints) = 0;
    virtual HRESULT STDMETHODCALLTYPE MapColorFrameToCameraSpace( UINT depthDataPointCount, const UINT16 *depthFrameData, UINT cameraPointCount, CameraSpacePoint *cameraSpacePoints) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetDepthFrameToCameraSpaceTable( UINT32 *tableEntryCount, _Outptr_result_buffer_(*tableEntryCount) PointF **tableEntries) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetDepthCameraIntrinsics( CameraIntrinsics *cameraIntrinsics) = 0;
};

// {3C6EBA94-0DE1-4360-B6D4-653A10794C8B}
struct IKinectSensor : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SubscribeIsAvailableChanged( WAITABLE_HANDLE *waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnsubscribeIsAvailableChanged( WAITABLE_HANDLE waitableHandle) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetIsAvailableChangedEventData( WAITABLE_HANDLE waitableHandle, IIsAvailableChangedEventArgs **eventData) = 0;
    virtual HRESULT STDMETHODCALLTYPE Open( void) = 0;
    virtual HRESULT STDMETHODCALLTYPE Close( void) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsOpen( BOOLEAN *isOpen) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsAvailable( BOOLEAN *isAvailable) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ColorFrameSource( IColorFrameSource **colorFrameSource) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_DepthFrameSource( IDepthFrameSource **depthFrameSource) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_BodyFrameSource( IBodyFrameSource **bodyFrameSource) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_BodyIndexFrameSource( IBodyIndexFrameSource **bodyIndexFrameSource) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_InfraredFrameSource( IInfraredFrameSource **infraredFrameSource) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_LongExposureInfraredFrameSource( ILongExposureInfraredFrameSource **longExposureInfraredFrameSource) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_AudioSource( IAudioSource **audioSource) = 0;
    virtual HRESULT STDMETHODCALLTYPE OpenMultiSourceFrameReader( DWORD enabledFrameSourceTypes, IMultiSourceFrameReader **multiSourceFrameReader) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_CoordinateMapper( ICoordinateMapper **coordinateMapper) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_UniqueKinectId( UINT bufferSize, WCHAR *uniqueKinectId) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_KinectCapabilities( DWORD *capabilities) = 0;
};

