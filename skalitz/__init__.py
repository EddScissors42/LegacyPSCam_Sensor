"""
Skalitz Tracking Engine — Standalone, Backend-Agnostic Motion Tracking Package.

Zero imports of MediaPipe, PySide6/Qt, or Win32/ctypes.windll anywhere in this package.
All heavy submodules are lazily imported via PEP 562 `__getattr__` for fast startup.
"""
from __future__ import annotations

import importlib

try:
    from version import ENGINE_NAME, ENGINE_VERSION
except ImportError:
    ENGINE_NAME = "Skalitz Tracking Engine"
    ENGINE_VERSION = "0.1.1"

_LAZY_EXPORTS = {
    # Contracts & logging
    "RawPoseDetection": (".types", "RawPoseDetection"),
    "PoseBackend": (".types", "PoseBackend"),
    "PoseBackendFactory": (".types", "PoseBackendFactory"),
    "CropPoseBackend": (".types", "CropPoseBackend"),
    "PipelinedCropBackend": (".types", "PipelinedCropBackend"),
    "RelayPoseBackend": (".types", "RelayPoseBackend"),
    "SecondPlayerProbeBackend": (".types", "SecondPlayerProbeBackend"),
    "LowFpsTrackingBackend": (".types", "LowFpsTrackingBackend"),
    "set_logger_sink": (".logging_bridge", "set_logger_sink"),
    # Engine
    "SkalitzTracker": (".engine.tracker", "SkalitzTracker"),
    "PoseTracker": (".engine.tracker", "PoseTracker"),
    "PlayerFrame": (".engine.player_slot", "PlayerFrame"),
    "MultiPoseFrame": (".engine.player_slot", "MultiPoseFrame"),
    "PlayerSlotState": (".engine.player_slot", "PlayerSlotState"),
    "compose_player_index_mask": (".engine.player_slot", "compose_player_index_mask"),
    "AsyncPoseWorker": (".engine.async_pipeline", "AsyncPoseWorker"),
    "AsyncBridgeImageWorker": (".engine.async_pipeline", "AsyncBridgeImageWorker"),
    "AsyncGPUCameraWorker": (".engine.async_pipeline", "AsyncGPUCameraWorker"),
    "compute_optimal_opencv_threads": (".engine.async_pipeline", "compute_optimal_opencv_threads"),
    "GPUAccelerator": (".engine.gpu_accelerator", "GPUAccelerator"),
    "GPUPoseBackend": (".engine.gpu_accelerator", "GPUPoseBackend"),
    "get_gpu_accelerator": (".engine.gpu_accelerator", "get_gpu_accelerator"),
    # Kinematics
    "HandAnchorFilter": (".kinematics.pose_filters", "HandAnchorFilter"),
    "AdaptiveSmoother": (".kinematics.pose_filters", "AdaptiveSmoother"),
    "UnifiedSkeletonEstimator": (".kinematics.skeleton_estimator", "UnifiedSkeletonEstimator"),
    "LimbEnergyScaler": (".kinematics.energy_scale", "LimbEnergyScaler"),
    "ArticulationEnergyMeter": (".kinematics.energy_meter", "ArticulationEnergyMeter"),
    "EnergyMeterSnapshot": (".kinematics.energy_meter", "EnergyMeterSnapshot"),
    "SmallSpaceAssist": (".kinematics.small_space", "SmallSpaceAssist"),
    "KINECT_CONNECTIONS": (".kinematics.pose_filters", "KINECT_CONNECTIONS"),
    "avg": (".kinematics.pose_filters", "avg"),
    "lerp": (".kinematics.pose_filters", "lerp"),
    "SkeletonCalibrator": (".kinematics.calibration", "SkeletonCalibrator"),
    "CameraSpaceXTracker": (".kinematics.calibration", "CameraSpaceXTracker"),
    "CameraSpaceYTracker": (".kinematics.calibration", "CameraSpaceYTracker"),
    "apply_camera_space_translation": (".kinematics.calibration", "apply_camera_space_translation"),
    "apply_camera_space_y_translation": (".kinematics.calibration", "apply_camera_space_y_translation"),
    "apply_slot_snap": (".kinematics.calibration", "apply_slot_snap"),
    "SessionBodyCache": (".kinematics.body_cache", "SessionBodyCache"),
    "WristOpticalFlowTracker": (".kinematics.arm_surgery", "WristOpticalFlowTracker"),
    "ArmTwoBoneIKSolver": (".kinematics.arm_surgery", "ArmTwoBoneIKSolver"),
    # Vision
    "build_body_mask": (".vision.body_mask", "build_body_mask"),
    "extract_joints_2d": (".vision.body_mask", "extract_joints_2d"),
    "StereoCalibrator": (".vision.stereo_matcher", "StereoCalibrator"),
    "StereoDepthEngine": (".vision.stereo_matcher", "StereoDepthEngine"),
    "STEREO_MODE_DISABLED": (".vision.stereo_matcher", "STEREO_MODE_DISABLED"),
    "STEREO_MODE_SPARSE_METRIC": (".vision.stereo_matcher", "STEREO_MODE_SPARSE_METRIC"),
    "STEREO_MODE_FULL_DEPTH": (".vision.stereo_matcher", "STEREO_MODE_FULL_DEPTH"),
    "InertialCoastingFilter": (".vision.person_lock", "InertialCoastingFilter"),
    "DancerIdentityLock": (".vision.person_lock", "DancerIdentityLock"),
    "PersonLockController": (".vision.person_lock", "PersonLockController"),
    "AppearanceSignature": (".vision.player_reid", "AppearanceSignature"),
    "LongTermIdentityProfile": (".vision.player_reid", "LongTermIdentityProfile"),
    "MultiPlayerAssociator": (".vision.player_reid", "MultiPlayerAssociator"),
    "StaticBackgroundRejector": (".vision.player_reid", "StaticBackgroundRejector"),
    "suppress_duplicate_poses": (".vision.player_reid", "suppress_duplicate_poses"),
    "is_plausible_human_dancer": (".vision.player_reid", "is_plausible_human_dancer"),
    "explain_plausibility_rejection": (".vision.player_reid", "explain_plausibility_rejection"),
    "ArmRaiseGestureDetector": (".vision.gesture_detector", "ArmRaiseGestureDetector"),
    "check_arm_raised": (".vision.gesture_detector", "check_arm_raised"),
    # Overlay
    "TrackingOverlay": (".overlay", "TrackingOverlay"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals().keys()) | set(_LAZY_EXPORTS.keys()))


__all__ = ["ENGINE_NAME", "ENGINE_VERSION", *_LAZY_EXPORTS.keys()]
