"""
Model files for the experimental RTMPose backend.

Two ONNX files from the OpenMMLab model zoo (Apache-2.0), downloaded on first use into
`<data folder>/models/rtmpose/` and checked against pinned SHA-256 hashes. They are never bundled:
users who keep MediaPipe never download them.

- YOLOX-tiny (Human-Art): finds people when nobody is being followed yet.
- RTMPose-s Halpe26 (256x192): 26 body keypoints, feet included, for each person box.
"""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

_BASE_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
_ALLOWED_PREFIX = _BASE_URL
_MAX_ZIP_BYTES = 80 * 1024 * 1024

# YOLOX detector: decoded boxes (1, N, 4) and per-class scores (1, N, 80), before its built-in NMS
DETECTOR_OUTPUTS = (("1189", [1, "N", 4]), ("1191", [1, "N", 80]))


@dataclass(frozen=True)
class RtmModelSpec:
    key: str
    file_name: str          # name inside <models>/rtmpose/
    zip_name: str
    zip_sha256: str
    onnx_sha256: str        # of the file as stored (after the graph cut, for the detector)
    size_mb: int
    source_onnx_sha256: str = ""   # of end2end.onnx in the archive, when it is cut before storing

    @property
    def url(self) -> str:
        return _BASE_URL + self.zip_name


MODELS: Dict[str, RtmModelSpec] = {
    "detector": RtmModelSpec(
        key="detector",
        file_name="yolox_tiny_humanart.onnx",
        zip_name="yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
        zip_sha256="36e09ca555916253fa1b5d51bec01e48e98e1f0af966c51ce3e844d8c8fc4cfc",
        onnx_sha256="e840deaea43dce5e59bc838f659e47949ab413d5a4f5b6a70ca372ddd1de8c1f",
        size_mb=19,
        source_onnx_sha256="ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250",
    ),
    "pose": RtmModelSpec(
        key="pose",
        file_name="rtmpose_s_halpe26_256x192.onnx",
        zip_name="rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.zip",
        zip_sha256="0b3d2545ab048c403c3824af8320f0842c52570f5bc1b6745087749f4fef3a28",
        onnx_sha256="85c5d669aa0b0c7969799ea9e0620d3b8c1d3c2b6878243e98a1ef8351457986",
        size_mb=21,
    ),
}


def get_rtmpose_dir() -> Path:
    from pose_backends.mediapipe.model_manager import get_models_dir

    d = Path(get_models_dir()) / "rtmpose"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path(key: str, models_dir: Optional[Path] = None) -> Path:
    return (models_dir or get_rtmpose_dir()) / MODELS[key].file_name


def is_model_valid(key: str, models_dir: Optional[Path] = None) -> bool:
    p = model_path(key, models_dir)
    return p.is_file() and _sha256_file(p) == MODELS[key].onnx_sha256


def models_ready(models_dir: Optional[Path] = None) -> bool:
    """True when both ONNX files are present and match their pinned hashes."""
    return all(is_model_valid(k, models_dir) for k in MODELS)


def _fetch(url: str, progress: Optional[Callable[[int, int], None]], timeout_s: float) -> bytes:
    if not url.startswith(_ALLOWED_PREFIX):
        raise ValueError(f"refusing to download from {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "LegacyPSCam-Sensor"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        if not str(resp.geturl()).startswith(_ALLOWED_PREFIX):
            raise ValueError("unexpected redirect while downloading the RTMPose models")
        total = int(resp.headers.get("Content-Length") or 0)
        if total > _MAX_ZIP_BYTES:
            raise ValueError("model archive is larger than expected")
        buf = io.BytesIO()
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            buf.write(chunk)
            if buf.tell() > _MAX_ZIP_BYTES:
                raise ValueError("model archive is larger than expected")
            if progress is not None:
                progress(buf.tell(), total)
        return buf.getvalue()


def download_models(
    progress: Optional[Callable[[str, int, int], None]] = None,
    models_dir: Optional[Path] = None,
    timeout_s: float = 30.0,
) -> Path:
    """
    Downloads and verifies the missing model files. Blocking: call it from a worker thread.
    Only the single `end2end.onnx` member is read from each archive (nothing else is extracted).
    Raises on any network, hash or archive error; a partial file is never left behind.
    """
    out_dir = models_dir or get_rtmpose_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, spec in MODELS.items():
        if is_model_valid(key, out_dir):
            continue
        data = _fetch(spec.url, (lambda d, t, k=key: progress(k, d, t)) if progress else None, timeout_s)
        if _sha256_bytes(data) != spec.zip_sha256:
            raise ValueError(f"{spec.zip_name}: checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            members = [n for n in zf.namelist() if n.endswith("/end2end.onnx") or n == "end2end.onnx"]
            if len(members) != 1:
                raise ValueError(f"{spec.zip_name}: expected one end2end.onnx")
            onnx = zf.read(members[0])
        if spec.source_onnx_sha256:
            if _sha256_bytes(onnx) != spec.source_onnx_sha256:
                raise ValueError(f"{spec.zip_name}: checksum mismatch")
            from pose_backends.rtmpose.onnx_graph import cut_graph

            onnx = cut_graph(onnx, DETECTOR_OUTPUTS)[0]
        if _sha256_bytes(onnx) != spec.onnx_sha256:
            raise ValueError(f"{spec.file_name}: checksum mismatch")
        tmp = out_dir / (spec.file_name + ".part")
        tmp.write_bytes(onnx)
        tmp.replace(out_dir / spec.file_name)
    return out_dir


__all__ = ["MODELS", "RtmModelSpec", "download_models", "get_rtmpose_dir", "is_model_valid", "model_path", "models_ready"]
