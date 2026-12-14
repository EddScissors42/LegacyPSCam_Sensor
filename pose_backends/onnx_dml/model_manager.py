"""
On-Demand ONNX Model Manager for PlayStation Camera — Reworked.

Downloads and caches RTMPose-m (Halpe-26 SimCC) and YOLOX-tiny (HumanArt) into
`%APPDATA%\\LegacyPSCam_Sensor\\models\\pscam_reworked\\` with atomic `.part` writes,
safe ZIP extraction (Zip-Slip guarded), and structural ONNX validation.
"""
from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from sensor.config_manager import get_models_dir


REWORKED_MODEL_SPECS: Dict[str, Dict[str, object]] = {
    "rtmpose_halpe26": {
        "filename": "rtmpose_m_halpe26.onnx",
        "min_size_bytes": 10_000_000,
        "input_size": (192, 256),  # (W, H)
        "urls": (
            "https://huggingface.co/datasets/DavidPagnon/rtmlib_models/resolve/main/mmpose/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx",
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip",
        ),
    },
    "yolox_tiny": {
        "filename": "yolox_tiny_humanart.onnx",
        "min_size_bytes": 4_000_000,
        "input_size": (416, 416),  # (W, H)
        "urls": (
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
            "https://huggingface.co/datasets/DavidPagnon/rtmlib_models/resolve/main/mmpose/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx",
        ),
    },
}


class PSCamReworkedModelManager:
    """Thread-safe on-demand cache & downloader for PlayStation Camera — Reworked ONNX models."""

    _LOCK = threading.Lock()

    @staticmethod
    def get_cache_dir(portable: Optional[bool] = None) -> Path:
        return get_models_dir(portable=portable) / "pscam_reworked"

    @staticmethod
    def get_model_path(model_key: str, cache_dir: Optional[Path] = None) -> Path:
        spec = REWORKED_MODEL_SPECS[model_key]
        base = Path(cache_dir) if cache_dir is not None else PSCamReworkedModelManager.get_cache_dir()
        return base / str(spec["filename"])

    @staticmethod
    def validate_onnx_file(path: Path, model_key: str) -> bool:
        """Verifies the ONNX file exists, meets minimum size, and looks like a valid protobuf ONNX binary."""
        if not path or not path.is_file():
            return False
        spec = REWORKED_MODEL_SPECS.get(model_key)
        if not spec:
            return False
        try:
            size = path.stat().st_size
            if size < int(spec["min_size_bytes"]):
                return False
            with open(path, "rb") as f:
                head = f.read(64)
            # Reject HTML error pages or ZIP containers accidentally saved as .onnx
            if not head or head.lstrip().startswith(b"<") or head.startswith(b"PK\x03\x04"):
                return False
            return True
        except OSError:
            return False

    @classmethod
    def are_models_cached(cls, cache_dir: Optional[Path] = None) -> bool:
        return all(
            cls.validate_onnx_file(cls.get_model_path(k, cache_dir=cache_dir), k)
            for k in ("rtmpose_halpe26", "yolox_tiny")
        )

    @classmethod
    def get_cached_size_mb(cls, cache_dir: Optional[Path] = None) -> float:
        total = 0
        for k in ("rtmpose_halpe26", "yolox_tiny"):
            p = cls.get_model_path(k, cache_dir=cache_dir)
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total / (1024.0 * 1024.0)

    @classmethod
    def remove_cached_models(cls, cache_dir: Optional[Path] = None) -> int:
        """Deletes all cached PlayStation Camera — Reworked ONNX models and partial files."""
        removed = 0
        with cls._LOCK:
            base = Path(cache_dir) if cache_dir is not None else cls.get_cache_dir()
            for k in ("rtmpose_halpe26", "yolox_tiny"):
                p = cls.get_model_path(k, cache_dir=base)
                for cand in (p, p.with_suffix(".dl.part"), p.with_suffix(".onnx.part")):
                    if cand.is_file():
                        try:
                            cand.unlink()
                            removed += 1
                        except OSError:
                            pass
            try:
                if base.is_dir() and not any(base.iterdir()):
                    base.rmdir()
            except OSError:
                pass
        return removed

    @staticmethod
    def _extract_onnx_from_zip(zip_path: Path, dest_part: Path) -> bool:
        """Extracts the primary `.onnx` entry from an OpenMMLab SDK archive with Zip-Slip guards."""
        if not zipfile.is_zipfile(zip_path):
            return False
        with zipfile.ZipFile(zip_path, "r") as zf:
            onnx_members = [
                info for info in zf.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".onnx")
            ]
            if not onnx_members:
                return False
            # Pick the largest .onnx member (OpenMMLab archives package a single `end2end.onnx`)
            target_info = max(onnx_members, key=lambda i: i.file_size)
            # Zip-Slip hygiene: never trust archive member paths; stream bytes directly to dest_part
            with zf.open(target_info, "r") as src, open(dest_part, "wb") as dst:
                while True:
                    chunk = src.read(131072)
                    if not chunk:
                        break
                    dst.write(chunk)
        return True

    @classmethod
    def ensure_model(
        cls,
        model_key: str,
        *,
        cache_dir: Optional[Path] = None,
        allow_download: bool = True,
        timeout_s: float = 35.0,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> Optional[Path]:
        """Returns a verified local `.onnx` path, downloading on demand if permitted."""
        target = cls.get_model_path(model_key, cache_dir=cache_dir)
        if cls.validate_onnx_file(target, model_key):
            return target
        if not allow_download:
            return None

        spec = REWORKED_MODEL_SPECS[model_key]
        with cls._LOCK:
            if cls.validate_onnx_file(target, model_key):
                return target
            target.parent.mkdir(parents=True, exist_ok=True)
            for url in spec["urls"]:
                dl_tmp = target.with_suffix(".dl.part")
                onnx_tmp = target.with_suffix(".onnx.part")
                try:
                    print(f"[PSCAM-REWORKED] Downloading '{target.name}' from {url} ...")
                    req = urllib.request.Request(
                        str(url),
                        headers={"User-Agent": "LegacyPSCamSensor/0.14"},
                    )
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        total = int(resp.headers.get("Content-Length") or 0)
                        downloaded = 0
                        with open(dl_tmp, "wb") as out:
                            while True:
                                chunk = resp.read(131072)
                                if not chunk:
                                    break
                                out.write(chunk)
                                downloaded += len(chunk)
                                if progress_cb is not None:
                                    try:
                                        progress_cb(model_key, downloaded, total)
                                    except Exception:
                                        pass
                    if str(url).lower().endswith(".zip") or zipfile.is_zipfile(dl_tmp):
                        ok_ext = cls._extract_onnx_from_zip(dl_tmp, onnx_tmp)
                        try:
                            dl_tmp.unlink(missing_ok=True)
                        except OSError:
                            pass
                        if not ok_ext:
                            onnx_tmp.unlink(missing_ok=True)
                            continue
                    else:
                        os.replace(dl_tmp, onnx_tmp)

                    if cls.validate_onnx_file(onnx_tmp, model_key):
                        os.replace(onnx_tmp, target)
                        sha = cls.compute_sha256(target)[:12]
                        mb = target.stat().st_size / (1024.0 * 1024.0)
                        print(f"[PSCAM-REWORKED] Cached '{target.name}' ({mb:.1f} MB, sha256={sha}...).")
                        return target
                    print(f"[PSCAM-REWORKED] Downloaded file for '{target.name}' failed ONNX validation; discarding.")
                    onnx_tmp.unlink(missing_ok=True)
                except Exception as exc:
                    print(f"[PSCAM-REWORKED] Download failed from {url}: {exc}")
                    for tmp in (dl_tmp, onnx_tmp):
                        try:
                            tmp.unlink(missing_ok=True)
                        except OSError:
                            pass
        return None

    @classmethod
    def ensure_all_models(
        cls,
        *,
        cache_dir: Optional[Path] = None,
        allow_download: bool = True,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> Tuple[Optional[Path], Optional[Path]]:
        """Ensures both RTMPose-m Halpe-26 and YOLOX-tiny ONNX models are present locally."""
        pose_path = cls.ensure_model(
            "rtmpose_halpe26",
            cache_dir=cache_dir,
            allow_download=allow_download,
            progress_cb=progress_cb,
        )
        det_path = cls.ensure_model(
            "yolox_tiny",
            cache_dir=cache_dir,
            allow_download=allow_download,
            progress_cb=progress_cb,
        )
        return pose_path, det_path

    @staticmethod
    def compute_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(131072)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest().lower()


__all__ = ["REWORKED_MODEL_SPECS", "PSCamReworkedModelManager"]
