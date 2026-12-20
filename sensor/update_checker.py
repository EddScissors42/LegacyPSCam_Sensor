"""
Lightweight GitHub Releases Update Checker for Legacy PSCam Sensor.
Uses only Python standard library modules (`urllib.request`, `json`, `re`) with strict
URL validation, short network timeouts, and silent offline fallback.
Checks only stable GitHub Releases (`/releases/latest`, ignoring drafts and pre-releases).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Optional, Tuple
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

GITHUB_REPO = "EddScissors42/LegacyPSCam_Sensor"
GITHUB_LATEST_RELEASE_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
ALLOWED_RELEASE_URL_PREFIX = f"https://github.com/{GITHUB_REPO}/"
ALLOWED_DOWNLOAD_URL_PREFIX = f"https://github.com/{GITHUB_REPO}/releases/download/"
_SAFE_TAG_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_ALLOWED_REDIRECT_HOSTS = frozenset(
    (
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "codeload.github.com",
    )
)

ASSET_ONEFILE_EXE = "LegacyPSCam.exe"
ASSET_PORTABLE_ZIP = "LegacyPSCam-Portable-Windows.zip"
ASSET_CHECKSUMS = "SHA256SUMS.txt"

_VERSION_NUM_RE = re.compile(r"(\d+(?:\.\d+)*)")


@dataclass(frozen=True)
class UpdateInfo:
    """Represents a verified stable GitHub release check result (Stable/Latest only)."""

    available: bool
    latest_version: str
    tag_name: str
    release_url: str
    release_name: str = ""
    release_notes: str = ""
    exe_asset_url: str = ""
    exe_asset_size: int = 0
    portable_zip_url: str = ""
    portable_zip_size: int = 0
    checksums_url: str = ""


def parse_version_tuple(raw_version: str) -> Tuple[int, ...]:
    """
    Extracts a numeric semantic version tuple from strings such as:
    'v0.12.1', '0.13.0', 'v1.2.3 (Alpha)', '0.12.1-rc1'.
    Returns an empty tuple if no numeric version segment is found.
    """
    if not raw_version:
        return ()
    m = _VERSION_NUM_RE.search(str(raw_version).strip())
    if not m:
        return ()
    return tuple(int(part) for part in m.group(1).split("."))


def is_newer_version(remote_tag: str, current_version: str) -> bool:
    """
    Returns True iff `remote_tag` represents a strictly newer numeric version than `current_version`.
    Pads shorter tuples with trailing zeros so '0.12' == '0.12.0' and '0.12.1' > '0.12'.
    """
    remote_t = parse_version_tuple(remote_tag)
    current_t = parse_version_tuple(current_version)
    if not remote_t or not current_t:
        return False
    max_len = max(len(remote_t), len(current_t))
    remote_pad = remote_t + (0,) * (max_len - len(remote_t))
    current_pad = current_t + (0,) * (max_len - len(current_t))
    return remote_pad > current_pad


def _validate_https_url_prefix(url: str, expected_host: str, required_path_prefix: str) -> bool:
    if not url or not isinstance(url, str):
        return False
    raw = url.strip()
    if any(ch in raw for ch in ("\r", "\n", "\x00", "\\")):
        return False
    parsed = urlsplit(raw)
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username or parsed.password:
        return False
    if (parsed.hostname or "").lower() != expected_host.lower():
        return False
    if parsed.port not in (None, 443):
        return False
    path = parsed.path or ""
    if ".." in path.split("/"):
        return False
    return path.startswith(required_path_prefix)


def is_allowed_release_url(url: str) -> bool:
    """Validates that a release URL points strictly to the official project GitHub repository over HTTPS."""
    return _validate_https_url_prefix(url, "github.com", f"/{GITHUB_REPO}/")


def is_allowed_download_url(url: str) -> bool:
    """Validates that a release asset URL points strictly to the official project GitHub downloads over HTTPS."""
    return _validate_https_url_prefix(url, "github.com", f"/{GITHUB_REPO}/releases/download/")


def is_allowed_redirect_url(url: str) -> bool:
    """Validates 30x redirect targets during update downloads (HTTPS only, official GitHub CDN hosts)."""
    if not url or not isinstance(url, str):
        return False
    raw = url.strip()
    if any(ch in raw for ch in ("\r", "\n", "\x00", "\\")):
        return False
    parsed = urlsplit(raw)
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username or parsed.password:
        return False
    if parsed.port not in (None, 443):
        return False
    return (parsed.hostname or "").lower() in _ALLOWED_REDIRECT_HOSTS


def parse_latest_release_payload(
    payload: Any,
    current_version: str,
) -> Optional[UpdateInfo]:
    """
    Parses a GitHub `/releases/latest` JSON object, strictly accepting ONLY stable releases
    (rejecting drafts, pre-releases, malformed tags, and untrusted URLs).
    Extracts verified download URLs for LegacyPSCam.exe, LegacyPSCam-Portable-Windows.zip,
    and SHA256SUMS.txt when present.
    """
    if not isinstance(payload, dict):
        return None
    if payload.get("draft") or payload.get("prerelease"):
        return None

    tag_name = str(payload.get("tag_name") or "").strip()
    html_url = str(payload.get("html_url") or "").strip()
    release_name = str(payload.get("name") or tag_name).strip()
    release_notes = str(payload.get("body") or "").strip()
    if not tag_name or not is_allowed_release_url(html_url):
        return None
    # The tag ends up in file names and in the updater's PowerShell script: allow plain tag characters only
    if not _SAFE_TAG_RE.fullmatch(tag_name):
        return None

    remote_tuple = parse_version_tuple(tag_name)
    if not remote_tuple:
        return None

    exe_url = ""
    exe_size = 0
    zip_url = ""
    zip_size = 0
    checksums_url = ""

    raw_assets = payload.get("assets")
    if isinstance(raw_assets, list):
        for asset in raw_assets:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get("name") or "").strip()
            dl_url = str(asset.get("browser_download_url") or "").strip()
            try:
                size_b = max(0, int(asset.get("size") or 0))
            except Exception:
                size_b = 0
            if not name or not is_allowed_download_url(dl_url):
                continue
            name_low = name.lower()
            if name_low == ASSET_ONEFILE_EXE.lower():
                exe_url = dl_url
                exe_size = size_b
            elif name_low == ASSET_PORTABLE_ZIP.lower():
                zip_url = dl_url
                zip_size = size_b
            elif name_low == ASSET_CHECKSUMS.lower():
                checksums_url = dl_url

    latest_version = ".".join(str(p) for p in remote_tuple)
    available = is_newer_version(tag_name, current_version)
    return UpdateInfo(
        available=available,
        latest_version=latest_version,
        tag_name=tag_name if tag_name.lower().startswith("v") else f"v{latest_version}",
        release_url=html_url,
        release_name=release_name,
        release_notes=release_notes,
        exe_asset_url=exe_url,
        exe_asset_size=exe_size,
        portable_zip_url=zip_url,
        portable_zip_size=zip_size,
        checksums_url=checksums_url,
    )


def check_latest_release(
    current_version: str,
    timeout_s: float = 4.0,
    api_url: str = GITHUB_LATEST_RELEASE_API_URL,
) -> Optional[UpdateInfo]:
    """
    Queries GitHub Releases (`/releases/latest`) for a newer stable release.
    Returns `UpdateInfo` on valid response, or `None` silently if offline, timed out,
    rate-limited, or if no stable release exists.
    """
    try:
        req = Request(
            api_url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": f"LegacyPSCamSensor/{current_version}",
            },
        )
        with urlopen(req, timeout=max(0.5, float(timeout_s))) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                return None
            raw_bytes = resp.read(256 * 1024)
        payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        return parse_latest_release_payload(payload, current_version)
    except Exception:
        return None
