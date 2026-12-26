__version__ = "0.15.3"
STAGE = "Alpha"
VERSION_STRING = f"v{__version__} ({STAGE})"
APP_NAME = "Legacy PSCam Sensor"
WINDOW_TITLE = f"{APP_NAME} {VERSION_STRING}"

# Internal Skalitz Tracking Engine identity & version (single source of truth)
ENGINE_NAME = "Skalitz Tracking Engine"
ENGINE_VERSION = "0.3.0"

__all__ = [
    "__version__",
    "STAGE",
    "VERSION_STRING",
    "APP_NAME",
    "WINDOW_TITLE",
    "ENGINE_NAME",
    "ENGINE_VERSION",
]
