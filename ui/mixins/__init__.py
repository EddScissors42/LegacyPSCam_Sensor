"""
Modular UI Mixins for Legacy PSCam Sensor Qt 6 GUI.
Splits window event handlers and live device readouts into focused, cohesive modules
while keeping `LegacySensorQtGUI` (`ui/gui_qt.py`) lean and readable.

Each mixin opens with an annotation-only "host contract": the window attributes it reads
(always present, or optional behind hasattr guards), the state it owns, and a docstring list of
the host methods it calls. The annotations create no class attributes, so the hasattr guards keep
their meaning; tests/test_ui_characterization.py checks the contracts against a real window.
"""
from .device_readout import UIDeviceReadoutMixin
from .camera_handlers import UICameraHandlersMixin
from .phone_handlers import UIPhoneHandlersMixin
from .phone_ctrl_handlers import UIPhoneCtrlHandlersMixin
from .ds4_handlers import UIDS4HandlersMixin
from .tracking_handlers import UITrackingHandlersMixin

__all__ = [
    "UIDeviceReadoutMixin",
    "UICameraHandlersMixin",
    "UIPhoneHandlersMixin",
    "UIPhoneCtrlHandlersMixin",
    "UIDS4HandlersMixin",
    "UITrackingHandlersMixin",
]
