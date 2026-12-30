"""
Loading window: the first thing the app shows, before cv2, the sensor layer and the menu pages are imported.

A plain white window with the gray camera logo and "Loading..." opens at the size and place of the main window.
When the menu is built, it takes that exact place with the same picture on top, which then fades out.
In the one-file .exe the PyInstaller boot splash draws the same window (packaging/legacy_pscam_sensor.spec) while
the files are unpacked; this one opens right over it. Import nothing heavy here.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

from PySide6.QtCore import QEasingCurve, QPoint, QPointF, QPropertyAnimation, QRect, Qt
from PySide6.QtGui import QColor, QCursor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QGraphicsOpacityEffect, QVBoxLayout, QWidget

from assets import LOADING_IMAGE_PATH

WINDOW_SIZE = (960, 640)
WINDOW_MIN_SIZE = (920, 540)
PICTURE_SCALE = 4        # loading.png pixels per window pixel (tools/generate_splash.py)
FADE_MS = 220


class LoadingView(QWidget):
    """White surface with the gray logo and "Loading..." in the middle (one picture: loading a font takes 0.2 s)."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self._source = QImage(str(LOADING_IMAGE_PATH))
        self._scaled: Optional[QPixmap] = None

    def _picture(self) -> QPixmap:
        dpr = self.devicePixelRatioF()
        if self._scaled is None or self._scaled.devicePixelRatio() != dpr:
            width = max(1, round(self._source.width() * dpr / PICTURE_SCALE))
            image = self._source.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
            self._scaled = QPixmap.fromImage(image)
            self._scaled.setDevicePixelRatio(dpr)
        return self._scaled

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#FFFFFF"))
        if not self._source.isNull():
            picture = self._picture()
            size = picture.deviceIndependentSize()
            p.drawPixmap(QPointF((self.width() - size.width()) / 2.0, (self.height() - size.height()) / 2.0), picture)
        p.end()


class LoadingWindow(QWidget):
    """Shown at once by `launch_app`; `reveal(main_window)` swaps it for the menu."""

    def __init__(self, title: str):
        super().__init__(None)
        self.cancelled = False       # the user closed it before the menu was ready
        self._revealing = False
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setWindowTitle(title)
        self.setMinimumSize(*WINDOW_MIN_SIZE)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(LoadingView(self))
        self.setGeometry(_boot_splash_rect(title) or _centered_rect())

    def open(self) -> None:
        """Shows the window and paints it now: the imports that follow block the event loop."""
        _set_window_animation(self, False)     # opens at once, over the boot splash when there is one
        self.show()
        self.activateWindow()
        QApplication.processEvents()
        self.repaint()
        QApplication.processEvents()

    def closeEvent(self, event):
        if not self._revealing:
            self.cancelled = True
        event.accept()

    def dismiss(self) -> None:
        """Closes it without a menu to show (the app went to the system tray)."""
        self._revealing = True
        self.close()

    def reveal(self, window: QWidget) -> None:
        """Puts `window` in this exact place, still showing the loading picture, and fades it into the menu."""
        self._revealing = True
        cover = LoadingView(window)
        _set_window_animation(window, False)
        if self.isMinimized():
            window.setGeometry(self.normalGeometry())
            cover.setGeometry(window.rect())
            cover.raise_()
            window.showMinimized()
        elif self.isMaximized():
            window.setGeometry(self.normalGeometry())
            cover.setGeometry(QRect(0, 0, self.width(), self.height()))
            cover.raise_()
            window.showMaximized()
        else:
            window.setGeometry(self.geometry())
            cover.setGeometry(window.rect())
            cover.raise_()
            window.show()
        cover.setGeometry(window.rect())
        cover.show()
        QApplication.processEvents()
        self.close()
        _set_window_animation(window, True)

        effect = QGraphicsOpacityEffect(cover)
        cover.setGraphicsEffect(effect)
        cover.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, False)
        cover.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        fade = QPropertyAnimation(effect, b"opacity", cover)
        fade.setDuration(FADE_MS)
        fade.setStartValue(1.0)
        fade.setEndValue(0.0)
        fade.setEasingCurve(QEasingCurve.Type.InOutQuad)
        fade.finished.connect(cover.deleteLater)
        fade.start()


def _centered_rect() -> QRect:
    # The monitor in use (where the mouse is), like Qt's own placement
    screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
    rect = QRect(0, 0, *WINDOW_SIZE)
    if screen is not None:
        area = screen.availableGeometry()
        rect.moveCenter(area.center())
        # On a small screen the title bar and the left side stay reachable
        rect.moveTopLeft(QPoint(max(area.left(), rect.left()), max(area.top() + 32, rect.top())))
    return rect


def _find_boot_splash(user32, title: str):
    from ctypes import wintypes

    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    return user32.FindWindowW("TkTopLevel", title)


def _boot_splash_rect(title: str) -> Optional[QRect]:
    """Where the .exe boot splash is now (the user may have moved it), so this window opens right over it."""
    if sys.platform != "win32" or "_PYI_SPLASH_IPC" not in os.environ:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32")
        user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        hwnd, origin = _find_boot_splash(user32, title), wintypes.POINT(0, 0)
        if not hwnd or not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            return None
        screen = QApplication.primaryScreen()
        dpr = screen.devicePixelRatio()
        found = QRect(round(origin.x / dpr), round(origin.y / dpr), *WINDOW_SIZE)
        return found if screen.geometry().contains(found.center()) else None
    except Exception:
        return None


def hide_boot_splash(title: str) -> None:
    """Hides the .exe boot splash itself: its own close message was once seen not to arrive."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32")
        user32.ShowWindowAsync.argtypes = [wintypes.HWND, ctypes.c_int]
        hwnd = _find_boot_splash(user32, title)
        if hwnd:
            user32.ShowWindowAsync(hwnd, 0)    # SW_HIDE
    except Exception:
        pass


def _set_window_animation(window: QWidget, enabled: bool) -> None:
    """Turns the Windows open/close animation of one window on or off (it would show the swap)."""
    if sys.platform != "win32" or QApplication.platformName() != "windows":
        return
    try:
        import ctypes

        disabled = ctypes.c_int(0 if enabled else 1)
        # DWMWA_TRANSITIONS_FORCEDISABLED = 3
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(int(window.winId())), 3, ctypes.byref(disabled), ctypes.sizeof(disabled)
        )
    except Exception:
        pass
