"""
System tray icon for Background Mode.

Legacy PSCam lives here while idle ("Legacy PSCam — Idle"); the main window wakes tracking when
Just Dance opens. The menu opens the main window, starts or stops tracking by hand, or quits.
"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

APP_LABEL = "Legacy PSCam"


class BackgroundTray(QObject):
    """Tray icon with a status line and the Open / Start / Stop / Quit actions."""

    open_requested = Signal()
    start_requested = Signal()
    stop_requested = Signal()
    quit_requested = Signal()

    def __init__(self, icon: QIcon, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._tray = QSystemTrayIcon(icon, parent)
        self._menu = QMenu()
        self.act_status = QAction("Idle", self._menu)
        self.act_status.setEnabled(False)
        self.act_open = QAction(f"Open {APP_LABEL}", self._menu)
        self.act_start = QAction("Start Tracking Now", self._menu)
        self.act_stop = QAction("Stop Tracking", self._menu)
        self.act_quit = QAction("Quit", self._menu)
        self._menu.addAction(self.act_status)
        self._menu.addSeparator()
        self._menu.addAction(self.act_open)
        self._menu.addAction(self.act_start)
        self._menu.addAction(self.act_stop)
        self._menu.addSeparator()
        self._menu.addAction(self.act_quit)
        self._tray.setContextMenu(self._menu)

        self.act_open.triggered.connect(self.open_requested.emit)
        self.act_start.triggered.connect(self.start_requested.emit)
        self.act_stop.triggered.connect(self.stop_requested.emit)
        self.act_quit.triggered.connect(self.quit_requested.emit)
        self._tray.activated.connect(self._on_activated)

        self.status_text = ""
        self.set_status("Idle", tracking=False)

    @staticmethod
    def is_available() -> bool:
        return bool(QSystemTrayIcon.isSystemTrayAvailable())

    def _on_activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self.open_requested.emit()

    def set_status(self, text: str, tracking: bool) -> None:
        """Shows `text` as the tooltip ("Legacy PSCam — Idle") and the menu's status line."""
        self.status_text = str(text)
        self._tray.setToolTip(f"{APP_LABEL} — {self.status_text}")
        self.act_status.setText(self.status_text)
        self.act_start.setEnabled(not tracking)
        self.act_stop.setEnabled(bool(tracking))

    def notify(self, title: str, message: str, warning: bool = False) -> None:
        icon = QSystemTrayIcon.MessageIcon.Warning if warning else QSystemTrayIcon.MessageIcon.Information
        self._tray.showMessage(str(title), str(message), icon, 5000)

    def show(self) -> None:
        self._tray.show()

    def hide(self) -> None:
        self._tray.hide()

    def is_visible(self) -> bool:
        return bool(self._tray.isVisible())
