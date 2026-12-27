"""
Full-Window Settings View — Legacy PSCam Sensor (Qt 6).
Embedded inside the main window's root stack (index 1) with PlayStation Camera-style
top tab navigation across four tabs:
  - Tab 0 (General):      Display Stats Overlay toggle, Open Logs Folder, Check for Updates
  - Tab 1 (Experimental): Embedded ExperimentalPage (Dark Mode, GPU Assist)
  - Tab 2 (Shenanigans):  Playful optional extras (all OFF by default, e.g. Local Weather Balloon)
  - Tab 3 (About):        Embedded CreditsInfoPage (Credits, Skalitz Engine, Library Versions)
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from sensor import platform_support as _platform_support
from ui.credits_dialog import CreditsInfoPage
from ui.pages.experimental_page import ExperimentalPage
from ui.theme import PALETTE
from ui.widgets import CardSectionHeader, SettingRow, SlidingStackedWidget, ToggleSwitch


class SettingsPage(QWidget):
    """Full-window 4-tab Settings page (General, Experimental, Shenanigans, About) embedded in root_stack."""

    TAB_ORDER = ("general", "experimental", "shenanigans", "about")

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        show_hud_enabled: bool = True,
        background_mode_enabled: bool = False,
        dark_mode_enabled: bool = False,
        gpu_accel_enabled: bool = False,
        webapp_controller_enabled: bool = True,
        show_local_weather_enabled: bool = False,
        on_show_hud_toggled: Optional[Callable[[bool], None]] = None,
        on_background_mode_toggled: Optional[Callable[[bool], None]] = None,
        on_open_logs: Optional[Callable[[], None]] = None,
        on_check_updates: Optional[Callable[[], None]] = None,
        on_repair_ps4_driver: Optional[Callable[[], None]] = None,
        on_uninstall_ps4_driver: Optional[Callable[[], None]] = None,
        on_open_ps4_driver_folder: Optional[Callable[[], None]] = None,
        on_dark_mode_toggled: Optional[Callable[[bool], None]] = None,
        on_gpu_accel_toggled: Optional[Callable[[bool], None]] = None,
        on_webapp_controller_toggled: Optional[Callable[[bool], None]] = None,
        on_show_local_weather_toggled: Optional[Callable[[bool], None]] = None,
        on_connect_phone_telemetry: Optional[Callable[[], None]] = None,
        on_disconnect_phone_telemetry: Optional[Callable[[], None]] = None,
        on_experimental_opened: Optional[Callable[[], None]] = None,
        on_back: Optional[Callable[[], None]] = None,
        pix_gear_act: Optional[QPixmap] = None,
        pix_gear_inact: Optional[QPixmap] = None,
        pix_lab_act: Optional[QPixmap] = None,
        pix_lab_inact: Optional[QPixmap] = None,
        pix_shenanigans_act: Optional[QPixmap] = None,
        pix_shenanigans_inact: Optional[QPixmap] = None,
        pix_info_act: Optional[QPixmap] = None,
        pix_info_inact: Optional[QPixmap] = None,
        energy_scale: float = 1.0,
        on_energy_scale_changed: Optional[Callable[[float], None]] = None,
    ):
        super().__init__(parent)
        self._energy_scale = energy_scale
        self._on_energy_scale_changed = on_energy_scale_changed
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self._on_show_hud_toggled = on_show_hud_toggled
        self._on_background_mode_toggled = on_background_mode_toggled
        self._on_open_logs = on_open_logs
        self._on_check_updates = on_check_updates
        self._on_repair_ps4_driver = on_repair_ps4_driver
        self._on_uninstall_ps4_driver = on_uninstall_ps4_driver
        self._on_open_ps4_driver_folder = on_open_ps4_driver_folder
        self._on_webapp_controller_toggled = on_webapp_controller_toggled
        self._on_show_local_weather_toggled = on_show_local_weather_toggled
        self._ps4_driver_info: dict = {}
        self._on_experimental_opened = on_experimental_opened
        self._on_back = on_back
        self.active_tab: str = "general"

        self._pix_gear_act = pix_gear_act or QPixmap()
        self._pix_gear_inact = pix_gear_inact or QPixmap()
        self._pix_lab_act = pix_lab_act or QPixmap()
        self._pix_lab_inact = pix_lab_inact or QPixmap()
        self._pix_shenanigans_act = pix_shenanigans_act or QPixmap()
        self._pix_shenanigans_inact = pix_shenanigans_inact or QPixmap()
        self._pix_info_act = pix_info_act or QPixmap()
        self._pix_info_inact = pix_info_inact or QPixmap()
        self._general_theme_widgets = []
        self._shenanigans_theme_widgets = []

        self.setObjectName("settingsPage")
        self._build_ui(
            show_hud_enabled=bool(show_hud_enabled),
            background_mode_enabled=bool(background_mode_enabled),
            dark_mode_enabled=bool(dark_mode_enabled),
            gpu_accel_enabled=bool(gpu_accel_enabled),
            webapp_controller_enabled=bool(webapp_controller_enabled),
            show_local_weather_enabled=bool(show_local_weather_enabled),
            on_dark_mode_toggled=on_dark_mode_toggled,
            on_gpu_accel_toggled=on_gpu_accel_toggled,
            on_webapp_controller_toggled=on_webapp_controller_toggled,
            on_connect_phone_telemetry=on_connect_phone_telemetry,
            on_disconnect_phone_telemetry=on_disconnect_phone_telemetry,
        )
        self.refresh_theme()

    def _build_ui(
        self,
        show_hud_enabled: bool,
        background_mode_enabled: bool,
        dark_mode_enabled: bool,
        gpu_accel_enabled: bool,
        on_dark_mode_toggled: Optional[Callable[[bool], None]],
        on_gpu_accel_toggled: Optional[Callable[[bool], None]],
        webapp_controller_enabled: bool = False,
        show_local_weather_enabled: bool = False,
        on_webapp_controller_toggled: Optional[Callable[[bool], None]] = None,
        on_connect_phone_telemetry: Optional[Callable[[], None]] = None,
        on_disconnect_phone_telemetry: Optional[Callable[[], None]] = None,
    ) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 20, 28, 18)
        outer.setSpacing(12)

        # Top Centered Multi-Tab Bar (matching PlayStation Camera tab navigation design)
        top_nav = QHBoxLayout()
        top_nav.setContentsMargins(0, 0, 0, 2)
        top_nav.setSpacing(10)

        self.btn_tab_general = QPushButton("  General", self)
        self.btn_tab_general.setFixedSize(126, 42)
        self.btn_tab_general.setIconSize(QSize(18, 18))
        self.btn_tab_general.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_general.clicked.connect(lambda: self.switch_tab("general"))

        self.btn_tab_experimental = QPushButton("  Experimental", self)
        self.btn_tab_experimental.setFixedSize(148, 42)
        self.btn_tab_experimental.setIconSize(QSize(18, 18))
        self.btn_tab_experimental.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_experimental.clicked.connect(lambda: self.switch_tab("experimental"))

        self.btn_tab_shenanigans = QPushButton("  Shenanigans", self)
        self.btn_tab_shenanigans.setFixedSize(146, 42)
        self.btn_tab_shenanigans.setIconSize(QSize(18, 18))
        self.btn_tab_shenanigans.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_shenanigans.clicked.connect(lambda: self.switch_tab("shenanigans"))

        self.btn_tab_about = QPushButton("  About", self)
        self.btn_tab_about.setFixedSize(116, 42)
        self.btn_tab_about.setIconSize(QSize(18, 18))
        self.btn_tab_about.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_about.clicked.connect(lambda: self.switch_tab("about"))

        top_nav.addStretch()
        top_nav.addWidget(self.btn_tab_general)
        top_nav.addWidget(self.btn_tab_experimental)
        top_nav.addWidget(self.btn_tab_shenanigans)
        top_nav.addWidget(self.btn_tab_about)
        top_nav.addStretch()
        outer.addLayout(top_nav)

        # Hairline divider directly below top tab bar
        self.top_sep = QFrame(self)
        self.top_sep.setFrameShape(QFrame.Shape.HLine)
        outer.addWidget(self.top_sep)

        # Sliding Stacked Content across the 4 Settings tabs
        self.tab_stack = SlidingStackedWidget(self)
        outer.addWidget(self.tab_stack, 1)

        # Tab 0 — General
        self.general_tab = self._build_general_tab(
            show_hud_enabled=show_hud_enabled,
            background_mode_enabled=background_mode_enabled,
            legacy_phone_modes_enabled=not bool(webapp_controller_enabled),
        )
        self.tab_stack.addWidget(self.general_tab)

        # Tab 1 — Experimental (embedded existing ExperimentalPage)
        self.experimental_tab = ExperimentalPage(
            self.tab_stack,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            dark_mode_enabled=dark_mode_enabled,
            gpu_accel_enabled=gpu_accel_enabled,
            webapp_controller_enabled=webapp_controller_enabled,
            on_dark_mode_toggled=on_dark_mode_toggled,
            on_gpu_accel_toggled=on_gpu_accel_toggled,
            on_webapp_controller_toggled=on_webapp_controller_toggled,
            on_connect_phone_telemetry=on_connect_phone_telemetry,
            on_disconnect_phone_telemetry=on_disconnect_phone_telemetry,
            on_back=self._on_back,
            embedded=True,
            energy_scale=self._energy_scale,
            on_energy_scale_changed=self._on_energy_scale_changed,
        )
        self.tab_stack.addWidget(self.experimental_tab)

        # Tab 2 — Shenanigans (playful optional extras, all OFF by default)
        self.shenanigans_tab = self._build_shenanigans_tab(
            show_local_weather_enabled=show_local_weather_enabled,
        )
        self.tab_stack.addWidget(self.shenanigans_tab)

        # Tab 3 — About (embedded CreditsInfoPage without Check for Updates button)
        self.about_tab = CreditsInfoPage(
            self.tab_stack,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_back=self._on_back,
            on_check_updates=None,
            embedded=True,
        )
        self.tab_stack.addWidget(self.about_tab)

        # Shared Bottom-Left '<' Back button
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        self.btn_back = QPushButton("<", self)
        self.btn_back.setProperty("class", "btn_secondary")
        self.btn_back.setFixedSize(38, 38)
        self.btn_back.setToolTip("Back")
        self.btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_back is not None:
            self.btn_back.clicked.connect(self._on_back)
        footer.addWidget(self.btn_back, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        footer.addStretch()
        outer.addLayout(footer)

    def _build_general_tab(
        self,
        show_hud_enabled: bool,
        background_mode_enabled: bool = False,
        legacy_phone_modes_enabled: bool = False,
    ) -> QWidget:
        """Builds Tab 0 (General): Display Stats Overlay, Phone Input Modes, Logs Folder, and Updates."""
        container = QWidget(self.tab_stack)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 4, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(container)
        scroll.setObjectName("settingsGeneralScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        # Scoped to the viewport: an unscoped sheet cascades and strips borders from every child
        scroll.viewport().setStyleSheet(
            "QWidget#qt_scrollarea_viewport { background: transparent; border: none; }"
        )

        scroll_host = QWidget()
        scroll_host.setObjectName("scrollHost")
        scroll_host.setStyleSheet("QWidget#scrollHost { background: transparent; }")
        host_lay = QHBoxLayout(scroll_host)
        host_lay.setContentsMargins(0, 0, 0, 0)
        host_lay.addStretch(1)

        col_widget = QWidget(scroll_host)
        col_widget.setMaximumWidth(740)
        col_widget.setObjectName("scrollColumn")
        col_widget.setStyleSheet("QWidget#scrollColumn { background: transparent; }")
        col = QVBoxLayout(col_widget)
        col.setContentsMargins(4, 4, 8, 8)
        col.setSpacing(14)

        # Hero Header
        header_box = QVBoxLayout()
        header_box.setSpacing(2)

        self.lbl_general_title = QLabel("General", col_widget)
        header_box.addWidget(self.lbl_general_title)

        self.lbl_general_sub = QLabel(
            "Preview overlay, diagnostic logs, and software updates.",
            col_widget,
        )
        self.lbl_general_sub.setWordWrap(True)
        header_box.addWidget(self.lbl_general_sub)
        col.addLayout(header_box)

        # Card 1 — Startup & Preview
        self.general_overlay_card = QFrame(col_widget)
        self.general_overlay_card.setProperty("class", "card")
        ov_lay = QVBoxLayout(self.general_overlay_card)
        ov_lay.setContentsMargins(0, 0, 0, 4)
        ov_lay.setSpacing(0)

        hdr_ov = CardSectionHeader(
            "Startup & Preview",
            "Auto-start tracking on launch and tracking window visual overlay",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.general_overlay_card,
        )
        self._general_theme_widgets.append(hdr_ov)
        ov_lay.addWidget(hdr_ov)

        row_background_mode = SettingRow(
            "Background Mode (System Tray)",
            "Waits in the system tray and starts tracking with your last device when Just Dance opens, with no windows while you play",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.general_overlay_card,
        )
        self.chk_background_mode = ToggleSwitch("", row_background_mode)
        self.chk_background_mode.setChecked(bool(background_mode_enabled))
        self.chk_background_mode.toggled.connect(self._handle_background_mode_toggled)
        row_background_mode.control_layout.addWidget(self.chk_background_mode)
        self._general_theme_widgets.extend([row_background_mode, self.chk_background_mode])
        ov_lay.addWidget(row_background_mode)

        row_hud = SettingRow(
            "Display Stats Overlay",
            "Show live status, FPS, and shortcuts in the preview window",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.general_overlay_card,
        )
        self.chk_hud = ToggleSwitch("", row_hud)
        self.chk_hud.setChecked(bool(show_hud_enabled))
        self.chk_hud.toggled.connect(self._handle_show_hud_toggled)
        row_hud.control_layout.addWidget(self.chk_hud)
        self._general_theme_widgets.extend([row_hud, self.chk_hud])
        ov_lay.addWidget(row_hud)
        col.addWidget(self.general_overlay_card)

        # Card 2 — Phone Input Modes (Re-enable classic Phone Camera & Phone Controller)
        self.general_phone_card = QFrame(col_widget)
        self.general_phone_card.setProperty("class", "card")
        ph_lay = QVBoxLayout(self.general_phone_card)
        ph_lay.setContentsMargins(0, 0, 0, 4)
        ph_lay.setSpacing(0)

        hdr_ph = CardSectionHeader(
            "Phone Input Modes",
            "Switch between the unified WebApp and the classic smartphone tabs",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.general_phone_card,
        )
        self._general_theme_widgets.append(hdr_ph)
        ph_lay.addWidget(hdr_ph)

        row_legacy_ph = SettingRow(
            "Legacy Phone Camera & Controller",
            "Re-enable the classic Phone Camera (Kinect-style tracking) and Phone Controller menus instead of WebApp",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.general_phone_card,
        )
        self.chk_legacy_phone_modes = ToggleSwitch("", row_legacy_ph)
        self.chk_legacy_phone_modes.setChecked(bool(legacy_phone_modes_enabled))
        self.chk_legacy_phone_modes.toggled.connect(self._handle_legacy_phone_modes_toggled)
        row_legacy_ph.control_layout.addWidget(self.chk_legacy_phone_modes)
        self._general_theme_widgets.extend([row_legacy_ph, self.chk_legacy_phone_modes])
        ph_lay.addWidget(row_legacy_ph)
        col.addWidget(self.general_phone_card)

        # Card 3 — PlayStation 4 Camera Driver Management
        self.general_ps4_driver_card = QFrame(col_widget)
        self.general_ps4_driver_card.setProperty("class", "card")
        ps4_drv_lay = QVBoxLayout(self.general_ps4_driver_card)
        ps4_drv_lay.setContentsMargins(0, 0, 0, 8)
        ps4_drv_lay.setSpacing(0)

        hdr_ps4_drv = CardSectionHeader(
            "PlayStation 4 Camera Driver",
            "Inspect WinUSB driver location, repair installation, or remove driver package",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.general_ps4_driver_card,
        )
        self._general_theme_widgets.append(hdr_ps4_drv)
        ps4_drv_lay.addWidget(hdr_ps4_drv)

        row_ps4_loc = SettingRow(
            "Driver Status & Path",
            "Checking PlayStation 4 Camera driver status...",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.general_ps4_driver_card,
        )
        self.lbl_ps4_driver_status = row_ps4_loc.lbl_subtitle
        self.btn_ps4_open_folder = QPushButton("Open Folder", row_ps4_loc)
        self.btn_ps4_open_folder.setProperty("class", "btn_secondary")
        self.btn_ps4_open_folder.setFixedHeight(34)
        self.btn_ps4_open_folder.setEnabled(False)
        self.btn_ps4_open_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_open_ps4_driver_folder is not None:
            self.btn_ps4_open_folder.clicked.connect(self._on_open_ps4_driver_folder)
        row_ps4_loc.control_layout.addWidget(self.btn_ps4_open_folder)
        self._general_theme_widgets.append(row_ps4_loc)
        ps4_drv_lay.addWidget(row_ps4_loc)

        ps4_path_wrap = QWidget(self.general_ps4_driver_card)
        ps4_path_lay = QVBoxLayout(ps4_path_wrap)
        ps4_path_lay.setContentsMargins(16, 4, 16, 6)
        ps4_path_lay.setSpacing(2)
        self.lbl_ps4_driver_path = QLabel("Path: Detecting...", ps4_path_wrap)
        self.lbl_ps4_driver_path.setWordWrap(True)
        self.lbl_ps4_driver_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        ps4_path_lay.addWidget(self.lbl_ps4_driver_path)
        ps4_drv_lay.addWidget(ps4_path_wrap)

        row_ps4_maint = SettingRow(
            "Driver Maintenance",
            "Reinstall/repair WinUSB association or uninstall Legacy PSCam's driver package",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.general_ps4_driver_card,
        )
        self.btn_ps4_repair = QPushButton("Repair", row_ps4_maint)
        self.btn_ps4_repair.setProperty("class", "btn_secondary")
        self.btn_ps4_repair.setFixedHeight(34)
        self.btn_ps4_repair.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_repair_ps4_driver is not None:
            self.btn_ps4_repair.clicked.connect(self._on_repair_ps4_driver)
        row_ps4_maint.control_layout.addWidget(self.btn_ps4_repair)

        self.btn_ps4_uninstall = QPushButton("Uninstall", row_ps4_maint)
        self.btn_ps4_uninstall.setProperty("class", "btn_secondary")
        self.btn_ps4_uninstall.setFixedHeight(34)
        self.btn_ps4_uninstall.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_uninstall_ps4_driver is not None:
            self.btn_ps4_uninstall.clicked.connect(self._on_uninstall_ps4_driver)
        row_ps4_maint.control_layout.addWidget(self.btn_ps4_uninstall)

        self._general_theme_widgets.append(row_ps4_maint)
        ps4_drv_lay.addWidget(row_ps4_maint)
        col.addWidget(self.general_ps4_driver_card)
        self.general_ps4_driver_card.setVisible(bool(_platform_support.CAPABILITIES.ps4_camera))

        # Card 4 — Diagnostics & Updates
        self.general_diag_card = QFrame(col_widget)
        self.general_diag_card.setProperty("class", "card")
        diag_lay = QVBoxLayout(self.general_diag_card)
        diag_lay.setContentsMargins(0, 0, 0, 4)
        diag_lay.setSpacing(0)

        hdr_diag = CardSectionHeader(
            "Diagnostics & Updates",
            "Local session files and stable release checks",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.general_diag_card,
        )
        self._general_theme_widgets.append(hdr_diag)
        diag_lay.addWidget(hdr_diag)

        # Row 1: Open Logs Folder + brief description
        row_logs = SettingRow(
            "Session Logs",
            "Open the folder with diagnostic logs and motion telemetry CSVs",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.general_diag_card,
        )
        self.btn_logs_folder = QPushButton("Open Logs Folder", row_logs)
        self.btn_logs_folder.setProperty("class", "btn_secondary")
        self.btn_logs_folder.setFixedHeight(34)
        self.btn_logs_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_open_logs is not None:
            self.btn_logs_folder.clicked.connect(self._on_open_logs)
        row_logs.control_layout.addWidget(self.btn_logs_folder)
        self._general_theme_widgets.append(row_logs)
        diag_lay.addWidget(row_logs)

        # Row 2: Check for Updates (moved from About / Credits right below Logs Folder)
        row_upd = SettingRow(
            "Software Updates",
            "Check for the latest stable release of Legacy PSCam Sensor",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.general_diag_card,
        )
        self.btn_check_updates = QPushButton("Check for Updates", row_upd)
        self.btn_check_updates.setProperty("class", "btn_secondary")
        self.btn_check_updates.setFixedHeight(34)
        self.btn_check_updates.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_check_updates is not None:
            self.btn_check_updates.clicked.connect(self._on_check_updates)
        row_upd.control_layout.addWidget(self.btn_check_updates)
        self._general_theme_widgets.append(row_upd)
        diag_lay.addWidget(row_upd)

        col.addWidget(self.general_diag_card)
        col.addStretch()

        host_lay.addWidget(col_widget, 10)
        host_lay.addStretch(1)
        scroll.setWidget(scroll_host)
        outer.addWidget(scroll, 1)
        return container

    def _build_shenanigans_tab(self, show_local_weather_enabled: bool = False) -> QWidget:
        """Builds Tab 2 (Shenanigans): playful optional extras — everything disabled by default."""
        container = QWidget(self.tab_stack)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 4, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(container)
        scroll.setObjectName("settingsShenanigansScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.viewport().setStyleSheet(
            "QWidget#qt_scrollarea_viewport { background: transparent; border: none; }"
        )

        scroll_host = QWidget()
        scroll_host.setObjectName("scrollHost")
        scroll_host.setStyleSheet("QWidget#scrollHost { background: transparent; }")
        host_lay = QHBoxLayout(scroll_host)
        host_lay.setContentsMargins(0, 0, 0, 0)
        host_lay.addStretch(1)

        col_widget = QWidget(scroll_host)
        col_widget.setMaximumWidth(740)
        col_widget.setObjectName("scrollColumn")
        col_widget.setStyleSheet("QWidget#scrollColumn { background: transparent; }")
        col = QVBoxLayout(col_widget)
        col.setContentsMargins(4, 4, 8, 8)
        col.setSpacing(14)

        header_box = QVBoxLayout()
        header_box.setSpacing(2)

        self.lbl_shenanigans_title = QLabel("Shenanigans", col_widget)
        header_box.addWidget(self.lbl_shenanigans_title)

        self.lbl_shenanigans_sub = QLabel(
            "Playful, completely optional extras. Everything here is off by default.",
            col_widget,
        )
        self.lbl_shenanigans_sub.setWordWrap(True)
        header_box.addWidget(self.lbl_shenanigans_sub)
        col.addLayout(header_box)

        self.shenanigans_sidebar_card = QFrame(col_widget)
        self.shenanigans_sidebar_card.setProperty("class", "card")
        card_lay = QVBoxLayout(self.shenanigans_sidebar_card)
        card_lay.setContentsMargins(0, 0, 0, 4)
        card_lay.setSpacing(0)

        hdr_extra = CardSectionHeader(
            "Sidebar Extras",
            "Fun little gadgets that live in the sidebar — zero impact on tracking",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.shenanigans_sidebar_card,
        )
        self._shenanigans_theme_widgets.append(hdr_extra)
        card_lay.addWidget(hdr_extra)

        row_weather = SettingRow(
            "Local Weather Balloon",
            "Show your city, weather icon, current temperature, and feels-like above Settings. Location is only requested after turning this on.",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.shenanigans_sidebar_card,
        )
        self.chk_local_weather = ToggleSwitch("", row_weather)
        self.chk_local_weather.setChecked(bool(show_local_weather_enabled))
        self.chk_local_weather.toggled.connect(self._handle_local_weather_toggled)
        row_weather.control_layout.addWidget(self.chk_local_weather)
        self._shenanigans_theme_widgets.extend([row_weather, self.chk_local_weather])
        card_lay.addWidget(row_weather)

        col.addWidget(self.shenanigans_sidebar_card)
        col.addStretch()

        host_lay.addWidget(col_widget, 10)
        host_lay.addStretch(1)
        scroll.setWidget(scroll_host)
        outer.addWidget(scroll, 1)
        return container

    def _handle_local_weather_toggled(self, checked: bool) -> None:
        if self._on_show_local_weather_toggled is not None:
            self._on_show_local_weather_toggled(bool(checked))

    def set_local_weather_checked(self, checked: bool) -> None:
        """Synchronizes the Local Weather Balloon toggle without re-emitting the callback."""
        prev = self.chk_local_weather.blockSignals(True)
        self.chk_local_weather.setChecked(bool(checked))
        self.chk_local_weather.blockSignals(prev)

    def _handle_show_hud_toggled(self, checked: bool) -> None:
        if self._on_show_hud_toggled is not None:
            self._on_show_hud_toggled(bool(checked))

    def _handle_background_mode_toggled(self, checked: bool) -> None:
        if self._on_background_mode_toggled is not None:
            self._on_background_mode_toggled(bool(checked))

    def set_background_mode_checked(self, checked: bool) -> None:
        """Synchronizes the Background Mode toggle without re-emitting the callback."""
        prev = self.chk_background_mode.blockSignals(True)
        self.chk_background_mode.setChecked(bool(checked))
        self.chk_background_mode.blockSignals(prev)

    def _handle_legacy_phone_modes_toggled(self, checked: bool) -> None:
        if self._on_webapp_controller_toggled is not None:
            self._on_webapp_controller_toggled(not bool(checked))

    def set_legacy_phone_modes_checked(self, checked: bool) -> None:
        """Synchronizes Legacy Phone Modes toggle without re-emitting callback."""
        prev = self.chk_legacy_phone_modes.blockSignals(True)
        self.chk_legacy_phone_modes.setChecked(bool(checked))
        self.chk_legacy_phone_modes.blockSignals(prev)

    def set_ps4_driver_info(self, info: Optional[dict] = None, busy_text: str = "") -> None:
        """Updates the PlayStation 4 Camera Driver card status, path box, and action buttons."""
        if info is not None:
            self._ps4_driver_info = dict(info)
        cur = self._ps4_driver_info or {}
        is_busy = bool(busy_text)

        if is_busy:
            self.lbl_ps4_driver_status.setText(str(busy_text))
        else:
            status_lbl = str(cur.get("status_label") or "Not installed")
            fw_note = "OV580 firmware cached" if cur.get("firmware_present") else "OV580 firmware downloads on first use"
            self.lbl_ps4_driver_status.setText(f"{status_lbl} · {fw_note}")

        drv_path = str(cur.get("driver_path") or "").strip()
        fw_path = str(cur.get("firmware_path") or "").strip()
        if drv_path:
            path_txt = f"Driver: {drv_path}"
            if fw_path and cur.get("firmware_present"):
                path_txt += f"\nFirmware: {fw_path}"
            self.lbl_ps4_driver_path.setText(path_txt)
            self.lbl_ps4_driver_path.setToolTip(path_txt)
        elif fw_path and cur.get("firmware_present"):
            path_txt = f"Driver: Not installed in DriverStore\nFirmware: {fw_path}"
            self.lbl_ps4_driver_path.setText(path_txt)
            self.lbl_ps4_driver_path.setToolTip(path_txt)
        else:
            self.lbl_ps4_driver_path.setText("Driver: Not installed in Windows DriverStore")
            self.lbl_ps4_driver_path.setToolTip("")

        has_folder = bool(drv_path) or bool(fw_path and cur.get("firmware_present"))
        self.btn_ps4_open_folder.setEnabled((not is_busy) and has_folder)
        self.btn_ps4_repair.setEnabled(not is_busy)
        self.btn_ps4_repair.setText("Working..." if is_busy else ("Repair" if cur.get("installed") else "Install"))
        self.btn_ps4_uninstall.setEnabled((not is_busy) and bool(cur.get("is_own")))

    def switch_tab(self, tab_id: str, animate: bool = True) -> None:
        """Switches smoothly between 'general', 'experimental', 'shenanigans', and 'about' tabs."""
        if tab_id not in self.TAB_ORDER:
            tab_id = "general"
        self.active_tab = tab_id
        idx = self.TAB_ORDER.index(tab_id)
        if animate:
            self.tab_stack.slide_to_index(idx)
        else:
            self.tab_stack.setCurrentIndex(idx)
        self._apply_tab_styles()
        if tab_id == "experimental" and self._on_experimental_opened is not None:
            self._on_experimental_opened()

    def set_tab_icons(
        self,
        gear_act: QPixmap,
        gear_inact: QPixmap,
        lab_act: QPixmap,
        lab_inact: QPixmap,
        info_act: QPixmap,
        info_inact: QPixmap,
        shenanigans_act: Optional[QPixmap] = None,
        shenanigans_inact: Optional[QPixmap] = None,
    ) -> None:
        self._pix_gear_act = gear_act or QPixmap()
        self._pix_gear_inact = gear_inact or QPixmap()
        self._pix_lab_act = lab_act or QPixmap()
        self._pix_lab_inact = lab_inact or QPixmap()
        self._pix_info_act = info_act or QPixmap()
        self._pix_info_inact = info_inact or QPixmap()
        if shenanigans_act is not None:
            self._pix_shenanigans_act = shenanigans_act
        if shenanigans_inact is not None:
            self._pix_shenanigans_inact = shenanigans_inact
        self._apply_tab_styles()

    def _apply_tab_styles(self) -> None:
        act_css = f"""
            QPushButton {{
                background-color: {PALETTE["tab_gray_act"]};
                color: {PALETTE["text_main"]};
                font-family: '{self.font_heading}', sans-serif;
                font-size: 12px;
                font-weight: 600;
                border: 1px solid {PALETTE["tab_gray_border"]};
                border-radius: 10px;
            }}
        """
        inact_css = f"""
            QPushButton {{
                background-color: transparent;
                color: {PALETTE["text_muted"]};
                font-family: '{self.font_heading}', sans-serif;
                font-size: 12px;
                font-weight: 600;
                border: 1px solid transparent;
                border-radius: 10px;
            }}
            QPushButton:hover {{
                background-color: {PALETTE["tab_gray_hover"]};
                color: {PALETTE["text_main"]};
            }}
        """
        specs = (
            ("general", self.btn_tab_general, self._pix_gear_act, self._pix_gear_inact),
            ("experimental", self.btn_tab_experimental, self._pix_lab_act, self._pix_lab_inact),
            ("shenanigans", self.btn_tab_shenanigans, self._pix_shenanigans_act, self._pix_shenanigans_inact),
            ("about", self.btn_tab_about, self._pix_info_act, self._pix_info_inact),
        )
        for tid, btn, p_act, p_inact in specs:
            is_act = self.active_tab == tid
            btn.setStyleSheet(act_css if is_act else inact_css)
            pix = p_act if is_act else p_inact
            if not pix.isNull():
                btn.setIcon(QIcon(pix))
                btn.setIconSize(QSize(18, 18))

    def set_show_hud_checked(self, checked: bool) -> None:
        prev = self.chk_hud.blockSignals(True)
        self.chk_hud.setChecked(bool(checked))
        self.chk_hud.blockSignals(prev)

    def set_dark_mode_checked(self, checked: bool) -> None:
        self.experimental_tab.set_dark_mode_checked(bool(checked))

    def set_gpu_accel_checked(self, checked: bool) -> None:
        self.experimental_tab.set_gpu_accel_checked(bool(checked))

    def set_gpu_status(self, tone: str, text: str) -> None:
        self.experimental_tab.set_gpu_status(tone, text)

    def set_update_check_status(self, text: str, enabled: bool = True) -> None:
        if hasattr(self, "btn_check_updates"):
            self.btn_check_updates.setText(str(text))
            self.btn_check_updates.setEnabled(bool(enabled))

    def refresh_theme(self) -> None:
        """Refreshes top tabs, General tab, Experimental tab, About tab, and back button."""
        self.setStyleSheet(
            f"""
            QWidget#settingsPage {{
                background-color: {PALETTE["bg_window"]};
                color: {PALETTE["text_main"]};
                font-family: '{self.font_body}';
            }}
            QScrollArea#settingsGeneralScroll, QScrollArea#settingsShenanigansScroll {{
                background: transparent;
                border: none;
            }}
            """
        )
        self.top_sep.setStyleSheet(
            f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;"
        )
        self._apply_tab_styles()
        self.lbl_general_title.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 24px; font-weight: 600; "
            f"color: {PALETTE['ps_blue']}; background: transparent; border: none;"
        )
        self.lbl_general_sub.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 13px; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        for widget in getattr(self, "_general_theme_widgets", []):
            widget.refresh_theme()
        if hasattr(self, "lbl_shenanigans_title"):
            self.lbl_shenanigans_title.setStyleSheet(
                f"font-family: '{self.font_title}'; font-size: 24px; font-weight: 600; "
                f"color: {PALETTE['ps_blue']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_shenanigans_sub"):
            self.lbl_shenanigans_sub.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 13px; "
                f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        for widget in getattr(self, "_shenanigans_theme_widgets", []):
            widget.refresh_theme()
        action_btn_css = (
            f"QPushButton {{ font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 600; "
            f"background-color: {PALETTE['bg_sidebar_btn']}; color: {PALETTE['text_main']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 8px; padding: 0 14px; }}"
            f"QPushButton:hover {{ background-color: {PALETTE['bg_sidebar_btn_hover']}; }}"
            f"QPushButton:focus {{ border: 1px solid {PALETTE['ps_blue']}; }}"
            f"QPushButton:disabled {{ color: {PALETTE['text_dim']}; }}"
        )
        self.btn_logs_folder.setStyleSheet(action_btn_css)
        self.btn_check_updates.setStyleSheet(action_btn_css)
        if hasattr(self, "btn_ps4_open_folder"):
            self.btn_ps4_open_folder.setStyleSheet(action_btn_css)
        if hasattr(self, "btn_ps4_repair"):
            self.btn_ps4_repair.setStyleSheet(action_btn_css)
        if hasattr(self, "btn_ps4_uninstall"):
            uninstall_btn_css = (
                f"QPushButton {{ font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 600; "
                f"background-color: {PALETTE['bg_sidebar_btn']}; color: #DC2626; "
                f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 8px; padding: 0 14px; }}"
                f"QPushButton:hover {{ background-color: rgba(220, 38, 38, 0.12); border-color: rgba(220, 38, 38, 0.45); }}"
                f"QPushButton:focus {{ border: 1px solid {PALETTE['ps_blue']}; }}"
                f"QPushButton:disabled {{ color: {PALETTE['text_dim']}; border-color: {PALETTE['border_subtle']}; }}"
            )
            self.btn_ps4_uninstall.setStyleSheet(uninstall_btn_css)
        if hasattr(self, "lbl_ps4_driver_path"):
            self.lbl_ps4_driver_path.setStyleSheet(
                f"font-family: 'Consolas', '{self.font_body}'; font-size: 10.5px; "
                f"color: {PALETTE['text_muted']}; background-color: {PALETTE['input_bg']}; "
                f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 8px; padding: 6px 10px;"
            )
        self.experimental_tab.refresh_theme()
        self.about_tab.refresh_theme()
        self.btn_back.setStyleSheet(
            f"QPushButton {{ background-color: {PALETTE['bg_sidebar_btn']}; padding: 0px 0px 2px 0px; font-size: 16px; font-weight: 700; }}"
            f"QPushButton:hover {{ background-color: {PALETTE['bg_sidebar_btn_hover']}; }}"
        )


__all__ = ["SettingsPage"]
