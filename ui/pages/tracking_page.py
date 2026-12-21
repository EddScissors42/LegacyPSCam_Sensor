"""
Declarative Qt 6 Page 1 Builder: Tracking & Quality Presets.
Constructs the 2x2 Quality Presets grid (Performance, Balanced, High, Custom),
model download & 2P tip banners, 1P/2P selector, and the Fine-Tune Tracking card
(Tracking Detail, Body Silhouette, Dancer Lock).
"""
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QFrame, QSlider
)

from ui.theme import PALETTE, CALIB_PRESETS, is_dark_mode
from ui.widgets import (
    CalibPresetCard, CardSectionHeader, SettingRow, SegmentedControl, ToggleSwitch, SyncedHiddenCombo
)


class UITrackingPageMixin:
    """Declarative builder for Page 1 (Tracking & Calibration)."""

    def _build_calib_view(self):
        """Constructs Page 1: Tracking Quality Presets & Custom Options."""
        self.page_calib = QWidget()
        layout = QVBoxLayout(self.page_calib)
        layout.setContentsMargins(0, 4, 6, 0)
        layout.setSpacing(12)

        self._tracking_theme_widgets = []

        # --- Card 1: Tracking Quality Presets & Players ---
        main_card = QFrame(self.page_calib)
        main_card.setProperty("class", "card")
        card_layout = QVBoxLayout(main_card)
        card_layout.setContentsMargins(0, 0, 0, 4)
        card_layout.setSpacing(0)

        hdr_quality = CardSectionHeader(
            "Tracking Quality",
            "Pick a preset that matches your PC, or customize individual options below",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=main_card,
        )
        self.lbl_calib_head = hdr_quality.lbl_title
        self.lbl_calib_sub = hdr_quality.lbl_subtitle
        self._tracking_theme_widgets.append(hdr_quality)
        card_layout.addWidget(hdr_quality)

        # Body area for 2x2 preset cards + status banners
        presets_body = QWidget(main_card)
        presets_body_layout = QVBoxLayout(presets_body)
        presets_body_layout.setContentsMargins(16, 12, 16, 12)
        presets_body_layout.setSpacing(10)

        # 4 Quality Preset cards in a crisp 2x2 grid (Performance, Balanced, High, Custom)
        cards_grid = QGridLayout()
        cards_grid.setSpacing(10)
        cards_grid.setColumnStretch(0, 1)
        cards_grid.setColumnStretch(1, 1)

        for idx, (pid, pdata) in enumerate(CALIB_PRESETS.items()):
            pix_act, pix_inact = self.mode_pixmaps.get(pid, (QPixmap(), QPixmap()))
            card = CalibPresetCard(pid, pdata, self.font_heading, self.font_body, pix_act, pix_inact, presets_body)
            card.clicked.connect(self._select_calib_preset)
            cards_grid.addWidget(card, idx // 2, idx % 2)
            self.calib_cards[pid] = card

        presets_body_layout.addLayout(cards_grid)

        # On-demand AI Model Download Status Banner (hidden unless downloading Full AI to %APPDATA%)
        self.model_dl_box = QFrame(presets_body)
        self.model_dl_box.setObjectName("modelDownloadBox")
        mdl_layout = QHBoxLayout(self.model_dl_box)
        mdl_layout.setContentsMargins(12, 8, 12, 8)
        mdl_layout.setSpacing(10)
        self.lbl_model_dl_status = QLabel("", self.model_dl_box)
        self.lbl_model_dl_status.setWordWrap(True)
        mdl_layout.addWidget(self.lbl_model_dl_status, stretch=1)
        self.model_dl_box.setVisible(False)
        presets_body_layout.addWidget(self.model_dl_box)

        # 2-Player Performance Tip Banner (displayed when 2 Players is active)
        self.two_player_warn_box = QFrame(presets_body)
        self.two_player_warn_box.setObjectName("twoPlayerWarnBox")
        tp_warn_layout = QHBoxLayout(self.two_player_warn_box)
        tp_warn_layout.setContentsMargins(12, 9, 12, 9)
        tp_warn_layout.setSpacing(10)

        self.lbl_tp_icon = QLabel("!", self.two_player_warn_box)
        self.lbl_tp_icon.setFixedSize(20, 20)
        self.lbl_tp_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tp_warn_layout.addWidget(self.lbl_tp_icon, alignment=Qt.AlignmentFlag.AlignTop)

        self.lbl_2p_model_warning = QLabel(
            "Tip for 2 Players: Performance mode is recommended to keep both dancers smooth and responsive.",
            self.two_player_warn_box,
        )
        self.lbl_2p_model_warning.setWordWrap(True)
        tp_warn_layout.addWidget(self.lbl_2p_model_warning, stretch=1)
        self.two_player_warn_box.setVisible(int(self.cfg.get("max_players", 1)) >= 2)
        presets_body_layout.addWidget(self.two_player_warn_box)

        card_layout.addWidget(presets_body)

        # Hairline divider above Players row
        div_players_wrap = QHBoxLayout()
        div_players_wrap.setContentsMargins(16, 0, 16, 0)
        self.tracking_players_divider = QFrame(main_card)
        self.tracking_players_divider.setFixedHeight(1)
        div_players_wrap.addWidget(self.tracking_players_divider)
        card_layout.addLayout(div_players_wrap)

        # Players Mode Row (1P / 2P segmented pill synced with cb_players_mode)
        row_players = SettingRow(
            "Players",
            "Dance solo or with a friend side by side",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=main_card,
        )
        self.seg_players_mode = SegmentedControl(
            ["1P", "2P"],
            tooltips=[
                "1 Player (Solo)",
                "2 Players [Experimental] — Track two dancers side by side",
            ],
            font_heading=self.font_heading,
            parent=row_players,
        )
        self.cb_players_mode = SyncedHiddenCombo(self.seg_players_mode, parent=main_card)
        self.cb_players_mode.addItems([
            "1 Player",
            "2 Players [Experimental]",
        ])
        curr_mp = max(1, min(2, int(self.cfg.get("max_players", 1))))
        self.cb_players_mode.setCurrentIndex(curr_mp - 1)
        self.cb_players_mode.currentIndexChanged.connect(self._on_players_mode_changed)
        self.seg_players_mode.indexChanged.connect(self.cb_players_mode.setCurrentIndex)
        row_players.control_layout.addWidget(self.seg_players_mode)
        self._tracking_theme_widgets.extend([row_players, self.seg_players_mode])
        card_layout.addWidget(row_players)

        # Low-End PC / Eco Mode Row (Lite AI 256p, 12 Hz BGRA IPC, 10 FPS Preview, Low-Core Guard)
        low_core_hint = " — Recommended for your CPU" if (os.cpu_count() or 8) <= 4 else ""
        row_low_end = SettingRow(
            "Low-End PC / Eco Mode",
            f"Uses Lite AI (256p), lowers preview & video overhead, and prevents stutter on 2–4 thread CPUs{low_core_hint}",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=main_card,
        )
        self.chk_low_end_mode = ToggleSwitch("", row_low_end)
        self.chk_low_end_mode.setChecked(bool(self.cfg.get("low_end_mode", False)))
        self.chk_low_end_mode.toggled.connect(self._on_low_end_mode_toggled)
        row_low_end.control_layout.addWidget(self.chk_low_end_mode)
        self._tracking_theme_widgets.extend([row_low_end, self.chk_low_end_mode])
        card_layout.addWidget(row_low_end)

        # Small Space Assist Row (completes limbs cut by the image border, lateral boost, full field of view)
        row_small_space = SettingRow(
            "Small Space Assist",
            "For dancing close to the camera (1.1–1.6 m): keeps arms and legs steady when they leave the picture",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=main_card,
        )
        self.chk_small_space = ToggleSwitch("", row_small_space)
        self.chk_small_space.setChecked(bool(self.cfg.get("small_space_assist_enabled", False)))
        self.chk_small_space.toggled.connect(self._on_small_space_toggled)
        row_small_space.control_layout.addWidget(self.chk_small_space)
        self._tracking_theme_widgets.extend([row_small_space, self.chk_small_space])
        card_layout.addWidget(row_small_space)

        # Play Space Calibration Wizard Row (interactive 3-step room setup saved to room_calibration_cache)
        row_play_space = SettingRow(
            "Play Space Calibration",
            "Guided room setup to measure your floor, distance, and play area",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=main_card,
        )
        self.lbl_play_space_sub = row_play_space.lbl_subtitle
        self.btn_reset_room_calib = QPushButton("Reset", row_play_space)
        self.btn_reset_room_calib.setProperty("class", "btn_secondary")
        self.btn_reset_room_calib.setFixedHeight(32)
        self.btn_reset_room_calib.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_room_calib.setToolTip("Clear saved play space measurements for this camera")
        self.btn_reset_room_calib.clicked.connect(self._reset_play_space_calibration)
        self.btn_reset_room_calib.setVisible(False)
        row_play_space.control_layout.addWidget(self.btn_reset_room_calib)

        self.btn_calibrate_room = QPushButton("Calibrate", row_play_space)
        self.btn_calibrate_room.setProperty("class", "btn_secondary")
        self.btn_calibrate_room.setFixedHeight(32)
        self.btn_calibrate_room.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_calibrate_room.setToolTip("Open the interactive Play Space Calibration wizard")
        self.btn_calibrate_room.clicked.connect(self._open_play_space_wizard)
        row_play_space.control_layout.addWidget(self.btn_calibrate_room)

        self._tracking_theme_widgets.append(row_play_space)
        card_layout.addWidget(row_play_space)

        # Advanced settings controls (hidden legacy drawer)
        self.btn_toggle_adv = QPushButton("Show Advanced Filter Settings ▼", main_card)
        self.btn_toggle_adv.setProperty("class", "btn_secondary")
        self.btn_toggle_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_adv.clicked.connect(self._toggle_advanced_calib)
        self.btn_toggle_adv.setVisible(False)

        self.adv_drawer = QFrame(main_card)
        self.adv_drawer.setVisible(False)
        adv_layout = QVBoxLayout(self.adv_drawer)
        adv_layout.setContentsMargins(14, 10, 14, 10)
        adv_layout.setSpacing(6)

        self.lbl_smooth = QLabel("", self.adv_drawer)
        adv_layout.addWidget(self.lbl_smooth)
        self.slider_smooth = QSlider(Qt.Orientation.Horizontal, self.adv_drawer)
        self.slider_smooth.setRange(20, 85)
        self.slider_smooth.setValue(int(self.cfg.get("smoothing_alpha", 0.55) * 100))
        self.slider_smooth.valueChanged.connect(self._on_smooth_slider_changed)
        adv_layout.addWidget(self.slider_smooth)
        self._update_smooth_label(self.cfg.get("smoothing_alpha", 0.55))

        self.lbl_conf = QLabel("", self.adv_drawer)
        adv_layout.addWidget(self.lbl_conf)
        self.slider_conf = QSlider(Qt.Orientation.Horizontal, self.adv_drawer)
        self.slider_conf.setRange(30, 80)
        self.slider_conf.setValue(int(self.cfg.get("detection_confidence", 0.50) * 100))
        self.slider_conf.valueChanged.connect(self._on_conf_slider_changed)
        adv_layout.addWidget(self.slider_conf)
        self._update_conf_label(self.cfg.get("detection_confidence", 0.50))

        adv_actions = QHBoxLayout()
        btn_reset = QPushButton("↺ Reset to Recommended Preset (Balanced — Full AI)", self.adv_drawer)
        btn_reset.setProperty("class", "btn_secondary")
        btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset.clicked.connect(lambda: self._select_calib_preset("balanced"))
        adv_actions.addWidget(btn_reset)
        adv_actions.addStretch()
        adv_layout.addLayout(adv_actions)
        self.adv_drawer.setVisible(False)

        layout.addWidget(main_card)

        # --- Card 2: Fine-Tune Tracking (Modern Grouped Rows) ---
        self.custom_tracking_card = QFrame(self.page_calib)
        self.custom_tracking_card.setProperty("class", "card")
        cust_layout = QVBoxLayout(self.custom_tracking_card)
        cust_layout.setContentsMargins(0, 0, 0, 4)
        cust_layout.setSpacing(0)

        hdr_cust = CardSectionHeader(
            "Fine-Tune Tracking",
            "Changing any setting below switches your preset to Custom",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.custom_tracking_card,
        )
        self.lbl_cust_head = hdr_cust.lbl_title
        self.lbl_cust_sub = hdr_cust.lbl_subtitle
        self._tracking_theme_widgets.append(hdr_cust)
        cust_layout.addWidget(hdr_cust)

        # Row 1: Tracking Detail (Low | Auto | High)
        row_detail = SettingRow(
            "Tracking Detail",
            "Auto adapts quality on the fly to keep framerate smooth",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.custom_tracking_card,
        )
        self.seg_infer_quality = SegmentedControl(
            ["Low", "Auto", "High"],
            tooltips=[
                "Low (Fastest) — Lowest CPU load",
                "Auto (Recommended) — Balances detail and speed automatically",
                "High (Sharpest) — Maximum pose detail",
            ],
            font_heading=self.font_heading,
            parent=row_detail,
        )
        self.cb_infer_quality = SyncedHiddenCombo(self.seg_infer_quality, parent=self.custom_tracking_card)
        self.cb_infer_quality.addItems(["Low (Fastest)", "Auto (Recommended)", "High (Sharpest)"])
        self.cb_infer_quality.currentIndexChanged.connect(self._on_custom_tracking_option_changed)
        self.seg_infer_quality.indexChanged.connect(self.cb_infer_quality.setCurrentIndex)
        row_detail.control_layout.addWidget(self.seg_infer_quality)
        self._tracking_theme_widgets.extend([row_detail, self.seg_infer_quality])
        cust_layout.addWidget(row_detail)

        # Row 2: Body Silhouette (Fast | Accurate)
        row_sil = SettingRow(
            "Body Silhouette",
            "Accurate creates a tighter player cutout in the HUD",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.custom_tracking_card,
        )
        self.seg_silhouette_mode = SegmentedControl(
            ["Fast", "Accurate"],
            tooltips=[
                "Fast (Recommended) — Lightweight retro silhouette",
                "Accurate (Detailed) — Full-resolution smooth cutout",
            ],
            font_heading=self.font_heading,
            parent=row_sil,
        )
        self.cb_silhouette_mode = SyncedHiddenCombo(self.seg_silhouette_mode, parent=self.custom_tracking_card)
        self.cb_silhouette_mode.addItems(["Fast (Recommended)", "Accurate (Detailed)"])
        self.cb_silhouette_mode.currentIndexChanged.connect(self._on_custom_tracking_option_changed)
        self.seg_silhouette_mode.indexChanged.connect(self.cb_silhouette_mode.setCurrentIndex)
        row_sil.control_layout.addWidget(self.seg_silhouette_mode)
        self._tracking_theme_widgets.extend([row_sil, self.seg_silhouette_mode])
        cust_layout.addWidget(row_sil)

        # Row 3: Dancer Lock (Toggle Switch synced with cb_player_lock)
        row_lock = SettingRow(
            "Dancer Lock",
            "Stay focused on you even if someone walks behind you",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.custom_tracking_card,
        )
        self.sw_player_lock = ToggleSwitch("", row_lock)
        self.cb_player_lock = SyncedHiddenCombo(
            self.sw_player_lock,
            toggle_checked_index=0,
            parent=self.custom_tracking_card,
        )
        self.cb_player_lock.addItems(["Enabled (Recommended)", "Disabled"])
        self.cb_player_lock.currentIndexChanged.connect(self._on_custom_tracking_option_changed)
        self.sw_player_lock.stateChanged.connect(
            lambda _state: self.cb_player_lock.setCurrentIndex(0 if self.sw_player_lock.isChecked() else 1)
        )
        row_lock.control_layout.addWidget(self.sw_player_lock)
        self._tracking_theme_widgets.extend([row_lock, self.sw_player_lock])
        cust_layout.addWidget(row_lock)

        layout.addWidget(self.custom_tracking_card)
        layout.addStretch()

        self.scroll_calib = self._create_scroll_page(self.page_calib)
        self.stacked_view.addWidget(self.scroll_calib)
        self._sync_tracking_option_combos()
        self._update_calib_cards_ui()
        self._refresh_tracking_page_theme()

    def _refresh_tracking_page_theme(self) -> None:
        """Refreshes inline colors, headers, rows, and callout banners on the Tracking page from PALETTE."""
        dark = is_dark_mode()

        for widget in getattr(self, "_tracking_theme_widgets", []):
            widget.refresh_theme()
        if hasattr(self, "tracking_players_divider"):
            self.tracking_players_divider.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; border: none;")

        if hasattr(self, "model_dl_box"):
            self.model_dl_box.setStyleSheet(f"""
                QFrame#modelDownloadBox {{
                    background-color: {PALETTE["ps_blue_tint"]};
                    border: 1px solid {PALETTE["ps_blue_border"]};
                    border-radius: 8px;
                }}
            """)
        if hasattr(self, "lbl_model_dl_status"):
            self.lbl_model_dl_status.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10.5px; font-weight: 600; color: {PALETTE['blue_dark']}; background: transparent; border: none;"
            )
        if hasattr(self, "two_player_warn_box"):
            self.two_player_warn_box.setStyleSheet(f"""
                QFrame#twoPlayerWarnBox {{
                    background-color: {PALETTE["status_warn_bg"]};
                    border: 1px solid {PALETTE["status_warn_border"]};
                    border-radius: 11px;
                }}
            """)
        if hasattr(self, "lbl_tp_icon"):
            self.lbl_tp_icon.setStyleSheet(
                f"font-size: 11px; font-weight: bold; color: {'#1C1917' if dark else '#FFFFFF'}; "
                f"background-color: {PALETTE['status_warn']}; border-radius: 10px; border: none;"
            )
        if hasattr(self, "lbl_2p_model_warning"):
            self.lbl_2p_model_warning.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10.5px; font-weight: 600; "
                f"color: {'#FCD34D' if dark else '#92400E'}; background: transparent; border: none;"
            )
        if hasattr(self, "adv_drawer"):
            self.adv_drawer.setStyleSheet(f"""
                QFrame {{
                    background-color: {PALETTE["bg_card"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 8px;
                }}
            """)
        for attr in ("lbl_smooth", "lbl_conf"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {PALETTE['text_main']}; background: transparent; border: none;"
                )
