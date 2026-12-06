"""
Declarative Qt 6 Page 1 Builder: Tracking & Quality Presets.
Constructs the 2x2 Quality Presets grid (Performance, Balanced, High, Custom),
model download & 2P warning banners, 1P/2P selector, automatic height calibration callout,
and the 2x2 Custom Tracking Options card (AI Model, Inference Quality, Silhouette Cutout, Player Lock).
"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QComboBox, QFrame, QSlider
)

from ui.theme import PALETTE, CALIB_PRESETS, is_dark_mode
from ui.widgets import CalibPresetCard, SettingBlock


class UITrackingPageMixin:
    """Declarative builder for Page 1 (Tracking & Calibration)."""

    def _build_calib_view(self):
        """Constructs Page 1: Tracking Quality Presets & Custom Options."""
        self.page_calib = QWidget()
        layout = QVBoxLayout(self.page_calib)
        layout.setContentsMargins(0, 4, 6, 0)
        layout.setSpacing(12)

        main_card = QFrame(self.page_calib)
        main_card.setProperty("class", "card")
        card_layout = QVBoxLayout(main_card)
        card_layout.setContentsMargins(16, 14, 16, 14)
        card_layout.setSpacing(10)

        self.lbl_calib_head = QLabel("Tracking Quality", main_card)
        self.lbl_calib_sub = QLabel("Pick a preset that matches your PC, or fine-tune individual options below.", main_card)
        card_layout.addWidget(self.lbl_calib_head)
        card_layout.addWidget(self.lbl_calib_sub)

        # 4 Quality Preset cards in a crisp 2x2 grid (Performance, Balanced, High, Custom)
        cards_grid = QGridLayout()
        cards_grid.setSpacing(10)
        cards_grid.setColumnStretch(0, 1)
        cards_grid.setColumnStretch(1, 1)

        for idx, (pid, pdata) in enumerate(CALIB_PRESETS.items()):
            pix_act, pix_inact = self.mode_pixmaps.get(pid, (QPixmap(), QPixmap()))
            card = CalibPresetCard(pid, pdata, self.font_heading, self.font_body, pix_act, pix_inact, main_card)
            card.clicked.connect(self._select_calib_preset)
            cards_grid.addWidget(card, idx // 2, idx % 2)
            self.calib_cards[pid] = card

        card_layout.addLayout(cards_grid)

        # On-demand AI Model Download Status Banner (hidden unless downloading Full AI to %APPDATA%)
        self.model_dl_box = QFrame(main_card)
        self.model_dl_box.setObjectName("modelDownloadBox")
        mdl_layout = QHBoxLayout(self.model_dl_box)
        mdl_layout.setContentsMargins(12, 8, 12, 8)
        mdl_layout.setSpacing(10)
        self.lbl_model_dl_status = QLabel("", self.model_dl_box)
        self.lbl_model_dl_status.setWordWrap(True)
        self.lbl_model_dl_status.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 10.5px; font-weight: 600; color: {PALETTE['blue_dark']}; background: transparent; border: none;"
        )
        mdl_layout.addWidget(self.lbl_model_dl_status, stretch=1)
        self.model_dl_box.setVisible(False)
        card_layout.addWidget(self.model_dl_box)

        # 2-Player Lite AI Warning Banner (displayed right below model selection when 2 Players is active)
        self.two_player_warn_box = QFrame(main_card)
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
        card_layout.addWidget(self.two_player_warn_box)

        # Players Mode Selector Block (1 Player Solo / 2 Players Duo)
        self.block_players_mode = SettingBlock(
            "Players",
            "Dance solo or with a friend — both players stay tracked cleanly without swapping places.",
            object_name="settingBlockPlayersMode",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=96,
            spacing=3,
            parent=main_card,
        )
        pm_layout = self.block_players_mode.content_layout

        self.cb_players_mode = QComboBox(self.block_players_mode)
        self.cb_players_mode.setFixedHeight(32)
        self.cb_players_mode.addItems([
            "1 Player",
            "2 Players [Experimental]",
        ])
        curr_mp = max(1, min(2, int(self.cfg.get("max_players", 1))))
        self.cb_players_mode.setCurrentIndex(1 if curr_mp >= 2 else 0)
        self.cb_players_mode.currentIndexChanged.connect(self._on_players_mode_changed)
        pm_layout.addWidget(self.cb_players_mode)
        card_layout.addWidget(self.block_players_mode)

        # Auto-height callout
        self.auto_h_frame = QFrame(main_card)
        ah_layout = QHBoxLayout(self.auto_h_frame)
        ah_layout.setContentsMargins(14, 10, 14, 10)
        ah_layout.setSpacing(10)
        lbl_ruler = QLabel("", self.auto_h_frame)
        lbl_ruler.setVisible(False)
        ah_text = QVBoxLayout()
        ah_text.setSpacing(2)
        self.ah_title = QLabel("Automatic Height Adjustment", self.auto_h_frame)
        self.ah_sub = QLabel(
            "Automatically adapts to your height and room distance while you dance — no manual calibration needed.",
            self.auto_h_frame
        )
        self.ah_sub.setWordWrap(True)
        ah_text.addWidget(self.ah_title)
        ah_text.addWidget(self.ah_sub)
        ah_layout.addLayout(ah_text, stretch=1)
        card_layout.addWidget(self.auto_h_frame)

        # Advanced settings controls (hidden for now per user request)
        self.btn_toggle_adv = QPushButton("Show Advanced Filter Settings ▼", main_card)
        self.btn_toggle_adv.setProperty("class", "btn_secondary")
        self.btn_toggle_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_adv.clicked.connect(self._toggle_advanced_calib)
        self.btn_toggle_adv.setVisible(False)

        # Advanced drawer (hidden for now per user request)
        self.adv_drawer = QFrame(main_card)
        self.adv_drawer.setVisible(False)
        self.adv_drawer.setStyleSheet(f"""
            QFrame {{
                background-color: {PALETTE["bg_card"]};
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 8px;
            }}
        """)
        adv_layout = QVBoxLayout(self.adv_drawer)
        adv_layout.setContentsMargins(14, 10, 14, 10)
        adv_layout.setSpacing(6)

        # Slider 1: Smoothing
        self.lbl_smooth = QLabel("", self.adv_drawer)
        self.lbl_smooth.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        adv_layout.addWidget(self.lbl_smooth)
        self.slider_smooth = QSlider(Qt.Orientation.Horizontal, self.adv_drawer)
        self.slider_smooth.setRange(20, 85)
        self.slider_smooth.setValue(int(self.cfg.get("smoothing_alpha", 0.55) * 100))
        self.slider_smooth.valueChanged.connect(self._on_smooth_slider_changed)
        adv_layout.addWidget(self.slider_smooth)
        self._update_smooth_label(self.cfg.get("smoothing_alpha", 0.55))

        # Slider 2: Confidence
        self.lbl_conf = QLabel("", self.adv_drawer)
        self.lbl_conf.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        adv_layout.addWidget(self.lbl_conf)
        self.slider_conf = QSlider(Qt.Orientation.Horizontal, self.adv_drawer)
        self.slider_conf.setRange(30, 80)
        self.slider_conf.setValue(int(self.cfg.get("detection_confidence", 0.50) * 100))
        self.slider_conf.valueChanged.connect(self._on_conf_slider_changed)
        adv_layout.addWidget(self.slider_conf)
        self._update_conf_label(self.cfg.get("detection_confidence", 0.50))

        # Reset button row (preserved inside hidden legacy drawer)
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

        # Custom Tracking Options Card (2x2 SettingBlocks matching Video & Controller pages)
        self.custom_tracking_card = QFrame(self.page_calib)
        self.custom_tracking_card.setProperty("class", "card")
        cust_layout = QVBoxLayout(self.custom_tracking_card)
        cust_layout.setContentsMargins(16, 14, 16, 14)
        cust_layout.setSpacing(10)

        self.lbl_cust_head = QLabel("Fine-Tune Tracking", self.custom_tracking_card)
        self.lbl_cust_sub = QLabel(
            "Adjust individual options below. Changing any setting switches your preset to Custom.",
            self.custom_tracking_card,
        )
        cust_layout.addWidget(self.lbl_cust_head)
        cust_layout.addWidget(self.lbl_cust_sub)

        # Row 1: Tracking Model + Video Detail
        row_opt_1 = QHBoxLayout()
        row_opt_1.setSpacing(10)

        self.block_ai_model = SettingBlock(
            "Tracking Model",
            "Fast keeps older PCs smooth; Detailed captures subtler hand and arm moves.",
            object_name="settingBlockAiModel",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=108,
            parent=self.custom_tracking_card,
        )
        self.cb_ai_model = QComboBox(self.block_ai_model)
        self.cb_ai_model.setFixedHeight(32)
        self.cb_ai_model.addItems(["Fast (Lite)", "Detailed (Full)"])
        self.cb_ai_model.currentIndexChanged.connect(self._on_custom_tracking_option_changed)
        self.block_ai_model.content_layout.addWidget(self.cb_ai_model)
        row_opt_1.addWidget(self.block_ai_model, stretch=1)

        self.block_infer_quality = SettingBlock(
            "Tracking Detail",
            "Auto adjusts quality on the fly to keep your framerate smooth.",
            object_name="settingBlockInferQuality",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=108,
            parent=self.custom_tracking_card,
        )
        self.cb_infer_quality = QComboBox(self.block_infer_quality)
        self.cb_infer_quality.setFixedHeight(32)
        self.cb_infer_quality.addItems(["Low (Fastest)", "Auto (Recommended)", "High (Sharpest)"])
        self.cb_infer_quality.currentIndexChanged.connect(self._on_custom_tracking_option_changed)
        self.block_infer_quality.content_layout.addWidget(self.cb_infer_quality)
        row_opt_1.addWidget(self.block_infer_quality, stretch=1)

        cust_layout.addLayout(row_opt_1)

        # Row 2: Body Silhouette + Dancer Lock
        row_opt_2 = QHBoxLayout()
        row_opt_2.setSpacing(10)

        self.block_silhouette = SettingBlock(
            "Body Silhouette",
            "Fast uses less PC power; Accurate creates a tighter cutout around you.",
            object_name="settingBlockSilhouette",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=108,
            parent=self.custom_tracking_card,
        )
        self.cb_silhouette_mode = QComboBox(self.block_silhouette)
        self.cb_silhouette_mode.setFixedHeight(32)
        self.cb_silhouette_mode.addItems(["Fast (Recommended)", "Accurate (Detailed)"])
        self.cb_silhouette_mode.currentIndexChanged.connect(self._on_custom_tracking_option_changed)
        self.block_silhouette.content_layout.addWidget(self.cb_silhouette_mode)
        row_opt_2.addWidget(self.block_silhouette, stretch=1)

        self.block_player_lock = SettingBlock(
            "Dancer Lock",
            "Stays focused on you even if someone walks behind you.",
            object_name="settingBlockPlayerLock",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=108,
            parent=self.custom_tracking_card,
        )
        self.cb_player_lock = QComboBox(self.block_player_lock)
        self.cb_player_lock.setFixedHeight(32)
        self.cb_player_lock.addItems(["Enabled (Recommended)", "Disabled"])
        self.cb_player_lock.currentIndexChanged.connect(self._on_custom_tracking_option_changed)
        self.block_player_lock.content_layout.addWidget(self.cb_player_lock)
        row_opt_2.addWidget(self.block_player_lock, stretch=1)

        cust_layout.addLayout(row_opt_2)

        layout.addWidget(self.custom_tracking_card)
        layout.addStretch()

        self.scroll_calib = self._create_scroll_page(self.page_calib)
        self.stacked_view.addWidget(self.scroll_calib)
        self._sync_tracking_option_combos()
        self._update_calib_cards_ui()
        self._refresh_tracking_page_theme()

    def _refresh_tracking_page_theme(self) -> None:
        """Refreshes inline colors and callout banners on the Tracking page from PALETTE."""
        dark = is_dark_mode()
        heading_13 = f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
        body_muted = f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"

        for attr in ("lbl_calib_head", "lbl_cust_head"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(heading_13)
        for attr in ("lbl_calib_sub", "lbl_cust_sub"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(body_muted)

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
        if hasattr(self, "auto_h_frame"):
            self.auto_h_frame.setStyleSheet(f"""
                QFrame {{
                    background-color: {PALETTE["input_bg"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 11px;
                }}
            """)
        if hasattr(self, "ah_title"):
            self.ah_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "ah_sub"):
            self.ah_sub.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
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
