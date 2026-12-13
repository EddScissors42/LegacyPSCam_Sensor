"""
Clean In-App Update Dialog — Legacy PSCam Sensor (Qt 6).

Presents verified Stable/Latest GitHub Release notes, download size, a clean
progress bar (step text + percentage underneath), cancel support, and
automatic restart-and-replace for `--onefile` and `--onedir` builds
(or GitHub browser handoff in developer `source` mode).
"""
from __future__ import annotations

import threading
from typing import Callable, Optional

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from sensor.auto_updater import (
    InstallMode,
    StagedUpdate,
    UpdateCancelledError,
    detect_install_mode,
    download_and_stage_update,
)
from sensor.update_checker import UpdateInfo
from ui.theme import PALETTE, apply_windows_titlebar_theme, is_dark_mode
from version import VERSION_STRING


class UpdateDialog(QDialog):
    """PlayStation/Apple-clean modal for downloading and installing verified app updates."""

    progress_signal = Signal(int, str)
    finished_signal = Signal(bool, object, str)

    def __init__(
        self,
        info: UpdateInfo,
        parent: Optional[QWidget] = None,
        *,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        install_mode: Optional[InstallMode] = None,
        on_open_github: Optional[Callable[[str], None]] = None,
        on_ready_to_install: Optional[Callable[[StagedUpdate], None]] = None,
    ):
        super().__init__(parent)
        self.info = info
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self.install_mode: InstallMode = install_mode or detect_install_mode()
        self._on_open_github = on_open_github
        self._on_ready_to_install = on_ready_to_install
        self._cancel_event = threading.Event()
        self._is_downloading = False
        self._closed = False

        self.setWindowTitle(f"Update Available — {info.tag_name}")
        self.setModal(True)
        self.setMinimumSize(480, 380)
        self.resize(520, 430)
        self.setObjectName("updateDialog")

        self._build_ui()
        self._apply_theme()

        self.progress_signal.connect(self._on_progress)
        self.finished_signal.connect(self._on_download_finished)

        try:
            apply_windows_titlebar_theme(int(self.winId()), is_dark_mode())
        except Exception:
            pass

    def _can_auto_install(self) -> bool:
        if self.install_mode == "source":
            return False
        if not self.info.checksums_url:
            return False
        if self.install_mode == "onedir":
            return bool(self.info.portable_zip_url)
        return bool(self.info.exe_asset_url)

    def _format_size_label(self) -> str:
        size_b = self.info.portable_zip_size if self.install_mode == "onedir" else self.info.exe_asset_size
        if size_b <= 0:
            return ""
        return f"{size_b / (1024 * 1024):.1f} MB"

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 20)
        root.setSpacing(14)

        # Header
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(10)
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)

        self.lbl_title = QLabel(f"Update {self.info.tag_name}", self)
        hdr_col.addWidget(self.lbl_title)

        size_txt = self._format_size_label()
        mode_hint = (
            "Portable Folder Update"
            if self.install_mode == "onedir"
            else ("Standalone App Update" if self.install_mode == "onefile" else "GitHub Release")
        )
        sub_parts = [f"Current: {VERSION_STRING}", mode_hint]
        if size_txt:
            sub_parts.append(size_txt)
        self.lbl_sub = QLabel("  •  ".join(sub_parts), self)
        hdr_col.addWidget(self.lbl_sub)
        hdr_row.addLayout(hdr_col, 1)

        self.lbl_badge = QLabel("STABLE", self)
        self.lbl_badge.setObjectName("updateStableBadge")
        hdr_row.addWidget(self.lbl_badge, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(hdr_row)

        # Release notes box
        self.notes_view = QTextBrowser(self)
        self.notes_view.setObjectName("updateNotesBox")
        self.notes_view.setOpenExternalLinks(True)
        notes_md = (self.info.release_notes or "").strip()
        if notes_md:
            self.notes_view.setMarkdown(notes_md)
        else:
            self.notes_view.setPlainText(
                f"A new stable version ({self.info.tag_name}) of Legacy PSCam Sensor is available."
            )
        root.addWidget(self.notes_view, 1)

        # Clean progress card (hidden until download starts)
        self.progress_box = QFrame(self)
        self.progress_box.setObjectName("updateProgressBox")
        prog_lay = QVBoxLayout(self.progress_box)
        prog_lay.setContentsMargins(14, 10, 14, 10)
        prog_lay.setSpacing(6)

        self.progress_bar = QProgressBar(self.progress_box)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        prog_lay.addWidget(self.progress_bar)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 0)
        meta_row.setSpacing(8)
        self.lbl_step = QLabel("Preparing update...", self.progress_box)
        self.lbl_pct = QLabel("0%", self.progress_box)
        self.lbl_pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        meta_row.addWidget(self.lbl_step, 1)
        meta_row.addWidget(self.lbl_pct)
        prog_lay.addLayout(meta_row)

        self.progress_box.setVisible(False)
        root.addWidget(self.progress_box)

        # Status / error message label (hidden unless needed)
        self.lbl_error = QLabel("", self)
        self.lbl_error.setWordWrap(True)
        self.lbl_error.setVisible(False)
        root.addWidget(self.lbl_error)

        # Action footer
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.btn_github = QPushButton("Open on GitHub", self)
        self.btn_github.setObjectName("updateSecondaryBtn")
        self.btn_github.setFixedHeight(38)
        self.btn_github.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_github.clicked.connect(self._handle_open_github)
        btn_row.addWidget(self.btn_github)

        btn_row.addStretch(1)

        self.btn_later = QPushButton("Later", self)
        self.btn_later.setObjectName("updateSecondaryBtn")
        self.btn_later.setFixedHeight(38)
        self.btn_later.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_later.clicked.connect(self._handle_later_or_cancel)
        btn_row.addWidget(self.btn_later)

        self.btn_install = QPushButton("Download & Install", self)
        self.btn_install.setObjectName("updatePrimaryBtn")
        self.btn_install.setFixedHeight(38)
        self.btn_install.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_install.clicked.connect(self._start_download)
        if not self._can_auto_install():
            self.btn_install.setVisible(False)
        btn_row.addWidget(self.btn_install)

        root.addLayout(btn_row)

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            f"""
            QDialog#updateDialog {{
                background-color: {PALETTE['bg_window']};
                color: {PALETTE['text_main']};
                font-family: '{self.font_body}';
            }}
            QLabel#updateStableBadge {{
                font-family: '{self.font_heading}';
                background-color: {PALETTE['status_ok_bg']};
                color: {PALETTE['status_ok']};
                border: 1px solid {PALETTE['status_ok_border']};
                border-radius: 9px;
                padding: 3px 10px;
                font-size: 11px;
                font-weight: 700;
            }}
            QTextBrowser#updateNotesBox {{
                font-family: '{self.font_body}';
                font-size: 12.5px;
                background-color: {PALETTE['bg_card']};
                color: {PALETTE['text_main']};
                border: 1px solid {PALETTE['border_subtle']};
                border-radius: 12px;
                padding: 10px 12px;
            }}
            QFrame#updateProgressBox {{
                background-color: {PALETTE['bg_card_subtle']};
                border: 1px solid {PALETTE['border_subtle']};
                border-radius: 12px;
            }}
            QPushButton#updatePrimaryBtn {{
                font-family: '{self.font_heading}';
                font-size: 12.5px;
                font-weight: 700;
                background-color: {PALETTE['ps_blue']};
                color: #FFFFFF;
                border: none;
                border-radius: 10px;
                padding: 0px 18px;
            }}
            QPushButton#updatePrimaryBtn:hover {{
                background-color: {PALETTE['ps_blue_hover']};
            }}
            QPushButton#updatePrimaryBtn:disabled {{
                background-color: {PALETTE['border_subtle']};
                color: {PALETTE['text_dim']};
            }}
            QPushButton#updateSecondaryBtn {{
                font-family: '{self.font_heading}';
                font-size: 12px;
                font-weight: 600;
                background-color: {PALETTE['bg_sidebar_btn']};
                color: {PALETTE['text_main']};
                border: 1px solid {PALETTE['border_subtle']};
                border-radius: 10px;
                padding: 0px 14px;
            }}
            QPushButton#updateSecondaryBtn:hover {{
                background-color: {PALETTE['bg_sidebar_btn_hover']};
            }}
            """
        )
        self.lbl_title.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 20px; font-weight: 600; color: {PALETTE['ps_blue']}; background: transparent;"
        )
        self.lbl_sub.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11.5px; color: {PALETTE['text_muted']}; background: transparent;"
        )
        self.lbl_step.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        self.lbl_error.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11.5px; color: {PALETTE['status_err']}; background: transparent;"
        )
        self._style_progress_bar(0)

    def _style_progress_bar(self, pct: int) -> None:
        bar_color = PALETTE["status_ok"] if pct >= 100 else PALETTE["ps_blue"]
        self.progress_bar.setStyleSheet(
            f"""
            QProgressBar {{
                background-color: {PALETTE['border_subtle']};
                border: none;
                border-radius: 3px;
            }}
            QProgressBar::chunk {{
                background-color: {bar_color};
                border-radius: 3px;
            }}
            """
        )
        self.lbl_pct.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {bar_color}; background: transparent; border: none;"
        )

    def _handle_open_github(self) -> None:
        if self._on_open_github is not None and self.info.release_url:
            self._on_open_github(self.info.release_url)

    def _mark_closed_and_cancel(self) -> None:
        self._closed = True
        if self._is_downloading:
            self._cancel_event.set()

    def reject(self) -> None:
        self._mark_closed_and_cancel()
        super().reject()

    def closeEvent(self, event) -> None:
        self._mark_closed_and_cancel()
        super().closeEvent(event)

    def _handle_later_or_cancel(self) -> None:
        if self._is_downloading:
            self._cancel_event.set()
            self.btn_later.setEnabled(False)
            self.lbl_step.setText("Cancelling download...")
            return
        self.reject()

    def _start_download(self) -> None:
        if self._is_downloading or self._closed:
            return
        self._is_downloading = True
        self._cancel_event.clear()
        self.lbl_error.setVisible(False)
        self.btn_install.setEnabled(False)
        self.btn_install.setText("Downloading...")
        self.btn_later.setText("Cancel")
        self.progress_box.setVisible(True)
        self._on_progress(2, "Starting update download...")

        def _safe_emit_progress(p: int, s: str) -> None:
            if self._closed:
                return
            try:
                self.progress_signal.emit(p, s)
            except RuntimeError:
                pass

        def _safe_emit_finished(ok: bool, staged: object, err: str) -> None:
            if self._closed:
                return
            try:
                self.finished_signal.emit(ok, staged, err)
            except RuntimeError:
                pass

        def _worker():
            try:
                staged = download_and_stage_update(
                    self.info,
                    install_mode=self.install_mode,
                    progress_callback=_safe_emit_progress,
                    cancel_event=self._cancel_event,
                )
                _safe_emit_finished(True, staged, "")
            except UpdateCancelledError as exc:
                _safe_emit_finished(False, None, str(exc))
            except Exception as exc:
                _safe_emit_finished(False, None, str(exc))

        threading.Thread(target=_worker, daemon=True, name="AutoUpdateDownloadThread").start()

    @Slot(int, str)
    def _on_progress(self, pct: int, step_text: str) -> None:
        if self._closed:
            return
        val = max(0, min(100, int(pct)))
        self.progress_bar.setValue(val)
        self._style_progress_bar(val)
        self.lbl_step.setText(str(step_text))
        self.lbl_pct.setText(f"{val}%")

    @Slot(bool, object, str)
    def _on_download_finished(self, ok: bool, staged: object, err_msg: str) -> None:
        self._is_downloading = False
        if self._closed:
            return
        if ok and isinstance(staged, StagedUpdate):
            self._on_progress(100, "Restarting to finish update...")
            if self._on_ready_to_install is not None:
                self._on_ready_to_install(staged)
            self.accept()
            return

        self.progress_box.setVisible(False)
        self.btn_install.setEnabled(True)
        self.btn_install.setText("Download & Install")
        self.btn_later.setEnabled(True)
        self.btn_later.setText("Later")
        if err_msg and "cancelled" not in err_msg.lower():
            self.lbl_error.setText(err_msg)
            self.lbl_error.setVisible(True)


__all__ = ["UpdateDialog"]
