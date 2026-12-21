"""
Skalitz Studio — Qt interface (development tool, never packaged, never imported by the app).

Layout after Kinect Studio 2.0: top tabs (MONITOR / LOG), a side panel with the connection, the streams and live
telemetry, and the monitor area with 2D View / 3D View / Room Radar and their toolbars. The camera and the tracker
run on a worker thread (StudioWorker); the Qt thread only draws the views, so the window never freezes.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import skalitz_studio as core

ROOT = core.PROJECT_ROOT
ACCENT = "#1565C0"
ZOOM_STEPS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
SOURCES = (("PS4 Camera", "pscam", None), ("Webcam 0", "webcam", 0), ("Webcam 1", "webcam", 1),
           ("Webcam 2", "webcam", 2), ("Webcam 3", "webcam", 3))

QSS = f"""
QWidget {{ color: #222; }}
QMainWindow, QWidget#Root, QWidget#Page {{ background: #E6E6E6; }}
QWidget#TabBar {{ background: #E6E6E6; border-bottom: 1px solid #BDBDBD; }}
QPushButton#Brand {{ background: {ACCENT}; color: white; border: none; padding: 7px 24px; font-weight: 600;
    letter-spacing: 1px; }}
QPushButton#Brand::menu-indicator {{ image: none; width: 0; }}
QPushButton#TopTab {{ background: transparent; border: 1px solid transparent; border-bottom: none;
    padding: 7px 20px; color: #333; }}
QPushButton#TopTab:checked {{ background: white; border: 1px solid #BDBDBD; border-bottom: 1px solid white;
    color: {ACCENT}; }}
QFrame#Card {{ background: white; border: 1px solid #D3D3D3; }}
QPushButton#ViewTab {{ background: transparent; border: 1px solid transparent; padding: 6px 16px; color: #808080;
    font-size: 15px; }}
QPushButton#ViewTab:checked {{ border: 1px solid #CFCFCF; color: {ACCENT}; }}
QPushButton#Tool {{ background: white; border: 1px solid #A0A0A0; padding: 3px 8px; min-width: 22px;
    min-height: 22px; }}
QPushButton#Tool:hover {{ border-color: {ACCENT}; }}
QPushButton#Tool:checked {{ background: {ACCENT}; color: white; border-color: {ACCENT}; }}
QPushButton#Connect {{ background: white; border: 1px solid #A0A0A0; padding: 5px 10px; }}
QPushButton#Connect:hover {{ border-color: {ACCENT}; }}
QComboBox {{ background: white; border: 1px solid #A0A0A0; padding: 3px 8px; min-height: 22px; }}
QListWidget {{ border: 1px solid #A0A0A0; background: white; }}
QListWidget::item {{ padding: 4px 2px; }}
QLabel#Section {{ color: #666; font-weight: 600; }}
QLabel#Status {{ font-size: 13px; }}
QPlainTextEdit {{ background: white; border: 1px solid #D3D3D3; font-family: Consolas, monospace; }}
QStatusBar {{ background: #E6E6E6; color: #444; }}
"""


# ============================================================== log capture
class LogBuffer:
    """Keeps the last lines printed by the studio, the tracker and the camera (shown in the LOG tab)."""

    def __init__(self, maxlen: int = 3000):
        self.lines: deque = deque(maxlen=maxlen)
        self.total = 0
        self._lock = threading.Lock()
        self._partial = ""

    def write(self, text: str) -> None:
        with self._lock:
            self._partial += text
            while "\n" in self._partial:
                line, self._partial = self._partial.split("\n", 1)
                if line.strip():
                    self.lines.append(time.strftime("%H:%M:%S  ") + line)
                    self.total += 1

    def since(self, count: int) -> Tuple[List[str], int]:
        with self._lock:
            new = min(self.total - count, len(self.lines))
            return (list(self.lines)[-new:] if new > 0 else []), self.total


class _Tee:
    """stdout/stderr replacement that also feeds the LOG tab (the original stream is None under pythonw)."""

    def __init__(self, original, buffer: LogBuffer):
        self.original = original
        self.buffer = buffer

    def write(self, text):
        self.buffer.write(str(text))
        if self.original is not None:
            try:
                self.original.write(text)
            except Exception:
                pass
        return len(text)

    def flush(self):
        if self.original is not None:
            try:
                self.original.flush()
            except Exception:
                pass


# ============================================================== worker
class StudioWorker:
    """Builds the StudioApp (camera + tracker) and runs read -> compute -> commit on its own thread."""

    def __init__(self, factory: Callable[[], "core.StudioApp"], label: str):
        self.factory = factory
        self.label = label
        self.app: Optional[core.StudioApp] = None
        self.state = "connecting"      # connecting | connected | error | stopped
        self.error = ""
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="SkalitzStudioWorker")

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        try:
            self.app = self.factory()
        except Exception as e:
            self.state, self.error = "error", str(e)
            print(f"[STUDIO] could not open {self.label}: {e}")
            traceback.print_exc()
            return
        self.state = "connected"
        print(f"[STUDIO] connected: {self.label}")
        app = self.app
        last_err = 0.0
        try:
            while not self._stop.is_set():
                try:
                    app.run_actions()
                    if app.frozen:
                        time.sleep(0.02)
                        continue
                    got = app.read_camera()
                    if got is None:
                        wait = getattr(app.camera, "wait_for_new_frame", None)
                        if wait is not None:
                            wait(0.02)
                        else:
                            time.sleep(0.005)
                        continue
                    app.commit(got[0], got[1], app.compute(*got))
                except Exception as e:
                    if time.time() - last_err > 5.0:
                        print(f"[STUDIO] frame error: {e}")
                        last_err = time.time()
                    time.sleep(0.05)
        finally:
            app.close()
            self.state = "stopped"

    def stop(self, timeout: float = 6.0) -> None:
        self._stop.set()
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout)


# ============================================================== image view
class ImageView(QWidget):
    """Draws a BGR numpy image on a dark grey canvas and reports mouse events in image coordinates."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(False)
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._img: Optional[np.ndarray] = None
        self._qimg: Optional[QImage] = None
        self.origin = QPoint(0, 0)       # where the image's top-left sits in the widget
        self.placeholder = "Not connected"
        self.on_press: Optional[Callable] = None
        self.on_move: Optional[Callable] = None
        self.on_release: Optional[Callable] = None
        self.on_wheel: Optional[Callable] = None
        self.on_double: Optional[Callable] = None
        self.pan = QPoint(0, 0)

    def set_image(self, img: Optional[np.ndarray]) -> None:
        if img is None:
            self._img = self._qimg = None
        else:
            self._img = np.ascontiguousarray(img)
            h, w = self._img.shape[:2]
            self._qimg = QImage(self._img.data, w, h, 3 * w, QImage.Format.Format_BGR888)
        self.update()

    def image_size(self) -> Tuple[int, int]:
        return (0, 0) if self._img is None else (self._img.shape[1], self._img.shape[0])

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#4B4B4B"))
        if self._qimg is None:
            p.setPen(QColor("#C8C8C8"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
        else:
            iw, ih = self.image_size()
            self.origin = QPoint((self.width() - iw) // 2 + self.pan.x(), (self.height() - ih) // 2 + self.pan.y())
            p.drawImage(self.origin, self._qimg)
        p.end()

    def _local(self, ev) -> Tuple[int, int]:
        pos = ev.position().toPoint()
        return pos.x() - self.origin.x(), pos.y() - self.origin.y()

    def mousePressEvent(self, ev):
        if self.on_press:
            self.on_press(ev.button(), *self._local(ev), ev.position().toPoint())

    def mouseMoveEvent(self, ev):
        if self.on_move:
            self.on_move(ev.buttons(), *self._local(ev), ev.position().toPoint())

    def mouseReleaseEvent(self, ev):
        if self.on_release:
            self.on_release(ev.button())

    def mouseDoubleClickEvent(self, ev):
        if self.on_double:
            self.on_double(ev.button(), *self._local(ev))

    def wheelEvent(self, ev):
        if self.on_wheel:
            self.on_wheel(ev.angleDelta().y())


def _tool(text: str, tip: str, checkable: bool = False) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName("Tool")
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return b


# ============================================================== main window
class StudioWindow(QMainWindow):
    STREAMS = (("Body (skeleton)", "show_skeleton"), ("Silhouette overlay", "show_mask"),
               ("Stereo depth", "depth_enabled"), ("Room memory", "cloud_memory"),
               ("Flat surfaces (walls)", "flatten_planes"))

    def __init__(self, log: LogBuffer, source: Tuple[str, int, str, int], app_factory=None, autoconnect=True):
        super().__init__()
        self.log = log
        self._log_seen = 0
        self._factory_override = app_factory
        self.worker: Optional[StudioWorker] = None
        self.mode = "2d"           # 2d | 3d | radar
        self.stream2d = "rgb"      # rgb | depth
        self.zoom: Optional[float] = None   # None = zoom to fit
        self._drag: Optional[Tuple[str, QPoint]] = None
        self._applied = False
        self.setWindowTitle("Skalitz Studio")
        icon = ROOT / "assets" / "icons" / "app_icon.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1440, 860)
        self._build(source)
        self.setStyleSheet(QSS)
        self._shortcuts()
        self.render_timer = QTimer(self, interval=33, timeout=self._render_tick)
        self.info_timer = QTimer(self, interval=250, timeout=self._info_tick)
        self.render_timer.start()
        self.info_timer.start()
        if autoconnect:
            self.connect_source()

    # ------------------------------------------------------------ build
    def _build(self, source: Tuple[str, int, str, int]) -> None:
        root = QWidget(objectName="Root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        tabbar = QWidget(objectName="TabBar")
        tl = QHBoxLayout(tabbar)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(4)
        self.brand = QPushButton("SKALITZ", objectName="Brand")
        menu = QMenu(self)
        menu.addAction("Save snapshot", self.snapshot)
        menu.addAction("Open snapshots folder", self.open_snapshots)
        menu.addSeparator()
        menu.addAction("Exit", self.close)
        self.brand.setMenu(menu)
        tl.addWidget(self.brand)
        self.top_tabs: Dict[str, QPushButton] = {}
        for key, label in (("monitor", "MONITOR"), ("log", "LOG")):
            b = QPushButton(label, objectName="TopTab", checkable=True)
            b.clicked.connect(lambda _c=False, k=key: self.set_page(k))
            tl.addWidget(b)
            self.top_tabs[key] = b
        tl.addStretch(1)
        outer.addWidget(tabbar)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_monitor(source))
        self.pages.addWidget(self._build_log())
        outer.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self.status_left = QLabel("")
        self.status_right = QLabel("")
        self.statusBar().addWidget(self.status_left, 1)
        self.statusBar().addPermanentWidget(self.status_right)
        self.set_page("monitor")

    def _build_monitor(self, source: Tuple[str, int, str, int]) -> QWidget:
        page = QWidget(objectName="Page")
        lay = QHBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(14)

        # ---- side panel
        side = QFrame(objectName="Card")
        side.setFixedWidth(320)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(14, 14, 14, 14)
        sl.setSpacing(10)
        row = QHBoxLayout()
        self.connect_btn = QPushButton("Connect", objectName="Connect")
        self.connect_btn.clicked.connect(self.toggle_connection)
        self.status_label = QLabel("Not connected", objectName="Status")
        row.addWidget(self.connect_btn)
        row.addWidget(self.status_label, 1)
        sl.addLayout(row)
        self.source_combo = QComboBox()
        for label, _m, _i in SOURCES:
            self.source_combo.addItem(label)
        mode, index, eye, orientation = source
        for i, (_label, m, idx) in enumerate(SOURCES):
            if m == mode and (idx is None or idx == index):
                self.source_combo.setCurrentIndex(i)
        self.eye_combo = QComboBox()
        self.eye_combo.addItems(["Right eye", "Left eye"])
        self.eye_combo.setCurrentIndex(0 if eye == "right" else 1)
        self._orientation = orientation
        src_row = QHBoxLayout()
        src_row.addWidget(self.source_combo, 2)
        src_row.addWidget(self.eye_combo, 1)
        sl.addLayout(src_row)
        self.source_combo.currentIndexChanged.connect(lambda _i: self._source_changed())
        self.eye_combo.currentIndexChanged.connect(lambda _i: self._source_changed())

        self.streams_label = QLabel("", objectName="Section")
        sl.addWidget(self.streams_label)
        self.stream_list = QListWidget()
        self.stream_list.setFixedHeight(len(self.STREAMS) * 30 + 6)
        for label, attr in self.STREAMS:
            it = QListWidgetItem(label)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if attr != "show_mask" else Qt.CheckState.Unchecked)
            it.setData(Qt.ItemDataRole.UserRole, attr)
            self.stream_list.addItem(it)
        self.stream_list.itemChanged.connect(self._stream_toggled)
        sl.addWidget(self.stream_list)
        self._update_streams_label()

        sl.addWidget(QLabel("TELEMETRY", objectName="Section"))
        self.telemetry = QLabel("")
        self.telemetry.setTextFormat(Qt.TextFormat.RichText)
        self.telemetry.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.telemetry.setWordWrap(True)
        sl.addWidget(self.telemetry, 1)
        lay.addWidget(side)

        # ---- monitor area
        card = QFrame(objectName="Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(16, 14, 16, 10)
        self.view_tabs: Dict[str, QPushButton] = {}
        for key, label in (("2d", "Monitor 2D View"), ("3d", "Monitor 3D View"), ("radar", "Room Radar")):
            b = QPushButton(label, objectName="ViewTab", checkable=True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _c=False, k=key: self.set_mode(k))
            head.addWidget(b)
            self.view_tabs[key] = b
        head.addStretch(1)
        cl.addLayout(head)
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color: #DDDDDD;")
        cl.addWidget(line)

        bar = QHBoxLayout()
        bar.setContentsMargins(12, 8, 12, 8)
        bar.setSpacing(6)
        self.toolbars = QStackedWidget()
        self.toolbars.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.toolbars.addWidget(self._toolbar_2d())
        self.toolbars.addWidget(self._toolbar_3d())
        self.toolbars.addWidget(self._toolbar_radar())
        bar.addWidget(self.toolbars, 1)
        self.freeze_btn = _tool("Freeze", "Freeze / resume the picture (Space)", checkable=True)
        self.freeze_btn.toggled.connect(self.set_frozen)
        bar.addWidget(self.freeze_btn)
        for text, tip, fn in (("Snapshot", "Save RGB, depth, 3D view, .ply and JSON (S)", self.snapshot),
                              ("Recalibrate", "Reset skeleton calibration and the room (C)", self.recalibrate),
                              ("Rotate 90°", "Rotate the camera picture (O)", self.rotate),
                              ("Full screen", "Full screen (F11, Esc leaves)", self.toggle_fullscreen)):
            b = _tool(text, tip)
            b.clicked.connect(fn)
            bar.addWidget(b)
        cl.addLayout(bar)

        self.view = ImageView()
        self.view.on_press = self._press
        self.view.on_move = self._move
        self.view.on_release = self._release
        self.view.on_wheel = self._wheel
        self.view.on_double = self._double
        cl.addWidget(self.view, 1)
        lay.addWidget(card, 1)
        self.set_mode("2d")
        return page

    def _toolbar_2d(self) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        h.addWidget(QLabel("MONITOR:"))
        self.monitor_name = QLabel("<b>COLOR</b>")
        h.addWidget(self.monitor_name)
        h.addSpacing(8)
        self.stream_combo = QComboBox()
        self.stream_combo.addItems(["Color + Body", "Depth"])
        self.stream_combo.currentIndexChanged.connect(self._stream2d_changed)
        h.addWidget(self.stream_combo)
        h.addSpacing(10)
        minus = _tool("−", "Zoom out")
        minus.clicked.connect(lambda: self.step_zoom(-1))
        self.zoom_combo = QComboBox()
        self.zoom_combo.addItem("Zoom to fit")
        for z in ZOOM_STEPS:
            self.zoom_combo.addItem(f"{int(z * 100)}%")
        self.zoom_combo.currentIndexChanged.connect(self._zoom_changed)
        plus = _tool("+", "Zoom in")
        plus.clicked.connect(lambda: self.step_zoom(1))
        h.addWidget(minus)
        h.addWidget(self.zoom_combo)
        h.addWidget(plus)
        h.addStretch(1)
        return w

    def _toolbar_3d(self) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        reset = _tool("Reset view", "Back to the camera's point of view (double-click)")
        reset.clicked.connect(self.reset_view)
        h.addWidget(reset)
        h.addSpacing(8)
        h.addWidget(QLabel("Shade:"))
        self.shade_combo = QComboBox()
        self.shade_combo.addItems(["Camera brightness", "Distance"])
        self.shade_combo.currentIndexChanged.connect(lambda i: self._set_attr("gray_by_depth", i == 1))
        h.addWidget(self.shade_combo)
        h.addSpacing(8)
        self.hq_check = QCheckBox(f"HQ depth ({core.SGBM_HQ[0]}×{core.SGBM_HQ[1]})")
        self.hq_check.setChecked(True)
        self.hq_check.toggled.connect(self.set_hq)
        h.addWidget(self.hq_check)
        h.addStretch(1)
        h.addWidget(QLabel("drag: rotate · right-drag: pan · wheel: zoom"))
        return w

    def _toolbar_radar(self) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QLabel("Top-down view of the room (X × Z), camera at the bottom"))
        h.addStretch(1)
        return w

    def _build_log(self) -> QWidget:
        page = QWidget(objectName="Page")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        lay.addWidget(self.log_view)
        return page

    def _shortcuts(self) -> None:
        keys = {
            "Space": lambda: self.freeze_btn.toggle(), "S": self.snapshot, "C": self.recalibrate, "O": self.rotate,
            "R": lambda: self.hq_check.toggle(), "M": lambda: self._toggle_stream("show_mask"),
            "A": lambda: self._toggle_stream("cloud_memory"), "B": lambda: self._toggle_stream("show_skeleton"),
            "W": lambda: self._toggle_stream("flatten_planes"),
            "T": lambda: self.shade_combo.setCurrentIndex(1 - self.shade_combo.currentIndex()),
            "1": lambda: self.set_mode("2d"), "2": lambda: self.set_mode("3d"), "3": lambda: self.set_mode("radar"),
            "F11": self.toggle_fullscreen, "Escape": self._escape,
        }
        for seq, fn in keys.items():
            QShortcut(QKeySequence(seq), self, activated=fn)

    # ------------------------------------------------------------ state helpers
    @property
    def app(self) -> Optional[core.StudioApp]:
        w = self.worker
        return w.app if w is not None and w.state == "connected" else None

    def set_page(self, key: str) -> None:
        for k, b in self.top_tabs.items():
            b.setChecked(k == key)
        self.pages.setCurrentIndex(0 if key == "monitor" else 1)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        for k, b in self.view_tabs.items():
            b.setChecked(k == mode)
        self.toolbars.setCurrentIndex({"2d": 0, "3d": 1, "radar": 2}[mode])
        self.view.pan = QPoint(0, 0)
        self._drag = None

    def _stream2d_changed(self, i: int) -> None:
        self.stream2d = "rgb" if i == 0 else "depth"
        self.monitor_name.setText("<b>COLOR</b>" if i == 0 else "<b>DEPTH</b>")
        self.view.pan = QPoint(0, 0)

    def _zoom_changed(self, i: int) -> None:
        self.zoom = None if i == 0 else ZOOM_STEPS[i - 1]
        self.view.pan = QPoint(0, 0)

    def step_zoom(self, direction: int) -> None:
        i = self.zoom_combo.currentIndex()
        if i == 0:
            i = 1 + ZOOM_STEPS.index(1.0)
        self.zoom_combo.setCurrentIndex(int(np.clip(i + direction, 1, len(ZOOM_STEPS))))

    def _set_attr(self, attr: str, value) -> None:
        app = self.app
        if app is not None:
            setattr(app, attr, value)

    def _stream_toggled(self, item: QListWidgetItem) -> None:
        self._set_attr(item.data(Qt.ItemDataRole.UserRole), item.checkState() == Qt.CheckState.Checked)
        self._update_streams_label()

    def _toggle_stream(self, attr: str) -> None:
        for i in range(self.stream_list.count()):
            it = self.stream_list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == attr:
                it.setCheckState(Qt.CheckState.Unchecked if it.checkState() == Qt.CheckState.Checked
                                 else Qt.CheckState.Checked)

    def _update_streams_label(self) -> None:
        n = self.stream_list.count()
        on = sum(self.stream_list.item(i).checkState() == Qt.CheckState.Checked for i in range(n))
        self.streams_label.setText(f"{n} STREAMS  ({on} on, {n - on} off)")

    def _apply_ui_state(self, app: core.StudioApp) -> None:
        """Pushes the panel's toggles into a freshly connected app."""
        for i in range(self.stream_list.count()):
            it = self.stream_list.item(i)
            setattr(app, it.data(Qt.ItemDataRole.UserRole), it.checkState() == Qt.CheckState.Checked)
        app.gray_by_depth = self.shade_combo.currentIndex() == 1
        app.hq = self.hq_check.isChecked()

    # ------------------------------------------------------------ connection
    def current_source(self) -> Tuple[str, int, str, int, str]:
        label, mode, idx = SOURCES[self.source_combo.currentIndex()]
        eye = "right" if self.eye_combo.currentIndex() == 0 else "left"
        index = idx if idx is not None else int(core.load_app_settings().get("camera_index", 0) or 0)
        return mode, index, eye, self._orientation, label

    def connect_source(self) -> None:
        mode, index, eye, orientation, label = self.current_source()
        if self._factory_override is not None:
            factory = self._factory_override
        else:
            def factory():
                return core.StudioApp(mode, index, eye=eye, orientation=orientation)
        new = StudioWorker(factory, label)
        old, self.worker = self.worker, new
        self._applied = False

        def swap():
            if old is not None:
                old.stop()          # the camera is exclusive: release it before opening it again
            new.start()

        threading.Thread(target=swap, daemon=True, name="SkalitzStudioConnect").start()

    def disconnect_source(self) -> None:
        old, self.worker = self.worker, None
        if old is not None:
            threading.Thread(target=old.stop, daemon=True, name="SkalitzStudioDisconnect").start()

    def toggle_connection(self) -> None:
        if self.worker is None or self.worker.state in ("error", "stopped"):
            self.connect_source()
        else:
            self.disconnect_source()

    def _source_changed(self) -> None:
        if self.worker is not None:
            self.connect_source()

    # ------------------------------------------------------------ actions
    def set_frozen(self, on: bool) -> None:
        self._set_attr("frozen", bool(on))

    def set_hq(self, on: bool) -> None:
        app = self.app
        if app is not None:
            app.queue(lambda: app.set_hq(on))

    def snapshot(self) -> None:
        app = self.app
        if app is not None:
            app.queue(lambda: print(f"[STUDIO] snapshot saved: {app.save_snapshot()}"))

    def open_snapshots(self) -> None:
        core.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(str(core.SNAPSHOT_DIR))

    def recalibrate(self) -> None:
        app = self.app
        if app is not None:
            app.queue(app.recalibrate)

    def rotate(self) -> None:
        app = self.app
        if app is not None:
            self._orientation = (self._orientation + 90) % 360
            app.queue(app.rotate)

    def reset_view(self) -> None:
        app = self.app
        if app is not None:
            with app.lock:
                app.view3d.reset()

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _escape(self) -> None:
        if self.isFullScreen():
            self.showNormal()

    # ------------------------------------------------------------ mouse
    def _panel_name(self) -> str:
        return {"2d": self.stream2d, "3d": "3d", "radar": "radar"}[self.mode]

    def _press(self, button, x: int, y: int, wpos: QPoint) -> None:
        app = self.app
        if app is None:
            return
        if self.mode == "3d":
            self._drag = ("orbit" if button == Qt.MouseButton.LeftButton else "pan", wpos)
        elif self.mode == "2d":
            if button == Qt.MouseButton.LeftButton:
                iw, ih = self.view.image_size()
                if 0 <= x < iw and 0 <= y < ih:
                    with app.lock:
                        app._probe_click((self.stream2d, x, y, iw, ih))
            else:
                self._drag = ("pan2d", wpos)

    def _move(self, _buttons, _x: int, _y: int, wpos: QPoint) -> None:
        app = self.app
        if self._drag is None or app is None:
            return
        kind, last = self._drag
        dx, dy = wpos.x() - last.x(), wpos.y() - last.y()
        if kind == "pan2d":
            self.view.pan += QPoint(dx, dy)
        else:
            with app.lock:
                if kind == "orbit":
                    app.view3d.orbit(dx, dy)
                else:
                    app.view3d.pan(dx, dy)
        self._drag = (kind, wpos)

    def _release(self, _button) -> None:
        self._drag = None

    def _wheel(self, delta: int) -> None:
        app = self.app
        if self.mode == "3d" and app is not None:
            with app.lock:
                app.view3d.zoom(1.0 if delta > 0 else -1.0)
        elif self.mode == "2d":
            self.step_zoom(1 if delta > 0 else -1)

    def _double(self, button, _x: int, _y: int) -> None:
        if self.mode == "3d" and button == Qt.MouseButton.LeftButton:
            self.reset_view()

    # ------------------------------------------------------------ timers
    def _render_size(self, app: core.StudioApp) -> Tuple[int, int]:
        vw, vh = max(64, self.view.width()), max(64, self.view.height())
        if self.mode != "2d" or self.zoom is None or app.frame is None:
            return vw, vh
        fh, fw = app.frame.shape[:2]
        extra = 60 if self.stream2d == "depth" else 0
        return int(fw * self.zoom) + extra, int(fh * self.zoom)

    def _render_tick(self) -> None:
        w = self.worker
        app = self.app
        if app is not None and not self._applied:
            self._apply_ui_state(app)
            self._applied = True
        if app is None:
            self.view.placeholder = {"connecting": f"Connecting to {w.label}…" if w else "",
                                     "error": f"Could not open {w.label if w else ''}: {w.error if w else ''}",
                                     "stopped": "Not connected"}.get(w.state if w else "stopped", "Not connected")
            self.view.set_image(None)
            return
        if self.pages.currentIndex() != 0:
            return
        rw, rh = self._render_size(app)
        img = app.render_panel(self._panel_name(), rw, rh)
        if img is None:
            self.view.placeholder = "Waiting for frames…"
        self.view.set_image(img)

    def _info_tick(self) -> None:
        w = self.worker
        state = w.state if w else "stopped"
        label = w.label if w else ""
        text = {"connecting": f"Connecting… ({label})", "connected": f"Connected: {label}",
                "error": "Not connected (error)", "stopped": "Not connected"}[state]
        self.status_label.setText(text)
        self.connect_btn.setText("Disconnect" if state in ("connecting", "connected") else "Connect")
        app = self.app
        if app is not None:
            items = app.telemetry_items()
            rows = "".join(f"<tr><td style='color:#777;padding-right:10px'>{k}</td><td>{v}</td></tr>" for k, v in items)
            self.telemetry.setText(f"<table cellspacing='0' cellpadding='2'>{rows}</table>")
            fps = dict(items)
            self.status_left.setText(text + ("   ·   FROZEN" if app.frozen else ""))
            self.status_right.setText(f"Capture {fps['Capture']}   ·   Tracking {fps['Tracking']}   ")
        else:
            self.telemetry.setText("<span style='color:#999'>No device</span>")
            self.status_left.setText(text if state != "error" else f"Error: {w.error}")
            self.status_right.setText("")
        lines, self._log_seen = self.log.since(self._log_seen)
        for line in lines:
            self.log_view.appendPlainText(line)

    # ------------------------------------------------------------ close
    def closeEvent(self, event):
        self.render_timer.stop()
        self.info_timer.stop()
        self.hide()
        if self.worker is not None:
            self.worker.stop()
            self.worker = None
        event.accept()


def _load_font(app: QApplication) -> None:
    path = ROOT / "assets" / "fonts" / "InterTight-VariableFont_wght.ttf"
    if path.exists():
        fid = QFontDatabase.addApplicationFont(str(path))
        fams = QFontDatabase.applicationFontFamilies(fid) if fid >= 0 else []
        if fams:
            app.setFont(QFont(fams[0], 10))


def run_qt(args) -> int:
    log = LogBuffer()
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)
    qapp = QApplication.instance() or QApplication(sys.argv[:1])
    qapp.setApplicationName("Skalitz Studio")
    _load_font(qapp)
    try:
        source = core.resolve_source(args, core.load_app_settings())
        win = StudioWindow(log, source)
        if getattr(args, "tab", "overview") in ("3d", "radar", "depth"):
            win.set_mode({"3d": "3d", "radar": "radar", "depth": "2d"}[args.tab])
            if args.tab == "depth":
                win.stream_combo.setCurrentIndex(1)
        win.show()
        return qapp.exec()
    except Exception:
        err = traceback.format_exc()
        print(err)
        QMessageBox.critical(None, "Skalitz Studio", f"Skalitz Studio could not start:\n\n{err[-1500:]}")
        return 1
