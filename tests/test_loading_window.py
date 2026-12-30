"""The loading window: opens before anything heavy is imported and hands its place over to the menu."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtCore import QRect, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from ui import loading_window as lw  # noqa: E402


class TestLoadingWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _pump_until(self, done, timeout=3.0):
        end = time.monotonic() + timeout
        while not done() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertTrue(done())

    def test_picture_is_white_with_a_gray_logo(self):
        win = lw.LoadingWindow("Legacy PSCam Sensor")
        win.open()
        image = win.grab().toImage()
        self.assertEqual(image.pixelColor(5, 5).name(), "#ffffff")
        grays = [
            c for x in range(0, image.width(), 3) for y in range(0, image.height(), 3)
            if (c := image.pixelColor(x, y)).lightness() < 215
        ]
        self.assertGreater(len(grays), 200)
        self.assertLess(max(c.saturation() for c in grays), 30)
        win.dismiss()
        self.assertFalse(win.cancelled)

    def test_menu_takes_the_same_place_and_the_picture_fades_out(self):
        win = lw.LoadingWindow("t")
        win.open()
        win.resize(1000, 700)
        menu = QWidget()
        win.reveal(menu)
        self.assertTrue(menu.isVisible())
        self.assertFalse(win.isVisible())
        self.assertFalse(win.cancelled)
        self.assertEqual(menu.size().toTuple(), (1000, 700))
        cover = menu.findChildren(lw.LoadingView)
        self.assertEqual(len(cover), 1)
        self.assertEqual(cover[0].size(), menu.size())
        self._pump_until(lambda: not menu.findChildren(lw.LoadingView))
        menu.close()

    def test_closing_it_while_loading_is_remembered(self):
        win = lw.LoadingWindow("t")
        win.open()
        win.close()
        self.assertTrue(win.cancelled)

    def _launch(self, *, starts_hidden=False, close_early=False, background=False):
        import ui
        import ui.gui_qt

        calls = []

        class FakeMenu(QWidget):
            _quit_requested = False

            def __init__(self, cli_overrides=None, early_tray=None):
                super().__init__()
                self.starts_hidden = starts_hidden
                calls.append(self)

        def load(_app):
            loading = [w for w in QApplication.topLevelWidgets() if isinstance(w, lw.LoadingWindow) and w.isVisible()]
            calls.append(len(loading))
            if close_early:
                loading[0].close()

        with mock.patch("ui.gui_qt.LegacySensorQtGUI", FakeMenu), \
                mock.patch("ui._load_engine", load), \
                mock.patch("ui._background_mode_enabled", return_value=background), \
                mock.patch("ui._show_early_tray", return_value=None), \
                mock.patch("ui.controllers.camera_controller.start_early_webcam_hold"), \
                mock.patch.object(QApplication, "exec", return_value=7):
            code = ui.launch_app()
        return code, calls

    def test_launch_opens_it_before_loading_and_then_shows_the_menu(self):
        code, (loading_windows, menu) = self._launch()
        self.assertEqual((code, loading_windows), (7, 1))
        self.assertTrue(menu.isVisible())
        menu.close()

    def test_launch_quits_before_building_the_menu_when_it_was_closed(self):
        code, calls = self._launch(close_early=True)
        self.assertEqual((code, calls), (0, [1]))

    def test_minimized_while_loading_stays_minimized(self):
        for maximized in (False, True):
            win = lw.LoadingWindow("t")
            win.open()
            if maximized:
                win.showMaximized()
            win.setWindowState(win.windowState() | Qt.WindowState.WindowMinimized)
            menu = QWidget()
            win.reveal(menu)
            self.assertTrue(menu.isMinimized())
            menu.close()

    def test_opens_inside_a_small_screen(self):
        screen = mock.Mock()
        screen.availableGeometry.return_value = QRect(0, 0, 853, 460)
        with mock.patch.object(QApplication, "screenAt", return_value=screen):
            rect = lw._centered_rect()
        self.assertGreaterEqual(rect.left(), 0)
        self.assertGreaterEqual(rect.top(), 32)

    def test_launch_into_the_tray_leaves_no_window(self):
        _, (_, menu) = self._launch(starts_hidden=True, background=True)
        self.assertFalse(menu.isVisible())
        self.assertFalse([w for w in QApplication.topLevelWidgets() if isinstance(w, lw.LoadingWindow) and w.isVisible()])

    def test_nothing_heavy_is_imported_before_it(self):
        code = (
            "import sys\n"
            "from sensor.single_instance import enforce_single_instance\n"
            "from sensor.config_manager import ConfigManager\n"
            "from sensor.session_logger import get_session_logger\n"
            "from ui import launch_app\n"
            "from ui.loading_window import LoadingWindow\n"
            "print([m for m in ('cv2', 'numpy', 'mediapipe', 'PIL', 'ui.gui_qt', 'skalitz') if m in sys.modules])\n"
        )
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT_DIR, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "[]", out.stderr)

    def test_every_lazy_name_exists(self):
        import sensor
        import ui

        for name in set(sensor.__all__) | set(sensor._LAZY_SYMBOL_MAP):
            self.assertIsNotNone(getattr(sensor, name), name)
        for name in ui.__all__:
            self.assertIsNotNone(getattr(ui, name), name)

    def test_boot_splash_is_the_inside_of_the_window(self):
        from PIL import Image

        from tools.generate_splash import generate_splash

        with tempfile.TemporaryDirectory() as td:
            with Image.open(generate_splash(Path(td) / "splash.png")) as im:
                self.assertEqual(im.size, lw.WINDOW_SIZE)
                self.assertEqual(im.getpixel((3, 3)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
