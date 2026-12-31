"""
Offscreen Qt tests for the opening pages of the Skalitz Tuner (`tools/tuner_home.py`) and for how
`tools/skalitz_tuner.py` goes from them into the wizard. Synthetic body only: no camera is ever opened.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from skalitz.kinematics.play_space_calibrator import compute_play_space_score  # noqa: E402
from tools import skalitz_tuner as tuner  # noqa: E402
from tools import tuner_home as home  # noqa: E402
from ui.theme import apply_theme_palette, is_dark_mode  # noqa: E402

Key = Qt.Key


def _failing_run(message: str):
    def run(worker) -> None:
        with worker._lock:
            worker.state, worker.error_msg = "error", message
    return run


def _silent_run(worker) -> None:
    """A camera that is still turning on: no picture and no error."""
    worker._stop.wait(20.0)


class TunerWindowCase(unittest.TestCase):
    def setUp(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        self._dark = is_dark_mode()
        self._tmp = tempfile.TemporaryDirectory()
        self._log = mock.patch.object(tuner, "ERROR_LOG", Path(self._tmp.name) / "error.log")
        self._log.start()
        self.win = tuner.SkalitzTunerWindow(demo_mode=True, auto_start_camera=False)
        self.win.resize(1280, 720)
        self.win.show()
        self.win.activateWindow()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.win.close()
        self.win.deleteLater()
        self.app.processEvents()
        self._log.stop()
        self._tmp.cleanup()
        apply_theme_palette(self._dark)

    def wait_until(self, condition, what: str, limit_s: float = 6.0) -> None:
        end = time.perf_counter() + limit_s
        while not condition():
            self.assertLess(time.perf_counter(), end, f"timed out waiting for: {what}")
            self.app.processEvents()
            time.sleep(0.005)

    def on(self, surface: int):
        return lambda: self.win.surface == surface

    def press(self, *keys) -> None:
        for key in keys:
            QTest.keyClick(self.win, key)

    def let_the_tutorial_end(self) -> None:
        self.win.tutorial_page.skip()
        self.wait_until(self.on(self.win.SURFACE_WIZARD), "the first stage")


class TestHome(TunerWindowCase):
    def test_home_is_the_first_page_and_leaves_the_camera_off(self) -> None:
        self.assertEqual(self.win.surface, self.win.SURFACE_HOME)
        self.assertIs(self.win.surface_stack.currentWidget(), self.win.home_page)
        self.assertEqual([c.text() for c in self.win.home_page.cards], ["Calibração de Espaço", "Verificar Câmera"])
        self.assertTrue(all(c.subtitle for c in self.win.home_page.cards))
        self.assertIsNone(self.win._worker)
        self.assertFalse(self.win.home_page.grab().isNull())

    def test_main_does_not_turn_the_camera_on_by_itself(self) -> None:
        with mock.patch.object(tuner, "SkalitzTunerWindow") as window, mock.patch.object(QApplication, "exec", return_value=0):
            self.assertEqual(tuner.main(["--windowed"]), 0)
        self.assertFalse(window.call_args.kwargs["auto_start_camera"])

    def test_auto_start_camera_keeps_the_home_page(self) -> None:
        self.win.start_camera()
        self.wait_until(lambda: self.win._worker.get_snapshot()[2] is not None, "the synthetic picture")
        self.assertEqual(self.win.surface, self.win.SURFACE_HOME)

    def test_arrows_move_between_cards_and_show_the_focus(self) -> None:
        page = self.win.home_page
        self.assertIs(page.current_card(), page.card_space)
        self.press(Key.Key_Down)
        self.assertIs(page.current_card(), page.card_camera)
        self.wait_until(page.card_camera.has_focus_ring, "the focus ring")
        self.press(Key.Key_Down)
        self.assertIs(page.current_card(), page.card_camera)
        self.press(Key.Key_Up)
        self.assertIs(page.current_card(), page.card_space)

    def test_enter_and_space_open_the_current_card(self) -> None:
        self.press(Key.Key_Return)
        self.assertEqual(self.win.surface, self.win.SURFACE_TUTORIAL)
        self.press(Key.Key_Escape)
        self.assertEqual(self.win.surface, self.win.SURFACE_HOME)
        self.press(Key.Key_Down, Key.Key_Space)
        self.assertEqual((self.win.surface, self.win.active_step), (self.win.SURFACE_WIZARD, 0))

    def test_mouse_click_opens_the_card(self) -> None:
        self.wait_until(lambda: not self.win.home_page._moving(), "the end of the entrance")
        QTest.mouseClick(self.win.home_page.card_camera, Qt.MouseButton.LeftButton)
        self.assertEqual((self.win.surface, self.win.active_step), (self.win.SURFACE_WIZARD, 0))

    def test_tab_reaches_every_button_and_enter_presses_it(self) -> None:
        page = self.win.home_page
        reached = []
        for _ in range(4):
            self.press(Key.Key_Tab)
            reached.append(self.win.focusWidget())
        self.assertEqual(reached, [page.card_space, page.card_camera, page.btn_fullscreen, page.btn_exit])
        self.press(Key.Key_Return)
        self.assertFalse(self.win.isVisible(), "Enter on 'Sair' closes the window")

    def test_f11_and_the_button_change_the_window(self) -> None:
        self.press(Key.Key_F11)
        self.assertTrue(self.win.isFullScreen())
        self.assertEqual(self.win.home_page.btn_fullscreen.text(), "Janela")
        self.win.home_page.btn_fullscreen.click()
        self.assertFalse(self.win.isFullScreen())
        self.assertEqual(self.win.btn_fullscreen.text(), "Tela cheia")


class TestCameraCheck(TunerWindowCase):
    def test_opens_on_its_own_and_goes_back_home(self) -> None:
        win = self.win
        win.home_page.card_camera.click()
        self.assertEqual((win.surface, win.active_step), (win.SURFACE_WIZARD, 0))
        self.wait_until(win.btn_start_wtc.isEnabled, "the camera")
        self.wait_until(lambda: not win.lbl_preview.pixmap().isNull(), "the preview")
        self.assertTrue(win.lbl_hw_pill.isVisible() and win.btn_reconnect.isVisible())
        self.assertFalse(win.step_progress.isVisible())
        self.assertNotIn("luma", win.lbl_c_light.text())
        win.btn_back.click()
        self.assertEqual(win.surface, win.SURFACE_HOME)
        self.assertIsNone(win._worker, "the camera must go off on the home page")

    def test_start_button_enters_the_first_stage(self) -> None:
        self.win.home_page.card_camera.click()
        self.wait_until(self.win.btn_start_wtc.isEnabled, "the camera")
        self.win.btn_start_wtc.click()
        self.assertEqual((self.win.surface, self.win.active_step), (self.win.SURFACE_WIZARD, 1))

    def test_failure_is_told_on_the_page_and_reconnect_works(self) -> None:
        win = self.win
        with mock.patch.object(tuner._PS4TunerWorker, "_run_demo", _failing_run("PlayStation 4 Camera não detectada.")):
            win.home_page.card_camera.click()
            self.wait_until(lambda: "Não achamos a câmera" in win.lbl_preview.text(), "the message")
        self.assertFalse(win.btn_start_wtc.isEnabled())
        win.btn_reconnect.click()
        self.assertEqual((win.surface, win.active_step), (win.SURFACE_WIZARD, 0))
        self.wait_until(win.btn_start_wtc.isEnabled, "the camera after reconnecting")


class TestTutorial(TunerWindowCase):
    def setUp(self) -> None:
        super().setUp()
        self.page = self.win.tutorial_page

    def test_leads_to_the_walk_stage(self) -> None:
        win = self.win
        win.home_page.card_space.click()
        self.assertEqual(win.surface, win.SURFACE_TUTORIAL)
        self.assertIsNotNone(win._worker, "the camera gets ready behind the tutorial")
        for index in range(len(self.page.screens)):
            self.assertEqual(self.page.index, index)
            self.assertFalse(self.page.grab().isNull())
            self.press(Key.Key_Right)
        self.wait_until(self.on(win.SURFACE_WIZARD), "the first stage")
        self.assertEqual(win.active_step, 1)
        self.assertIs(win.step_stack.currentWidget().findChild(tuner.WalkToCenterStage), win.wtc_stage)
        self.assertIs(win.focusWidget(), win.wizard_page, "no button may take the focus by itself")

    def test_stage_has_its_first_frame_before_it_appears(self) -> None:
        win = self.win
        win.home_page.card_space.click()
        self.wait_until(lambda: self.page._camera == "ready", "the camera")
        seen = []
        original = home.FadeStack.fade_to

        def fade_to(stack, index, *args):
            seen.append((win.wtc_stage._info is not None, win.wtc_stage._pip_pixmap is not None))
            original(stack, index, *args)

        with mock.patch.object(home.FadeStack, "fade_to", fade_to):
            self.page.skip()
        self.assertEqual(seen, [(True, True)])

    def test_keys_and_click_move_between_screens(self) -> None:
        self.win.home_page.card_space.click()
        for key in (Key.Key_Right, Key.Key_Return, Key.Key_Space):
            before = self.page.index
            self.press(key)
            self.assertEqual(self.page.index, before + 1)
        self.press(Key.Key_Left, Key.Key_Left)
        self.assertEqual(self.page.index, 1)
        QTest.mouseClick(self.page, Qt.MouseButton.LeftButton)
        self.assertEqual(self.page.index, 2)
        self.press(Key.Key_Left, Key.Key_Left, Key.Key_Left)
        self.assertEqual(self.win.surface, self.win.SURFACE_HOME)

    def test_double_click_on_the_card_keeps_the_greeting(self) -> None:
        self.wait_until(lambda: not self.win.home_page._moving(), "the end of the entrance")
        QTest.mouseClick(self.win.home_page.card_space, Qt.MouseButton.LeftButton)
        QTest.mouseClick(self.page, Qt.MouseButton.LeftButton)
        self.assertEqual((self.win.surface, self.page.index), (self.win.SURFACE_TUTORIAL, 0))

    def test_screens_move_on_by_themselves(self) -> None:
        with mock.patch.object(home, "reading_time_ms", return_value=30):
            self.win.home_page.card_space.click()
            self.wait_until(self.on(self.win.SURFACE_WIZARD), "the tutorial to end alone")
        self.assertEqual(self.win.active_step, 1)

    def test_reading_time_grows_with_the_text(self) -> None:
        times = [home.reading_time_ms(s) for s in home.TUTORIAL_SCREENS]
        self.assertTrue(all(3000 <= t <= 12000 for t in times), times)
        self.assertGreater(times[1], times[0])

    def test_skip_waits_for_the_camera_and_never_enters_blind(self) -> None:
        win = self.win
        with mock.patch.object(tuner._PS4TunerWorker, "_run_demo", _silent_run):
            win.home_page.card_space.click()
            self.page.btn_skip.click()
            QTest.qWait(250)
            self.assertEqual(win.surface, win.SURFACE_TUTORIAL)
            self.assertEqual(self.page.current_screen(), home.WAITING_SCREEN)
        win.start_camera()
        self.wait_until(self.on(win.SURFACE_WIZARD), "the first stage once the camera is ready")
        self.assertEqual(win.active_step, 1)

    def test_going_home_stops_the_tutorial(self) -> None:
        with mock.patch.object(home, "reading_time_ms", return_value=60):
            self.win.home_page.card_space.click()
            self.press(Key.Key_Escape)
            QTest.qWait(300)
        self.assertEqual(self.win.surface, self.win.SURFACE_HOME)
        self.assertIsNone(self.win._worker)

    def test_texts_are_plain_portuguese(self) -> None:
        texts = [t for s in (*home.TUTORIAL_SCREENS, home.WAITING_SCREEN, *home.CAMERA_TROUBLES.values()) for t in s]
        texts += [w.text() for w in self.win.findChildren(QPushButton)]
        for text in texts:
            for word in ("—", "simulador", "xbox", "microsoft", "luma", "pitch", "winusb", "estéreo"):
                self.assertNotIn(word, text.lower())


class TestCameraTrouble(TunerWindowCase):
    def open_with_missing_camera(self) -> None:
        with mock.patch.object(tuner._PS4TunerWorker, "_run_demo", _failing_run("PlayStation 4 Camera não detectada.")):
            self.win.home_page.card_space.click()
            self.wait_until(lambda: self.win.tutorial_page._camera == "trouble", "the failure")

    def test_missing_camera_is_told_and_retried(self) -> None:
        win = self.win
        self.open_with_missing_camera()
        self.assertEqual(win.surface, win.SURFACE_TUTORIAL, "the greeting is not cut in the middle")
        self.press(Key.Key_Right)
        self.assertEqual(win.surface, win.SURFACE_TROUBLE)
        self.assertEqual(win.trouble_page.screen, home.CAMERA_TROUBLES["missing"])
        self.assertFalse(win.trouble_page.grab().isNull())

        self.press(Key.Key_Return)  # "Tentar de novo"
        self.assertEqual(win.surface, win.SURFACE_TUTORIAL)
        self.assertEqual(win.tutorial_page.current_screen(), home.WAITING_SCREEN)
        self.wait_until(lambda: win.tutorial_page.index == 1, "the tutorial to go on where it stopped")

    def test_skip_with_a_missing_camera_does_not_enter_the_stage(self) -> None:
        self.open_with_missing_camera()
        self.win.tutorial_page.btn_skip.click()
        self.assertEqual(self.win.surface, self.win.SURFACE_TROUBLE)
        self.win.trouble_page.btn_home.click()
        self.assertEqual(self.win.surface, self.win.SURFACE_HOME)

    def test_picture_that_stops_during_a_stage(self) -> None:
        win = self.win
        win.home_page.card_space.click()
        self.let_the_tutorial_end()
        win._worker.request_stop()  # frames stop arriving, as with a loose cable
        with mock.patch.object(tuner.SkalitzTunerWindow, "CAMERA_SILENCE_LIMIT_S", 0.3):
            self.wait_until(self.on(win.SURFACE_TROUBLE), "the message")
        self.assertEqual(win.trouble_page.screen, home.CAMERA_TROUBLES["lost"])
        win.trouble_page.btn_retry.click()
        self.wait_until(self.on(win.SURFACE_WIZARD), "the first stage again")
        self.assertEqual(win.active_step, 1)

    def test_camera_that_never_answers(self) -> None:
        with mock.patch.object(tuner._PS4TunerWorker, "_run_demo", _silent_run), \
                mock.patch.object(tuner.SkalitzTunerWindow, "CAMERA_START_LIMIT_S", 0.2):
            self.win.home_page.card_space.click()
            self.win.tutorial_page.skip()
            self.wait_until(self.on(self.win.SURFACE_TROUBLE), "the message")
        self.assertEqual(self.win.trouble_page.screen, home.CAMERA_TROUBLES["silent"])

    def test_which_message_fits_each_error(self) -> None:
        self.assertEqual(home.camera_trouble_kind("PlayStation 4 Camera não detectada.\nConecte"), "missing")
        self.assertEqual(home.camera_trouble_kind("Backend estéreo nativo da PlayStation 4 Camera indisponível."), "busy")
        self.assertEqual(home.camera_trouble_kind("list index out of range"), "silent")

    def test_restart_does_not_hold_the_window(self) -> None:
        def slow_to_leave(worker) -> None:
            worker._stop.wait(20.0)
            time.sleep(0.8)  # releasing the camera takes a while

        with mock.patch.object(tuner._PS4TunerWorker, "_run_demo", slow_to_leave):
            self.win.start_camera()
        leaving = self.win._worker
        started = time.perf_counter()
        self.win.start_camera()
        self.assertLess(time.perf_counter() - started, 0.4)
        self.assertIsNone(self.win._worker.get_snapshot()[2])
        self.wait_until(lambda: self.win._worker.get_snapshot()[2] is not None, "the new worker")
        self.assertIsNone(leaving._thread, "the camera is opened only after the last worker let go of it")


class TestWizardChrome(TunerWindowCase):
    def visible_buttons(self) -> set:
        return {b.text() for b in self.win.wizard_page.findChildren(QPushButton) if b.isVisible()}

    def test_each_step_shows_only_what_it_needs(self) -> None:
        win = self.win
        win.home_page.card_space.click()
        self.let_the_tutorial_end()
        always = {"Tela cheia", "Sair"}
        self.assertEqual(self.visible_buttons(), always | {"Voltar ao início", "Recomeçar", "Pular"})
        self.assertTrue(win.step_progress.isVisible())
        self.assertFalse(win.lbl_hw_pill.isVisible())

        win.btn_wtc_skip.click()
        self.assertEqual((win.active_step, win.step_progress.step), (2, 2))
        self.assertEqual(self.visible_buttons(), always | {"Voltar", "Recomeçar", "Continuar"})
        win.btn_finish_paint.click()
        self.assertEqual(self.visible_buttons(), always | {"Voltar", "Recomeçar", "Confirmar aqui"})
        win._handle_back()
        self.assertEqual(win.active_step, 2)
        win._handle_space_shortcut()
        self.assertEqual(win.active_step, 3)
        win._finish_to_summary(play_sfx=False)
        self.assertEqual(self.visible_buttons(), always | {"Voltar", "Medir de novo", "Salvar meu espaço"})

        win._cfg_mgr = mock.Mock()
        win._cfg_mgr.config = {}
        win.btn_save.click()
        win._cfg_mgr.update_room_calibration.assert_called_once()
        self.assertEqual(win.btn_back.text(), "Voltar ao início")
        win.btn_back.click()
        self.assertEqual(win.surface, win.SURFACE_HOME)

    def test_summary_speaks_portuguese(self) -> None:
        from skalitz.kinematics.play_space_calibrator import PlaySpaceResult

        for z, luma, framing, tier in ((2.3, 120.0, "full", "wide"), (1.7, 45.0, "knees", "compact"), (0.9, 20.0, "bust", "")):
            result = PlaySpaceResult(
                baseline_z_m=z, center_x_offset_norm=0.0, span_x_m=2.4, floor_y_norm=0.9, pitch_deg=14.0,
                lighting_luma=luma, lighting_ok=luma > 48, feet_visible=framing == "full", play_space_tier=tier,
                recommend_small_space=False, samples_count=10, body_framing=framing,
            )
            report = compute_play_space_score(result)
            for text in (report.rating, report.headline, report.tip):
                shown = home.report_in_portuguese(text)
                self.assertNotEqual(shown, text)
                for english in ("your", "camera ", "room", "enable", "stand"):
                    self.assertNotIn(english, f"{shown} ".lower())

    def test_direct_step_calls_still_open_the_wizard(self) -> None:
        self.win._advance_to_step1(play_sfx=False)
        self.assertEqual((self.win.surface, self.win.active_step), (self.win.SURFACE_WIZARD, 1))
        self.win.start_camera()
        self.assertEqual((self.win.surface, self.win.active_step), (self.win.SURFACE_WIZARD, 0))


class TestFadeStack(TunerWindowCase):
    def test_page_changes_at_once_and_the_cover_goes_away(self) -> None:
        stack = self.win.surface_stack
        stack.fade_to(self.win.SURFACE_TUTORIAL, 120)
        self.assertEqual(stack.currentIndex(), self.win.SURFACE_TUTORIAL)
        self.assertTrue(stack.is_fading())
        QTest.qWait(40)
        stack.fade_to(self.win.SURFACE_HOME, 120)  # in the middle of the first one
        self.assertEqual(stack.currentIndex(), self.win.SURFACE_HOME)
        self.wait_until(lambda: not stack.is_fading(), "the end of the fade")
        self.assertTrue(stack._cover.new.isNull(), "the pictures are let go")


if __name__ == "__main__":
    unittest.main()
