"""Cena 3D do Skalitz Tuner: imagens prontas, caminho do boneco e etapa canto -> centro."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import QPointF  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from skalitz.kinematics.tuner_flow import WalkToCenterInfo  # noqa: E402
from tools.tuner_scene import PLACES, SceneActor, SceneAssets, draw_avatar  # noqa: E402
from tools.tuner_walk_stage import WalkToCenterStage  # noqa: E402

_APP = QApplication.instance() or QApplication([])


def _info(**changes) -> WalkToCenterInfo:
    values = dict(
        subphase="go_to_side",
        corner_side="left",
        tracked=True,
        player_nx_mirror=0.4,
        player_z_norm=0.5,
        distance_m=2.3,
        target_nx_mirror=0.18,
        target_z_norm=0.5,
        in_zone=False,
        foot_state="outside",
        center_loading=False,
        horiz_dir="ok",
        depth_dir="ok",
        progress=0.0,
        title="Vá para o canto da sala.",
        hint="Dê alguns passos para o lado.",
        step_badge="",
        just_hit_corner=False,
        just_completed=False,
    )
    values.update(changes)
    return WalkToCenterInfo(**values)


def _bright_center(image: QImage) -> float:
    """Posição horizontal média (0..1) dos pixels claros e sem cor, ou seja, do boneco e do móvel."""
    total = weight = 0.0
    for y in range(0, image.height(), 6):
        for x in range(0, image.width(), 6):
            c = QColor(image.pixel(x, y))
            if c.red() > 150 and c.saturation() < 40:
                total += x
                weight += 1.0
    return total / max(1.0, weight) / image.width()


class SceneAssetsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.assets = SceneAssets()

    def test_every_clip_is_complete(self) -> None:
        self.assertTrue(self.assets.available)
        expected = {"wait", "wait_step", "step", "step_hold", "hold", "raise_arm", "point"}
        self.assertEqual(set(self.assets.clips), expected)
        for name, clip in self.assets.clips.items():
            for index, (_x, _y, w, h) in enumerate(clip["frames"]):
                pix = self.assets.frame_pixmap(name, index, 1.0, 1.0, False)
                self.assertEqual((pix.width(), pix.height()), (w, h), f"{name} {index}")

    def test_cache_stays_small(self) -> None:
        for index in range(len(self.assets.clips["wait"]["frames"])):
            self.assets.frame_pixmap("wait", index, 0.5, 1.0, False)
        self.assertLessEqual(len(self.assets._frames), SceneAssets.MAX_FRAMES)

    def test_layout_covers_and_keeps_the_safe_area(self) -> None:
        canvas_w, canvas_h = self.assets.room["canvas"]
        safe_w, safe_h = self.assets.room["safe"]
        for w, h in ((1280, 720), (1920, 1080), (1280, 640), (1000, 700)):
            lay = self.assets.layout(w, h)
            self.assertLessEqual(lay.left, 0.01)
            self.assertLessEqual(lay.top, 0.01)
            self.assertGreaterEqual(lay.left + canvas_w * lay.scale, w - 0.01)
            self.assertGreaterEqual(lay.top + canvas_h * lay.scale, h - 0.01)
            corner = lay.point((canvas_w - safe_w) / 2, (canvas_h - safe_h) / 2)
            self.assertGreaterEqual(corner.x(), -0.01)
            self.assertGreaterEqual(corner.y(), -0.01)

    def test_mirrored_point(self) -> None:
        plain, mirrored = self.assets.layout(1280, 720), self.assets.layout(1280, 720, True)
        self.assertAlmostEqual(plain.point(500, 300).x() + mirrored.point(500, 300).x(), 1280.0, places=3)

    def test_missing_file_is_not_fatal(self) -> None:
        self.assertFalse(SceneAssets(PROJECT_ROOT / "tools" / "nao_existe.zip").available)


class SceneActorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.actor = SceneActor(SceneAssets())

    def _run(self, seconds: float) -> list:
        seen = []
        for _ in range(int(seconds / 0.033)):
            self.actor.advance(0.033)
            if not seen or seen[-1] != self.actor._clip:
                seen.append(self.actor._clip)
        return seen

    def test_walks_through_the_three_places_in_order(self) -> None:
        self.assertEqual(self._run(1.0), ["wait"])
        self.actor.go("step")
        self.assertEqual(self._run(3.0), ["wait_step", "step"])
        self.actor.go("hold")
        self.assertEqual(self._run(2.0), ["step_hold", "hold"])
        self.assertEqual(self.actor.place, "hold")

    def test_never_jumps_over_the_circle_edge(self) -> None:
        self.actor.go("hold")
        self.assertEqual(self._run(4.0), ["wait_step", "step_hold", "hold"])

    def test_going_back_crossfades(self) -> None:
        self.actor.go("hold")
        self._run(4.0)
        self.actor.go("wait")
        self.actor.advance(0.033)
        self.assertEqual(self.actor.place, "wait")
        self.actor.advance(0.2)
        self.assertEqual(len(self.actor.layers()), 2)
        self._run(0.6)
        self.assertEqual([layer.clip for layer in self.actor.layers()], ["wait"])

    def test_can_give_up_in_the_middle_of_a_walk(self) -> None:
        self.actor.go("step")
        self._run(0.5)
        self.assertTrue(self.actor.moving)
        self.actor.go("wait")
        self._run(0.1)
        self.assertFalse(self.actor.moving)
        self.assertEqual(self.actor.place, "wait")


class WalkToCenterStageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.stage = WalkToCenterStage()
        self.stage.resize(960, 540)

    def _settle(self, info: WalkToCenterInfo, seconds: float = 3.0) -> QImage:
        self.stage.set_state(info, None)
        for _ in range(int(seconds / 0.033)):
            self.stage.step_time(0.033)
        return self.stage.grab().toImage()

    def test_avatar_leads_the_player(self) -> None:
        place = WalkToCenterStage.place_for
        self.assertEqual(place(_info()), "wait")
        self.assertEqual(place(_info(subphase="walk_to_center")), "step")
        self.assertEqual(place(_info(subphase="walk_to_center", foot_state="one_foot_left")), "step")
        self.assertEqual(place(_info(subphase="walk_to_center", foot_state="both_in")), "hold")
        self.assertEqual(place(_info(subphase="locked")), "hold")
        self.assertTrue(set(PLACES) >= {"wait", "step", "hold"})

    def test_avatar_ignores_where_the_player_is(self) -> None:
        self._settle(_info(player_nx_mirror=0.1), 0.5)
        before = self.stage._actor.layers()[0].clip
        self._settle(_info(player_nx_mirror=0.9), 0.5)
        self.assertEqual(self.stage._actor.layers()[0].clip, before)

    def test_right_corner_mirrors_the_whole_scene(self) -> None:
        left = self._settle(_info(title="", hint=""))
        right = self._settle(_info(title="", hint="", corner_side="right"))
        self.assertAlmostEqual(_bright_center(left) + _bright_center(right), 1.0, delta=0.06)

    def test_paints_without_the_images(self) -> None:
        stage = WalkToCenterStage(assets=SceneAssets(PROJECT_ROOT / "tools" / "nao_existe.zip"))
        stage.resize(640, 400)
        stage.set_state(_info(), None)
        stage.step_time(0.1)
        self.assertFalse(stage.grab().isNull())

    def test_loose_avatar_stands_on_its_feet(self) -> None:
        for clip in ("raise_arm", "point"):
            canvas = QPixmap(600, 400)
            canvas.fill(QColor(0, 0, 0))
            painter = QPainter(canvas)
            self.assertTrue(draw_avatar(painter, QPointF(300, 350), 240.0, clip, 0.0))
            painter.end()
            image = canvas.toImage()
            rows = [y for y in range(400) if any(QColor(image.pixel(x, y)).red() > 120 for x in range(0, 600, 3))]
            self.assertAlmostEqual(rows[0], 110, delta=12)
            self.assertAlmostEqual(rows[-1], 350, delta=25)


if __name__ == "__main__":
    unittest.main()
