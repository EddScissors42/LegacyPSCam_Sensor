"""
Cena 3D do Skalitz Tuner: a sala com a TV, o círculo no chão e o boneco de massinha.

Nada é renderizado em 3D em tempo de execução. As imagens são geradas uma vez por
`tools/tuner_avatar/build.py` e guardadas em `tuner_avatar/tuner_scene.zip`; aqui elas só
são tocadas, como um slide show com transições. Assim o Tuner não depende de OpenGL e a
CPU fica livre para o rastreamento.

O boneco não segue o corpo do jogador. Ele passa por três lugares fixos:
`wait` (esperando no canto) -> `step` (um pé no círculo) -> `hold` (dentro do círculo).
"""
from __future__ import annotations

import json
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QPixmap

SCENE_PATH = Path(__file__).resolve().parent / "tuner_avatar" / "tuner_scene.zip"

PLACES: Tuple[str, ...] = ("wait", "step", "hold")
_MOVES: Dict[Tuple[str, str], str] = {("wait", "step"): "wait_step", ("step", "hold"): "step_hold"}


class SceneLayout(NamedTuple):
    """Como a tela larga da cena cobre um widget: escala e canto superior esquerdo."""

    scale: float
    left: float
    top: float
    canvas_w: float
    mirrored: bool

    def point(self, x: float, y: float) -> QPointF:
        sx = self.canvas_w - x if self.mirrored else x
        return QPointF(self.left + sx * self.scale, self.top + y * self.scale)


class SceneAssets:
    """Lê e guarda em cache (pouca coisa por vez) as imagens da cena."""

    MAX_FRAMES = 24

    def __init__(self, path: Path = SCENE_PATH) -> None:
        self._zip: Optional[zipfile.ZipFile] = None
        self.room: Dict[str, object] = {}
        self.clips: Dict[str, Dict[str, object]] = {}
        self._frames: "OrderedDict[Tuple[str, int, float, bool], QPixmap]" = OrderedDict()
        self._rooms: "OrderedDict[Tuple[int, int, float, bool], QPixmap]" = OrderedDict()
        self._room_image: Optional[QImage] = None
        try:
            self._zip = zipfile.ZipFile(path)
            meta = json.loads(self._zip.read("scene.json"))
            self.room, self.clips = meta["room"], meta["clips"]
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            self._zip = None

    @property
    def available(self) -> bool:
        return self._zip is not None

    def _decode(self, name: str) -> QImage:
        assert self._zip is not None
        pixels = cv2.imdecode(np.frombuffer(self._zip.read(name), np.uint8), cv2.IMREAD_UNCHANGED)
        if pixels is None:
            return QImage()
        h, w = pixels.shape[:2]
        if pixels.ndim == 3 and pixels.shape[2] == 4:
            fmt = QImage.Format.Format_ARGB32
        else:
            fmt = QImage.Format.Format_BGR888
        return QImage(pixels.tobytes(), w, h, int(pixels.strides[0]), fmt).copy()

    def layout(self, width: float, height: float, mirrored: bool = False) -> SceneLayout:
        """A área segura sempre aparece inteira e a imagem sempre cobre o widget."""
        canvas_w, canvas_h = self.room["canvas"]
        safe_w, safe_h = self.room["safe"]
        scale = max(min(width / safe_w, height / safe_h), width / canvas_w, height / canvas_h)
        return SceneLayout(
            scale, (width - canvas_w * scale) / 2.0, (height - canvas_h * scale) / 2.0, canvas_w, mirrored
        )

    def room_pixmap(self, width: int, height: int, dpr: float, mirrored: bool) -> QPixmap:
        key = (width, height, dpr, mirrored)
        pix = self._rooms.get(key)
        if pix is not None:
            return pix
        if self._room_image is None:
            self._room_image = self._decode("room.webp")
        lay = self.layout(width, height)
        image = self._room_image.flipped(Qt.Orientation.Horizontal) if mirrored else self._room_image
        pix = QPixmap(max(1, round(width * dpr)), max(1, round(height * dpr)))
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        target = QRectF(
            lay.left * dpr, lay.top * dpr, image.width() * lay.scale * dpr, image.height() * lay.scale * dpr
        )
        painter.drawImage(target, image)
        painter.end()
        pix.setDevicePixelRatio(dpr)
        self._rooms[key] = pix
        while len(self._rooms) > 2:
            self._rooms.popitem(last=False)
        return pix

    def frame_pixmap(self, clip: str, index: int, scale: float, dpr: float, mirrored: bool) -> QPixmap:
        real = round(scale * dpr, 3)
        key = (clip, index, real, mirrored)
        pix = self._frames.get(key)
        if pix is not None:
            self._frames.move_to_end(key)
            return pix
        image = self._decode(f"{clip}_{index:02d}.webp")
        if mirrored:
            image = image.flipped(Qt.Orientation.Horizontal)
        if abs(real - 1.0) > 0.002:
            image = image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied).scaled(
                max(1, round(image.width() * real)),
                max(1, round(image.height() * real)),
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        pix = QPixmap.fromImage(image)
        self._frames[key] = pix
        while len(self._frames) > self.MAX_FRAMES:
            self._frames.popitem(last=False)
        return pix

    def duration(self, clip: str) -> float:
        info = self.clips[clip]
        return len(info["frames"]) / float(info["fps"])

    def frame_at(self, clip: str, t: float) -> Tuple[int, int, float]:
        """Quadro atual, o seguinte e quanto do seguinte já misturar (só nos ciclos lentos)."""
        info = self.clips[clip]
        n = len(info["frames"])
        pos = max(0.0, t) * float(info["fps"])
        if not info["loop"]:
            i = min(n - 1, int(pos))
            return i, i, 0.0
        i = int(pos) % n
        return i, (i + 1) % n, pos - int(pos)


class Layer(NamedTuple):
    clip: str
    time_s: float
    opacity: float


class SceneActor:
    """Leva o boneco de um lugar a outro, sempre por um caminho suave."""

    FADE_INTO_MOVE_S = 0.16
    FADE_BACK_S = 0.40

    def __init__(self, assets: SceneAssets) -> None:
        self._assets = assets
        self.reset()

    def reset(self, place: str = "wait") -> None:
        self._place = place
        self._goal = place
        self._clip = place
        self._t = 0.0
        self._old: Optional[Tuple[str, float]] = None
        self._fade = 1.0
        self._fade_s = self.FADE_INTO_MOVE_S

    @property
    def place(self) -> str:
        """Último lugar em que o boneco chegou."""
        return self._place

    @property
    def moving(self) -> bool:
        return self._clip not in PLACES

    def go(self, place: str) -> None:
        self._goal = place

    def _play(self, clip: str, fade_s: float) -> None:
        self._old = (self._clip, self._t) if fade_s > 0.0 else None
        self._clip, self._t = clip, 0.0
        self._fade, self._fade_s = (0.0 if fade_s > 0.0 else 1.0), max(fade_s, 1e-3)

    def advance(self, dt: float) -> None:
        here, goal = PLACES.index(self._place), PLACES.index(self._goal)
        self._t += dt * (1.25 if self.moving and goal - here > 1 else 1.0)
        if self._fade < 1.0:
            self._fade = min(1.0, self._fade + dt / self._fade_s)
            if self._fade >= 1.0:
                self._old = None
        if goal < here or (goal == here and self.moving):
            self._place = self._goal
            self._play(self._goal, self.FADE_BACK_S)
        elif self.moving:
            if self._t >= self._assets.duration(self._clip):
                self._place = PLACES[here + 1]
                self._play(self._place, 0.0)
                if goal > here + 1:
                    self._play(_MOVES[(self._place, PLACES[here + 2])], 0.0)
        elif goal > here:
            self._play(_MOVES[(self._place, PLACES[here + 1])], self.FADE_INTO_MOVE_S)

    def layers(self) -> List[Layer]:
        ease = self._fade * self._fade * (3.0 - 2.0 * self._fade)
        if self._old is None:
            return [Layer(self._clip, self._t, 1.0)]
        # Num trecho curto o quadro antigo fica inteiro por baixo; na volta os dois se cruzam.
        under = 1.0 if self._fade_s <= self.FADE_INTO_MOVE_S else 1.0 - ease
        return [Layer(*self._old, under), Layer(self._clip, self._t, ease)]


_shared: Optional[SceneAssets] = None


def scene_assets() -> SceneAssets:
    global _shared
    if _shared is None:
        _shared = SceneAssets()
    return _shared


def _blit(
    painter: QPainter, assets: SceneAssets, layer: Layer, scale: float, origin: QPointF, mirrored: bool, axis: float
) -> None:
    """Desenha um quadro; `axis` é a coordenada x em torno da qual a imagem é espelhada."""
    dpr = painter.device().devicePixelRatioF()
    first, second, mix = assets.frame_at(layer.clip, layer.time_s)
    base = painter.opacity()
    for index, alpha in ((first, 1.0), (second, mix)):
        if alpha * layer.opacity <= 0.01:
            continue
        x, y, w, h = assets.clips[layer.clip]["frames"][index]
        if mirrored:
            x = 2.0 * axis - x - w
        pix = assets.frame_pixmap(layer.clip, index, scale, dpr, mirrored)
        painter.setOpacity(base * layer.opacity * alpha)
        painter.drawPixmap(
            QRectF(origin.x() + x * scale, origin.y() + y * scale, w * scale, h * scale), pix, QRectF(pix.rect())
        )
    painter.setOpacity(base)


def draw_actor(painter: QPainter, assets: SceneAssets, actor: SceneActor, layout: SceneLayout) -> None:
    """O boneco dentro da sala, no lugar e na perspectiva da cena."""
    origin = QPointF(layout.left, layout.top)
    for layer in actor.layers():
        _blit(painter, assets, layer, layout.scale, origin, layout.mirrored, layout.canvas_w / 2.0)


def draw_avatar(
    painter: QPainter,
    foot: QPointF,
    height_px: float,
    clip: str,
    time_s: float,
    *,
    mirrored: bool = False,
    opacity: float = 1.0,
) -> bool:
    """O mesmo boneco solto, com os pés em `foot` (adesivo de avançar e limites laterais)."""
    assets = scene_assets()
    if not assets.available or clip not in assets.clips:
        return False
    info = assets.clips[clip]
    scale = height_px / float(info["height"])
    ax, ay = info["anchor"]
    origin = QPointF(foot.x() - ax * scale, foot.y() - ay * scale)
    _blit(painter, assets, Layer(clip, time_s, opacity), scale, origin, mirrored, ax)
    return True
