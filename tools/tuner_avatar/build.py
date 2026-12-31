"""Renders the Tuner scene into tuner_scene.zip: py -m tools.tuner_avatar.build [--only room,wait,...] (about 6 minutes)"""

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path
import cv2
import numpy as np
from tools.tuner_avatar.model import V
from tools.tuner_avatar.render import look, persp
from tools.tuner_avatar.pose import skin
from tools.tuner_avatar.scene import FOV, RING, STEP, Scene, TGT, WAIT
from tools.tuner_avatar.clips import clips

SAFE = (1920, 1080)
CAN = (2400, 1350)
SW, SH_ = 832, 928


def bg():
    s = Scene(*CAN)
    f = 2 * np.degrees(np.arctan(np.tan(np.radians(FOV / 2)) * CAN[1] / SAFE[1]))
    s.cam = persp(f, CAN[0] / CAN[1]) @ look(s.eye, TGT)
    M = [s.fl] + [m for m, _, _ in s.pr + s.em]
    b = s.g.frame(s.cam, s.eye, M[1:], [(V(0, 1, 0), V(1, 1, 1))], (0, 0, 0), 3.3)
    s.floor = b[:, :, 3] < 40
    a = s.g.frame(s.cam, s.eye, M, s.lights(3.0), (0.2, 0.4, -0.3), 3.3, casters=M[1:], exposure=0.56)
    o = a.astype(np.float32)
    y, x = np.mgrid[0 : s.H, 0 : s.W].astype(np.float32)
    c = s.px((0, 0, 0))
    d = np.hypot((x - c[0]) / SAFE[1] / 1.02, (y - c[1]) / SAFE[1] / 0.80)
    v = np.clip(1.32 - 0.95 * d, 0.0, 1.32)[:, :, None]
    base = V(5, 9, 20)
    fl = o[:, :, :3] * v
    fl = fl + base * (1 - np.clip(v, 0, 1))
    o[:, :, :3] = np.where(s.floor[:, :, None], fl, o[:, :, :3] * np.clip(v * 1.2, 0.66, 1.0))
    o = s.emit(o)
    n = np.random.default_rng(1).normal(0, 0.8, o.shape[:2])
    im = (o[:, :, 2::-1] + n[:, :, None]).clip(0, 255).astype(np.uint8)
    return im


class Sprites(Scene):
    def __init__(s):
        super().__init__(SW, SH_, 2048)
        f = 2 * np.degrees(np.arctan(np.tan(np.radians(FOV / 2)) * CAN[1] / SAFE[1]))
        s.wide = persp(f, CAN[0] / CAN[1]) @ look(s.eye, TGT)
        s.L = s.lights(1.15)

    def shot(s, p, cam, eye, CW, CH, shadow=True, dx=-250, scene=True):
        P, N = skin(s.A, p)
        s.B.update(P, N)
        q = cam @ np.r_[p["x"], 0, p["z"], 1]
        ax, ay = (q[0] / q[3] * 0.5 + 0.5) * CW, (0.5 - q[1] / q[3] * 0.5) * CH
        ox, oy = int(round(ax + dx)), int(round(ay - SH_ + 130))
        C = np.eye(4)
        C[0, 0] = CW / SW
        C[1, 1] = CH / SH_
        C[0, 3] = (CW - 2 * ox) / SW - 1
        C[1, 3] = 1 - (CH - 2 * oy) / SH_
        m = C @ cam
        c = (p["x"], 0.72, p["z"])
        a = s.g.frame(m, eye, [s.B], s.L, c, 1.10, exposure=0.48).astype(np.float32)
        y, x = np.mgrid[0:SH_, 0:SW].astype(np.float32)
        if scene:
            r = s.wide @ np.r_[0, 0, 0, 1]
            c0 = ((r[0] / r[3] * 0.5 + 0.5) * CW, (0.5 - r[1] / r[3] * 0.5) * CH)
            d = np.hypot((x + ox - c0[0]) / SAFE[1] / 1.02, (y + oy - c0[1]) / SAFE[1] / 0.80)
            a[:, :, :3] *= np.clip((1.32 - 0.95 * d) * 1.2, 0.70, 1.0)[:, :, None]
        if shadow:
            h = (
                s.g.frame(m, eye, [s.fl], s.L, (p["x"] + 0.35, 0.45, p["z"] - 0.35), 1.75, casters=[s.B], mode=1)[
                    :, :, 3
                ].astype(np.float32)
                / 255
            )
            h = np.clip((h - 0.035) / 0.965, 0, 1)
            al = 1 - (1 - h) ** 0.62
            al = cv2.GaussianBlur(al, (0, 0), 1.2)
            edge = np.minimum.reduce(
                [np.clip(x / 40, 0, 1), np.clip((SW - 1 - x) / 90, 0, 1), np.clip((SH_ - 1 - y) / 40, 0, 1)]
            )
            al = al * edge * 0.86 * 255
            a[:, :, 3] = a[:, :, 3] + al * (1 - a[:, :, 3] / 255)
        al = a[:, :, 3:] / 255
        rgb = np.where(al > 1 / 300, a[:, :, :3] / np.maximum(al, 1e-4), 0)
        o = np.concatenate([rgb[:, :, ::-1], a[:, :, 3:]], 2).clip(0, 255)
        o[o[:, :, 3] < 1.5] = 0
        o = np.round(o).astype(np.uint8)
        ys, xs = np.nonzero(o[:, :, 3] > 2)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        top = np.nonzero((a[:, :, :3].sum(2) > 40).any(1))[0].min()
        return o[y0:y1, x0:x1], ox + x0, oy + y0, (ax, ay), oy + top


CLIPS = ("wait", "wait_step", "step", "step_hold", "hold", "raise_arm", "point")


def ellipse(s, x, z, r):
    """a circle on the floor as [cx, cy, rx, ry] in canvas pixels"""
    q = np.float32(
        [s.px((x + r * np.cos(k), 0, z + r * np.sin(k))) for k in np.linspace(0, 2 * np.pi, 180, endpoint=False)]
    )
    (cx, cy), (a, b), _ = cv2.fitEllipse(q)
    return [round(float(v), 2) for v in (cx, cy, max(a, b) / 2, min(a, b) / 2)]


def room_info(s):
    s.cam, s.W, s.H = s.wide, *CAN
    foot = s.px((STEP["fr"][0] + 0.05, 0, STEP["fr"][1] - 0.03))
    return dict(
        canvas=CAN,
        safe=SAFE,
        ring=ellipse(s, 0, 0, RING),
        corner_ring=ellipse(s, WAIT["x"], WAIT["z"], 0.38),
        step_foot=[round(float(v), 1) for v in foot],
    )


def render_clip(s, name, poses, fps, loop, folder):
    solo = name in ("raise_arm", "point")
    front = name == "raise_arm"
    if front:
        e = V(0, 0.75, 0) + 5.2 * V(0, np.sin(np.radians(7)), np.cos(np.radians(7)))
        cam = persp(24, 1.0) @ look(e, (0, 0.75, 0))
        arg = (cam, e, 760, 760)
    else:
        arg = (s.wide, s.eye, *CAN)
    frames = []
    for i, p in enumerate(poses):
        o, x, y, a, top = s.shot(
            p, *arg, shadow=not front, dx=-416 if front else (-330 if name == "point" else -250), scene=not solo
        )
        (folder / f"{name}_{i:02d}.webp").write_bytes(
            cv2.imencode(".webp", o, [cv2.IMWRITE_WEBP_QUALITY, 84])[1].tobytes()
        )
        frames.append([int(x), int(y), int(o.shape[1]), int(o.shape[0])])
    (folder / f"{name}.json").write_text(
        json.dumps(dict(fps=fps, loop=loop, frames=frames, anchor=[float(a[0]), float(a[1])], height=float(a[1] - top)))
    )


def pack(folder, target, room):
    clips_ = {n: json.loads((folder / f"{n}.json").read_text()) for n in CLIPS}
    names = ["room.webp"] + [f"{n}_{i:02d}.webp" for n in CLIPS for i in range(len(clips_[n]["frames"]))]
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:
        for n in names:
            z.writestr(zipfile.ZipInfo(n, (2026, 1, 1, 0, 0, 0)), (folder / n).read_bytes())
        z.writestr(zipfile.ZipInfo("scene.json", (2026, 1, 1, 0, 0, 0)), json.dumps(dict(room=room, clips=clips_)))


def unpack(archive, folder):
    """Bring back the parts of an existing scene, so that --only can redo just some of them."""
    with zipfile.ZipFile(archive) as z:
        meta = json.loads(z.read("scene.json"))
        for name in z.namelist():
            if name.endswith(".webp"):
                (folder / Path(name).name).write_bytes(z.read(name))
    for name, clip in meta["clips"].items():
        (folder / f"{name}.json").write_text(json.dumps(clip))


def main():
    from PySide6.QtGui import QGuiApplication

    parts = ("room", *CLIPS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="comma-separated parts to render again: " + ",".join(parts))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "tuner_scene.zip")
    args = parser.parse_args()
    want = [x for x in args.only.split(",") if x] or list(parts)
    unknown = sorted(set(want) - set(parts))
    if unknown:
        parser.error("unknown part: " + ", ".join(unknown))

    # The hidden OpenGL surface needs the real Windows platform; no window is ever shown.
    app = QGuiApplication([sys.argv[0], "-platform", "windows"])
    with tempfile.TemporaryDirectory(prefix="tuner_scene_") as temp:
        work = Path(temp)
        if args.only:
            unpack(args.out, work)
        if "room" in want:
            cv2.imwrite(str(work / "room.webp"), bg(), [cv2.IMWRITE_WEBP_QUALITY, 90])
            print("room", flush=True)
        sprites = Sprites()
        for name, (poses, fps, loop) in clips().items():
            if name in want:
                render_clip(sprites, name, poses, fps, loop, work)
                print(name, len(poses), flush=True)
        pack(work, args.out, room_info(sprites))
    print(args.out, args.out.stat().st_size // 1024, "KB")
    app.quit()


if __name__ == "__main__":
    main()
