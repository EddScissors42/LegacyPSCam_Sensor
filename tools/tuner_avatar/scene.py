"""The room, the camera, the lights and the three fixed poses of the avatar."""

import cv2
import numpy as np
from tools.tuner_avatar.model import V, build_avatar, props
from tools.tuner_avatar.render import GL, Mesh, cone_dirs, fib, look, persp
from tools.tuner_avatar.pose import mk

EL_, DIST, FOV, TGT = 30.0, 12.4, 16.6, V(0.05, 0.50, -0.30)


class Scene:
    def __init__(s, W, H, sm=3072):
        s.W, s.H = W, H
        s.g = GL(W, H, sm)
        s.A = build_avatar()
        n = len(s.A["P"])
        s.B = Mesh(
            s.g, s.A["P"], s.A["N"], np.tile([0.70, 0.71, 0.73], (n, 1)), np.tile([0.035, 0.40, 0.22], (n, 1)), s.A["F"]
        )
        s.em = []
        s.pr = []
        for P, N, F, c, q, e in props():
            (s.em if e else s.pr).append((Mesh(s.g, P, N, np.tile(c, (len(P), 1)), np.tile(q, (len(P), 1)), F), P, e))
        k = 30.0
        f = V([-k, 0, -k], [k, 0, -k], [k, 0, k], [-k, 0, k])
        s.fl = Mesh(
            s.g,
            f,
            np.tile([0, 1.0, 0], (4, 1)),
            np.tile([0.020, 0.043, 0.105], (4, 1)),
            np.tile([0.0, 0.55, 0.0], (4, 1)),
            [[0, 1, 2], [0, 2, 3]],
        )
        e = np.radians(EL_)
        s.eye = TGT + DIST * V(0, np.sin(e), np.cos(e))
        s.cam = persp(FOV, W / H) @ look(s.eye, TGT)

    def px(s, p):
        q = s.cam @ np.r_[np.asarray(p, float), 1]
        return (q[0] / q[3] * 0.5 + 0.5) * s.W, (0.5 - q[1] / q[3] * 0.5) * s.H

    def lights(s, q=1.0, fill=1.0):
        L = [(d, V(1.0, 0.975, 0.94) * 2.35 / int(26 * q)) for d in cone_dirs((-0.50, 1.05, 0.55), 11, int(26 * q))]
        n = int(60 * q)
        L += [
            (d, (V(0.62, 0.74, 1.0) * max(d[1], 0) + V(0.10, 0.14, 0.26) * (1 - abs(d[1]))) * 1.15 * fill / n)
            for d in fib(n, -0.15)
        ]
        m = int(14 * q)
        L += [(d, V(0.30, 0.55, 1.0) * 0.95 / m) for d in cone_dirs((0.80, 0.42, -0.60), 14, m)]
        return L

    def emit(s, a):  # glowing parts painted after the light passes
        o = a.astype(np.float32)
        for _m, P, e in s.em:
            q = np.array([s.px(p) for p in P])
            lay = np.zeros((s.H, s.W), np.float32)
            if e == 1.0:
                quad = q[[0, 1, 3, 2]]
                img = screen()
                M = cv2.getPerspectiveTransform(
                    np.float32([[0, img.shape[0]], [img.shape[1], img.shape[0]], [img.shape[1], 0], [0, 0]]),
                    np.float32(quad),
                )
                w = cv2.warpPerspective(img, M, (s.W, s.H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
                cv2.fillConvexPoly(lay, np.int32(np.round(quad * 16)), 1.0, cv2.LINE_AA, 4)
                o[:, :, :3] = o[:, :, :3] * (1 - lay[:, :, None]) + w * lay[:, :, None]
                glow = cv2.GaussianBlur(w * lay[:, :, None], (0, 0), s.H * 0.030)
                o[:, :, :3] += glow * 0.42
            else:
                c = q.mean(0)
                r = s.H * 0.0026
                cv2.circle(lay, (int(c[0] * 16), int(c[1] * 16)), int(max(1.0, r) * 16), 1.0, -1, cv2.LINE_AA, 4)
                g = cv2.GaussianBlur(lay, (0, 0), s.H * 0.007)
                o[:, :, :3] += (lay[:, :, None] * 0.9 + g[:, :, None] * 2.2) * V(70, 150, 255)
        return o


def screen(w=640, h=366):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((x - w / 2) / w, (y - h * 0.46) / h * 0.8)
    im = np.clip(1 - r * 1.5, 0, 1)[:, :, None] * V(30, 105, 235) + V(10, 26, 74)
    c = (w // 2, int(h * 0.66))
    cv2.ellipse(im, c, (int(w * 0.17), int(h * 0.085)), 0, 0, 360, (200, 235, 255), 5, cv2.LINE_AA)
    cv2.circle(im, (w // 2, int(h * 0.24)), int(h * 0.075), (235, 246, 255), -1, cv2.LINE_AA)
    cv2.line(im, (w // 2, int(h * 0.38)), (w // 2, int(h * 0.52)), (235, 246, 255), int(h * 0.13), cv2.LINE_AA)
    cv2.line(im, (w // 2 - 9, int(h * 0.52)), (w // 2 - 11, int(h * 0.67)), (235, 246, 255), 12, cv2.LINE_AA)
    cv2.line(im, (w // 2 + 9, int(h * 0.52)), (w // 2 + 11, int(h * 0.67)), (235, 246, 255), 12, cv2.LINE_AA)
    return im.astype(np.float32)


WAIT = mk(
    x=-1.70,
    z=0.96,
    yaw=136,
    dy=-0.012,
    sway=0.012,
    roll=-2.0,
    bend=2.5,
    lean=6.0,
    hyaw=-6,
    hpitch=0,
    hroll=0,
    fl=(-1.775, 0.885, 148, 0, 0),
    fr=(-1.625, 1.035, 122, 0, 0),
    al=(0.38, -0.92, -0.02),
    el=(0.16, -0.93, 0.34),
    ar=(-0.36, -0.93, -0.02),
    er=(-0.10, -0.93, 0.36),
)
STEP = mk(
    x=-0.50,
    z=0.28,
    yaw=124,
    dy=-0.045,
    lean=6,
    twist=6,
    hyaw=0,
    hpitch=13,
    fl=(-0.74, 0.345, 132, 0.0, 8),
    fr=(-0.155, 0.175, 120, 0, 0),
    al=(0.42, -0.80, 0.42),
    el=(0.12, -0.66, 0.74),
    ar=(-0.44, -0.87, -0.22),
    er=(-0.22, -0.93, 0.24),
)
HOLD = mk(
    x=0.0,
    z=0.0,
    yaw=134,
    dy=-0.010,
    lean=4,
    hyaw=-2,
    hpitch=-7,
    fl=(-0.074, -0.074, 146, 0, 0),
    fr=(0.074, 0.074, 122, 0, 0),
    al=(0.40, -0.92, 0.02),
    el=(0.18, -0.93, 0.30),
    ar=(-0.40, -0.92, 0.02),
    er=(-0.18, -0.93, 0.30),
)
RING = 0.50
