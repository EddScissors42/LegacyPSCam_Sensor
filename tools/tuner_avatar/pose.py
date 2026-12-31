"""Poses of the avatar: planted feet with leg IK, arms by direction, everything else by angles."""

import numpy as np
from tools.tuner_avatar.model import AD, BN, J, V, rot

I3 = np.eye(3)


def RY(d):
    return rot((0, 1, 0), d)


def between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = a @ b
    if c < -0.9999:
        return rot((0, 0, 1), 180)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return I3 + K + K @ K / (1 + c)


def frame(y, z):
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    x /= np.linalg.norm(x)
    return np.stack([x, y, np.cross(x, y)], 1)


BASE = dict(
    x=0.0,
    z=0.0,
    yaw=0.0,
    dy=-0.006,
    sway=0.0,
    roll=0.0,
    lean=2.0,
    twist=0.0,
    bend=0.0,
    hyaw=0.0,
    hpitch=0.0,
    hroll=0.0,
    shrug=0.0,
    fl=(0.105, 0.02, 10.0, 0.0, 0.0),
    fr=(-0.105, 0.0, -10.0, 0.0, 0.0),  # foot: x, z (world), yaw, lift, pitch
    al=(0.30, -0.95, 0.05),
    el=(0.12, -0.95, 0.30),
    hl=0.0,
    ar=(-0.30, -0.95, 0.05),
    er=(-0.12, -0.95, 0.30),
    hr=0.0,
)


def mk(**k):
    p = dict(BASE)
    p.update(k)
    return p


def solve(p):
    R, T = {}, {}
    yaw = RY(p["yaw"])
    H = J["hips"][1]
    R["hips"] = yaw @ rot((0, 0, 1), p["roll"]) @ rot((1, 0, 0), p["lean"] * 0.35)
    T["hips"] = V(p["x"], H[1] + p["dy"], p["z"]) + yaw @ V(p["sway"], 0, 0)

    def fk(b, L):
        a = J[b][0]
        T[b] = T[a] + R[a] @ (J[b][1] - J[a][1])
        R[b] = R[a] @ L

    fk(
        "spine",
        rot((0, 1, 0), p["twist"] * 0.4)
        @ rot((0, 0, 1), p["bend"] * 0.5 - p["roll"] * 0.6)
        @ rot((1, 0, 0), p["lean"] * 0.3),
    )
    fk(
        "chest",
        rot((0, 1, 0), p["twist"] * 0.6)
        @ rot((0, 0, 1), p["bend"] * 0.5 - p["roll"] * 0.4)
        @ rot((1, 0, 0), p["lean"] * 0.35),
    )
    fk("neck", rot((0, 1, 0), p["hyaw"] * 0.35) @ rot((1, 0, 0), p["hpitch"] * 0.4 - p["lean"] * 0.5))
    fk(
        "head",
        rot((0, 1, 0), p["hyaw"] * 0.65)
        @ rot((0, 0, 1), p["hroll"])
        @ rot((1, 0, 0), p["hpitch"] * 0.6 - p["lean"] * 0.4),
    )
    for s, m in (("L", 1.0), ("R", -1.0)):
        u, e, h = (V(*p["a" + s.lower()]), V(*p["e" + s.lower()]), p["h" + s.lower()])
        ad = AD * V(m, 1, 1)
        lift = max(0.0, u[1] / np.linalg.norm(u))
        fk("clav" + s, rot((0, 0, 1), m * (18 * lift + p["shrug"])))
        C = R["chest"]
        Ru = C @ between(ad, u)
        T["arm" + s] = T["clav" + s] + R["clav" + s] @ (J["arm" + s][1] - J["clav" + s][1])
        R["arm" + s] = Ru
        T["fore" + s] = T["arm" + s] + Ru @ (J["fore" + s][1] - J["arm" + s][1])
        g = Ru @ ad
        Rf = between(g, C @ e) @ Ru
        R["fore" + s] = Rf
        T["hand" + s] = T["fore" + s] + Rf @ (J["hand" + s][1] - J["fore" + s][1])
        R["hand" + s] = rot(C @ e, h) @ Rf
        fx, fz, fy, fl, fp = p["f" + s.lower()]
        Rt = RY(fy) @ rot((1, 0, 0), fp)
        an = J["foot" + s][1]
        A = V(fx, fl, fz) + Rt @ (an - V(an[0], 0, 0))
        hp = T["hips"] + R["hips"] @ (J["thigh" + s][1] - H)
        l1 = np.linalg.norm(J["shin" + s][1] - J["thigh" + s][1])
        l2 = np.linalg.norm(an - J["shin" + s][1])
        d = A - hp
        D = min(np.linalg.norm(d), l1 + l2 - 0.0008)
        d = d / np.linalg.norm(d)
        fw = yaw @ V(0, 0, 1.0) * 0.6 + RY(fy) @ V(0, 0, 1.0) * 0.6 + V(0, 0.0, 0)
        fw = fw - d * (fw @ d)
        fw /= np.linalg.norm(fw)
        c = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D)
        k = hp + d * l1 * c + fw * l1 * np.sqrt(max(0, 1 - c * c))
        A = hp + d * D
        for b, a, e2 in (("thigh" + s, hp, k), ("shin" + s, k, A)):
            cb = {"thigh" + s: "shin" + s, "shin" + s: "foot" + s}[b]
            R[b] = frame(a - e2, fw) @ frame(J[b][1] - J[cb][1], V(0, 0, 1.0)).T
            T[b] = a
        R["foot" + s] = Rt
        T["foot" + s] = A
    return R, T


def skin(A, p):
    R, T = solve(p)
    P = np.zeros_like(A["P"])
    N = np.zeros_like(P)
    for i, b in enumerate(BN):
        w = A["W"][:, i]
        k = np.nonzero(w > 1e-3)[0]
        if len(k):
            P[k] += w[k, None] * ((A["P"][k] - J[b][1]) @ R[b].T + T[b])
            N[k] += w[k, None] * (A["N"][k] @ R[b].T)
    s = np.where(A["W"] > 1e-3, A["W"], 0).sum(1, keepdims=True)
    return P / s, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def lerp(a, b, t):
    o = {}
    for k in a:
        o[k] = (
            tuple(np.asarray(a[k], float) * (1 - t) + np.asarray(b[k], float) * t)
            if isinstance(a[k], tuple)
            else a[k] * (1 - t) + b[k] * t
        )
    return o
