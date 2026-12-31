"""Original console-style avatar and room props, modelled as smooth signed-distance shapes and meshed with surface nets.
Metres, y up, front = +z, the avatar's left = +x. Every part has one material, so the color edges stay crisp."""

from __future__ import annotations
from functools import lru_cache

import numpy as np

V = lambda *a: np.array(a, float)


# ------------------------------------------------------------------ distance functions: p (n,3) -> d (n,)
def ell(p, c, r):
    r = np.asarray(r, float)
    q = (p - c) / r
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / r, axis=1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def cone(p, a, b, ra, rb):  # round cone between two spheres
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    L = ba @ ba
    t = np.clip(((p - a) @ ba) / L, 0, 1)
    return np.linalg.norm(p - a - t[:, None] * ba, axis=1) - (ra + (rb - ra) * t)


def rbox(p, c, h, r, R=None):
    q = p - c
    q = q if R is None else q @ R
    q = np.abs(q) - (np.asarray(h, float) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def torus(p, c, R, r, n=(0, 1, 0), sq=1.0):
    n = np.asarray(n, float) / np.linalg.norm(n)
    q = p - c
    h = q @ n
    s = np.linalg.norm(q - h[:, None] * n, axis=1)
    return np.hypot(s - R, h * sq) - r


def U(k, *d):
    o = d[0]
    for e in d[1:]:
        h = np.clip(0.5 + 0.5 * (e - o) / k, 0, 1)
        o = e * (1 - h) + o * h - k * h * (1 - h)
    return o


def sub(k, a, b):
    h = np.clip(0.5 - 0.5 * (a + b) / k, 0, 1)
    return a * (1 - h) - b * h + k * h * (1 - h)


def cut(k, a, b):
    return -U(k, -a, -b)  # smooth intersection


def rot(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


# ------------------------------------------------------------------ surface nets
def mesh(f, lo, hi, h):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    D = np.empty(n, np.float32)
    yz = np.stack(np.meshgrid(ax[1], ax[2], indexing="ij"), -1).reshape(-1, 2)
    for i in range(0, n[0], 8):
        x = ax[0][i : i + 8]
        p = np.concatenate([np.repeat(x, len(yz))[:, None], np.tile(yz, (len(x), 1))], 1)
        D[i : i + 8] = f(p).reshape(len(x), n[1], n[2])
    s = D < 0
    c = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    cnt = sum(s[i : n[0] - 1 + i, j : n[1] - 1 + j, k : n[2] - 1 + k].astype(np.int8) for i, j, k in c)
    act = (cnt > 0) & (cnt < 8)
    I = np.argwhere(act)
    idx = -np.ones(act.shape, int)
    idx[act] = np.arange(len(I))
    P = np.zeros((len(I), 3))
    W = np.zeros(len(I))
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(c[a] - c[b]).sum() != 1:
                continue
            da = D[tuple((I + c[a]).T)]
            db = D[tuple((I + c[b]).T)]
            q = (da < 0) != (db < 0)
            t = da[q] / (da[q] - db[q])
            P[q] += I[q] + c[a] + t[:, None] * (c[b] - c[a])
            W[q] += 1
    P = lo + h * P / W[:, None]
    F = []
    for a in range(3):
        b, d = (a + 1) % 3, (a + 2) % 3
        e = np.zeros(3, int)
        e[a] = 1
        sl = [slice(None)] * 3
        sl[a] = slice(0, -1)
        s0 = s[tuple(sl)]
        sl[a] = slice(1, None)
        s1 = s[tuple(sl)]
        E = np.argwhere(s0 != s1)
        E = E[(E[:, b] > 0) & (E[:, d] > 0) & (E[:, b] < n[b] - 1) & (E[:, d] < n[d] - 1)]
        eb = np.zeros(3, int)
        eb[b] = 1
        ed = np.zeros(3, int)
        ed[d] = 1
        q = [idx[tuple((E - o).T)] for o in (0 * eb, eb, eb + ed, ed)]
        fl = s[tuple(E.T)]
        Q = np.stack(q, 1)
        Q[~fl] = Q[~fl][:, ::-1]
        F += [Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]
    F = np.concatenate(F)
    F = F[(F >= 0).all(1)]
    g = np.stack([f(P + o) - f(P - o) for o in np.eye(3) * h * 0.35], 1)
    N = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    P -= N * f(P)[:, None] * 0.9
    return P, N, F


# ------------------------------------------------------------------ skeleton (rest pose: arms 45 deg down)
s45 = np.sqrt(0.5)
SH = V(0.142, 1.222, -0.006)
AD = V(s45, -s45, 0.0)
EL = SH + 0.225 * AD
WR = EL + 0.205 * AD
J = {
    "hips": ("", V(0, 0.86, 0)),
    "spine": ("hips", V(0, 0.97, 0)),
    "chest": ("spine", V(0, 1.09, 0)),
    "neck": ("chest", V(0, 1.275, -0.01)),
    "head": ("neck", V(0, 1.345, 0)),
}
for sd, m in (("L", 1.0), ("R", -1.0)):
    M = V(m, 1, 1)
    J["clav" + sd] = ("chest", V(0.045, 1.225, 0) * M)
    J["arm" + sd] = ("clav" + sd, SH * M)
    J["fore" + sd] = ("arm" + sd, EL * M)
    J["hand" + sd] = ("fore" + sd, WR * M)
    J["thigh" + sd] = ("hips", V(0.080, 0.83, 0) * M)
    J["shin" + sd] = ("thigh" + sd, V(0.086, 0.455, 0.008) * M)
    J["foot" + sd] = ("shin" + sd, V(0.088, 0.085, -0.012) * M)
BN = list(J)
TIP = {
    "head": V(0, 1.6, 0),
    "handL": WR + 0.13 * AD,
    "handR": (WR + 0.13 * AD) * V(-1, 1, 1),
    "footL": V(0.095, 0.03, 0.12),
    "footR": V(-0.095, 0.03, 0.12),
}


def seg(b):
    ch = [c for c in BN if J[c][0] == b and c[-1:] == (b[-1:] if b[-1:] in "LR" else c[-1:])]
    e = TIP.get(b, J[ch[0]][1] if ch else J[b][1] + V(0, 0.05, 0))
    return J[b][1], e


def weights(P, bones, pw=5.0, soft=0.012):
    d = []
    for b in bones:
        a, e = seg(b)
        ba = e - a
        t = np.clip(((P - a) @ ba) / max(ba @ ba, 1e-9), 0, 1)
        d.append(np.linalg.norm(P - a - t[:, None] * ba, axis=1) + soft)
    w = 1 / np.stack(d, 1) ** pw
    return w / w.sum(1, keepdims=True)


PARTS = []
LEG = 0.86


def part(name, mat, f, lo, hi, h, bones, pw=5.0, mirror=False):
    P, N, F = mesh(f, lo, hi, h)
    out = [(P, N, F, bones)]
    if mirror:
        out.append(
            (
                P * V(-1, 1, 1),
                N * V(-1, 1, 1),
                F[:, ::-1],
                [b[:-1] + "R" if b[-1:] == "L" and b in J else b for b in bones],
            )
        )
    for P, N, F, bs in out:
        w = np.zeros((len(P), len(BN)))
        q = weights(P, bs, pw)
        for i, b in enumerate(bs):
            w[:, BN.index(b)] = q[:, i]
        PARTS.append((name, mat, P, N, F, w))


SKIN, HEAD, HAIR, HOOD, TRIM, PANTS, SOLE, SHOE, DARK, ACC = range(10)
HC = V(0, 1.505, 0.0)


def f_head(p):
    d = U(
        0.055,
        ell(p, HC + V(0, 0.022, -0.008), (0.130, 0.132, 0.136)),
        ell(p, HC + V(0, -0.062, 0.018), (0.102, 0.098, 0.108)),
    )
    q = p * V(1, 1, 1)
    q[:, 0] = np.abs(q[:, 0])
    d = U(0.03, d, ell(q, HC + V(0.052, -0.045, 0.085), (0.040, 0.036, 0.034)))  # cheeks
    d = sub(0.03, d, ell(q, HC + V(0.050, 0.004, 0.163), (0.040, 0.026, 0.026)))  # soft eye sockets
    d = U(0.016, d, ell(p, HC + V(0, -0.028, 0.127), (0.0165, 0.019, 0.021)))
    d = U(0.02, d, ell(p, HC + V(0, -0.118, 0.062), (0.038, 0.026, 0.036)))  # nose, chin
    e = ell(q, HC + V(0.131, -0.012, -0.008), (0.017, 0.034, 0.024))
    e = sub(0.008, e, ell(q, HC + V(0.146, -0.010, 0.004), (0.010, 0.020, 0.013)))
    return U(0.010, d, e)


def onface(x, y, dz=0.0):  # point of the head surface in front of (x, y)
    z = np.linspace(0.20, 0.02, 900)
    q = np.stack([np.full(900, x), np.full(900, y), z], 1)
    d = f_head(q)
    i = np.argmax(d < 0)
    return V(x, y, z[i] + dz)


def f_face(p):  # sculpted, not painted: eyes, brows, smile
    d = f_head(p)
    q = p.copy()
    q[:, 0] = np.abs(q[:, 0])
    e = _FACE["eye"]
    d = U(
        0.0035,
        sub(0.0045, d, ell(q, e + V(0, 0, 0.0045), (0.0255, 0.0325, 0.0056))),
        ell(q, e + V(0, 0, -0.0010), (0.0220, 0.0290, 0.0100)),
    )
    d = sub(0.0030, d, ell(p, e * V(1, 1, 1) + V(-0.002, 0.001, 0.0100), (0.0088, 0.0118, 0.0040)))
    d = sub(0.0030, d, ell(p, e * V(-1, 1, 1) + V(-0.002, 0.001, 0.0100), (0.0088, 0.0118, 0.0040)))
    b = _FACE["brow"]
    d = U(0.007, d, cone(q, b[0], b[1], 0.0052, 0.0068), cone(q, b[1], b[2], 0.0068, 0.0036))
    m = _FACE["mouth"]
    for a, c in zip(m, m[1:], strict=False):
        d = sub(0.005, d, cone(p, a, c, 0.0050, 0.0050))
    return d


_FACE = {}


def f_neck(p):
    return cone(p, (0, 1.22, -0.014), (0, 1.42, -0.008), 0.056, 0.052)


def f_hair(p):
    d = ell(p, HC + V(0, 0.038, -0.014), (0.143, 0.142, 0.149))
    face = ell(p, HC + V(0, -0.050, 0.120), (0.121, 0.122, 0.135))
    d = sub(0.012, d, face)
    h = p - HC
    az = np.arctan2(h[:, 0], -(h[:, 2] + 0.014))
    bk = np.clip((0.045 - h[:, 2]) / 0.07, 0, 1)
    bk = (
        bk
        * bk
        * (3 - 2 * bk)
        * (
            1
            - np.clip((np.abs(h[:, 0]) - 0.095) / 0.03, 0, 1)
            * np.clip((0.02 - h[:, 1]) / 0.05, 0, 1)
            * np.clip((h[:, 2] + 0.075) / 0.04, 0, 1)
        )
    )
    ph = az * 4.4 + (h[:, 1] - 0.10) * 4.2 + 0.35 * np.sin(az * 2.0 + 1.0)
    lk = np.abs(np.sin(ph)) ** 0.75
    dn = np.clip((0.165 - h[:, 1]) / 0.09, 0, 1)  # combed back: soft locks lying on the cap
    d -= bk * dn * (0.013 * lk - 0.002 + 0.006 * np.clip((0.02 - h[:, 1]) / 0.08, 0, 1))
    d = cut(0.010, d, -(h[:, 1] + 0.058 + bk * (0.012 + 0.030 * lk) + 0.22 * np.maximum(p[:, 2] + 0.02, 0)))
    L = []  # combed locks: crown to fringe, thick root and soft tip
    for a, b, c, r0, r1, r2 in (
        ((0.055, 0.128, 0.020), (0.020, 0.118, 0.112), (-0.030, 0.074, 0.136), 0.050, 0.036, 0.013),
        ((0.095, 0.098, 0.020), (0.080, 0.086, 0.098), (0.040, 0.052, 0.133), 0.044, 0.031, 0.011),
        ((0.010, 0.140, 0.000), (-0.050, 0.118, 0.088), (-0.094, 0.060, 0.106), 0.050, 0.036, 0.013),
        ((0.118, 0.060, 0.000), (0.118, 0.040, 0.066), (0.098, 0.010, 0.104), 0.036, 0.025, 0.010),
        ((-0.060, 0.120, -0.010), (-0.108, 0.086, 0.050), (-0.128, 0.030, 0.062), 0.046, 0.032, 0.012),
        ((0.030, 0.142, -0.040), (0.010, 0.166, 0.030), (-0.040, 0.160, 0.088), 0.050, 0.036, 0.014),
        ((-0.020, 0.138, -0.070), (-0.060, 0.150, -0.010), (-0.106, 0.122, 0.040), 0.052, 0.036, 0.014),
    ):
        a, b, c = (HC + V(*a), HC + V(*b), HC + V(*c))
        L.append(U(0.02, cone(p, a, b, r0, r1), cone(p, b, c, r1, r2)))
    return U(0.017, d, *L)


def f_top(p):  # hoodie with its sleeves in one piece
    q = p.copy()
    q[:, 2] *= 1.20
    m = p.copy()
    m[:, 0] = np.abs(m[:, 0])
    e = EL + V(0, 0, -0.004)
    d = U(
        0.08,
        cone(q, (0, 1.150, 0), (0, 0.935, 0.004), 0.132, 0.124),
        cone(m, (0, 1.200, -0.006), (0.095, 1.205, -0.006), 0.064, 0.058),
    )
    d = U(0.04, d, ell(q, (0, 0.905, 0.002), (0.140, 0.062, 0.139)))
    a = U(0.03, cone(m, SH + V(-0.030, -0.004, 0), e, 0.057, 0.050), cone(m, e, WR - 0.012 * AD, 0.050, 0.047))
    w = (m - SH) @ AD
    a += 0.0030 * np.sin(w * 88 + 1.0) * np.exp(-(((w - 0.225) / 0.055) ** 2)) + 0.0026 * np.sin(w * 105) * np.exp(
        -(((w - 0.385) / 0.042) ** 2)
    )
    d = U(0.034, d, a)
    y = p[:, 1]
    d += 0.0022 * np.sin(y * 92 + p[:, 0] * 22) * np.exp(-(((y - 0.915) / 0.030) ** 2))
    z = np.abs(p[:, 0]) - 0.0030
    d = sub(0.006, d, np.maximum(z, np.maximum(-(p[:, 2] - 0.03), np.abs(d) - 0.007)))
    return cut(0.014, d, -(p[:, 1] - 0.868))


def f_cuff(p):
    return U(
        0.006, torus(p, WR - 0.012 * AD, 0.034, 0.0135, AD), cone(p, WR - 0.03 * AD, WR + 0.000 * AD, 0.036, 0.034)
    )


def f_hem(p):
    q = p.copy()
    q[:, 2] *= 1.10
    return torus(q, (0, 0.872, 0.002), 0.112, 0.0205, sq=0.95)


def f_collar(p):  # the hood lying on the back
    q = p - V(0, 1.262, -0.012)
    q = q @ rot((1, 0, 0), -24)
    d = torus(q, (0, 0, 0), 0.078, 0.029, sq=0.72)
    return U(0.035, d, ell(p, (0, 1.205, -0.100), (0.112, 0.078, 0.040)))


def f_hand(p):
    o = WR + 0.006 * AD
    up = V(0, 0, 1.0)
    sd = np.cross(up, AD)
    pc = o + 0.052 * AD
    R = np.stack([AD, sd, up], 1)
    q = (p - pc) @ R
    d = ell(q, (0, 0, 0), (0.050, 0.0235, 0.040))
    d = U(0.02, d, cone(p, o - 0.02 * AD, o + 0.03 * AD, 0.0265, 0.029))
    for _i, (z, l) in enumerate(((0.0285, 0.052), (0.0100, 0.060), (-0.0085, 0.056), (-0.0260, 0.044))):
        b = pc + 0.034 * AD + up * z
        k = b + AD * l * 0.55 - sd * 0.004
        d = U(0.009, d, cone(p, b, k, 0.0128, 0.0122), cone(p, k, k + AD * l * 0.42 - sd * 0.017, 0.0122, 0.0112))
    t = pc - 0.022 * AD + up * 0.030
    return U(
        0.014,
        d,
        cone(p, t, t + 0.030 * AD + up * 0.026 - sd * 0.006, 0.0150, 0.0130),
        cone(p, t + 0.030 * AD + up * 0.026 - sd * 0.006, t + 0.060 * AD + up * 0.030 - sd * 0.012, 0.0130, 0.0118),
    )


def f_pants(p):
    q = p.copy()
    q[:, 0] = np.abs(q[:, 0])
    T, K, A = J["thighL"][1], J["shinL"][1], J["footL"][1]
    d = U(0.045, ell(p, (0, 0.862, -0.002), (0.118, 0.075, 0.102)), cone(q, T + V(-0.004, 0.012, 0), K, 0.079, 0.056))
    d = U(0.03, d, cone(q, K, A + V(0, 0.030, 0.002), 0.056, 0.052))
    y = p[:, 1]
    d += 0.0024 * np.sin(y * 88 + q[:, 2] * 14) * np.exp(-(((y - 0.145) / 0.05) ** 2)) + 0.0016 * np.sin(
        y * 100 + q[:, 2] * 20
    ) * np.exp(-(((y - 0.455) / 0.055) ** 2))
    return cut(0.008, d, -(y - 0.092))


AN = J["footL"][1]
FD = rot((0, 1, 0), 7) @ V(0, 0, 1.0)


def f_shoe(p):
    b = V(AN[0], 0, AN[2])
    d = U(
        0.03,
        ell(p, b + V(0, 0.060, -0.012), (0.049, 0.050, 0.062)),
        ell(p, b + FD * 0.085 + V(0, 0.044, 0), (0.050, 0.038, 0.078)),
    )
    d = U(0.02, d, cone(p, b + V(0, 0.07, -0.012), b + V(0, 0.112, -0.014), 0.047, 0.045))
    return cut(0.006, d, -(p[:, 1] - 0.022))


def f_sole(p):
    b = V(AN[0], 0, AN[2])
    q = p.copy()
    y = p[:, 1].copy()
    q[:, 1] = 0
    d = U(
        0.05,
        np.hypot(*(q - b - V(0, 0, -0.018))[:, [0, 2]].T) - 0.050,
        np.hypot(*(q - b - FD * 0.030)[:, [0, 2]].T) - 0.046,
        np.hypot(*(q - b - FD * 0.098)[:, [0, 2]].T) - 0.054,
    )
    h = np.abs(y - 0.0165) - 0.0085
    return np.minimum(np.maximum(d, h), 0) + np.hypot(np.maximum(d, 0), np.maximum(h, 0)) - 0.0075


def f_toe(p):
    b = V(AN[0], 0, AN[2])
    return cut(
        0.008,
        ell(p, b + FD * 0.092 + V(0, 0.041, 0), (0.0535, 0.0370, 0.0765)),
        cut(0.008, -((p - b - FD * 0.118) @ FD), -(p[:, 1] - 0.02)),
    )


def f_laces(p):
    b = V(AN[0], 0, AN[2])
    d = []
    for i in range(3):
        c = b + FD * (0.040 + 0.022 * i) + V(0, 0.0905 - 0.0085 * i, 0)
        s = np.cross(FD, V(0, 1, 0))
        d.append(cone(p, c - s * 0.022, c + s * 0.022, 0.0046, 0.0046))
    return np.minimum.reduce(d)


@lru_cache(maxsize=1)
def build_avatar():
    """Mesh, skinning weights and final joint positions. Cached: it also rescales the skeleton J, once."""
    PARTS.clear()
    _FACE.update(
        eye=onface(0.047, HC[1] + 0.000, -0.0035),
        brow=[
            onface(0.024, HC[1] + 0.0465, -0.001),
            onface(0.050, HC[1] + 0.0530, -0.001),
            onface(0.076, HC[1] + 0.0400, -0.001),
        ],
        mouth=[onface(x, HC[1] - 0.083 + 9.0 * x * x, 0.0005) for x in np.linspace(-0.036, 0.036, 9)],
    )
    part("head", HEAD, f_face, (-0.17, 1.35, -0.16), (0.17, 1.68, 0.17), 0.0027, ["head"])
    part("neck", SKIN, f_neck, (-0.08, 1.18, -0.09), (0.08, 1.45, 0.08), 0.009, ["chest", "neck", "head"], 3)
    part("hair", HAIR, f_hair, (-0.19, 1.38, -0.21), (0.19, 1.73, 0.19), 0.0055, ["head"])
    part(
        "top",
        HOOD,
        f_top,
        (-0.53, 0.83, -0.17),
        (0.53, 1.31, 0.17),
        0.0062,
        ["hips", "spine", "chest", "armL", "foreL", "armR", "foreR"],
        5,
    )
    P, w = PARTS[-1][2], PARTS[-1][5]
    st = lambda t: (lambda u: u * u * (3 - 2 * u))(
        np.clip(t, 0, 1)
    )  # the sleeves own only the sleeves: the body of the hoodie stays with the trunk
    for sd, sg in (("L", 1.0), ("R", -1.0)):
        m = (P * V(sg, 1, 1)) - SH
        a = m @ AD
        g = st((a + 0.065) / 0.17) * st((0.118 - np.linalg.norm(m - np.clip(a, 0, None)[:, None] * AD, axis=1)) / 0.066)
        g = np.where(
            a > 0.16, st((0.140 - np.linalg.norm(m - np.clip(a, 0, None)[:, None] * AD, axis=1)) / 0.05), g
        ) * (P[:, 0] * sg > 0)
        for b in ("arm", "fore"):
            w[:, BN.index(b + sd)] *= g
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    part("cuff", TRIM, f_cuff, (0.36, 0.83, -0.07), (0.52, 1.0, 0.07), 0.0055, ["foreL"], 5, True)
    part("hem", TRIM, f_hem, (-0.17, 0.83, -0.16), (0.17, 0.92, 0.16), 0.0065, ["hips", "spine"], 5)
    part("collar", HOOD, f_collar, (-0.15, 1.12, -0.18), (0.15, 1.33, 0.12), 0.0065, ["chest", "neck"], 4)
    part("hand", SKIN, f_hand, (0.40, 0.72, -0.09), (0.62, 0.96, 0.09), 0.0048, ["handL"], 5, True)
    part(
        "pants",
        PANTS,
        f_pants,
        (-0.19, 0.06, -0.13),
        (0.19, 0.96, 0.13),
        0.0085,
        ["hips", "thighL", "shinL", "thighR", "shinR"],
        6,
    )
    part("shoe", SHOE, f_shoe, (0.0, 0.0, -0.10), (0.18, 0.18, 0.19), 0.0060, ["footL"], 5, True)
    part("sole", SOLE, f_sole, (0.0, -0.01, -0.11), (0.19, 0.05, 0.19), 0.0050, ["footL"], 5, True)
    part("toe", SOLE, f_toe, (0.0, 0.0, 0.03), (0.19, 0.10, 0.19), 0.0050, ["footL"], 5, True)
    part("laces", SOLE, f_laces, (0.02, 0.05, -0.01), (0.17, 0.11, 0.13), 0.0034, ["footL"], 5, True)
    grow = {
        "head": (V(0, 1.345, 0), 1.20),
        "hair": (V(0, 1.345, 0), 1.20),
        "hand": (WR, 1.17),
        "cuff": (WR, 1.06),
        "shoe": (V(0.088, 0, -0.012), 1.17),
        "sole": (V(0.088, 0, -0.012), 1.17),
        "toe": (V(0.088, 0, -0.012), 1.17),
        "laces": (V(0.088, 0, -0.012), 1.17),
    }
    P = []
    N = []
    F = []
    M = []
    Wt = []
    o = 0
    ym = lambda y: (
        np.where(y < 0.13, y, np.where(y < 0.84, 0.13 + (y - 0.13) * LEG, y - (1 - LEG) * 0.71))
        - np.where(y > 1.30, 0.052, np.clip((y - 1.20) / 0.10, 0, 1) * 0.052)
    )
    for nm, m, p, n, f, w in PARTS:
        if nm in grow:
            c, k = grow[nm]
            c = c * V(-1 if p[:, 0].mean() < -0.03 else 1, 1, 1)
            p = c + (p - c) * k
        if nm in ("head", "hair"):
            p = p - V(0, 0.052 + (1 - LEG) * 0.71, 0)
        else:
            p = p.copy()
            p[:, 1] = ym(p[:, 1])
        P.append(p)
        N.append(n)
        F.append(f + o)
        M.append(np.full(len(p), m))
        Wt.append(w)
        o += len(p)
    for b in BN:
        J[b] = (J[b][0], V(J[b][1][0], float(ym(J[b][1][1])), J[b][1][2]))
    return dict(
        P=np.concatenate(P), N=np.concatenate(N), F=np.concatenate(F), M=np.concatenate(M), W=np.concatenate(Wt)
    )


# ------------------------------------------------------------------ props: list of (P,N,F,rgb,(spec,gloss,wrap),emissive)
def props(tv_at=(1.92, 0, -1.78), tv_yaw=-46.0):
    R = rot((0, 1, 0), tv_yaw)
    o = V(*tv_at)
    clay = (0.62, 0.64, 0.67)
    out = []

    def add(f, lo, hi, h, c, q=(0.035, 0.40, 0.25), em=0.0):
        P, N, F = mesh(f, lo, hi, h)
        out.append((P @ R.T + o, N @ R.T, F, c, q, em))

    add(
        lambda p: np.minimum(
            rbox(p, V(0, 0.245, 0), (0.80, 0.155, 0.20), 0.022),
            np.minimum(
                cone(p, (-0.66, 0.02, 0.10), (-0.66, 0.10, 0.10), 0.022, 0.026),
                cone(p, (0.66, 0.02, 0.10), (0.66, 0.10, 0.10), 0.022, 0.026),
            ),
        ),
        (-0.86, -0.01, -0.24),
        (0.86, 0.44, 0.24),
        0.014,
        clay,
    )
    add(
        lambda p: rbox(p, V(-0.39, 0.245, 0.203), (0.365, 0.115, 0.012), 0.010),
        (-0.80, 0.10, 0.17),
        (0.0, 0.39, 0.24),
        0.009,
        (0.66, 0.68, 0.71),
    )
    add(
        lambda p: rbox(p, V(0.39, 0.245, 0.203), (0.365, 0.115, 0.012), 0.010),
        (0.0, 0.10, 0.17),
        (0.80, 0.39, 0.24),
        0.009,
        (0.66, 0.68, 0.71),
    )
    add(
        lambda p: rbox(p, V(0, 0.945, -0.04), (0.70, 0.415, 0.028), 0.018),
        (-0.74, 0.50, -0.09),
        (0.74, 1.38, 0.01),
        0.011,
        (0.50, 0.52, 0.55),
    )
    add(
        lambda p: np.minimum(
            rbox(p, V(0, 0.47, -0.05), (0.07, 0.075, 0.018), 0.012),
            rbox(p, V(0, 0.411, -0.05), (0.24, 0.011, 0.085), 0.010),
        ),
        (-0.28, 0.39, -0.16),
        (0.28, 0.56, 0.06),
        0.008,
        (0.50, 0.52, 0.55),
    )
    x, y = np.meshgrid(np.linspace(-0.665, 0.665, 2), np.linspace(0.565, 1.325, 2))
    P = np.stack([x.ravel(), y.ravel(), np.full(4, -0.0105)], 1)
    out.append(
        (
            P @ R.T + o,
            np.tile(V(0, 0, 1.0) @ R.T, (4, 1)),
            np.array([[0, 1, 3], [0, 3, 2]]),
            (0.02, 0.03, 0.05),
            (0.05, 0.8, 0.0),
            1.0,
        )
    )
    k = 1.75
    c = V(0, 0.411 + 0.0165 * k, 0.115)  # PlayStation-camera-like bar under the screen
    add(
        lambda p: rbox(p, c, V(0.093, 0.0140, 0.0135) * k, 0.0035 * k),
        (-0.19, 0.40, 0.07),
        (0.19, 0.49, 0.16),
        0.0045,
        (0.10, 0.11, 0.13),
        (0.05, 0.6, 0.1),
    )
    for sx in (-0.052, 0.052):
        add(
            lambda p, sx=sx: rbox(p, c + V(sx * k, 0, 0.0100 * k), V(0.020, 0.0118, 0.0055) * k, 0.004 * k),
            (sx * k - 0.05, 0.41, 0.10),
            (sx * k + 0.05, 0.47, 0.17),
            0.0036,
            (0.045, 0.05, 0.06),
            (0.08, 0.7, 0.0),
        )
        add(
            lambda p, sx=sx: ell(p, c + V(sx * k, 0, 0.0150 * k), V(0.0082, 0.0082, 0.0040) * k),
            (sx * k - 0.03, 0.42, 0.12),
            (sx * k + 0.03, 0.46, 0.16),
            0.0024,
            (0.02, 0.03, 0.05),
            (0.12, 0.85, 0.0),
        )
    add(
        lambda p: ell(p, c + V(0, 0, 0.0135 * k), V(0.0060, 0.0022, 0.0016) * k),
        (-0.02, 0.43, 0.12),
        (0.02, 0.45, 0.15),
        0.0014,
        (0.1, 0.4, 1.0),
        (0.05, 0.5, 0.0),
        2.0,
    )
    return out
