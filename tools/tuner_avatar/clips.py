"""Clips of the walk-to-centre picture: planted steps, soft loops, and the sprites with their floor shadow."""

import numpy as np
from tools.tuner_avatar.model import J, V, rot
from tools.tuner_avatar.pose import RY, lerp, mk, solve
from tools.tuner_avatar.scene import HOLD, STEP, WAIT

ez = lambda t: (lambda u: u * u * u * (u * (u * 6 - 15) + 10))(np.clip(t, 0, 1))


def gs(x, s):
    x = np.asarray(x, float)
    k = int(4 * s + 1)
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / max(s, 1e-6)) ** 2)
    w /= w.sum()
    return np.convolve(np.pad(x, k, mode="edge"), w, "valid")


def reach(p):
    """largest hip height (up to the asked one) at which both ankles are reachable"""
    q = dict(p)
    for _ in range(80):
        R, T = solve(q)
        bad = False
        for s, k in (("L", "fl"), ("R", "fr")):
            fx, fz, fy, fl, fp = q[k]
            an = J["foot" + s][1]
            A = V(fx, fl, fz) + RY(fy) @ rot((1, 0, 0), fp) @ (an - V(an[0], 0, 0))
            hp = T["thigh" + s]
            L = np.linalg.norm(J["shin" + s][1] - J["thigh" + s][1]) + np.linalg.norm(an - J["shin" + s][1])
            bad |= np.linalg.norm(A - hp) > L * 0.992
        if not bad:
            break
        q["dy"] -= 0.005
    return q["dy"]


def walk(a, b, steps, T, fps, yawmid=None, swing=0.0):
    n = int(round(T * fps))
    ft = {"L": [], "R": []}
    for i in range(n):
        t = (i + 1) / fps
        o = {}
        for s in "LR":
            c = np.array(a["f" + s.lower()], float)
            for t0, t1, f, to, up in steps:
                if f != s or t < t0:
                    continue
                u = np.clip((t - t0) / (t1 - t0), 0, 1)
                e = ez(u) * 0.55 + 0.45 * (0.5 - 0.5 * np.cos(np.pi * u))
                to = np.array(to, float)
                d = c + (to - c) * e
                d[3] = to[3] * u + up * np.sin(np.pi * u) ** 1.1
                d[4] = (
                    c[4] * (1 - u)
                    + to[4] * u
                    + (
                        22 * np.sin(np.pi * np.clip(u / 0.55, 0, 1)) * (u < 0.55)
                        - 14 * np.sin(np.pi * np.clip((u - 0.55) / 0.45, 0, 1)) * (u >= 0.55)
                    )
                    * (up / 0.07)
                )
                c = d
            o[s] = c
        ft["L"].append(o["L"])
        ft["R"].append(o["R"])
    L, R = np.array(ft["L"]), np.array(ft["R"])
    m = (L[:, :2] + R[:, :2]) / 2
    oa = V(a["x"], a["z"]) - (np.array(a["fl"][:2]) + np.array(a["fr"][:2])) / 2
    ob = V(b["x"], b["z"]) - (np.array(b["fl"][:2]) + np.array(b["fr"][:2])) / 2
    sg = fps * 0.075
    mx = np.stack([gs(m[:, 0], sg), gs(m[:, 1], sg)], 1)
    P = []
    for i in range(n):
        u = (i + 1) / n
        e = ez(u)
        p = lerp(a, b, e)
        w = np.sin(np.pi * u) ** 0.6
        h = mx[i] + oa * (1 - e) + ob * e
        k = min(1.0, min(i + 1, n - i - 1) / (fps * 0.16))
        h = h * k + (m[i] + oa * (1 - e) + ob * e) * (1 - k)
        p.update(x=h[0], z=h[1], fl=tuple(L[i]), fr=tuple(R[i]))
        if yawmid is not None:
            p["yaw"] = (
                a["yaw"] * (1 - e) + b["yaw"] * e + (yawmid - (a["yaw"] + b["yaw"]) / 2) * w * (4 * u * (1 - u)) ** 0.5
            )
            p["hyaw"] = p["hyaw"] * (1 - 0.55 * w)
        df = (L[i, 0] - R[i, 0]) * np.sin(np.radians(p["yaw"])) + (L[i, 1] - R[i, 1]) * np.cos(np.radians(p["yaw"]))
        q = np.clip(df / 0.5, -1, 1) * swing * w
        p["al"] = tuple(V(*p["al"]) + V(0, 0, -q))
        p["ar"] = tuple(V(*p["ar"]) + V(0, 0, q))
        p["el"] = tuple(V(*p["el"]) + V(0, 0.10 * w, -q * 0.8))
        p["er"] = tuple(V(*p["er"]) + V(0, 0.10 * w, q * 0.8))
        p["twist"] = p["twist"] + (-7 * q / max(swing, 1e-6) * (swing > 0))
        p["lean"] = p["lean"] + 3 * w
        P.append(p)
    d = np.array([reach(p) for p in P])
    d = np.minimum(gs(d, fps * 0.05), d + 0.004)
    for p, v in zip(P, d, strict=False):
        p["dy"] = float(v)
    P[-1] = dict(b, dy=reach(b))
    return P


def plate(t, a, b, s=0.09):
    return 1 / (1 + np.exp(-(t - a) / s)) / (1 + np.exp(-(b - t) / s))


def loop(base, T, fps, fn):
    n = int(round(T * fps))
    o = []
    for i in range(n):
        p = dict(base)
        p["dy"] = reach(base)
        p.update(fn(i / n, p))
        o.append(p)
    return o


S1 = lambda u, k=1, ph=0.0: np.sin(2 * np.pi * (k * u + ph))


def f_wait(u, p):
    b = S1(u, 2)
    g = plate(u, 0.52, 0.88, 0.022)
    return dict(
        dy=p["dy"] - 0.0025 + 0.0025 * b,
        lean=p["lean"] - 0.9 * b,
        shrug=1.3 * b,
        sway=p["sway"] + 0.006 * S1(u, 1, 0.1),
        roll=p["roll"] + 0.8 * S1(u, 1, 0.1),
        hyaw=p["hyaw"] - 10 * g + 2 * S1(u, 1),
        hpitch=p["hpitch"] + 19 * g + 0.8 * b,
        hroll=p["hroll"] - 2 * g,
        al=tuple(V(*p["al"]) + V(0.012 * b, 0, 0.02 * S1(u))),
        ar=tuple(V(*p["ar"]) + V(-0.012 * b, 0, -0.02 * S1(u))),
    )


def f_step(u, p):
    b = S1(u, 1)
    tap = sum(np.exp(-(((u - c) / 0.045) ** 2)) for c in (0.30, 0.46))
    fx = list(p["fr"])
    fx[4] = -17 * tap
    fx[3] = 0.004 * tap
    return dict(
        dy=p["dy"] - 0.002 + 0.002 * b,
        lean=p["lean"] - 0.8 * b,
        shrug=1.1 * b,
        fr=tuple(fx),
        hpitch=p["hpitch"] + 1.2 * b,
        al=tuple(V(*p["al"]) + V(0.01 * b, 0, 0.02 * b)),
    )


def f_hold(u, p):
    b = S1(u, 2)
    nod = np.exp(-(((u - 0.30) / 0.030) ** 2)) + 0.8 * np.exp(-(((u - 0.40) / 0.030) ** 2))
    g = plate(u, 0.60, 0.86, 0.022)
    return dict(
        dy=p["dy"] - 0.0025 + 0.0025 * b,
        lean=p["lean"] - 0.9 * b,
        shrug=1.4 * b,
        sway=0.005 * S1(u, 1, 0.2),
        hpitch=p["hpitch"] + 7 * nod + 0.6 * b,
        hyaw=p["hyaw"] - 8 * g + 2 * S1(u),
        hroll=2 * g,
        al=tuple(V(*p["al"]) + V(0.014 * b, 0, 0.015 * S1(u))),
        ar=tuple(V(*p["ar"]) + V(-0.014 * b, 0, -0.015 * S1(u))),
    )


W2S = [
    (0.10, 0.46, "L", (-1.36, 0.625, 132, 0, 0), 0.055),
    (0.42, 0.84, "R", (-0.945, 0.590, 122, 0, 0), 0.07),
    (0.80, 1.18, "L", STEP["fl"], 0.06),
    (1.14, 1.62, "R", STEP["fr"], 0.075),
]
S2H = [(0.06, 0.52, "L", HOLD["fl"], 0.07), (0.48, 0.84, "R", HOLD["fr"], 0.045)]
RAISE = mk(
    yaw=164,
    hyaw=6,
    hpitch=-8,
    ar=(-0.58, 0.81, 0.06),
    er=(-0.16, 0.98, 0.02),
    al=(0.40, -0.92, 0.02),
    el=(0.16, -0.93, 0.30),
    fl=(-0.115, 0.02, 178, 0, 0),
    fr=(0.115, -0.02, 152, 0, 0),
    roll=-1.5,
    bend=3,
)
POINT = mk(
    yaw=168,
    hyaw=22,
    hpitch=0,
    sway=0.03,
    roll=-3,
    al=(0.93, 0.16, 0.24),
    el=(0.97, 0.20, 0.10),
    ar=(-0.40, -0.92, 0.02),
    er=(-0.18, -0.90, 0.36),
    fl=(-0.14, -0.02, 196, 0, 0),
    fr=(0.14, 0.02, 156, 0, 0),
    bend=-3,
)


def f_raise(u, p):
    w = S1(u, 2)
    b = S1(u, 1)
    return dict(
        er=tuple(V(-0.16, 0.98, 0.02) + V(-0.20 * w, 0, 0)),
        ar=tuple(V(*p["ar"]) + V(-0.05 * w, 0, 0)),
        dy=p["dy"] - 0.002 + 0.002 * b,
        shrug=b,
        hroll=-2 * b,
        hpitch=p["hpitch"] + b,
    )


def f_point(u, p):
    w = np.exp(-(((u - 0.3) / 0.05) ** 2)) + np.exp(-(((u - 0.5) / 0.05) ** 2))
    b = S1(u, 1)
    return dict(
        el=tuple(V(*p["el"]) + V(0.05 * w, 0, 0)),
        al=tuple(V(*p["al"]) + V(0, 0.03 * w, -0.16 * w)),
        dy=p["dy"] - 0.002 + 0.002 * b,
        shrug=b,
        hyaw=p["hyaw"] - 20 * plate(u, 0.66, 0.92, 0.022),
        hpitch=-3 * b,
    )


def clips(fl=12, fw=30):
    return dict(
        wait=(loop(WAIT, 4.0, fl, f_wait), fl, True),
        wait_step=(walk(WAIT, STEP, W2S, 1.72, fw, 124, 0.42), fw, False),
        step=(loop(STEP, 2.5, fl, f_step), fl, True),
        step_hold=(walk(STEP, HOLD, S2H, 0.95, fw, 128, 0.30), fw, False),
        hold=(loop(HOLD, 4.0, fl, f_hold), fl, True),
        raise_arm=(loop(RAISE, 2.0, 15, f_raise), 15, True),
        point=(loop(POINT, 2.4, 12, f_point), 12, True),
    )
