/*
 * Skalitz JS (Lite) - core: BlazePose layout, bones and small vector helpers.
 * Port of the Skalitz Engine (skalitz/kinematics/skeleton_estimator.py) for the phone WebApp.
 * Classic script: writes globalThis.SkalitzJS, so it runs inlined in the page and under Node (require).
 *
 * Internal axes (as the Python engine): x as BlazePose x, y UP, z AWAY from the camera, metres.
 * BlazePose world landmarks have y down, so only y changes sign on the way in and out.
 */
(function (root) {
  "use strict";
  const S = root.SkalitzJS || (root.SkalitzJS = {});

  S.VERSION = "1.0.0-lite";
  S.N = 33;

  // BlazePose indices
  const L = {
    NOSE: 0, L_SH: 11, R_SH: 12, L_EL: 13, R_EL: 14, L_WR: 15, R_WR: 16,
    L_PINKY: 17, R_PINKY: 18, L_INDEX: 19, R_INDEX: 20, L_THUMB: 21, R_THUMB: 22,
    L_HIP: 23, R_HIP: 24, L_KNEE: 25, R_KNEE: 26, L_ANK: 27, R_ANK: 28,
    L_HEEL: 29, R_HEEL: 30, L_FOOT: 31, R_FOOT: 32,
  };
  S.LM = L;

  // Arms: shoulder, elbow, wrist, points hanging from the wrist
  S.ARMS = [
    { sh: L.L_SH, el: L.L_EL, wr: L.L_WR, hand: [L.L_PINKY, L.L_INDEX, L.L_THUMB] },
    { sh: L.R_SH, el: L.R_EL, wr: L.R_WR, hand: [L.R_PINKY, L.R_INDEX, L.R_THUMB] },
  ];
  S.LEGS = [
    { hip: L.L_HIP, knee: L.L_KNEE, ank: L.L_ANK, foot: [L.L_HEEL, L.L_FOOT] },
    { hip: L.R_HIP, knee: L.R_KNEE, ank: L.R_ANK, foot: [L.R_HEEL, L.R_FOOT] },
  ];
  // (bone name, parent, child, points carried along with the child); left/right share one learned length
  S.BONES = [
    ["upper_arm", L.L_SH, L.L_EL, [L.L_WR, L.L_PINKY, L.L_INDEX, L.L_THUMB]],
    ["forearm", L.L_EL, L.L_WR, [L.L_PINKY, L.L_INDEX, L.L_THUMB]],
    ["upper_arm", L.R_SH, L.R_EL, [L.R_WR, L.R_PINKY, L.R_INDEX, L.R_THUMB]],
    ["forearm", L.R_EL, L.R_WR, [L.R_PINKY, L.R_INDEX, L.R_THUMB]],
    ["thigh", L.L_HIP, L.L_KNEE, [L.L_ANK, L.L_HEEL, L.L_FOOT]],
    ["calf", L.L_KNEE, L.L_ANK, [L.L_HEEL, L.L_FOOT]],
    ["thigh", L.R_HIP, L.R_KNEE, [L.R_ANK, L.R_HEEL, L.R_FOOT]],
    ["calf", L.R_KNEE, L.R_ANK, [L.R_HEEL, L.R_FOOT]],
  ];
  // Plausible adult/teen ranges (m): a learned length outside them is a bad fit, not a body
  S.BONE_RANGE = { upper_arm: [0.18, 0.42], forearm: [0.16, 0.40], thigh: [0.28, 0.60], calf: [0.26, 0.58] };
  // Extremities are noisier than the trunk
  S.EXTREMITIES = [15, 16, 17, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32];
  // Left/right point pairs, per limb, for the side guard
  S.SIDE_PAIRS = {
    arm: [[13, 14], [15, 16], [17, 18], [19, 20], [21, 22]],
    leg: [[25, 26], [27, 28], [29, 30], [31, 32]],
  };

  // ---- vec3 helpers on flat arrays (index i -> i*3) ----
  S.get = function (a, i, out) { const b = i * 3; out[0] = a[b]; out[1] = a[b + 1]; out[2] = a[b + 2]; return out; };
  S.dist = function (a, i, b, j) {
    const x = a[i * 3] - b[j * 3], y = a[i * 3 + 1] - b[j * 3 + 1], z = a[i * 3 + 2] - b[j * 3 + 2];
    return Math.sqrt(x * x + y * y + z * z);
  };
  S.norm3 = function (v) { return Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
  S.normalize = function (v) {
    const n = S.norm3(v);
    if (n > 1e-9) { v[0] /= n; v[1] /= n; v[2] /= n; }
    return n;
  };
  S.cross = function (a, b, out) {
    const x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0];
    out[0] = x; out[1] = y; out[2] = z; return out;
  };
  S.dot = function (a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  S.clamp = function (v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); };

  /** BlazePose world (99, y down) -> internal (y up), in place into `out`. */
  S.fromBlazePose = function (w, out) {
    for (let i = 0; i < 33; i++) {
      out[i * 3] = +w[i * 3] || 0;
      out[i * 3 + 1] = -(+w[i * 3 + 1] || 0);
      out[i * 3 + 2] = +w[i * 3 + 2] || 0;
    }
    return out;
  };
  /** Internal -> BlazePose world (99, y down), in place into `out`. */
  S.toBlazePose = function (p, out) {
    for (let i = 0; i < 33; i++) {
      out[i * 3] = p[i * 3];
      out[i * 3 + 1] = -p[i * 3 + 1];
      out[i * 3 + 2] = p[i * 3 + 2];
    }
    return out;
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
