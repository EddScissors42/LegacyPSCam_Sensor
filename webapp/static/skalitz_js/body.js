/*
 * Skalitz JS (Lite) - body: torso frame, learned bone lengths and the anatomical fit.
 * Port of UnifiedSkeletonEstimator._fit_body/_fit_bone/_limit_arm/_limit_knee/_reconstruct_z_thrust
 * (skalitz/kinematics/skeleton_estimator.py) and a light SessionBodyCache (skalitz/kinematics/body_cache.py).
 */
(function (root) {
  "use strict";
  const S = root.SkalitzJS || (root.SkalitzJS = {});
  const LM = S.LM;

  const DEFAULTS = {
    MIN_ELBOW_COS: -0.87,     // flexion stops near 150 deg
    BONE_SIGMA: 0.008,
    BIAS_XY: 0.004,           // systematic error used to decide what a bone constraint moves
    BIAS_Z: 0.040,
    LEARN_CONF: 0.80,         // both ends at least this visible to teach a bone length
    LEARN_SAMPLES: 90,        // samples per bone kept for the median; locked once full
    LEARN_MIN: 20,            // samples before a length is used
  };

  function BodyModel(cfg) {
    this.cfg = Object.assign({}, DEFAULTS, cfg || {});
    this.right = new Float64Array([1, 0, 0]);
    this.up = new Float64Array([0, 1, 0]);
    this.back = new Float64Array([0, 0, 1]);
    this.prevRight = new Float64Array([1, 0, 0]);
    this.prevUp = new Float64Array([0, 1, 0]);
    this.prevBack = new Float64Array([0, 0, 1]);
    this.frameReady = false;
    this._t = new Float64Array(3); this._t2 = new Float64Array(3);
    this._e = new Float64Array(3); this._w = new Float64Array(3); this._f = new Float64Array(3);
    this.resetLengths();
  }

  BodyModel.prototype.resetLengths = function () {
    this.samples = { upper_arm: [], forearm: [], thigh: [], calf: [] };
    this.lengths = { upper_arm: null, forearm: null, thigh: null, calf: null };
    this.locked = { upper_arm: false, forearm: false, thigh: false, calf: false };
  };
  BodyModel.prototype.reset = function () {
    this.frameReady = false;
    this.resetLengths();
  };

  /** Torso axes (right, up, back) from shoulders and hips; back points away from the camera for a dancer facing it. */
  BodyModel.prototype.updateTorso = function (p) {
    this.prevRight.set(this.right); this.prevUp.set(this.up); this.prevBack.set(this.back);
    const r = this._t, u = this._t2;
    const ls = LM.L_SH * 3, rs = LM.R_SH * 3, lh = LM.L_HIP * 3, rh = LM.R_HIP * 3;
    r[0] = (p[rs] + p[rh]) - (p[ls] + p[lh]);
    r[1] = (p[rs + 1] + p[rh + 1]) - (p[ls + 1] + p[lh + 1]);
    r[2] = (p[rs + 2] + p[rh + 2]) - (p[ls + 2] + p[lh + 2]);
    u[0] = 0.5 * (p[ls] + p[rs] - p[lh] - p[rh]);
    u[1] = 0.5 * (p[ls + 1] + p[rs + 1] - p[lh + 1] - p[rh + 1]);
    u[2] = 0.5 * (p[ls + 2] + p[rs + 2] - p[lh + 2] - p[rh + 2]);
    if (S.normalize(r) < 0.05 || S.normalize(u) < 0.05) return;
    const d = S.dot(u, r);
    u[0] -= d * r[0]; u[1] -= d * r[1]; u[2] -= d * r[2];
    if (S.normalize(u) < 1e-3) return;
    this.right.set(r); this.up.set(u);
    S.cross(this.up, this.right, this.back);
    S.normalize(this.back);
    if (!this.frameReady) {
      this.prevRight.set(this.right); this.prevUp.set(this.up); this.prevBack.set(this.back);
      this.frameReady = true;
    }
  };

  BodyModel.prototype.toLocal = function (v, out) {
    const x = S.dot(v, this.right), y = S.dot(v, this.up), z = S.dot(v, this.back);
    out[0] = x; out[1] = y; out[2] = z; return out;
  };
  BodyModel.prototype.toWorld = function (v, out) {
    const r = this.right, u = this.up, b = this.back;
    const x = v[0] * r[0] + v[1] * u[0] + v[2] * b[0];
    const y = v[0] * r[1] + v[1] * u[1] + v[2] * b[1];
    const z = v[0] * r[2] + v[1] * u[2] + v[2] * b[2];
    out[0] = x; out[1] = y; out[2] = z; return out;
  };

  /**
   * Velocity a hidden arm point inherits from the body (n*3 into `out`): the shoulder's velocity plus the
   * torso's turn since the last frame applied to the arm, so the arm rides along instead of freezing in place.
   */
  BodyModel.prototype.carriedVelocity = function (x, v, hidden, dt, out) {
    out.fill(0);
    if (!this.frameReady || dt <= 0) return out;
    const rel = this._e, loc = this._w, now = this._f;
    for (let a = 0; a < S.ARMS.length; a++) {
      const arm = S.ARMS[a];
      const pts = [arm.el, arm.wr].concat(arm.hand);
      for (let q = 0; q < pts.length; q++) {
        const j = pts[q];
        if (hidden[j] <= 0) continue;
        for (let k = 0; k < 3; k++) rel[k] = x[j * 3 + k] - x[arm.sh * 3 + k];
        // rel in the previous torso frame, then back to world with the current one: turn @ rel
        loc[0] = S.dot(rel, this.prevRight); loc[1] = S.dot(rel, this.prevUp); loc[2] = S.dot(rel, this.prevBack);
        this.toWorld(loc, now);
        for (let k = 0; k < 3; k++) out[j * 3 + k] = v[arm.sh * 3 + k] + (now[k] - rel[k]) / dt;
      }
    }
    return out;
  };

  /** Teaches the bone lengths from a clearly visible frame (median of LEARN_SAMPLES, left and right pooled). */
  BodyModel.prototype.learn = function (p, conf) {
    const c = this.cfg;
    for (let i = 0; i < S.BONES.length; i++) {
      const name = S.BONES[i][0], a = S.BONES[i][1], b = S.BONES[i][2];
      if (this.locked[name] || conf[a] < c.LEARN_CONF || conf[b] < c.LEARN_CONF) continue;
      const len = S.dist(p, a, p, b);
      const rg = S.BONE_RANGE[name];
      if (len < rg[0] || len > rg[1]) continue;
      const arr = this.samples[name];
      arr.push(len);
      if (arr.length >= c.LEARN_MIN) {
        const sorted = arr.slice().sort(function (x, y) { return x - y; });
        this.lengths[name] = sorted[sorted.length >> 1];
      }
      if (arr.length >= c.LEARN_SAMPLES) this.locked[name] = true;
    }
  };

  /** Moves the child (and what hangs from it) to the learned length along its least certain directions. */
  BodyModel.prototype.fitBone = function (p, varr, a, b, rest, length) {
    const c = this.cfg;
    const d0 = p[b * 3] - p[a * 3], d1 = p[b * 3 + 1] - p[a * 3 + 1];
    let d2 = p[b * 3 + 2] - p[a * 3 + 2];
    const vb0 = varr[b * 3], vb1 = varr[b * 3 + 1], vb2 = varr[b * 3 + 2];
    let cur = Math.sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    if (cur < 1e-4) return;
    let m0 = 0, m1 = 0, m2 = 0;
    if (cur < length) {
      // Foreshortened: the missing length is in depth, on the side the depth already points to
      const flat2 = d0 * d0 + d1 * d1;
      const want = Math.sqrt(Math.max(0, length * length - flat2));
      if (want > Math.abs(d2)) {
        const signSure = d2 * d2 / (d2 * d2 + 0.15 * vb2 + 1e-9);
        const flat = Math.sqrt(flat2);
        const wantVar = (flat * flat * (vb0 + vb1) * 0.5 + (length * c.BONE_SIGMA) ** 2) / Math.max(want * want, 1e-4);
        const gain = signSure * vb2 / (vb2 + wantVar);
        m2 = ((d2 >= 0 ? want : -want) - d2) * gain;
        d2 += m2;
        cur = Math.sqrt(flat2 + d2 * d2);
      }
    }
    if (Math.abs(cur - length) > 1e-4) {
      const n0 = d0 / cur, n1 = d1 / cur, n2 = d2 / cur;
      const denom = n0 * n0 * vb0 + n1 * n1 * vb1 + n2 * n2 * vb2;
      let err = length - cur;
      if (err > 0) err *= 0.5;   // still short: most likely unseen depth, do not stretch the image position
      const g = err / (denom + c.BONE_SIGMA * c.BONE_SIGMA);
      m0 += vb0 * n0 * g; m1 += vb1 * n1 * g; m2 += vb2 * n2 * g;
    }
    p[b * 3] += m0; p[b * 3 + 1] += m1; p[b * 3 + 2] += m2;
    for (let q = 0; q < rest.length; q++) {
      const j = rest[q];
      p[j * 3] += m0; p[j * 3 + 1] += m1; p[j * 3 + 2] += m2;
    }
  };

  /** Shoulder/elbow range and torso volume. Hidden arms obey fully; a clearly seen arm is left alone. */
  BodyModel.prototype.limitArm = function (p, arm, hidden) {
    const c = this.cfg;
    const h = Math.max(hidden[arm.el], hidden[arm.wr]);
    if (h <= 0) return;
    const sh = arm.sh * 3, el = arm.el * 3, wr = arm.wr * 3;
    const e = this._e, w = this._w, f = this._f, t = this._t;
    for (let k = 0; k < 3; k++) { t[k] = p[el + k] - p[sh + k]; }
    this.toLocal(t, e);
    for (let k = 0; k < 3; k++) { t[k] = p[wr + k] - p[sh + k]; }
    this.toLocal(t, w);
    const lUp = S.norm3(e);
    let lFo = 0;
    for (let k = 0; k < 3; k++) lFo += (w[k] - e[k]) * (w[k] - e[k]);
    lFo = Math.sqrt(lFo);
    if (lUp < 0.05 || lFo < 0.05) return;
    const e0 = [e[0], e[1], e[2]], w0 = [w[0], w[1], w[2]];
    // Extension: about 60 deg behind the body with the arm low, almost none with the arm raised
    const maxBack = lUp * (e[1] < -0.3 * lUp ? 0.87 : 0.45);
    if (e[2] > maxBack) {
      e[2] = maxBack;
      const flat = Math.hypot(e[0], e[1]) || 1e-6;
      const kk = Math.sqrt(Math.max(0, lUp * lUp - maxBack * maxBack)) / flat;
      e[0] *= kk; e[1] *= kk;
    }
    for (let k = 0; k < 3; k++) f[k] = w[k] - e[k];
    const fn = S.norm3(f) || 1e-6;
    f[0] /= fn; f[1] /= fn; f[2] /= fn;
    const u0 = e[0] / lUp, u1 = e[1] / lUp, u2 = e[2] / lUp;
    const cosang = f[0] * u0 + f[1] * u1 + f[2] * u2;
    if (cosang < c.MIN_ELBOW_COS) {
      let s0 = f[0] - cosang * u0, s1 = f[1] - cosang * u1, s2 = f[2] - cosang * u2;
      const sn = Math.sqrt(s0 * s0 + s1 * s1 + s2 * s2);
      if (sn > 1e-4) {
        const need = Math.sqrt(1 - c.MIN_ELBOW_COS * c.MIN_ELBOW_COS);
        s0 /= sn; s1 /= sn; s2 /= sn;
        f[0] = c.MIN_ELBOW_COS * u0 + need * s0;
        f[1] = c.MIN_ELBOW_COS * u1 + need * s1;
        f[2] = c.MIN_ELBOW_COS * u2 + need * s2;
      }
    }
    for (let k = 0; k < 3; k++) w[k] = e[k] + f[k] * lFo;
    // Torso volume: an elliptic cylinder the wrist cannot be inside of; it leaves by the side it is on
    const cs = 0.5;
    for (let k = 0; k < 3; k++) t[k] = p[sh + k] - cs * (p[LM.L_SH * 3 + k] + p[LM.R_SH * 3 + k]);
    const shc = this.toLocal(t, this._t2);
    const wx = w[0] + shc[0], wy = w[1] + shc[1], wz = w[2] + shc[2];
    if (wy > -0.55 && wy < 0.02) {
      const inside = (wx / 0.17) ** 2 + (wz / 0.11) ** 2;
      if (inside < 1) {
        const edge = 0.11 * Math.sqrt(Math.max(0, 1 - (wx / 0.17) ** 2));
        w[2] += (wz >= 0 ? edge : -edge) - wz;
      }
    }
    const de = [(e[0] - e0[0]) * h, (e[1] - e0[1]) * h, (e[2] - e0[2]) * h];
    const dw = [(w[0] - w0[0]) * h, (w[1] - w0[1]) * h, (w[2] - w0[2]) * h];
    this.toWorld(de, de); this.toWorld(dw, dw);
    for (let k = 0; k < 3; k++) { p[el + k] += de[k]; p[wr + k] += dw[k]; }
    for (let q = 0; q < arm.hand.length; q++) {
      const j = arm.hand[q] * 3;
      for (let k = 0; k < 3; k++) p[j + k] += dw[k];
    }
  };

  /** A knee bends forward: it may not sit behind the hip-ankle line, whichever way the body is turned. */
  BodyModel.prototype.limitKnee = function (p, leg) {
    const b = this.back, hp = leg.hip * 3, kn = leg.knee * 3, an = leg.ank * 3;
    let behind = 0;
    for (let k = 0; k < 3; k++) behind += (p[kn + k] - 0.5 * (p[hp + k] + p[an + k])) * b[k];
    if (behind > 0.04) {
      const push = (behind - 0.04) * 0.8;
      for (let k = 0; k < 3; k++) p[kn + k] -= push * b[k];
    }
  };

  /**
   * Frontal punch/push: a visible forearm much shorter in the image than its learned length gets its depth back
   * toward the camera (never pushing a backward-pointing arm forward).
   */
  BodyModel.prototype.zThrust = function (p, hidden) {
    const l = this.lengths.forearm;
    if (l === null || l < 0.16 || l > 0.42) return;
    for (let a = 0; a < S.ARMS.length; a++) {
      const arm = S.ARMS[a];
      if (hidden[arm.wr] >= 0.5) continue;
      const el = arm.el * 3, wr = arm.wr * 3;
      const dx = p[wr] - p[el], dy = p[wr + 1] - p[el + 1], dz = p[wr + 2] - p[el + 2];
      const flat = Math.hypot(dx, dy);
      if (flat >= 0.78 * l || dz > -0.025) continue;
      const want = -Math.sqrt(Math.max(0, l * l - flat * flat));
      if (want < dz) {
        const boost = Math.max(-0.18, (want - dz) * 0.55);
        p[wr + 2] += boost;
        for (let q = 0; q < arm.hand.length; q++) p[arm.hand[q] * 3 + 2] += boost;
      }
    }
  };

  /** The whole anatomical fit on the published pose `p` (n*3) with its spread `varr` (n*3). */
  BodyModel.prototype.fit = function (p, varr, hidden) {
    for (let a = 0; a < S.ARMS.length; a++) this.limitArm(p, S.ARMS[a], hidden);
    this.zThrust(p, hidden);
    for (let i = 0; i < S.BONES.length; i++) {
      const bone = S.BONES[i], len = this.lengths[bone[0]];
      if (len !== null) this.fitBone(p, varr, bone[1], bone[2], bone[3], len);
    }
    for (let l = 0; l < S.LEGS.length; l++) this.limitKnee(p, S.LEGS[l]);
  };

  S.BodyModel = BodyModel;
  S.BODY_DEFAULTS = DEFAULTS;
})(typeof globalThis !== "undefined" ? globalThis : this);
