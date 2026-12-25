/*
 * Skalitz JS (Lite) - imm: the Skalitz Engine's interacting-multiple-model Kalman filter.
 * Port of UnifiedSkeletonEstimator._mix_models/_predict/_update/_combined/_observe_noise/_prediction/
 * _absorb_jolts (skalitz/kinematics/skeleton_estimator.py). Every point and axis is a position+velocity state
 * tracked by three motion models at once (still, dancing, explosive); each model weighs in by how well it
 * explains the measurements, never by speed thresholds. Typed arrays, no allocation per frame.
 */
(function (root) {
  "use strict";
  const S = root.SkalitzJS || (root.SkalitzJS = {});

  const DEFAULTS = {
    ACCEL_PSD: [0.0043, 6.7, 77.0],   // acceleration power density (m^2/s^3) of the still/dancing/explosive models
    ACCEL_PSD_Z_SCALE: 0.57,          // depth changes slower and noisier than the image plane
    MODEL_SWITCH_HZ: 1.6,
    OUTLIER_D2: 4.0,                  // normalised innovation from which a measurement loses weight
    HIDDEN_MOTION_TAU: 0.14,          // a hidden point's own motion dies out with this time constant (s)
    PREDICTION_CAUTION: 4.0,
    MAX_PREDICTION_S: 0.060,
    MAX_PREDICTION_M: 0.14,
    MAX_JOLT: 4.1,                    // m/s a published step may exceed the estimated velocity by
    JOLT_TAU: 0.030,
    JOLT_SPEED_GAIN: 1.8,
    NOISE_REFERENCE: 0.011,           // image noise of a good camera through the 3rd difference (m)
    NOISE_TAU: 1.0,
    MAX_NOISE_SCALE: 3.0,
  };

  function IMMFilter(n, cfg) {
    this.n = n;
    this.cfg = Object.assign({}, DEFAULTS, cfg || {});
    const m = this.cfg.ACCEL_PSD.length;
    this.m = m;
    const sz = m * n * 3;
    this.x = new Float64Array(sz); this.v = new Float64Array(sz);
    this.pp = new Float64Array(sz); this.pv = new Float64Array(sz); this.vv = new Float64Array(sz);
    this.mu = new Float64Array(m * n);
    // scratch
    this._x0 = new Float64Array(sz); this._v0 = new Float64Array(sz);
    this._pp0 = new Float64Array(sz); this._pv0 = new Float64Array(sz); this._vv0 = new Float64Array(sz);
    this._prior = new Float64Array(m * n);
    this._w = new Float64Array(m * m);
    this._trans = new Float64Array(m * m);
    this._logl = new Float64Array(m);
    // combined estimate
    this.cx = new Float64Array(n * 3); this.cv = new Float64Array(n * 3);
    this.cpp = new Float64Array(n * 3); this.cvv = new Float64Array(n * 3);
    this.prevMeas = new Float64Array(n * 3);
    this.wasOutlier = new Uint8Array(n);
    this.out = new Float64Array(n * 3);
    this.jolt = new Float64Array(n * 3);
    this._recent = [new Float64Array(n * 3), new Float64Array(n * 3), new Float64Array(n * 3), new Float64Array(n * 3)];
    this._recentCount = 0;
    this._absDiff = new Float64Array(n * 2);
    this.noiseRough = -1;
    this.noiseScale = 1.0;
    this.started = false;
    this.hasOut = false;
  }

  IMMFilter.prototype.reset = function () {
    this.started = false;
    this.hasOut = false;
    this._recentCount = 0;
    this.noiseRough = -1;
    this.noiseScale = 1.0;
    this.jolt.fill(0);
    this.wasOutlier.fill(0);
  };

  /** First frame: every model starts on the measurement. */
  IMMFilter.prototype.start = function (z, sigZ) {
    const n = this.n, m = this.m, s2 = sigZ * sigZ;
    for (let a = 0; a < m; a++) {
      for (let i = 0; i < n * 3; i++) {
        const k = a * n * 3 + i;
        this.x[k] = z[i]; this.v[k] = 0; this.pp[k] = s2; this.pv[k] = 0; this.vv[k] = 1.0;
      }
      for (let j = 0; j < n; j++) this.mu[a * n + j] = 1.0 / m;
    }
    this.prevMeas.set(z);
    this.wasOutlier.fill(0);
    this.out.set(z);
    this.hasOut = true;
    this.jolt.fill(0);
    this.combine();
    this.started = true;
  };

  /** Learns how noisy this camera really is (3rd difference, median over the body: dancing is not noise). */
  IMMFilter.prototype.observeNoise = function (z, dt) {
    const n = this.n, c = this.cfg;
    const r = this._recent;
    const first = r.shift(); first.set(z); r.push(first);
    if (this._recentCount < 4) { this._recentCount++; if (this._recentCount < 4) return; }
    const a = r[0], b = r[1], cc = r[2], d = r[3], ad = this._absDiff;
    for (let j = 0; j < n; j++) {
      for (let k = 0; k < 2; k++) {
        const i = j * 3 + k;
        ad[j * 2 + k] = Math.abs(d[i] - 3 * cc[i] + 3 * b[i] - a[i]);
      }
    }
    const sorted = Array.prototype.slice.call(ad).sort(function (p, q) { return p - q; });
    const mid = sorted.length >> 1;
    const med = sorted.length % 2 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
    const rough = med * 1.4826;
    const alpha = 1.0 - Math.exp(-dt / c.NOISE_TAU);
    this.noiseRough = this.noiseRough < 0 ? rough : this.noiseRough + alpha * (rough - this.noiseRough);
    this.noiseScale = S.clamp(this.noiseRough / c.NOISE_REFERENCE, 1.0, c.MAX_NOISE_SCALE);
  };

  IMMFilter.prototype.mix = function (dt) {
    const n = this.n, m = this.m, N3 = n * 3;
    const stay = Math.exp(-this.cfg.MODEL_SWITCH_HZ * dt);
    const tr = this._trans;
    for (let a = 0; a < m; a++) for (let b = 0; b < m; b++) tr[a * m + b] = a === b ? stay : (1 - stay) / (m - 1);
    const w = this._w, prior = this._prior;
    const x = this.x, v = this.v, pp = this.pp, pv = this.pv, vv = this.vv;
    const x0 = this._x0, v0 = this._v0, pp0 = this._pp0, pv0 = this._pv0, vv0 = this._vv0;
    for (let j = 0; j < n; j++) {
      for (let b = 0; b < m; b++) {
        let s = 0;
        for (let a = 0; a < m; a++) s += tr[a * m + b] * this.mu[a * n + j];
        prior[b * n + j] = s;
        const den = Math.max(s, 1e-12);
        for (let a = 0; a < m; a++) w[a * m + b] = tr[a * m + b] * this.mu[a * n + j] / den;
      }
      for (let k = 0; k < 3; k++) {
        const i = j * 3 + k;
        for (let b = 0; b < m; b++) {
          let sx = 0, sv = 0;
          for (let a = 0; a < m; a++) { const wa = w[a * m + b]; sx += wa * x[a * N3 + i]; sv += wa * v[a * N3 + i]; }
          let spp = 0, spv = 0, svv = 0;
          for (let a = 0; a < m; a++) {
            const wa = w[a * m + b], q = a * N3 + i;
            const dx = x[q] - sx, dv = v[q] - sv;
            spp += wa * (pp[q] + dx * dx); spv += wa * (pv[q] + dx * dv); svv += wa * (vv[q] + dv * dv);
          }
          const o = b * N3 + i;
          x0[o] = sx; v0[o] = sv; pp0[o] = spp; pv0[o] = spv; vv0[o] = svv;
        }
      }
    }
    x.set(x0); v.set(v0); pp.set(pp0); pv.set(pv0); vv.set(vv0);
    this.mu.set(prior);
  };

  /**
   * Constant-velocity prediction. `hidden` (0..1 per point) makes a point's own motion die out, and
   * `carried` (n*3, m/s or null) is the velocity it inherits from the body (a hidden arm riding the torso).
   */
  IMMFilter.prototype.predict = function (dt, hidden, carried) {
    const n = this.n, m = this.m, N3 = n * 3, c = this.cfg;
    const x = this.x, v = this.v, pp = this.pp, pv = this.pv, vv = this.vv;
    for (let j = 0; j < n; j++) {
      const h = hidden ? hidden[j] : 0;
      const rate = h / c.HIDDEN_MOTION_TAU;
      const keep = Math.exp(-rate * dt);
      const span = rate > 1e-6 ? (1 - keep) / rate : dt;
      const noiseKeep = 1 - 0.97 * h;
      for (let k = 0; k < 3; k++) {
        const i = j * 3 + k;
        const cr = carried ? carried[i] : 0;
        const zs = k === 2 ? c.ACCEL_PSD_Z_SCALE : 1.0;
        for (let a = 0; a < m; a++) {
          const q = a * N3 + i;
          const own = v[q] - cr;
          x[q] += cr * dt + own * span;
          v[q] = cr + own * keep;
          const psd = c.ACCEL_PSD[a] * zs * noiseKeep;
          const p0 = pp[q], c0 = pv[q], w0 = vv[q];
          pp[q] = p0 + 2 * span * c0 + span * span * w0 + psd * dt * dt * dt / 3;
          pv[q] = keep * (c0 + span * w0) + psd * dt * dt / 2;
          vv[q] = keep * keep * w0 + psd * dt;
        }
      }
    }
  };

  /** Fuses measurement `z` (n*3) with per-axis deviations `sigma` (n*3). */
  IMMFilter.prototype.update = function (z, sigma, dt) {
    const n = this.n, m = this.m, N3 = n * 3, c = this.cfg;
    const x = this.x, v = this.v, pp = this.pp, pv = this.pv, vv = this.vv;
    this.combine();
    const cx = this.cx, cpp = this.cpp;
    for (let j = 0; j < n; j++) {
      let d2 = 0, step = 0;
      for (let k = 0; k < 3; k++) {
        const i = j * 3 + k, r = sigma[i] * sigma[i], s = z[i] - cx[i];
        const e = s * s / (cpp[i] + r);
        if (e > d2) d2 = e;
        const st = Math.abs(z[i] - this.prevMeas[i]);
        if (st > step) step = st;
      }
      const outlier = d2 > c.OUTLIER_D2;
      // A second frame agreeing with the first one is a real move, not a glitch
      const confirmed = outlier && this.wasOutlier[j] === 1 && step < 0.10 + 4.0 * dt;
      const loss = outlier && !confirmed ? d2 / c.OUTLIER_D2 : 1.0;
      this.wasOutlier[j] = outlier && !confirmed ? 1 : 0;
      const l2 = loss * loss;
      // model likelihoods
      let maxL = -Infinity;
      for (let a = 0; a < m; a++) {
        let ll = 0;
        for (let k = 0; k < 3; k++) {
          const i = j * 3 + k, q = a * N3 + i;
          const s = pp[q] + sigma[i] * sigma[i] * l2, inn = z[i] - x[q];
          ll += inn * inn / s + Math.log(s);
        }
        ll *= -0.5;
        this._logl[a] = ll;
        if (ll > maxL) maxL = ll;
      }
      let sum = 0;
      for (let a = 0; a < m; a++) {
        const u = this.mu[a * n + j] * Math.exp(Math.max(this._logl[a] - maxL, -30));
        this.mu[a * n + j] = u; sum += u;
      }
      sum = Math.max(sum, 1e-12);
      for (let a = 0; a < m; a++) this.mu[a * n + j] /= sum;
      // Kalman update per model and axis
      for (let k = 0; k < 3; k++) {
        const i = j * 3 + k, r = sigma[i] * sigma[i] * l2;
        for (let a = 0; a < m; a++) {
          const q = a * N3 + i;
          const s = pp[q] + r, inn = z[i] - x[q];
          const kp = pp[q] / s, kv = pv[q] / s;
          x[q] += kp * inn;
          v[q] += kv * inn;
          vv[q] -= kv * pv[q];
          pv[q] = (1 - kp) * pv[q];
          pp[q] = (1 - kp) * pp[q];
        }
      }
    }
    this.prevMeas.set(z);
    this.combine();
  };

  /** Model-weighted estimate: cx/cv and their spreads cpp/cvv. */
  IMMFilter.prototype.combine = function () {
    const n = this.n, m = this.m, N3 = n * 3;
    const x = this.x, v = this.v, pp = this.pp, vv = this.vv, mu = this.mu;
    for (let j = 0; j < n; j++) {
      for (let k = 0; k < 3; k++) {
        const i = j * 3 + k;
        let sx = 0, sv = 0;
        for (let a = 0; a < m; a++) { const u = mu[a * n + j]; sx += u * x[a * N3 + i]; sv += u * v[a * N3 + i]; }
        let spp = 0, svv = 0;
        for (let a = 0; a < m; a++) {
          const u = mu[a * n + j], q = a * N3 + i, dx = x[q] - sx, dv = v[q] - sv;
          spp += u * (pp[q] + dx * dx); svv += u * (vv[q] + dv * dv);
        }
        this.cx[i] = sx; this.cv[i] = sv; this.cpp[i] = spp; this.cvv[i] = svv;
      }
    }
  };

  /**
   * Published pose into `out`: estimate projected `horizon` s ahead, only as far as the velocity is
   * distinguishable from noise (Wiener shrinkage), then sudden steps spread over a few ms.
   */
  IMMFilter.prototype.publish = function (horizon, dt, out) {
    const n = this.n, c = this.cfg;
    const h = Math.min(c.MAX_PREDICTION_S, Math.max(0, horizon));
    const cx = this.cx, cv = this.cv, cvv = this.cvv;
    const decay = Math.exp(-dt / c.JOLT_TAU);
    for (let j = 0; j < n; j++) {
      const b = j * 3;
      let lx = 0, ly = 0, lz = 0;
      if (h > 1e-4) {
        const sxy = cv[b] * cv[b] + cv[b + 1] * cv[b + 1], sz = cv[b + 2] * cv[b + 2];
        const nxy = cvv[b] + cvv[b + 1], nz = cvv[b + 2];
        const gxy = sxy / (sxy + c.PREDICTION_CAUTION * nxy + 1e-9), gz = sz / (sz + c.PREDICTION_CAUTION * nz + 1e-9);
        lx = cv[b] * h * gxy; ly = cv[b + 1] * h * gxy; lz = cv[b + 2] * h * gz;
        const ln = Math.sqrt(lx * lx + ly * ly + lz * lz);
        if (ln > c.MAX_PREDICTION_M) { const s = c.MAX_PREDICTION_M / ln; lx *= s; ly *= s; lz *= s; }
      }
      const tx = cx[b] + lx, ty = cx[b + 1] + ly, tz = cx[b + 2] + lz;
      // jolt absorber
      let jx = this.jolt[b] * decay, jy = this.jolt[b + 1] * decay, jz = this.jolt[b + 2] * decay;
      if (this.hasOut) {
        const gx = tx + jx - (this.out[b] + cv[b] * dt);
        const gy = ty + jy - (this.out[b + 1] + cv[b + 1] * dt);
        const gz2 = tz + jz - (this.out[b + 2] + cv[b + 2] * dt);
        const size = Math.sqrt(gx * gx + gy * gy + gz2 * gz2);
        const vn = Math.sqrt(cv[b] * cv[b] + cv[b + 1] * cv[b + 1] + cv[b + 2] * cv[b + 2]);
        const limit = (c.MAX_JOLT + c.JOLT_SPEED_GAIN * vn) * dt;
        if (size > limit) {
          const ex = (size - limit) / Math.max(size, 1e-9);
          jx -= gx * ex; jy -= gy * ex; jz -= gz2 * ex;
        }
      }
      this.jolt[b] = jx; this.jolt[b + 1] = jy; this.jolt[b + 2] = jz;
      out[b] = this.out[b] = tx + jx;
      out[b + 1] = this.out[b + 1] = ty + jy;
      out[b + 2] = this.out[b + 2] = tz + jz;
    }
    this.hasOut = true;
    return h;
  };

  S.IMMFilter = IMMFilter;
  S.IMM_DEFAULTS = DEFAULTS;
})(typeof globalThis !== "undefined" ? globalThis : this);
