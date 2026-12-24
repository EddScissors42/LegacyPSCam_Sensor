/*
 * Skalitz JS (Lite) - engine: one call per camera frame.
 *
 *   const sk = new SkalitzJS.Engine();
 *   const w = sk.process(world99, vis33, frameTimeMs, latencyMs);   // Float32Array(99), BlazePose world layout
 *
 * Per frame: left/right guard -> torso frame -> IMM Kalman fuse (each point weighted by its visibility, hidden
 * arms riding the torso) -> latency prediction -> learned bone lengths, elbow/shoulder range, torso volume,
 * frontal Z thrust, knee direction. Cost on a phone: well under 1 ms (33 points, no image work).
 */
(function (root) {
  "use strict";
  const S = root.SkalitzJS || (root.SkalitzJS = {});
  const N = 33;

  const DEFAULTS = {
    SIGMA_XY: 0.013,          // measurement deviation (m) of a clearly visible point
    SIGMA_Z: 0.021,
    EXTREMITY_SIGMA_SCALE: 1.30,
    FULL_CONF: 0.75,          // below it the deviation grows, up to HIDDEN_SIGMA_GAIN at visibility 0.20
    HIDDEN_SIGMA_GAIN: 40.0,
    RESET_GAP_S: 0.45,        // a longer gap starts over (new person, camera paused)
    MIN_DT: 0.004,
    MAX_DT: 0.25,
  };

  function Engine(cfg) {
    cfg = cfg || {};
    this.cfg = Object.assign({}, DEFAULTS, cfg.engine || {});
    this.imm = new S.IMMFilter(N, cfg.imm);
    this.body = new S.BodyModel(cfg.body);
    this.guard = new S.SideGuard(cfg.guard);
    this.z = new Float64Array(N * 3);
    this.conf = new Float64Array(N);
    this.trust = new Float64Array(N);
    this.hidden = new Float64Array(N);
    this.sigma = new Float64Array(N * 3);
    this.carried = new Float64Array(N * 3);
    this.expect = new Float64Array(N * 3);
    this.pose = new Float64Array(N * 3);
    this.spread = new Float64Array(N * 3);
    this.result = new Float32Array(N * 3);
    this._extremity = new Uint8Array(N);
    for (let i = 0; i < S.EXTREMITIES.length; i++) this._extremity[S.EXTREMITIES[i]] = 1;
    this.lastTs = -1;
    this.frames = 0;
    this.lastHorizon = 0;
  }

  Engine.prototype.reset = function () {
    this.imm.reset();
    this.body.reset();
    this.lastTs = -1;
    this.frames = 0;
  };

  Engine.prototype._measurement = function () {
    const c = this.cfg, conf = this.conf, trust = this.trust, hidden = this.hidden, sig = this.sigma;
    trust.set(conf);
    // A half-visible elbow whose wrist is hidden belongs to a hidden arm: do not trust it on its own
    for (let a = 0; a < S.ARMS.length; a++) {
      const el = S.ARMS[a].el, wr = S.ARMS[a].wr;
      const doubt = S.clamp((0.65 - conf[el]) / 0.15, 0, 1);
      trust[el] -= doubt * Math.max(0, conf[el] - (conf[wr] + 0.05));
    }
    const ns = this.imm.noiseScale;
    for (let j = 0; j < N; j++) {
      const lack = S.clamp((c.FULL_CONF - trust[j]) / (c.FULL_CONF - 0.20), 0, 1);
      let g = (1 + c.HIDDEN_SIGMA_GAIN * lack * lack * lack) * ns;
      if (this._extremity[j]) g *= c.EXTREMITY_SIGMA_SCALE;
      sig[j * 3] = c.SIGMA_XY * g;
      sig[j * 3 + 1] = c.SIGMA_XY * g;
      sig[j * 3 + 2] = c.SIGMA_Z * g;
      hidden[j] = S.clamp((0.50 - trust[j]) / 0.25, 0, 1);
    }
  };

  /**
   * Refines one frame. `world` (99, BlazePose world, metres), `vis` (33, 0..1), `tsMs` the frame time in ms,
   * `latencyMs` the delay from capture to the game reading it (the pose is projected that far ahead, at most
   * 60 ms and only as far as the velocity is clearly real). Returns a Float32Array(99) in BlazePose layout
   * (the same buffer every call: copy it to keep it).
   */
  Engine.prototype.process = function (world, vis, tsMs, latencyMs) {
    const c = this.cfg, imm = this.imm, body = this.body, z = this.z, conf = this.conf;
    S.fromBlazePose(world, z);
    for (let j = 0; j < N; j++) conf[j] = S.clamp(+vis[j] || 0, 0, 1);
    const ts = +tsMs / 1000;
    const gap = this.lastTs < 0 ? Infinity : ts - this.lastTs;
    this.lastTs = ts;
    this.frames++;
    if (!imm.started || !(gap > 0) || gap > c.RESET_GAP_S) {
      if (gap > c.RESET_GAP_S) body.frameReady = false;
      body.updateTorso(z);
      imm.reset();
      imm.start(z, c.SIGMA_Z);
      return S.toBlazePose(z, this.result);
    }
    const dt = S.clamp(gap, c.MIN_DT, c.MAX_DT);

    // Left/right labels are fixed before anything is fused
    const ex = this.expect, cx = imm.cx, cv = imm.cv;
    for (let i = 0; i < N * 3; i++) ex[i] = cx[i] + cv[i] * dt;
    this.guard.apply(z, conf, ex);

    body.updateTorso(z);
    this._measurement();
    imm.observeNoise(z, dt);
    imm.mix(dt);
    imm.combine();
    body.carriedVelocity(imm.cx, imm.cv, this.hidden, dt, this.carried);
    imm.predict(dt, this.hidden, this.carried);
    imm.update(z, this.sigma, dt);
    body.learn(imm.cx, conf);

    this.lastHorizon = imm.publish((+latencyMs || 0) / 1000, dt, this.pose);
    const bc = body.cfg, sp = this.spread, cpp = imm.cpp;
    for (let j = 0; j < N; j++) {
      sp[j * 3] = cpp[j * 3] + bc.BIAS_XY * bc.BIAS_XY;
      sp[j * 3 + 1] = cpp[j * 3 + 1] + bc.BIAS_XY * bc.BIAS_XY;
      sp[j * 3 + 2] = cpp[j * 3 + 2] + bc.BIAS_Z * bc.BIAS_Z;
    }
    body.fit(this.pose, sp, this.hidden);
    return S.toBlazePose(this.pose, this.result);
  };

  /** Small summary for the HUD / logs. */
  Engine.prototype.stats = function () {
    const L = this.body.lengths;
    return {
      frames: this.frames,
      noise: Math.round(this.imm.noiseScale * 100) / 100,
      leadMs: Math.round(this.lastHorizon * 1000),
      swaps: this.guard.swaps,
      bonesCm: {
        upper_arm: L.upper_arm && Math.round(L.upper_arm * 100),
        forearm: L.forearm && Math.round(L.forearm * 100),
        thigh: L.thigh && Math.round(L.thigh * 100),
        calf: L.calf && Math.round(L.calf * 100),
      },
    };
  };

  S.Engine = Engine;
  S.ENGINE_DEFAULTS = DEFAULTS;
  S.FILES = ["core.js", "imm.js", "body.js", "guards.js", "engine.js"];
})(typeof globalThis !== "undefined" ? globalThis : this);
