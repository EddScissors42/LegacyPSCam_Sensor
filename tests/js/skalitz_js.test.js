// Skalitz JS (Lite) tests. Run: node --test tests/js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const path = require("node:path");

const DIR = path.join(__dirname, "..", "..", "assets", "webapp", "skalitz_js");
for (const f of ["core.js", "imm.js", "body.js", "guards.js", "engine.js"]) require(path.join(DIR, f));
const S = globalThis.SkalitzJS;

// Deterministic noise
function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }

/** A dancer facing the camera, BlazePose world layout (x image-right, y down, z away), metres. */
function pose(opt = {}) {
  const w = new Float64Array(99), v = new Float64Array(33).fill(0.98);
  const set = (i, x, y, z) => { w[i * 3] = x; w[i * 3 + 1] = y; w[i * 3 + 2] = z; };
  for (let i = 0; i <= 10; i++) set(i, (i % 2 ? 0.03 : -0.03) * (i > 0), -0.68, -0.08);
  const ox = opt.ox || 0;
  set(11, 0.18 + ox, -0.50, 0); set(12, -0.18 + ox, -0.50, 0);
  set(23, 0.10 + ox, 0, 0); set(24, -0.10 + ox, 0, 0);
  // arms hang down: upper arm 0.28, forearm 0.26
  const lw = opt.lwrist || [0.20 + ox, -0.50 + 0.28 + 0.26, 0];
  set(13, 0.19 + ox, -0.22, 0); set(15, lw[0], lw[1], lw[2]);
  set(14, -0.19 + ox, -0.22, 0); set(16, -0.20 + ox, 0.04, 0);
  for (const [i, wr] of [[17, 15], [19, 15], [21, 15], [18, 16], [20, 16], [22, 16]]) {
    set(i, w[wr * 3], w[wr * 3 + 1] + 0.06, w[wr * 3 + 2]);
  }
  set(25, 0.11 + ox, 0.45, opt.kneeZ || 0); set(26, -0.11 + ox, 0.45, 0);
  set(27, 0.11 + ox, 0.88, 0); set(28, -0.11 + ox, 0.88, 0);
  set(29, 0.11 + ox, 0.92, 0.05); set(30, -0.11 + ox, 0.92, 0.05);
  set(31, 0.11 + ox, 0.93, -0.12); set(32, -0.11 + ox, 0.93, -0.12);
  return { w, v };
}
function addNoise(w, r, s) { const o = Float64Array.from(w); for (let i = 0; i < 99; i++) o[i] += s * gauss(r); return o; }
const P = (a, i) => [a[i * 3], a[i * 3 + 1], a[i * 3 + 2]];
const d3 = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
const FPS = 30, DT = 1000 / FPS;

test("axes round trip and torso back points away from the camera", () => {
  const { w } = pose();
  const z = S.fromBlazePose(w, new Float64Array(99));
  assert.ok(z[11 * 3 + 1] > z[23 * 3 + 1], "shoulders above hips (y up)");
  const back = S.toBlazePose(z, new Float64Array(99));
  for (let i = 0; i < 99; i++) assert.ok(back[i] === w[i], `${i}: ${back[i]} vs ${w[i]}`);
  const b = new S.BodyModel();
  b.updateTorso(z);
  assert.ok(b.back[2] > 0.9, `back ${Array.from(b.back)}`);
});

test("still dancer: jitter drops by at least 3x", () => {
  const sk = new S.Engine(), r = rng(1), { w, v } = pose();
  let inJ = 0, outJ = 0, prevIn = null, prevOut = null;
  for (let f = 0; f < 240; f++) {
    const noisy = addNoise(w, r, 0.012);
    const out = Float64Array.from(sk.process(noisy, v, f * DT, 0));
    if (f > 60 && prevIn) { inJ += d3(P(noisy, 15), P(prevIn, 15)); outJ += d3(P(out, 15), P(prevOut, 15)); }
    prevIn = noisy; prevOut = out;
  }
  assert.ok(outJ * 3 < inJ, `jitter in ${inJ.toFixed(3)} out ${outJ.toFixed(3)}`);
});

test("a fast real move is followed within a few frames, a one-frame glitch is ignored", () => {
  const sk = new S.Engine(), { w, v } = pose();
  for (let f = 0; f < 60; f++) sk.process(w, v, f * DT, 0);
  // glitch: wrist jumps 0.4 m for one frame
  const g = Float64Array.from(w); g[15 * 3] += 0.4;
  let out = sk.process(g, v, 60 * DT, 0);
  assert.ok(Math.abs(out[15 * 3] - w[15 * 3]) < 0.06, `glitch leaked ${out[15 * 3] - w[15 * 3]}`);
  out = sk.process(w, v, 61 * DT, 0);
  // real move: forearm swung out sideways (same length), the wrist travels about 0.36 m in one frame
  const m = Float64Array.from(w);
  m[15 * 3] = w[13 * 3] + 0.26; m[15 * 3 + 1] = w[13 * 3 + 1];
  for (const k of [17, 19, 21]) { m[k * 3] = m[15 * 3] + 0.06; m[k * 3 + 1] = m[15 * 3 + 1]; }
  let f = 62, frames = 0;
  for (; frames < 10; frames++, f++) {
    out = sk.process(m, v, f * DT, 0);
    if (d3(P(out, 15), P(m, 15)) < 0.05) break;
  }
  assert.ok(frames <= 4, `took ${frames + 1} frames to follow`);
});

test("bone lengths are learned and a stretched forearm is pulled back", () => {
  const sk = new S.Engine(), r = rng(2), { w, v } = pose();
  for (let f = 0; f < 150; f++) sk.process(addNoise(w, r, 0.004), v, f * DT, 0);
  const L = sk.body.lengths;
  assert.ok(Math.abs(L.forearm - 0.26) < 0.02, `forearm ${L.forearm}`);
  assert.ok(sk.body.locked.forearm, "locked after enough samples");
  // the network stretches the forearm by 8 cm (wrist lower), elbow and wrist half visible
  const s = Float64Array.from(w); s[15 * 3 + 1] += 0.08;
  for (const k of [17, 19, 21]) s[k * 3 + 1] += 0.08;
  const vv = Float64Array.from(v); vv[15] = 0.5;
  let out;
  for (let f = 150; f < 165; f++) out = sk.process(s, vv, f * DT, 0);
  const len = d3(P(out, 13), P(out, 15));
  assert.ok(len < 0.30, `forearm out ${len.toFixed(3)} (stretched input ${d3(P(s, 13), P(s, 15)).toFixed(3)})`);
});

test("a hidden arm bent backwards is put back inside the elbow range", () => {
  const sk = new S.Engine(), { w, v } = pose();
  for (let f = 0; f < 30; f++) sk.process(w, v, f * DT, 0);
  // elbow hyper-extended: wrist folded back up next to the shoulder, arm barely visible
  const h = Float64Array.from(w);
  h[15 * 3] = 0.21; h[15 * 3 + 1] = -0.46; h[15 * 3 + 2] = 0.0;
  const vv = Float64Array.from(v); vv[13] = 0.15; vv[15] = 0.15;
  let out;
  for (let f = 30; f < 60; f++) out = sk.process(h, vv, f * DT, 0);
  const sh = P(out, 11), el = P(out, 13), wr = P(out, 15);
  const u = el.map((x, k) => x - sh[k]), fo = wr.map((x, k) => x - el[k]);
  const cos = (u[0] * fo[0] + u[1] * fo[1] + u[2] * fo[2]) / (Math.hypot(...u) * Math.hypot(...fo));
  assert.ok(cos >= -0.9, `elbow cos ${cos.toFixed(3)}`);
});

test("a knee behind the hip-ankle line is pushed forward", () => {
  const sk = new S.Engine(), { w, v } = pose();
  for (let f = 0; f < 20; f++) sk.process(w, v, f * DT, 0);
  const k = pose({ kneeZ: 0.16 }).w;
  let out;
  for (let f = 20; f < 50; f++) out = sk.process(k, v, f * DT, 0);
  assert.ok(out[25 * 3 + 2] < 0.08, `knee z ${out[25 * 3 + 2].toFixed(3)}`);
});

test("left/right arm labels swapped by the network are swapped back", () => {
  const sk = new S.Engine(), { w, v } = pose();
  for (let f = 0; f < 30; f++) sk.process(w, v, f * DT, 0);
  const s = Float64Array.from(w);
  for (const [l, r] of S.SIDE_PAIRS.arm) {
    for (let k = 0; k < 3; k++) { const t = s[l * 3 + k]; s[l * 3 + k] = s[r * 3 + k]; s[r * 3 + k] = t; }
  }
  const out = sk.process(s, v, 30 * DT, 0);
  assert.ok(out[15 * 3] > 0.1 && out[16 * 3] < -0.1, `wrists x ${out[15 * 3]} ${out[16 * 3]}`);
  assert.strictEqual(sk.guard.swaps, 1);
});

test("prediction leads a steady move by the latency, capped, without overshoot when it stops", () => {
  const sk = new S.Engine();
  let out, raw;
  const speed = 1.0; // m/s sideways, whole body
  for (let f = 0; f < 60; f++) {
    raw = pose({ ox: speed * f / FPS }).w;
    out = sk.process(raw, pose().v, f * DT, 40);
  }
  const lead = out[11 * 3] - raw[11 * 3];
  assert.ok(lead > 0.02 && lead <= 0.061, `lead ${lead.toFixed(3)} m at 1 m/s and 40 ms`);
  // stop dead
  const stopX = raw[11 * 3];
  let maxOver = 0;
  for (let f = 60; f < 90; f++) {
    out = sk.process(raw, pose().v, f * DT, 40);
    maxOver = Math.max(maxOver, out[11 * 3] - stopX);
  }
  assert.ok(maxOver < 0.07, `overshoot ${maxOver.toFixed(3)}`);
  assert.ok(Math.abs(out[11 * 3] - stopX) < 0.01, "settles on the stop");
});

test("a long gap starts over", () => {
  const sk = new S.Engine(), { w, v } = pose();
  for (let f = 0; f < 10; f++) sk.process(w, v, f * DT, 0);
  const moved = pose({ ox: 0.8 }).w;
  const out = sk.process(moved, v, 10 * DT + 1000, 0);
  assert.ok(Math.abs(out[11 * 3] - moved[11 * 3]) < 1e-6);
});

test("cost per frame stays well under a millisecond", () => {
  const sk = new S.Engine(), r = rng(3), { w, v } = pose();
  const frames = [];
  for (let i = 0; i < 50; i++) frames.push(addNoise(w, r, 0.01));
  for (let f = 0; f < 200; f++) sk.process(frames[f % 50], v, f * DT, 30);
  const t0 = process.hrtime.bigint();
  const n = 2000;
  for (let f = 200; f < 200 + n; f++) sk.process(frames[f % 50], v, f * DT, 30);
  const ms = Number(process.hrtime.bigint() - t0) / 1e6 / n;
  console.log(`  Skalitz JS process(): ${(ms * 1000).toFixed(0)} us/frame`);
  assert.ok(ms < 0.3, `${ms.toFixed(3)} ms/frame`);
});
