/*
 * Skalitz JS (Lite) - guards: left/right continuity.
 * A light stand-in for the Skalitz Engine's spin continuity and arm guards (skalitz/kinematics/pose_filters.py,
 * arm_guards.py): BlazePose sometimes labels the left arm or leg as the right one (crossed arms, a quick
 * turn). The labels of a limb are swapped back when the swap clearly fits where the limbs are expected to be.
 */
(function (root) {
  "use strict";
  const S = root.SkalitzJS || (root.SkalitzJS = {});

  const DEFAULTS = {
    SWAP_GAIN: 0.45,     // the swapped labels must cost under this fraction of the kept ones
    SWAP_MIN_M: 0.20,    // and the kept labels must be off by at least this much (sum over the limb, m)
  };

  function SideGuard(cfg) {
    this.cfg = Object.assign({}, DEFAULTS, cfg || {});
    this.swaps = 0;
  }

  function cost(z, conf, expect, pairs, swapped) {
    let s = 0;
    for (let i = 0; i < pairs.length; i++) {
      const l = pairs[i][0], r = pairs[i][1];
      const wl = Math.min(conf[l], 1), wr = Math.min(conf[r], 1);
      s += wl * S.dist(z, l, expect, swapped ? r : l) + wr * S.dist(z, r, expect, swapped ? l : r);
    }
    return s;
  }

  function swap(z, conf, pairs) {
    for (let i = 0; i < pairs.length; i++) {
      const l = pairs[i][0], r = pairs[i][1];
      for (let k = 0; k < 3; k++) { const t = z[l * 3 + k]; z[l * 3 + k] = z[r * 3 + k]; z[r * 3 + k] = t; }
      const c = conf[l]; conf[l] = conf[r]; conf[r] = c;
    }
  }

  /** Fixes the labels of `z`/`conf` in place against `expect` (the filter's estimate one frame ahead). */
  SideGuard.prototype.apply = function (z, conf, expect) {
    const c = this.cfg;
    let fixed = 0;
    const limbs = ["arm", "leg"];
    for (let li = 0; li < limbs.length; li++) {
      const pairs = S.SIDE_PAIRS[limbs[li]];
      const keep = cost(z, conf, expect, pairs, false);
      if (keep < c.SWAP_MIN_M) continue;
      const swp = cost(z, conf, expect, pairs, true);
      if (swp < c.SWAP_GAIN * keep) { swap(z, conf, pairs); fixed++; }
    }
    this.swaps += fixed;
    return fixed;
  };

  S.SideGuard = SideGuard;
  S.GUARD_DEFAULTS = DEFAULTS;
})(typeof globalThis !== "undefined" ? globalThis : this);
