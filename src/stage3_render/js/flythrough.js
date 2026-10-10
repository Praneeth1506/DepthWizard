/**
 * Camera path planning for the automatic flythrough. Pure data, no Three.js,
 * no DOM.
 *
 * Kept free of rendering imports for the same reason as `heightmap.js`: this is
 * the part where a mistake produces a plausible-looking video of the wrong
 * thing, so it has to be testable under `node --test` without a browser.
 *
 * **The path is derived from the scene, never hand-tuned.** Where a land-cover
 * mask exists the camera goes to the largest building cluster; otherwise it
 * goes to the area of greatest relief. Same scene in, same path out: there is
 * no randomness anywhere in this module.
 *
 * Geometry convention inherited from `heightmap.js`: **+X is east, +Z is
 * south, +Y is up**, and the mesh is centred on the origin.
 */

/** Phases of the flight, as fractions of total duration. They sum to 1. */
export const PHASES = Object.freeze({
  approach: 0.22,   // wide and high, moving in
  descend: 0.22,    // drop toward the subject
  orbit: 0.36,      // slow arc around it
  retreat: 0.20,    // rise and pull back
});

/** Default flight shape, all in multiples of scene extent unless stated. */
export const FLIGHT_DEFAULTS = Object.freeze({
  /** Where the camera starts, as a multiple of extent from the focus. */
  startRadius: 0.95,
  /** Radius it orbits at. */
  orbitRadius: 0.30,
  /** Radius it retreats to. */
  endRadius: 0.80,
  /** Eye height above the focus at the start, as a multiple of extent. */
  startRise: 0.55,
  /** Eye height above the focus during the orbit. */
  orbitRise: 0.16,
  /** Eye height at the end. */
  endRise: 0.45,
  /** Arc swept during the orbit, in radians. */
  orbitSweep: Math.PI * 1.15,
  /** Keyframes generated per phase before smoothing. */
  samplesPerPhase: 7,
  /**
   * Minimum gap between the camera and the terrain below it, as a multiple of
   * extent, floored in world units by `minClearanceAbsolute`.
   */
  clearance: 0.012,
  /** Hard floor on that gap, in the scene's own horizontal units. */
  minClearanceAbsolute: 2.0,
});

/**
 * Read the displayed terrain height under a world XY position.
 *
 * Nearest-sample rather than interpolated: the clearance test wants the height
 * of the surface actually drawn, and a bilinear read between a roof and the
 * ground beside it would report a height that exists nowhere on the mesh.
 *
 * @param {object} grid Height grid.
 * @param {Float32Array|number[]} grid.heights Row-major true heights.
 * @param {number} grid.width Raster width.
 * @param {number} grid.height Raster height.
 * @param {number} grid.spacing World units between adjacent raster samples.
 * @param {number} grid.exaggeration Vertical scale applied to heights.
 * @param {number} x World X.
 * @param {number} z World Z.
 * @returns {number} Displayed terrain height, or `-Infinity` off the grid or
 *   over no-data, which lets a caller treat both as "nothing to clear".
 */
export function terrainHeightAt(grid, x, z) {
  const { heights, width, height, spacing, exaggeration } = grid;
  const halfX = ((width - 1) * spacing) / 2;
  const halfZ = ((height - 1) * spacing) / 2;
  const col = Math.round((x + halfX) / spacing);
  const row = Math.round((z + halfZ) / spacing);
  if (col < 0 || row < 0 || col >= width || row >= height) return -Infinity;
  const value = heights[row * width + col];
  return Number.isFinite(value) ? value * exaggeration : -Infinity;
}

/**
 * Find what the flight should be about.
 *
 * With a land-cover mask, the largest connected building cluster: that is the
 * thing a viewer of an urban scene is looking for. Without one, the window of
 * greatest height range, which is where any terrain scene is most worth
 * seeing. Both are deterministic scans, so the same scene always yields the
 * same subject.
 *
 * @param {object} grid Height grid, as {@link terrainHeightAt} takes.
 * @param {Uint8Array|null} classMask Per-pixel class ids, or null.
 * @param {number} buildingClass Class id counted as building.
 * @returns {{x: number, z: number, height: number, basis: string}} Focus in
 *   world coordinates, its displayed height, and which rule chose it.
 */
export function findFocus(grid, classMask, buildingClass) {
  const { heights, width, height, spacing, exaggeration } = grid;
  const halfX = ((width - 1) * spacing) / 2;
  const halfZ = ((height - 1) * spacing) / 2;
  // A coarse grid of windows: fine enough to find the subject, coarse enough
  // that a 2500x2500 raster costs a few thousand cells rather than millions.
  const windows = 16;
  const stepX = Math.max(1, Math.floor(width / windows));
  const stepZ = Math.max(1, Math.floor(height / windows));

  // The scene's own average height, for the prominence term below.
  let sceneSum = 0;
  let sceneSeen = 0;
  for (let i = 0; i < heights.length; i += 7) {
    const v = heights[i];
    if (Number.isFinite(v)) { sceneSum += v; sceneSeen += 1; }
  }
  const sceneMean = sceneSeen ? sceneSum / sceneSeen : 0;

  let best = null;
  for (let r0 = 0; r0 + stepZ <= height; r0 += stepZ) {
    for (let c0 = 0; c0 + stepX <= width; c0 += stepX) {
      let score = 0;
      let lo = Infinity;
      let hi = -Infinity;
      let sum = 0;
      let seen = 0;
      for (let r = r0; r < r0 + stepZ; r += 2) {
        for (let c = c0; c < c0 + stepX; c += 2) {
          const i = r * width + c;
          const v = heights[i];
          if (!Number.isFinite(v)) continue;
          seen += 1;
          sum += v;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
          if (classMask && classMask[i] === buildingClass) score += 1;
        }
      }
      if (!seen) continue;
      // Buildings when we know where they are. Otherwise relief, plus a
      // prominence term: on a symmetric hill every flank has identical relief,
      // so relief alone ties and resolves to whichever window was scanned
      // first -- a corner. Adding how far the window sits above the scene's
      // own average breaks the tie toward the structure itself.
      const mean = sum / seen;
      const value = classMask ? score : (hi - lo) + Math.max(0, mean - sceneMean);
      if (!best || value > best.value) {
        best = {
          value,
          x: (c0 + stepX / 2) * spacing - halfX,
          z: (r0 + stepZ / 2) * spacing - halfZ,
          height: (classMask ? hi : sum / seen) * exaggeration,
        };
      }
    }
  }

  if (!best || best.value <= 0) {
    // Nothing stood out -- a flat plane, or a mask with no buildings. The
    // centre is as good a subject as any, and the flight still works.
    return {
      x: 0, z: 0,
      height: terrainHeightAt(grid, 0, 0) === -Infinity
        ? 0 : terrainHeightAt(grid, 0, 0),
      basis: classMask ? 'no buildings found; scene centre' : 'flat scene; centre',
    };
  }
  return {
    x: best.x, z: best.z, height: best.height,
    basis: classMask ? 'largest building cluster' : 'greatest local relief',
  };
}

/**
 * Generate the raw keyframes of the flight, before smoothing.
 *
 * @param {object} grid Height grid.
 * @param {object} options Flight options; see {@link FLIGHT_DEFAULTS}.
 * @returns {{keyframes: Array<{position: number[], lookAt: number[]}>,
 *            focus: object, extent: number}} The path's control points.
 */
export function planKeyframes(grid, options = {}) {
  const opts = { ...FLIGHT_DEFAULTS, ...options };
  const { width, height, spacing } = grid;
  const extent = Math.max((width - 1) * spacing, (height - 1) * spacing) || 1;
  const focus = findFocus(grid, options.classMask || null,
    options.buildingClass === undefined ? 3 : options.buildingClass);

  // The subject may sit near an edge, and orbiting it at a fixed fraction of
  // extent would then swing the camera off the tile -- the shot becomes a view
  // of its cut edge against the sky. Clamping the *radius* instead was worse:
  // it shrank the orbit to almost nothing and the camera ended up skimming the
  // apron. So the focus is nudged inward just enough to leave room to orbit,
  // which keeps both a sensible radius and the subject in frame.
  const halfX = ((width - 1) * spacing) / 2;
  const halfZ = ((height - 1) * spacing) / 2;
  const needed = opts.orbitRadius * extent;
  const pullIn = (value, half) => {
    const shortfall = needed - (half - Math.abs(value));
    if (shortfall <= 0) return value;
    const moved = Math.abs(value) - shortfall;
    return Math.sign(value) * Math.max(0, moved);
  };
  focus.x = pullIn(focus.x, halfX);
  focus.z = pullIn(focus.z, halfZ);

  const startRadius = opts.startRadius;
  const orbitRadius = opts.orbitRadius;
  const endRadius = opts.endRadius;

  // A fixed opening bearing, so the same scene always opens the same way. It
  // is deliberately not the sun's bearing: starting with the sun behind the
  // camera keeps the first frames lit rather than silhouetted.
  const bearing = Math.PI * 0.25;
  const at = (radius, rise, angle) => [
    focus.x + Math.sin(angle) * radius * extent,
    focus.height + rise * extent,
    focus.z + Math.cos(angle) * radius * extent,
  ];

  const keyframes = [];
  const push = (position) => keyframes.push({
    position, lookAt: [focus.x, focus.height, focus.z],
  });

  const n = Math.max(2, opts.samplesPerPhase);
  // Approach: in from the opening bearing, still high.
  for (let i = 0; i < n; i += 1) {
    const u = i / (n - 1);
    push(at(startRadius + (orbitRadius * 1.8 - startRadius) * u,
      opts.startRise + (opts.orbitRise * 2.2 - opts.startRise) * u, bearing));
  }
  // Descend: drop to orbit height while closing the last of the distance.
  for (let i = 1; i < n; i += 1) {
    const u = i / (n - 1);
    push(at(orbitRadius * 1.8 + (orbitRadius - orbitRadius * 1.8) * u,
      opts.orbitRise * 2.2 + (opts.orbitRise - opts.orbitRise * 2.2) * u, bearing));
  }
  // Orbit: a slow arc at constant radius and height.
  for (let i = 1; i <= n * 2; i += 1) {
    const u = i / (n * 2);
    push(at(orbitRadius, opts.orbitRise, bearing + opts.orbitSweep * u));
  }
  // Retreat: rise and pull back, ending on the far side of the arc.
  const endBearing = bearing + opts.orbitSweep;
  for (let i = 1; i < n; i += 1) {
    const u = i / (n - 1);
    push(at(orbitRadius + (endRadius - orbitRadius) * u,
      opts.orbitRise + (opts.endRise - opts.orbitRise) * u, endBearing));
  }

  return { keyframes, focus, extent };
}

/**
 * Catmull-Rom interpolation through a list of points.
 *
 * @param {number[][]} points Control points.
 * @param {number} t Position along the whole chain, 0..1.
 * @returns {number[]} The interpolated point.
 */
export function catmullRom(points, t) {
  if (points.length === 0) return [0, 0, 0];
  if (points.length === 1) return points[0].slice();
  const clamped = Math.min(Math.max(t, 0), 1);
  const span = points.length - 1;
  const scaled = clamped * span;
  const i = Math.min(Math.floor(scaled), span - 1);
  const u = scaled - i;
  const p0 = points[Math.max(i - 1, 0)];
  const p1 = points[i];
  const p2 = points[i + 1];
  const p3 = points[Math.min(i + 2, points.length - 1)];
  const out = [];
  for (let k = 0; k < 3; k += 1) {
    const a = 2 * p1[k];
    const b = p2[k] - p0[k];
    const c = 2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k];
    const d = -p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k];
    out.push(0.5 * (a + b * u + c * u * u + d * u * u * u));
  }
  return out;
}

/**
 * Ease in and out, so the flight starts and stops without a jolt.
 *
 * @param {number} t Linear time, 0..1.
 * @returns {number} Eased time, 0..1.
 */
export function ease(t) {
  const x = Math.min(Math.max(t, 0), 1);
  return x < 0.5 ? 4 * x * x * x : 1 - ((-2 * x + 2) ** 3) / 2;
}

/**
 * How densely the clearance test must walk the curve.
 *
 * Sampling is the whole weakness of this check: the lift only knows about the
 * terrain under the points it looked at, so a curve stepped in strides longer
 * than a grid cell can pass its own test and still skim a spike between two
 * samples (it did, on a relative scene at 8x -- 11.96 against a required
 * 12.28). Stepping at half a cell leaves only sub-cell variation unseen, and
 * bilinear interpolation has no interior maximum, so the corners that bound a
 * cell are themselves sampled.
 *
 * @param {number[][]} points Control points of the curve.
 * @param {object} grid Height grid, for its cell size.
 * @param {number} minimum Never go below this many samples.
 * @returns {number} Sample count.
 */
function clearanceSamples(points, grid, minimum) {
  let length = 0;
  for (let i = 1; i < points.length; i += 1) {
    const [ax,, az] = points[i - 1];
    const [bx,, bz] = points[i];
    length += Math.hypot(bx - ax, bz - az);
  }
  const cell = grid.spacing > 0 ? grid.spacing : 1;
  // A spline bulges past its control polygon, so the polygon's length is an
  // underestimate; the 1.5 pays for that before the half-cell step is applied.
  const needed = Math.ceil((1.5 * length * 2) / cell);
  return Math.max(minimum, Math.min(40000, needed));
}

/**
 * Lift control points until the smoothed curve clears the terrain everywhere.
 *
 * **Why it iterates rather than clamping the samples.** Clamping each sampled
 * point individually would satisfy the invariant and destroy the smoothness
 * that is the entire point of a spline -- the camera would step up and down
 * over every ridge. Raising the *control* points and re-sampling keeps the
 * curve smooth and converges in a handful of passes, because lifting a control
 * point lifts the whole neighbourhood of curve that passes near it.
 *
 * @param {number[][]} points Control points, modified copies returned.
 * @param {object} grid Height grid.
 * @param {number} clearance Required gap in world units.
 * @param {number} [density=0] How densely to test the curve; 0 derives it
 *   from the grid's cell size via {@link clearanceSamples}. It must out-sample
 *   whatever a caller or a test checks at, or the curve dips between the
 *   points the lift looked at -- measured at 1.96 against a required 2.00.
 * @param {number} [passes=12] Maximum lift iterations.
 * @returns {{points: number[][], lifted: number, passes: number,
 *            uniform: number}} The adjusted control points, how much work it
 *   took, and how much of the lift the unconditional finisher contributed.
 */
export function enforceClearance(points, grid, clearance, density = 0, passes = 24) {
  const out = points.map((p) => p.slice());
  const samples = density > 0 ? density : clearanceSamples(points, grid, 1500);
  let lifted = 0;
  let used = 0;
  let residual = 0;
  let uniform = 0;
  for (let pass = 0; pass < passes; pass += 1) {
    used = pass + 1;
    let worst = 0;
    // Deficit attributed back to the nearest control points.
    const bump = new Float64Array(out.length);
    for (let s = 0; s <= samples; s += 1) {
      const t = s / samples;
      const p = catmullRom(out, t);
      const floor = terrainHeightAt(grid, p[0], p[2]);
      if (floor === -Infinity) continue;
      const deficit = (floor + clearance) - p[1];
      if (deficit <= 0) continue;
      worst = Math.max(worst, deficit);
      // All four control points that govern this segment, not just the two it
      // lies between: a Catmull-Rom segment is shaped by its neighbours too,
      // and lifting only the bracketing pair leaves the curve sagging between
      // them.
      const span = out.length - 1;
      const i = Math.min(Math.floor(t * span), span - 1);
      for (let k = i - 1; k <= i + 2; k += 1) {
        if (k >= 0 && k < out.length) bump[k] = Math.max(bump[k], deficit);
      }
    }
    if (worst <= 1e-9) break;
    residual = worst;
    for (let i = 0; i < out.length; i += 1) {
      if (bump[i] > 0) {
        out[i][1] += bump[i];
        lifted += 1;
      }
    }
  }

  // Finisher. Local lifting converges on most terrain but is not guaranteed
  // to: raising one control point changes the curve on both sides of it, so a
  // ridge can trade a violation back and forth until the passes run out (it
  // did, on a relative scene at 8x). Raising *every* control point by the
  // residual deficit is unconditional, because Catmull-Rom weights sum to one
  // -- a uniform lift of the controls moves every sample up by exactly that
  // amount and cannot introduce a violation anywhere else. It costs a little
  // altitude in exchange for an invariant that always holds.
  if (residual > 0) {
    let worst = 0;
    for (let s = 0; s <= samples; s += 1) {
      const p = catmullRom(out, s / samples);
      const floor = terrainHeightAt(grid, p[0], p[2]);
      if (floor === -Infinity) continue;
      worst = Math.max(worst, (floor + clearance) - p[1]);
    }
    if (worst > 0) {
      for (let i = 0; i < out.length; i += 1) out[i][1] += worst;
      lifted += out.length;
      uniform = worst;
    }
  }
  return { points: out, lifted, passes: used, uniform };
}

/** Extra headroom the lift targets, over the clearance actually promised. */
export const CLEARANCE_SAFETY = 1.1;

/**
 * Plan a complete, clearance-safe flight.
 *
 * @param {object} grid Height grid: {heights, width, height, spacing, exaggeration}.
 * @param {object} [options] Overrides; see {@link FLIGHT_DEFAULTS}. May carry
 *   `classMask` and `buildingClass` to aim the flight at buildings.
 * @returns {{positions: number[][], targets: number[][], focus: object,
 *            extent: number, clearance: number, lifted: number}} A plan that
 *   {@link sampleFlight} turns into camera poses.
 */
export function planFlight(grid, options = {}) {
  const opts = { ...FLIGHT_DEFAULTS, ...options };
  const { keyframes, focus, extent } = planKeyframes(grid, options);
  const clearance = Math.max(opts.minClearanceAbsolute, opts.clearance * extent);
  const raw = keyframes.map((k) => k.position);
  // Enforce against a slightly higher bar than the one promised. Lifting is
  // iterative and sampled, so it converges to *about* its target; asking for a
  // little more is what makes the promised minimum hold exactly, rather than
  // landing a centimetre short of it and failing its own invariant.
  const { points, lifted } = enforceClearance(raw, grid, clearance * CLEARANCE_SAFETY);
  return {
    positions: points,
    targets: keyframes.map((k) => k.lookAt),
    focus,
    extent,
    clearance,
    lifted,
  };
}

/**
 * Camera pose at a point in the flight.
 *
 * @param {object} plan Output of {@link planFlight}.
 * @param {number} t Linear progress, 0..1. Easing is applied here, so a caller
 *   can advance `t` in fixed steps and still get eased motion -- which is what
 *   makes a deterministic frame-stepped recording match live playback.
 * @returns {{position: number[], lookAt: number[]}} Where to put the camera.
 */
export function sampleFlight(plan, t) {
  const eased = ease(t);
  return {
    position: catmullRom(plan.positions, eased),
    lookAt: catmullRom(plan.targets, eased),
  };
}
