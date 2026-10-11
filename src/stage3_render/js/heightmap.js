/**
 * Heightmap -> mesh geometry. Pure data transformation, no Three.js, no DOM.
 *
 * Kept free of rendering imports so it can be unit-tested under `node --test`,
 * which is the only part of the renderer that can be checked without a browser
 * and also the part where a silent error is most damaging: a wrong UV or a
 * transposed axis produces a picture that looks plausible and is wrong.
 *
 * The interface is deliberately just "a grid of heights plus a texture size".
 * It does not know whether the heights are metres or unitless relative depth,
 * and it must not learn: the georeferenced and relative branches of the
 * pipeline both converge here, exactly as the architecture intends.
 */

/** Value used for vertices with no valid height under the "flat" policy. */
export const FLAT_FILL_DEFAULT = 0;

/** How the mesh represents pixels with no valid height. */
export const INVALID_POLICIES = ['hole', 'flat', 'interpolate'];

/**
 * Pick sample indices along one axis, always including the last index.
 *
 * Using a plain stride would drop the final row whenever the stride does not
 * divide the extent, shrinking the mesh relative to the texture and shifting
 * every UV. Snapping the last sample to the edge keeps mesh and texture
 * covering exactly the same ground.
 *
 * @param {number} extent Number of samples available on this axis.
 * @param {number} target Desired number of samples.
 * @returns {Int32Array} Ascending, unique source indices.
 */
export function axisSamples(extent, target) {
  if (!Number.isInteger(extent) || extent < 2) {
    throw new RangeError(`extent must be an integer >= 2, got ${extent}`);
  }
  const count = Math.max(2, Math.min(target | 0, extent));
  const out = new Int32Array(count);
  for (let i = 0; i < count; i += 1) {
    out[i] = Math.round((i * (extent - 1)) / (count - 1));
  }
  return out;
}

/**
 * Defaults for wall extrusion. See {@link buildWallGeometry} for the reasoning.
 */
export const WALL_DEFAULTS = {
  enabled: false,
  /**
   * Minimum true height difference across a cell, in the heightmap's own
   * units, before that cell is considered a discontinuity.
   *
   * **On true heights, not displayed ones.** Vertical exaggeration is a
   * cosmetic slider; if the threshold read exaggerated heights, dragging it
   * would make walls appear and vanish as geometry popped in and out, and the
   * viewer's fast exaggeration path rescales vertices in place without
   * rebuilding the mesh, so the wall set would silently go stale. A building is
   * a building at 1.0x and at 8.0x.
   */
  minRise: 2.0,
  /**
   * Minimum rise-over-run before a discontinuity counts, as a ratio.
   *
   * Rise alone is not enough, and this is the difference between walls and
   * ruined terrain. On a 0.33 m/px city tile a building edge climbs ~12 m in
   * one cell, a gradient of about 36. On a 10 m/px alpine scene a genuinely
   * steep slope climbs maybe 5 m in one cell, a gradient of 0.5. A rise-only
   * test at 2 m would wall the entire Alps into a staircase. 2.0 is about 63
   * degrees: steeper than any real terrain, shallower than any building side.
   *
   * It is also what makes the test behave sensibly across mesh resolutions,
   * since halving the resolution doubles the run for the same rise.
   */
  minGradient: 2.0,
  /**
   * Per-source-pixel class ids, length width*height, or `null`.
   *
   * **The seam for segmentation, which is the next session's work.** When a
   * mask is supplied, only discontinuities whose *upper* pixel belongs to
   * {@link WALL_DEFAULTS.wallClasses} are extruded -- buildings get walls,
   * tree canopy keeps its soft rounded geometry, water and ground stay flat.
   * When it is `null`, which is the case until that model is wired in, every
   * qualifying discontinuity is walled and tree crowns get walls too. That is
   * wrong-looking and is meant to be: it is the argument for the mask.
   */
  classMask: null,
  /** Class ids that may produce walls. Ignored when `classMask` is null. */
  wallClasses: null,
  /**
   * `"footprint"` or `"gradient"`.
   *
   * Footprint extrusion takes building outlines from the class mask and is the
   * default whenever a mask exists, because gradient detection provably cannot
   * work on depth-model output (see `edgeSpan`). The gradient path is kept for
   * comparison and is the only option when no mask is available.
   */
  mode: "footprint",
  /** Class id treated as building. GAMUS numbering: 3. */
  buildingClass: 3,
  /**
   * How far outside a footprint to search for ground, in metres.
   *
   * Must exceed the width of the depth model's edge ramp, or the wall's base
   * lands partway up the building: measured, sampling only the adjacent ring
   * put a 12 m block's wall base at 10 m.
   */
  skirtSpan: 6.0,
  /**
   * Half-width, in source pixels, of the window the rise is measured across.
   *
   * **Measured, and the single most important number here.** Depth Anything
   * does not produce sharp edges: on scene 01 the largest height change
   * between two adjacent pixels anywhere in the raster is 4.3 m, and a 12 m
   * building climbs over a band 4 px wide at the median and 7 px at p90. A
   * test that looks only at one cell's four corners therefore never sees more
   * than a fraction of a building's height, and walls appear as scattered
   * fragments along the steepest part of each edge rather than as a wall.
   *
   * Widening the window to span the band lets every cell in it agree on the
   * same top and bottom, so the whole transition becomes one slab with the
   * interior faces culled -- a wall with a little thickness, which is what a
   * wall has. 4 covers the band to about p95.
   *
   * Expressed as a **width on the ground, in the heightmap's own horizontal
   * units**, and converted to cells against the mesh spacing. Pixels would be
   * the wrong unit: 4 px is 1.3 m on a 0.33 m/px city tile and 40 m on a
   * 10 m/px alpine scene, and a 40 m window is not a building edge. Sizing it
   * in metres makes it collapse to zero on coarse scenes, which correctly
   * returns them to the plain cell test.
   */
  edgeSpan: 3.0,
};

/**
 * Build a predicate deciding whether a source pixel may produce a wall.
 *
 * Separated out so the gate can be tested without building any geometry, and
 * so wiring a real segmentation mask in later is a change of argument rather
 * than a change of structure.
 *
 * @param {Uint8Array|number[]|null} classMask Per-source-pixel class ids, or null.
 * @param {number[]|Set<number>|null} wallClasses Ids allowed to produce walls.
 * @returns {(sourceIndex: number) => boolean} True when a wall is permitted.
 */
export function wallClassGate(classMask, wallClasses) {
  if (!classMask) {
    // No segmentation available: wall every qualifying discontinuity.
    return () => true;
  }
  const allowed = wallClasses instanceof Set
    ? wallClasses
    : new Set(wallClasses || []);
  if (allowed.size === 0) return () => false;
  return (sourceIndex) => allowed.has(classMask[sourceIndex]);
}

/**
 * Separable sliding-window min and max over a grid.
 *
 * Two 1-D passes rather than one 2-D pass: at a 9-cell window over a million
 * cells the naive form is ~80M comparisons per rebuild, and the mesh rebuilds
 * whenever resolution, shading or the wall toggle changes.
 *
 * @param {Float32Array} source Values, row-major, NaN allowed.
 * @param {number} w Grid width.
 * @param {number} h Grid height.
 * @param {number} radius Half-window in cells.
 * @returns {{min: Float32Array, max: Float32Array}} Windowed extremes, NaN
 *   wherever any cell in the window was NaN.
 */
export function windowExtremes(source, w, h, radius) {
  const passMin = new Float32Array(w * h);
  const passMax = new Float32Array(w * h);
  // Horizontal.
  for (let r = 0; r < h; r += 1) {
    for (let c = 0; c < w; c += 1) {
      let lo = Infinity;
      let hi = -Infinity;
      let bad = false;
      for (let k = Math.max(0, c - radius); k <= Math.min(w - 1, c + radius); k += 1) {
        const v = source[r * w + k];
        if (!Number.isFinite(v)) { bad = true; break; }
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      passMin[r * w + c] = bad ? NaN : lo;
      passMax[r * w + c] = bad ? NaN : hi;
    }
  }
  // Vertical.
  const min = new Float32Array(w * h);
  const max = new Float32Array(w * h);
  for (let r = 0; r < h; r += 1) {
    for (let c = 0; c < w; c += 1) {
      let lo = Infinity;
      let hi = -Infinity;
      let bad = false;
      for (let k = Math.max(0, r - radius); k <= Math.min(h - 1, r + radius); k += 1) {
        const a = passMin[k * w + c];
        const b = passMax[k * w + c];
        if (!Number.isFinite(a) || !Number.isFinite(b)) { bad = true; break; }
        if (a < lo) lo = a;
        if (b > hi) hi = b;
      }
      min[r * w + c] = bad ? NaN : lo;
      max[r * w + c] = bad ? NaN : hi;
    }
  }
  return { min, max };
}

/**
 * Extrude vertical walls at height discontinuities.
 *
 * **The problem.** A displaced flat grid has no vertical faces, so a building
 * side is a one-cell ramp with roof-adjacent texture stretched down it. It
 * reads as smearing, and directional lighting makes it worse rather than
 * better, because the shading is then correct for a shape that is wrong.
 *
 * **What this does.** A cell whose four corners span more than a threshold --
 * both in absolute rise and in rise-over-run -- has its two ramp triangles
 * dropped and is replaced by a flat-topped box: a roof patch at the cell's
 * highest corner, and vertical side faces down to its lowest. Only cells on a
 * building's *perimeter* qualify, since a cell in the middle of a roof or of
 * open ground spans almost nothing, so the cost scales with perimeter rather
 * than with area.
 *
 * **Faces do not share vertices.** Every face gets its own four, so
 * `computeVertexNormals` gives each its true normal. Sharing them would
 * average roof and wall normals together and the wall would shade as a soft
 * bevel -- which is exactly the look this exists to remove, and would leave
 * walls responding wrongly to the sun.
 *
 * **Interior faces are culled** against the neighbouring cell's own top, so a
 * contiguous building emits walls only around its outside.
 *
 * **Never at a no-data boundary.** A cell with any invalid corner is skipped
 * outright. Walling the edge of missing data would present absence as
 * structure, which is the one thing the hole policy exists to prevent.
 *
 * Two consequences worth stating plainly. The roof of a straddling cell is
 * flattened up to its highest corner, so a footprint grows by up to half a
 * cell -- 0.17 m on a 0.33 m/px tile. And without a class mask, anything with
 * a sharp edge is walled, including tree crowns.
 *
 * @param {object} options Options.
 * @param {Float32Array} options.rawHeights True per-vertex heights, NaN where invalid.
 * @param {Uint8Array} options.valid Per-vertex validity flags.
 * @param {Int32Array} options.cols Source column index per grid column.
 * @param {Int32Array} options.rows Source row index per grid row.
 * @param {number} options.gridWidth Vertices per row.
 * @param {number} options.gridHeight Vertices per column.
 * @param {number} options.width Source raster width.
 * @param {number} options.spacing World units between adjacent samples.
 * @param {number} options.exaggeration Vertical scale applied to heights.
 * @param {number} options.minRise Minimum true rise across a cell.
 * @param {number} options.minGradient Minimum rise-over-run across the window.
 * @param {number} options.edgeRadius Half-window in grid cells.
 * @param {(sourceIndex: number) => boolean} options.gate Class gate.
 * @returns {{positions: number[], uvs: number[], indices: number[],
 *            walledCells: Uint8Array, cellCount: number}} Wall attributes,
 *   with `walledCells` flagging which cells lost their ramp triangles.
 */
export function buildWallGeometry(options) {
  const {
    rawHeights, valid, cols, rows, gridWidth, gridHeight, width,
    spacing, exaggeration, minRise, minGradient, edgeRadius = 0, gate,
  } = options;

  const cellsX = gridWidth - 1;
  const cellsY = gridHeight - 1;
  const walledCells = new Uint8Array(Math.max(cellsX * cellsY, 0));
  const positions = [];
  const uvs = [];
  const indices = [];
  if (cellsX <= 0 || cellsY <= 0) {
    return { positions, uvs, indices, walledCells, cellCount: 0 };
  }

  // Per-cell top and bottom, measured across a window rather than across the
  // cell's own four corners. See WALL_DEFAULTS.edgeRadius: a depth model's
  // building edge is a band several pixels wide, so the cell alone never sees
  // the building's real height. Every cell in a band lands on the same top and
  // bottom, which is what lets the neighbour cull turn the band into one slab.
  const radius = Math.max(0, Math.round(edgeRadius));
  const windowed = radius > 0
    ? windowExtremes(rawHeights, gridWidth, gridHeight, radius)
    : null;
  const cellTop = new Float32Array(cellsX * cellsY);
  const cellBottom = new Float32Array(cellsX * cellsY);
  for (let r = 0; r < cellsY; r += 1) {
    for (let c = 0; c < cellsX; c += 1) {
      const a = r * gridWidth + c;
      const corners = [a, a + 1, a + gridWidth, a + gridWidth + 1];
      const ci = r * cellsX + c;
      if (corners.some((i) => !valid[i])) {
        cellTop[ci] = NaN;
        cellBottom[ci] = NaN;
        continue;
      }
      let lo = Infinity;
      let hi = -Infinity;
      if (windowed) {
        for (const i of corners) {
          const a2 = windowed.min[i];
          const b2 = windowed.max[i];
          if (!Number.isFinite(a2) || !Number.isFinite(b2)) { lo = NaN; break; }
          if (a2 < lo) lo = a2;
          if (b2 > hi) hi = b2;
        }
      } else {
        for (const i of corners) {
          const h = rawHeights[i];
          if (h < lo) lo = h;
          if (h > hi) hi = h;
        }
      }
      cellTop[ci] = Number.isFinite(lo) ? hi : NaN;
      cellBottom[ci] = Number.isFinite(lo) ? lo : NaN;
    }
  }

  // The gradient is measured across the window, not across one cell. Dividing
  // a window-wide rise by a single cell's width would report a 40 m alpine
  // slope as a 4.0 gradient and wall the Alps into a staircase.
  const run = (spacing > 0 ? spacing : 1) * (2 * radius + 1);
  let cellCount = 0;

  for (let r = 0; r < cellsY; r += 1) {
    for (let c = 0; c < cellsX; c += 1) {
      const ci = r * cellsX + c;
      const top = cellTop[ci];
      const bottom = cellBottom[ci];
      if (!Number.isFinite(top) || !Number.isFinite(bottom)) continue;
      const rise = top - bottom;
      if (rise < minRise) continue;
      if (rise / run < minGradient) continue;

      // The gate reads the cell's highest corner: a wall belongs to whatever
      // stands up, which is the roof, not the ground beside it.
      const a = r * gridWidth + c;
      const corners = [a, a + 1, a + gridWidth, a + gridWidth + 1];
      let peak = corners[0];
      for (const i of corners) if (rawHeights[i] > rawHeights[peak]) peak = i;
      const peakRow = rows[Math.floor(peak / gridWidth)];
      const peakCol = cols[peak % gridWidth];
      if (!gate(peakRow * width + peakCol)) continue;

      walledCells[ci] = 1;
      cellCount += 1;

      const halfX = ((gridWidth - 1) * spacing) / 2;
      const halfZ = ((gridHeight - 1) * spacing) / 2;
      const x0 = c * spacing - halfX;
      const x1 = (c + 1) * spacing - halfX;
      const z0 = r * spacing - halfZ;
      const z1 = (r + 1) * spacing - halfZ;
      const yTop = top * exaggeration;
      const yBottom = bottom * exaggeration;

      // Walls carry no photo texture -- a nadir image has no facades in it --
      // so their UVs are parked on one texel and the renderer gives them their
      // own flat material. Keeping them in the same buffer as the terrain and
      // separating by draw group is what leaves the terrain's own UVs, and the
      // alignment guarantee that rests on them, completely untouched.
      const quad = (corners3) => {
        const base = positions.length / 3;
        for (const [x, y, z] of corners3) {
          positions.push(x, y, z);
          uvs.push(0, 0);
        }
        indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
      };

      // Roof patch: flat, at the cell's highest corner.
      quad([[x0, yTop, z0], [x0, yTop, z1], [x1, yTop, z1], [x1, yTop, z0]]);

      // Side faces, each culled when the neighbour already stands as high.
      const neighbourTop = (nr, nc) => {
        if (nr < 0 || nc < 0 || nr >= cellsY || nc >= cellsX) return -Infinity;
        const t = cellTop[nr * cellsX + nc];
        return Number.isFinite(t) ? t : -Infinity;
      };
      // Neighbouring cells in the same band land on windows that differ by a
      // few millimetres, and at 1e-4 every one of those differences emitted a
      // hairline face. Across a building front that is thousands of slivers,
      // which is what produced the speckle over the wall. A face has to be
      // worth drawing: nothing below a twentieth of the wall threshold is.
      const EPSILON = Math.max(1e-4, minRise * 0.05);
      // -Z face (north), wound so its normal points away from the cell.
      if (neighbourTop(r - 1, c) < top - EPSILON) {
        quad([[x0, yTop, z0], [x1, yTop, z0], [x1, yBottom, z0], [x0, yBottom, z0]]);
      }
      // +Z face (south).
      if (neighbourTop(r + 1, c) < top - EPSILON) {
        quad([[x1, yTop, z1], [x0, yTop, z1], [x0, yBottom, z1], [x1, yBottom, z1]]);
      }
      // -X face (west).
      if (neighbourTop(r, c - 1) < top - EPSILON) {
        quad([[x0, yTop, z1], [x0, yTop, z0], [x0, yBottom, z0], [x0, yBottom, z1]]);
      }
      // +X face (east).
      if (neighbourTop(r, c + 1) < top - EPSILON) {
        quad([[x1, yTop, z0], [x1, yTop, z1], [x1, yBottom, z1], [x1, yBottom, z0]]);
      }
    }
  }

  return { positions, uvs, indices, walledCells, cellCount };
}

/**
 * Extrude walls at building *footprints* rather than at height discontinuities.
 *
 * **Why this replaces the gradient path.** Depth Anything produces no sharp
 * edges. Measured on scene 01: the largest height change between two adjacent
 * pixels anywhere in the raster is 4.3 m against buildings 12 m tall, and edges
 * ramp over a band 4 px wide at the median. There is no discontinuity to
 * detect, so detection was always going to be partial. A land-cover mask says
 * where the building *is*, which sidesteps the problem rather than fighting it:
 * **shape comes from the mask, height from the data.**
 *
 * A cell is inside the footprint when its four corners are all building class.
 * Boundary cells -- inside, with at least one non-building neighbour -- get the
 * vertical faces. Roof height is a robust statistic of the heights *within the
 * footprint region*, not of the cell, so a roof stays flat across a building
 * even where the depth map is noisy, and a wall descends to the ground beside
 * it rather than to whatever the ramp happened to reach.
 *
 * Faces do not share vertices, so `computeVertexNormals` gives each its true
 * normal and walls shade correctly under the sun.
 *
 * Cells with any invalid corner are skipped, for the same reason as the
 * gradient path: walling missing data presents absence as structure.
 *
 * @param {object} options Options.
 * @param {Float32Array} options.rawHeights True per-vertex heights, NaN where invalid.
 * @param {Uint8Array} options.valid Per-vertex validity flags.
 * @param {Uint8Array} options.vertexClass Per-vertex land-cover class id.
 * @param {number} options.buildingClass Class id that is a building.
 * @param {number} options.gridWidth Vertices per row.
 * @param {number} options.gridHeight Vertices per column.
 * @param {number} options.spacing World units between adjacent samples.
 * @param {number} options.exaggeration Vertical scale applied to heights.
 * @param {number} options.minRise Minimum roof-above-ground rise worth extruding.
 * @param {number} options.skirtSearch How far outside a footprint to look for
 *   ground, in cells.
 * @returns {{positions: number[], uvs: number[], indices: number[],
 *            roofIndices: number[], walledCells: Uint8Array,
 *            cellCount: number}} Wall attributes. `roofIndices` are the flat
 *   tops, kept separate because they carry the photo texture and belong in the
 *   terrain draw group; only the vertical faces get the flat wall material.
 */
export function buildFootprintWalls(options) {
  const {
    rawHeights, valid, vertexClass, buildingClass,
    gridWidth, gridHeight, spacing, exaggeration, minRise,
    skirtSearch = 12, cols, rows, width, height,
  } = options;

  const cellsX = gridWidth - 1;
  const cellsY = gridHeight - 1;
  const walledCells = new Uint8Array(Math.max(cellsX * cellsY, 0));
  const positions = [];
  const uvs = [];
  const indices = [];
  const roofIndices = [];
  if (cellsX <= 0 || cellsY <= 0) {
    return { positions, uvs, indices, roofIndices, walledCells, cellCount: 0 };
  }

  // Which cells lie inside a footprint, and what each cell's height range is.
  const inside = new Uint8Array(cellsX * cellsY);
  const cellMax = new Float32Array(cellsX * cellsY);
  const cellMin = new Float32Array(cellsX * cellsY);
  for (let r = 0; r < cellsY; r += 1) {
    for (let c = 0; c < cellsX; c += 1) {
      const a = r * gridWidth + c;
      const corners = [a, a + 1, a + gridWidth, a + gridWidth + 1];
      const ci = r * cellsX + c;
      if (corners.some((i) => !valid[i])) {
        cellMax[ci] = NaN;
        cellMin[ci] = NaN;
        continue;
      }
      let lo = Infinity;
      let hi = -Infinity;
      for (const i of corners) {
        const h = rawHeights[i];
        if (h < lo) lo = h;
        if (h > hi) hi = h;
      }
      cellMax[ci] = hi;
      cellMin[ci] = lo;
      inside[ci] = corners.every((i) => vertexClass[i] === buildingClass) ? 1 : 0;
    }
  }

  // Connected footprints, so roof height is a property of a building rather
  // than of a cell. A flood fill over 4-neighbours; buildings are compact, so
  // an explicit stack is cheaper than recursion and cannot blow it.
  const region = new Int32Array(cellsX * cellsY).fill(-1);
  const roofHeight = [];
  const groundHeight = [];
  const stack = [];
  for (let seed = 0; seed < inside.length; seed += 1) {
    if (!inside[seed] || region[seed] !== -1) continue;
    const id = roofHeight.length;
    const members = [];
    stack.push(seed);
    region[seed] = id;
    while (stack.length) {
      const ci = stack.pop();
      members.push(ci);
      const r = Math.floor(ci / cellsX);
      const c = ci - r * cellsX;
      const neighbours = [
        r > 0 ? ci - cellsX : -1,
        r < cellsY - 1 ? ci + cellsX : -1,
        c > 0 ? ci - 1 : -1,
        c < cellsX - 1 ? ci + 1 : -1,
      ];
      for (const n of neighbours) {
        if (n >= 0 && inside[n] && region[n] === -1) {
          region[n] = id;
          stack.push(n);
        }
      }
    }
    // Roof: an upper quantile rather than the maximum, so one noisy depth
    // sample cannot lift a whole roof. Ground: the lowest heights found just
    // outside the footprint, which is what the wall has to reach down to.
    const tops = members.map((ci) => cellMax[ci]).filter(Number.isFinite);
    tops.sort((a, b) => a - b);
    const roof = tops.length ? tops[Math.floor(tops.length * 0.75)] : NaN;
    // Ground has to be looked for *past the ramp*. The mask's footprint edge is
    // crisp but the heights are not: a depth model's building edge falls over
    // several pixels, so the cell immediately outside the footprint is still
    // most of the way up the building. Sampling only the adjacent ring put the
    // wall's base at 10 m on a 12 m block. Walking outward until clear of the
    // ramp is what makes the wall reach the actual ground.
    const skirt = [];
    for (const ci of members) {
      const r = Math.floor(ci / cellsX);
      const c = ci - r * cellsX;
      for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
        for (let step = 1; step <= skirtSearch; step += 1) {
          const nr = r + dr * step;
          const nc = c + dc * step;
          if (nr < 0 || nc < 0 || nr >= cellsY || nc >= cellsX) break;
          const n = nr * cellsX + nc;
          if (inside[n]) break;             // still inside some building
          if (Number.isFinite(cellMin[n])) skirt.push(cellMin[n]);
        }
      }
    }
    skirt.sort((a, b) => a - b);
    // A low quantile rather than the minimum: one stray low sample must not
    // drop every wall in the building through the floor.
    const ground = skirt.length
      ? skirt[Math.floor(skirt.length * 0.10)]
      : (tops.length ? tops[0] : NaN);
    roofHeight.push(roof);
    groundHeight.push(ground);
  }

  const halfX = ((gridWidth - 1) * spacing) / 2;
  const halfZ = ((gridHeight - 1) * spacing) / 2;
  let cellCount = 0;

  /**
   * Emit one quad.
   *
   * @param {number[][]} corners3 Four corners, wound so the normal faces out.
   * @param {number[][]|null} corners2 Matching UVs, or null for a wall face.
   * @param {number[]} target Index array to append to.
   */
  const quad = (corners3, corners2, target) => {
    const base = positions.length / 3;
    corners3.forEach(([x, y, z], i) => {
      positions.push(x, y, z);
      const uv = corners2 ? corners2[i] : [0, 0];
      uvs.push(uv[0], uv[1]);
    });
    target.push(base, base + 1, base + 2, base, base + 2, base + 3);
  };

  /**
   * Texel-centre UV for a source cell corner, matching the terrain's own
   * convention exactly -- the roof is photo-textured like everything else, and
   * a different convention here would misalign it against its own surroundings.
   *
   * @param {number} srcRow Source row index.
   * @param {number} srcCol Source column index.
   * @returns {number[]} `[u, v]`.
   */
  const uvAt = (srcRow, srcCol) => [
    (srcCol + 0.5) / width, 1 - (srcRow + 0.5) / height,
  ];

  for (let r = 0; r < cellsY; r += 1) {
    for (let c = 0; c < cellsX; c += 1) {
      const ci = r * cellsX + c;
      if (!inside[ci]) continue;
      const id = region[ci];
      const roof = roofHeight[id];
      const ground = groundHeight[id];
      if (!Number.isFinite(roof) || !Number.isFinite(ground)) continue;
      if (roof - ground < minRise) continue;

      walledCells[ci] = 1;
      cellCount += 1;

      const x0 = c * spacing - halfX;
      const x1 = (c + 1) * spacing - halfX;
      const z0 = r * spacing - halfZ;
      const z1 = (r + 1) * spacing - halfZ;
      const yTop = roof * exaggeration;
      const yBottom = ground * exaggeration;

      // Flat roof across the whole footprint: this is the "hard flat top" a
      // building has, and it is why the mask beats a gradient here. It keeps
      // the aerial photo, so it goes to the terrain group with real UVs -- a
      // roof rendered in the flat wall colour throws away the imagery that is
      // the point of the texture.
      const r0s = rows[r];
      const r1s = rows[Math.min(r + 1, gridHeight - 1)];
      const c0s = cols[c];
      const c1s = cols[Math.min(c + 1, gridWidth - 1)];
      quad(
        [[x0, yTop, z0], [x0, yTop, z1], [x1, yTop, z1], [x1, yTop, z0]],
        [uvAt(r0s, c0s), uvAt(r1s, c0s), uvAt(r1s, c1s), uvAt(r0s, c1s)],
        roofIndices);

      // Vertical faces only where the footprint actually ends.
      const outside = (nr, nc) => (
        nr < 0 || nc < 0 || nr >= cellsY || nc >= cellsX
        || !inside[nr * cellsX + nc] || region[nr * cellsX + nc] !== id);
      if (outside(r - 1, c)) {
        quad([[x0, yTop, z0], [x1, yTop, z0], [x1, yBottom, z0], [x0, yBottom, z0]], null, indices);
      }
      if (outside(r + 1, c)) {
        quad([[x1, yTop, z1], [x0, yTop, z1], [x0, yBottom, z1], [x1, yBottom, z1]], null, indices);
      }
      if (outside(r, c - 1)) {
        quad([[x0, yTop, z1], [x0, yTop, z0], [x0, yBottom, z0], [x0, yBottom, z1]], null, indices);
      }
      if (outside(r, c + 1)) {
        quad([[x1, yTop, z0], [x1, yTop, z1], [x1, yBottom, z1], [x1, yBottom, z0]], null, indices);
      }
    }
  }

  return { positions, uvs, indices, roofIndices, walledCells, cellCount };
}

/**
 * Build interleaved mesh attributes from a heightmap.
 *
 * Geometry convention: X is the raster's column axis, Z its row axis, Y is up.
 * The mesh is centred on the origin so orbit controls rotate about the scene
 * rather than a corner.
 *
 * UV convention, which is the whole of "projection accuracy": vertex at source
 * column `c` gets `u = (c + 0.5) / width`, i.e. the CENTRE of texel `c`, not
 * `c / (width - 1)`. The naive mapping stretches the texture by half a texel
 * at each edge, which puts roofs slightly beside the buildings that cast them.
 *
 * @param {object} options Options.
 * @param {Float32Array|number[]} options.heights Row-major heights, length width*height.
 * @param {number} options.width Raster width in pixels.
 * @param {number} options.height Raster height in pixels.
 * @param {number} [options.resolution=256] Target vertices per axis.
 * @param {number} [options.exaggeration=1] Vertical scale applied to heights.
 * @param {number} [options.spacing=1] World units between adjacent samples.
 * @param {string} [options.invalidPolicy='hole'] One of {@link INVALID_POLICIES}.
 * @param {number} [options.flatFill=FLAT_FILL_DEFAULT] Height used by the "flat" policy.
 * @returns {{positions: Float32Array, uvs: Float32Array, indices: Uint32Array,
 *            gridWidth: number, gridHeight: number, stats: object}} Mesh attributes.
 */
export function buildTerrainGeometry(options) {
  const {
    heights, width, height,
    resolution = 256, exaggeration = 1, spacing = 1,
    invalidPolicy = 'hole', flatFill = FLAT_FILL_DEFAULT,
    walls = null,
  } = options;
  const wallOptions = { ...WALL_DEFAULTS, ...(walls || {}) };

  if (!INVALID_POLICIES.includes(invalidPolicy)) {
    throw new RangeError(
      `invalidPolicy must be one of ${INVALID_POLICIES.join(', ')}, got ${invalidPolicy}`);
  }
  if (heights.length !== width * height) {
    throw new RangeError(
      `heights has ${heights.length} values but width*height is ${width * height}`);
  }

  const cols = axisSamples(width, resolution);
  const rows = axisSamples(height, resolution);
  const gridWidth = cols.length;
  const gridHeight = rows.length;
  const vertexCount = gridWidth * gridHeight;

  const positions = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const valid = new Uint8Array(vertexCount);
  // True, unexaggerated heights. positions[] carries y * exaggeration, and the
  // discontinuity test must not read that; see WALL_DEFAULTS.minRise.
  const rawHeights = new Float32Array(vertexCount);

  const halfX = ((gridWidth - 1) * spacing) / 2;
  const halfZ = ((gridHeight - 1) * spacing) / 2;

  let invalidVertices = 0;
  let minHeight = Infinity;
  let maxHeight = -Infinity;

  for (let r = 0; r < gridHeight; r += 1) {
    const srcRow = rows[r];
    for (let c = 0; c < gridWidth; c += 1) {
      const srcCol = cols[c];
      const vi = r * gridWidth + c;
      const raw = heights[srcRow * width + srcCol];
      const isValid = Number.isFinite(raw);
      rawHeights[vi] = isValid ? raw : NaN;
      if (isValid) {
        valid[vi] = 1;
        if (raw < minHeight) minHeight = raw;
        if (raw > maxHeight) maxHeight = raw;
      } else {
        invalidVertices += 1;
      }
      const y = isValid ? raw : flatFill;
      positions[vi * 3] = c * spacing - halfX;
      positions[vi * 3 + 1] = y * exaggeration;
      positions[vi * 3 + 2] = r * spacing - halfZ;
      // Texel centres: see the note above. This is the alignment guarantee.
      uvs[vi * 2] = (srcCol + 0.5) / width;
      uvs[vi * 2 + 1] = 1 - (srcRow + 0.5) / height;
    }
  }

  if (invalidPolicy === 'interpolate' && invalidVertices > 0) {
    fillInvalidByNearest(positions, valid, gridWidth, gridHeight, exaggeration);
  }

  // Footprint extrusion needs the mask per mesh vertex, since the mesh may be
  // coarser than the raster.
  let vertexClass = null;
  if (wallOptions.classMask) {
    vertexClass = new Uint8Array(vertexCount);
    for (let r = 0; r < gridHeight; r += 1) {
      const srcRow = rows[r];
      for (let c = 0; c < gridWidth; c += 1) {
        vertexClass[r * gridWidth + c] = wallOptions.classMask[srcRow * width + cols[c]];
      }
    }
  }

  const useFootprint = wallOptions.mode !== "gradient" && vertexClass !== null;
  let wall = null;
  if (wallOptions.enabled && useFootprint) {
    wall = buildFootprintWalls({
      rawHeights, valid, vertexClass,
      buildingClass: wallOptions.buildingClass,
      gridWidth, gridHeight, spacing, exaggeration,
      cols, rows, width, height,
      minRise: wallOptions.minRise,
      // Far enough out to clear a depth model's edge ramp, which is metres
      // wide, expressed on the ground so it means the same at any resolution.
      skirtSearch: spacing > 0
        ? Math.max(2, Math.min(24, Math.round(wallOptions.skirtSpan / spacing)))
        : 4,
    });
  } else if (wallOptions.enabled) {
    wall = buildWallGeometry({
      rawHeights, valid, cols, rows, gridWidth, gridHeight, width,
      spacing, exaggeration,
      minRise: wallOptions.minRise,
      minGradient: wallOptions.minGradient,
      // A width on the ground to a half-window in cells. Clamped: a window
      // wider than a few cells stops describing an edge and starts describing
      // the neighbourhood.
      edgeRadius: spacing > 0
        ? Math.min(8, Math.round(wallOptions.edgeSpan / (2 * spacing)))
        : 0,
      gate: wallClassGate(wallOptions.classMask, wallOptions.wallClasses),
    });
  }
  const cellsX = gridWidth - 1;

  const indices = [];
  let droppedTriangles = 0;
  let replacedTriangles = 0;
  for (let r = 0; r < gridHeight - 1; r += 1) {
    for (let c = 0; c < gridWidth - 1; c += 1) {
      const a = r * gridWidth + c;
      const b = a + 1;
      const d = a + gridWidth;
      const e = d + 1;
      // A walled cell's ramp is what the wall replaces; leaving it in place
      // would put the smeared slope inside the box, poking through its faces.
      if (wall && wall.walledCells[r * cellsX + c]) {
        replacedTriangles += 2;
        continue;
      }
      for (const tri of [[a, d, b], [b, d, e]]) {
        if (invalidPolicy === 'hole' && tri.some((i) => !valid[i])) {
          droppedTriangles += 1;
          continue;
        }
        indices.push(tri[0], tri[1], tri[2]);
      }
    }
  }

  // Terrain triangles first, then walls, so the renderer can draw each with
  // its own material by index range without reordering anything. Footprint
  // roofs are terrain, not wall: they carry the photo texture.
  let finalPositions = positions;
  let finalUvs = uvs;
  let finalIndices = indices;
  let terrainIndexCount = indices.length;
  if (wall && wall.cellCount > 0) {
    finalPositions = new Float32Array(positions.length + wall.positions.length);
    finalPositions.set(positions, 0);
    finalPositions.set(wall.positions, positions.length);
    finalUvs = new Float32Array(uvs.length + wall.uvs.length);
    finalUvs.set(uvs, 0);
    finalUvs.set(wall.uvs, uvs.length);
    const roofs = (wall.roofIndices || []).map((i) => i + vertexCount);
    const sides = wall.indices.map((i) => i + vertexCount);
    finalIndices = indices.concat(roofs, sides);
    terrainIndexCount = indices.length + roofs.length;
  }

  return {
    positions: finalPositions,
    uvs: finalUvs,
    indices: new Uint32Array(finalIndices),
    gridWidth,
    gridHeight,
    terrainIndexCount,
    wallIndexCount: finalIndices.length - terrainIndexCount,
    stats: {
      vertexCount: finalPositions.length / 3,
      gridVertexCount: vertexCount,
      triangleCount: finalIndices.length / 3,
      wallTriangleCount: (finalIndices.length - terrainIndexCount) / 3,
      roofTriangleCount: wall && wall.roofIndices
        ? wall.roofIndices.length / 3 : 0,
      walledCells: wall ? wall.cellCount : 0,
      wallMode: wall ? (useFootprint ? "footprint" : "gradient") : "off",
      replacedTriangles,
      invalidVertices,
      droppedTriangles,
      invalidFraction: vertexCount ? invalidVertices / vertexCount : 0,
      minHeight: Number.isFinite(minHeight) ? minHeight : null,
      maxHeight: Number.isFinite(maxHeight) ? maxHeight : null,
      sourceWidth: width,
      sourceHeight: height,
      invalidPolicy,
      exaggeration,
    },
  };
}

/**
 * Replace invalid vertex heights with the nearest valid neighbour's height.
 *
 * A cheap multi-pass flood rather than a proper inpaint: it removes the visual
 * cliff without inventing structure. Only used by the "interpolate" policy,
 * which is off by default precisely because it does invent something.
 *
 * @param {Float32Array} positions Vertex positions, modified in place.
 * @param {Uint8Array} valid Per-vertex validity flags, modified in place.
 * @param {number} gridWidth Vertices per row.
 * @param {number} gridHeight Vertices per column.
 * @param {number} exaggeration Vertical scale, so filled values match neighbours.
 * @returns {void}
 */
function fillInvalidByNearest(positions, valid, gridWidth, gridHeight, exaggeration) {
  const filled = Uint8Array.from(valid);
  for (let pass = 0; pass < Math.max(gridWidth, gridHeight); pass += 1) {
    let changed = 0;
    for (let r = 0; r < gridHeight; r += 1) {
      for (let c = 0; c < gridWidth; c += 1) {
        const vi = r * gridWidth + c;
        if (filled[vi]) continue;
        let sum = 0;
        let n = 0;
        for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
          const rr = r + dr;
          const cc = c + dc;
          if (rr < 0 || cc < 0 || rr >= gridHeight || cc >= gridWidth) continue;
          const ni = rr * gridWidth + cc;
          if (!filled[ni]) continue;
          sum += positions[ni * 3 + 1];
          n += 1;
        }
        if (n > 0) {
          positions[vi * 3 + 1] = sum / n;
          filled[vi] = 1;
          changed += 1;
        }
      }
    }
    if (changed === 0) break;
  }
  // Interpolated vertices now carry a height, so their triangles may be drawn.
  valid.set(filled);
  void exaggeration;
}

/**
 * Summarise a heightmap for the UI readout.
 *
 * @param {Float32Array|number[]} heights Row-major heights.
 * @returns {{min: number|null, max: number|null, mean: number|null, validCount: number}} Stats.
 */
export function heightStats(heights) {
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let n = 0;
  for (let i = 0; i < heights.length; i += 1) {
    const v = heights[i];
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    n += 1;
  }
  return n === 0
    ? { min: null, max: null, mean: null, validCount: 0 }
    : { min, max, mean: sum / n, validCount: n };
}

/**
 * World units between adjacent MESH VERTICES, in metres where that is known.
 *
 * This is not a constant, and treating it as one was a real bug. The mesh has
 * `gridWidth` vertices spanning `meta.width` raster pixels, so a fixed spacing
 * of 1 made the scene's horizontal size depend on the display resolution, and
 * made one world unit mean one *pixel* horizontally but one *metre*
 * vertically. On GAMUS (0.33 m/px) that baked a silent 3x vertical stretch
 * into every scene while the UI reported "1.0x true scale"; on 10 m satellite
 * imagery it drew terrain as a spike thirty times too tall.
 *
 * Metre spacing needs BOTH a ground sample distance and metric heights. A
 * georeferenced scene that Stage 2 could not calibrate has a real pixel size
 * but unitless heights, and giving it metre spacing pairs a 25 km horizontal
 * extent with a height range of a couple of hundred arbitrary units — the
 * terrain renders as a pancake at 1.0x. There is no true scale to honour when
 * one axis has no unit, so those scenes keep vertex-unit spacing, which is
 * what makes them legible.
 *
 * @param {object} meta Scene metadata.
 * @param {number} gridWidth Mesh vertices per row.
 * @returns {number} World units per vertex step.
 */
export function spacingFor(meta, gridWidth) {
  const rasterStep = gridWidth > 1 ? (meta.width - 1) / (gridWidth - 1) : 1;
  return meta.is_metric && meta.pixel_size_m
    ? meta.pixel_size_m * rasterStep
    : rasterStep;
}

/**
 * Fraction of the scene's horizontal extent that its relief should occupy at
 * the default view, when the default has to be chosen for it.
 *
 * Calibrated against the prepared scenes rather than picked for tidiness: a
 * 1024 px GAMUS tile of low-rise New York sits at 0.054 and reads clearly as
 * buildings, while a 25 km Sentinel-2 scene of Madrid sits at 0.0013 and
 * renders as a flat slab. 0.05 is the lower end of what still reads as
 * terrain.
 */
export const EXAGGERATION_TARGET_RATIO = 0.05;

/** Never open a scene above this, whatever the arithmetic suggests. */
export const MAX_DEFAULT_EXAGGERATION = 8;

/** Range of the viewer's exaggeration slider, which a scene cannot exceed. */
export const EXAGGERATION_RANGE = [0.2, 12];

/**
 * Choose the vertical exaggeration a scene should OPEN at.
 *
 * True scale is the honest default only where it is also legible. A scene
 * whose relief is a thousandth of its width is geometrically correct at 1.0x
 * and shows the viewer nothing: Madrid spans 25 km and rises 31 m, so at true
 * scale it is a photograph lying flat on the floor. This picks a default that
 * makes the relief visible, and it is only a *default* — the slider stays
 * where the user puts it, the value is displayed at all times, and the
 * viewer's note says plainly that anything but 1.0x is not true scale.
 *
 * It only ever exaggerates. A scene that already reads well at 1.0x keeps
 * 1.0x, because flattening a good scene to hit a ratio would be a worse
 * failure than leaving it alone.
 *
 * @param {object} meta Scene metadata (`width`, `height`, `is_metric`,
 *   `pixel_size_m`, and an optional `default_exaggeration` override).
 * @param {number} relief Height range of the scene, max minus min, in the
 *   scene's own units.
 * @returns {number} Exaggeration to open at, >= 1.
 */
export function defaultExaggeration(meta, relief) {
  // An explicit value in the payload wins: whoever exported the scene knew
  // more about it than this heuristic can.
  const stated = Number(meta?.default_exaggeration);
  if (Number.isFinite(stated) && stated > 0) {
    // Bounded by the slider, not by the heuristic's cap: the cap is there to
    // keep an automatic guess modest, and a stated value is not a guess.
    const [low, high] = EXAGGERATION_RANGE;
    return Math.min(high, Math.max(low, stated));
  }
  if (!Number.isFinite(relief) || relief <= 0) return 1;

  // Horizontal extent in the same units the heights are drawn in. Relative
  // scenes have no metre spacing, so their extent is in vertex units -- which
  // is exactly the comparison that matters, since that is what the mesh uses.
  const spacing = meta?.is_metric && meta?.pixel_size_m ? meta.pixel_size_m : 1;
  const extent = Math.max((meta?.width || 0) - 1, (meta?.height || 0) - 1) * spacing;
  if (!(extent > 0)) return 1;

  const wanted = (EXAGGERATION_TARGET_RATIO * extent) / relief;
  if (!(wanted > 1)) return 1;
  // Halves, so the figure on screen is one a person would have chosen.
  return Math.min(MAX_DEFAULT_EXAGGERATION, Math.round(wanted * 2) / 2);
}

/**
 * Bound a first-person camera to the scene it is flying over.
 *
 * Pure arithmetic, kept here so the bounds can be tested without a browser:
 * the failure it prevents (a camera under the terrain, or so far out that the
 * tile is a speck) is invisible to every other test in the suite and very
 * visible to an audience.
 *
 * It only ever pulls the camera back inside. A camera already in bounds is
 * returned unchanged, so movement never feels sticky.
 *
 * @param {{x: number, y: number, z: number}} position Camera position, in
 *   world units, with the scene centred on the origin.
 * @param {object} bounds Limits.
 * @param {number} bounds.extent Longest horizontal extent of the mesh.
 * @param {number} bounds.floor Terrain height under the camera, already scaled
 *   by the vertical exaggeration.
 * @param {number} bounds.centre Vertical centre of the scene, already scaled.
 * @param {number} [bounds.radiusFraction=0.75] Horizontal radius as a fraction
 *   of the extent.
 * @param {number} [bounds.ceilingFraction=1.5] Ceiling above the centre, as a
 *   fraction of the extent.
 * @returns {{x: number, y: number, z: number}} The bounded position.
 */
export function clampFlyPosition(position, bounds) {
  const { extent, floor, centre } = bounds;
  const radiusFraction = bounds.radiusFraction ?? 0.75;
  const ceilingFraction = bounds.ceilingFraction ?? 1.5;
  let { x, z } = position;

  const limit = extent * radiusFraction;
  const radius = Math.hypot(x, z);
  if (radius > limit && radius > 0) {
    const scale = limit / radius;
    x *= scale;
    z *= scale;
  }

  // Standing room scaled to the scene: 0.5 m on a 340 m city tile, 37 m on a
  // 25 km alpine one, where being half a metre off the ground would mean
  // being inside a single pixel of terrain.
  const clearance = Math.max(extent * 0.0015, 0.4);
  const minY = floor + clearance;
  const maxY = centre + extent * ceilingFraction;
  // The floor wins if the two ever cross, so a scene with extreme relief
  // cannot produce a ceiling below the ground.
  const y = Math.max(minY, Math.min(maxY, position.y));
  return { x, y, z };
}
