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
  } = options;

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

  const indices = [];
  let droppedTriangles = 0;
  for (let r = 0; r < gridHeight - 1; r += 1) {
    for (let c = 0; c < gridWidth - 1; c += 1) {
      const a = r * gridWidth + c;
      const b = a + 1;
      const d = a + gridWidth;
      const e = d + 1;
      for (const tri of [[a, d, b], [b, d, e]]) {
        if (invalidPolicy === 'hole' && tri.some((i) => !valid[i])) {
          droppedTriangles += 1;
          continue;
        }
        indices.push(tri[0], tri[1], tri[2]);
      }
    }
  }

  return {
    positions,
    uvs,
    indices: new Uint32Array(indices),
    gridWidth,
    gridHeight,
    stats: {
      vertexCount,
      triangleCount: indices.length / 3,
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
