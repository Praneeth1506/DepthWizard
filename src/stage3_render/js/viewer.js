/**
 * Stage 3 terrain viewer.
 *
 * Takes a scene payload (heights + texture) and renders a navigable 3D scene.
 * It knows nothing about Stage 1, Stage 2 or GAMUS: georeferenced and relative
 * inputs arrive in the same shape and are rendered identically, with only the
 * unit label differing. That is the property that keeps this usable for the
 * large georeferenced ISRO scene later.
 */

import * as THREE from 'three';
import { Environment, exposureForTexture, sunAngleFor } from './environment.js';
import { planFlight, sampleFlight } from './flythrough.js';
import { accuracyNote } from './accuracy.js';
import { errorDisplay, measurementContext, sceneCaveats } from './uncertainty.js';
import { maskNote } from './landcover.js';
import {
  clampToDaylight, daylightLabel, daylightWindow, formatSolarTime,
  sceneSunContext, solarPosition, solarTimeToUTC, sunLabel,
} from './sunpath.js';
import {
  DIMMED_ALPHA, HIGHLIGHT_ALPHA, SLOPE_RAMP, SMOOTHING_M, correlationNote,
  describeAspect, slopeAt, slopeAvailability, slopeCaveat, slopeField,
  slopeLegend, smoothHeights,
} from './slope.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';

import {
  buildTerrainGeometry, clampFlyPosition, defaultExaggeration, heightStats,
  spacingFor, WALL_DEFAULTS,
} from './heightmap.js';
import {
  MEASURE_OK, formatMeasurement, localGradient, measureHeight, measureSlope,
  sampleHeight, slopeUnavailableReason, worldToPixel,
} from './measure.js';
import { formatHeight, loadScene } from './scene-loader.js';

/**
 * Opening mesh resolution, overridable with a `res` URL parameter.
 *
 * The default is the full raster. The override exists for the headless
 * click-path harness, which checks correctness rather than rendering quality:
 * software rendering a million-vertex mesh made that run take minutes and time
 * out on its own assertions, which turned a slow machine into something
 * indistinguishable from a regression. Every code path is the same at 512.
 *
 * @returns {number} A resolution from the selector's allowed set.
 */
function initialResolution() {
  const allowed = [128, 256, 512, 1024];
  const requested = Number(new URLSearchParams(location.search).get('res'));
  return allowed.includes(requested) ? requested : 1024;
}

/** Current world extent of the mesh along its longest axis. @returns {number} Metres. */
function meshExtent() {
  return Math.max(
    (state.gridWidth - 1) * state.spacing,
    (state.gridHeight - 1) * state.spacing,
  ) || 1;
}

const state = {
  scene: null, camera: null, renderer: null, mesh: null,
  orbit: null, fly: null, mode: 'orbit',
  data: null, texture: null,
  resolution: initialResolution(), exaggeration: 1, invalidPolicy: 'hole', shading: 'texture',
  baseHeights: null, appliedExaggeration: 1, normalTimer: 0, defaultExaggeration: 1,
  gridWidth: 0, gridHeight: 0, verticalCentre: 0, spacing: 1, accuracyNote: null,
  tool: 'off', pending: null, measurements: [], markerGroup: null, refusalTimer: 0,
  raycaster: null, pointer: null,
  keys: new Set(), lastFrame: performance.now(), fpsAccum: [], velocity: new THREE.Vector3(),
  environment: null, exposure: 1.15, walls: false, lastBuild: null, useMask: true,
  // Flythrough. `restore` holds the pose to put back on cancel, so Esc and a
  // scene change both leave the camera where the user had it.
  flight: null, flightTime: 0, flightDuration: 36, flightRestore: null,
  recorder: null,
  wallMode: 'footprint',
  // Expected-error overlay. `classError` is the measured file, fetched once;
  // `errorDisplay` is what may be shown for the scene now loaded.
  classError: null, errorDisplay: null, errorOverlay: null, errorOn: false,
  // Sun control. `sun` is where the control currently points; `sunDefault` is
  // the scene's own angle, so Reset and the untouched state are the same
  // thing the viewer showed before this control existed.
  sun: null, sunDefault: null, sunWindow: null, sunFogTimer: 0,
  // Slope map. `slopeSmoothed` is a copy of the heights, never the heights
  // themselves; `slopeInfo` is the field both the overlay and the readout
  // are painted and printed from.
  slopeSmoothed: null, slopeInfo: null, slopeOverlay: null, slopeOn: false,
  slopeThreshold: 0, slopeAvailable: false,
};

/**
 * Land-cover classes whose edges are extruded into walls.
 *
 * GAMUS numbering, which is what the labelled tiles ship with: 3 is building.
 * Trees (6) and low vegetation (2) are deliberately absent -- canopy should
 * keep its rounded geometry, not acquire vertical sides. Ground, road and
 * water are flat and have no edges worth extruding.
 *
 * A segmentation model's own class ids will need mapping onto these; that
 * mapping is next session's work and belongs wherever the mask is produced,
 * not here.
 */
const BUILDING_CLASSES = [3];

const el = (id) => document.getElementById(id);

/**
 * Build (or rebuild) the terrain mesh from the loaded scene.
 *
 * @returns {void}
 */
function rebuildMesh() {
  const { heights, meta } = state.data;
  const provisional = spacingFor(meta, Math.max(2, Math.min(state.resolution, meta.width)));
  const built = buildTerrainGeometry({
    heights, width: meta.width, height: meta.height,
    resolution: state.resolution,
    exaggeration: state.exaggeration,
    spacing: provisional,
    invalidPolicy: state.invalidPolicy,
    walls: {
      ...WALL_DEFAULTS,
      enabled: state.walls,
      // The seam for segmentation. A scene may already carry a land-cover
      // mask (GAMUS tiles ship labelled); a scene without one walls every
      // qualifying discontinuity, tree crowns included.
      classMask: state.useMask ? (state.data.classMask || null) : null,
      wallClasses: BUILDING_CLASSES,
      buildingClass: BUILDING_CLASSES[0],
      // Footprint extrusion whenever a mask exists; the gradient path stays
      // reachable for comparison. See buildFootprintWalls for why.
      mode: state.wallMode,
    },
  });

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(built.positions, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(built.uvs, 2));
  geometry.setIndex(new THREE.BufferAttribute(built.indices, 1));
  geometry.computeVertexNormals();

  if (state.mesh) {
    state.scene.remove(state.mesh);
    state.mesh.geometry.dispose();
    // The mesh carries an array of materials once walls exist, and calling
    // dispose() on an array is a silent no-op that leaks a GPU program per
    // rebuild -- and the mesh rebuilds on every resolution or shading change.
    for (const material of [state.mesh.material].flat()) material.dispose();
  }

  // Keep the unexaggerated Y of every vertex so the exaggeration slider can
  // rescale in place. Rebuilding the whole geometry costs ~130 ms at full
  // raster resolution, which turns a slider drag into a slideshow.
  const base = new Float32Array(built.stats.vertexCount);
  for (let i = 0, v = 0; i < built.positions.length; i += 3, v += 1) {
    base[v] = state.exaggeration === 0 ? 0 : built.positions[i + 1] / state.exaggeration;
  }
  state.baseHeights = base;
  state.appliedExaggeration = state.exaggeration;

  // Walls carry no photo texture, so they are drawn as a second group with a
  // flat material. Splitting by index range leaves the terrain's own UVs, and
  // the texture-to-mesh alignment guarantee that rests on them, untouched.
  geometry.clearGroups();
  if (built.wallIndexCount > 0) {
    geometry.addGroup(0, built.terrainIndexCount, 0);
    geometry.addGroup(built.terrainIndexCount, built.wallIndexCount, 1);
  }
  const material = makeMaterial(built, geometry);
  state.mesh = new THREE.Mesh(geometry, material);
  state.mesh.frustumCulled = false;
  // Terrain shadows itself: ridges shade valleys, buildings shade streets.
  // Both flags are needed on the one mesh, since there is nothing else in the
  // scene to cast onto it. No-data holes are missing triangles rather than
  // flat ones, so they cast nothing and simply let the light through.
  state.mesh.castShadow = true;
  state.mesh.receiveShadow = true;
  state.scene.add(state.mesh);

  // The overlays share this geometry, so a rebuild invalidates them.
  refreshErrorOverlay();
  refreshSlopeOverlay();

  state.lastBuild = built;
  state.spacing = spacingFor(meta, built.gridWidth);
  state.gridWidth = built.gridWidth;
  state.gridHeight = built.gridHeight;
  el('verts').textContent = built.stats.vertexCount.toLocaleString();
  el('tris').textContent = built.stats.triangleCount.toLocaleString();
}

/**
 * Rescale existing vertex heights without rebuilding the mesh.
 *
 * Used by the exaggeration slider: only Y changes, so the index buffer, UVs
 * and X/Z positions are all still valid. Normals are recomputed because
 * lighting would otherwise stay flat as the relief grows.
 *
 * Normals are NOT recomputed here. At full raster resolution that costs over
 * 100 ms on 2M triangles, which would make a slider drag stutter badly. They
 * are refreshed once the slider settles, via {@link scheduleNormalRefresh}.
 *
 * @returns {boolean} True if the fast path applied.
 */
function applyExaggerationInPlace() {
  if (!state.mesh || !state.baseHeights) return false;
  const attr = state.mesh.geometry.getAttribute('position');
  const base = state.baseHeights;
  for (let v = 0; v < base.length; v += 1) {
    attr.array[v * 3 + 1] = base[v] * state.exaggeration;
  }
  attr.needsUpdate = true;
  state.appliedExaggeration = state.exaggeration;
  scheduleNormalRefresh();
  return true;
}

/**
 * Recompute lighting normals once the user stops dragging.
 *
 * Shading is briefly stale mid-drag, which is far less noticeable than the
 * frame rate collapsing while the slider moves.
 *
 * @returns {void}
 */
function scheduleNormalRefresh() {
  clearTimeout(state.normalTimer);
  state.normalTimer = setTimeout(() => {
    if (!state.mesh) return;
    state.mesh.geometry.computeVertexNormals();
    state.mesh.geometry.computeBoundingSphere();
  }, 140);
}

/**
 * Create the surface material for the current shading mode.
 *
 * @param {object} built Output of buildTerrainGeometry, for the height range.
 * @param {THREE.BufferGeometry} geometry The geometry this material will be
 *   applied to. The height ramp writes a per-vertex colour attribute, and it
 *   has to land on THIS geometry: writing it to `state.mesh` instead targeted
 *   the previous mesh, whose geometry had already been disposed, so the new
 *   one was drawn with `vertexColors: true` and no colours — solid black.
 * @returns {THREE.Material|THREE.Material[]} One material, or a pair when the
 *   geometry carries wall groups: index 0 terrain, index 1 walls.
 */
function makeMaterial(built, geometry) {
  const surface = makeSurfaceMaterial(built, geometry);
  if (built.wallIndexCount > 0) return [surface, makeWallMaterial()];
  return surface;
}

/**
 * Material for extruded walls.
 *
 * A nadir photo contains no facades, so there is nothing truthful to map onto
 * a wall. A neutral mineral grey, identical on every wall, reads as a stated
 * convention rather than as a texturing bug -- which is what a stretched strip
 * of roof pixels reads as. Slightly rougher and slightly darker than the
 * terrain so the corner between roof and wall stays visible under a high sun.
 *
 * @returns {THREE.Material} The wall material.
 */
function makeWallMaterial() {
  return new THREE.MeshStandardMaterial({
    color: 0x8d8579, roughness: 0.88, metalness: 0,
    // Single-sided: a wall is the outside of something solid, and backface
    // culling stops the far side of a building showing through its own roof.
    side: THREE.FrontSide,
  });
}

/**
 * Create the terrain surface material for the current shading mode.
 *
 * @param {object} built Output of buildTerrainGeometry, for the height range.
 * @param {THREE.BufferGeometry} geometry The geometry this material applies to.
 * @returns {THREE.Material} The material to use.
 */
function makeSurfaceMaterial(built, geometry) {
  if (state.shading === 'wireframe') {
    return new THREE.MeshBasicMaterial({ color: 0x5ac8fa, wireframe: true });
  }
  if (state.shading === 'height') {
    // Colour by height. Uses the same viridis-like ramp idea as Stage 1's
    // previews so the two are visually comparable.
    const { minHeight, maxHeight } = built.stats;
    const span = (maxHeight - minHeight) || 1;
    const colors = new Float32Array((built.positions.length / 3) * 3);
    for (let i = 0, v = 0; i < built.positions.length; i += 3, v += 3) {
      const t = (built.positions[i + 1] / state.exaggeration - minHeight) / span;
      const c = new THREE.Color().setHSL(0.72 - 0.72 * Math.min(Math.max(t, 0), 1), 0.75, 0.45);
      colors[v] = c.r; colors[v + 1] = c.g; colors[v + 2] = c.b;
    }
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    return new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.95, metalness: 0, side: THREE.DoubleSide,
    });
  }
  return new THREE.MeshStandardMaterial({
    map: state.texture, roughness: 0.95, metalness: 0, side: THREE.DoubleSide,
  });
}





/**
 * State where this scene's land-cover mask came from, or why it has none.
 *
 * Three outcomes have to stay distinguishable: supplied labels are measured,
 * the model's output is predicted, and an absent mask has a reason. Showing a
 * prediction with the same weight as a measurement would be the same error this
 * project refuses everywhere else, and a blank panel where the resolution guard
 * fired teaches a viewer nothing about why.
 *
 * @returns {void}
 */
function updateMaskNote() {
  const note = el('mask-note');
  const cover = state.data?.meta?.land_cover;
  if (!cover) { note.hidden = true; return; }
  note.hidden = false;
  // Wording and any dataset name come from the scene's own record; see
  // landcover.js for why none of it is written here.
  const described = maskNote(cover);
  note.innerHTML = `${described.label}. ${described.reason}${described.share}`;
}

/**
 * Report what wall extrusion did to this scene, and what it cannot yet know.
 *
 * The count is worth showing because it is the honest measure of how much
 * geometry this feature added, and because on a scene with tree cover it will
 * be conspicuously too high -- which is the argument for the segmentation mask
 * rather than something to hide.
 *
 * @returns {void}
 */
function updateWallNote() {
  const note = el('walls-note');
  if (!state.walls) {
    note.textContent = 'Flat grid: building edges render as one-cell ramps with '
      + 'roof texture stretched down them.';
    return;
  }
  const stats = state.lastBuild?.stats;
  if (!stats) { note.textContent = ''; return; }
  const masked = state.useMask && Boolean(state.data?.classMask);
  note.innerHTML = `${stats.walledCells.toLocaleString()} edge cells extruded, `
    + `${stats.wallTriangleCount.toLocaleString()} wall triangles. `
    + (masked
      ? 'Gated by this scene\'s land-cover mask, so only building edges are '
        + 'walled and tree canopy keeps its rounded shape.'
      : '<b>No land-cover mask for this scene</b>, so every sharp edge is walled '
        + '&mdash; including tree crowns, which should stay rounded.');
}

/**
 * State where this scene's sun angle came from.
 *
 * A real position and an invented one must not look alike in the interface.
 * The georeferenced scenes get a true angle for their own coordinates; GAMUS
 * tiles get a chosen one, and the panel says so rather than implying the light
 * means something.
 *
 * @returns {void}
 */
function updateSunNote() {
  const sun = state.sun;
  if (!sun) return;
  // One sentence, from sunpath.js, so the panel and any recorded caption
  // cannot describe the sun differently -- in particular cannot differ about
  // whether there is a time of day at all.
  el('sun-readout').textContent = sunLabel(sun);
  el('sun-note').innerHTML = sun.mode === 'solar'
    ? `The real sun over <b>${sun.latitude.toFixed(2)}, ${sun.longitude.toFixed(2)}</b> `
      + 'at the date and time set above. Lighting is cosmetic: shadow direction '
      + 'says nothing about the accuracy of the surface it falls on.'
    : 'This scene has no coordinates, so there is no real sun to compute and '
      + 'no date or time to show. The angle below is chosen for legibility. '
      + 'Lighting is cosmetic.';
}

/**
 * Milliseconds of stillness before the fog colour is re-sampled.
 *
 * Sampling the horizon means rendering the sky to a target and reading it
 * back, which stalls the GPU. At 60 Hz during a drag that is a visible frame
 * rate cost for a colour that moves slowly, so the sky and shadows follow the
 * slider on every frame and the fog catches up when the hand stops.
 */
const SUN_FOG_SETTLE_MS = 120;

/**
 * Point the sun where the control says, and update everything downstream.
 *
 * @param {boolean} [settling=true] Whether to re-sample the fog after a pause
 *   rather than immediately. True while dragging.
 * @returns {void}
 */
function applySun(settling = true) {
  if (!state.environment || !state.sun) return;
  state.environment.setSunAngle({
    azimuthDeg: state.sun.azimuthDeg,
    elevationDeg: state.sun.elevationDeg,
    real: state.sun.mode === 'solar',
  }, state.exaggeration, !settling);
  if (settling) {
    clearTimeout(state.sunFogTimer);
    state.sunFogTimer = setTimeout(() => {
      // Sampled as a target, not applied outright: stepFogBlend eases the
      // colour over the next few frames so the catch-up is not a cut.
      state.environment.matchFogToSky(false);
    }, SUN_FOG_SETTLE_MS);
  }
  updateSunNote();
}

/**
 * Recompute the sun from the date and time controls.
 *
 * Only ever called for a scene that records coordinates; the illustrative
 * branch has no date or time to read.
 *
 * @param {boolean} [settling=true] Passed through to {@link applySun}.
 * @returns {void}
 */
function sunFromClock(settling = true) {
  const { latitude, longitude } = state.sun;
  const dateISO = el('sun-date').value || state.sun.dateISO;
  state.sunWindow = daylightWindow(latitude, longitude, dateISO);
  const slider = el('sun-time');
  // The slider spans the daylight the place and date actually have, so the
  // sun cannot be dragged below the horizon and lit from underneath.
  const night = state.sunWindow.kind === 'polar-night';
  slider.min = String(Math.round(state.sunWindow.startMinutes));
  slider.max = String(Math.round(state.sunWindow.endMinutes));
  slider.disabled = night;
  const minutes = clampToDaylight(Number(slider.value), state.sunWindow);
  slider.value = String(Math.round(minutes));

  const label = daylightLabel(state.sunWindow);
  el('sun-daylight').hidden = !label;
  el('sun-daylight').textContent = label;
  if (night) {
    // Nothing to show: keep the last usable sun rather than lighting the
    // terrain from below the horizon.
    el('sun-time-value').textContent = '--:--';
    return;
  }

  const when = solarTimeToUTC(dateISO, minutes, longitude);
  const position = solarPosition(latitude, longitude, when);
  state.sun = {
    ...state.sun, dateISO, minutes, instant: when.toISOString(), ...position,
  };
  el('sun-time-value').textContent = formatSolarTime(minutes);
  applySun(settling);
}

/**
 * Read the azimuth and elevation sliders of an unreferenced scene.
 *
 * @param {boolean} [settling=true] Passed through to {@link applySun}.
 * @returns {void}
 */
function sunFromAngles(settling = true) {
  state.sun = {
    ...state.sun,
    azimuthDeg: Number(el('sun-azimuth').value),
    elevationDeg: Number(el('sun-elevation').value),
  };
  applySun(settling);
}

/**
 * Put the control back to the scene's own sun.
 *
 * @returns {void}
 */
function resetSun() {
  state.sun = { ...state.sunDefault };
  syncSunControls();
  applySun(false);
}

/**
 * Make the controls show the state the sun is actually in.
 *
 * @returns {void}
 */
function syncSunControls() {
  const solar = state.sun.mode === 'solar';
  el('sun-solar').hidden = !solar;
  el('sun-free').hidden = solar;
  if (solar) {
    el('sun-date').value = state.sun.dateISO;
    state.sunWindow = daylightWindow(
      state.sun.latitude, state.sun.longitude, state.sun.dateISO);
    el('sun-time').min = String(Math.round(state.sunWindow.startMinutes));
    el('sun-time').max = String(Math.round(state.sunWindow.endMinutes));
    el('sun-time').value = String(Math.round(state.sun.minutes));
    el('sun-time-value').textContent = formatSolarTime(state.sun.minutes);
    const label = daylightLabel(state.sunWindow);
    el('sun-daylight').hidden = !label;
    el('sun-daylight').textContent = label;
  } else {
    el('sun-azimuth').value = String(Math.round(state.sun.azimuthDeg));
    el('sun-elevation').value = String(state.sun.elevationDeg.toFixed(1));
    el('sun-daylight').hidden = true;
  }
}

/**
 * Prepare the sun control for a newly loaded scene.
 *
 * The default is whatever the viewer would have lit this scene with anyway,
 * so a scene that nobody touches looks exactly as it did before this control
 * existed.
 *
 * @returns {void}
 */
function initSunControl() {
  const meta = state.data.meta;
  const fallback = sunAngleFor(meta.lighting);
  // The date and time come from the scene's recorded instant, but the angle
  // itself stays the one the viewer already used: this module's solar
  // position differs from the stored astral value by about 0.03 degrees of
  // elevation (refraction), and an untouched scene has to render identically
  // to how it rendered before this control existed.
  state.sunDefault = {
    ...sceneSunContext(meta, fallback),
    azimuthDeg: fallback.azimuthDeg,
    elevationDeg: fallback.elevationDeg,
  };
  state.sun = { ...state.sunDefault };
  syncSunControls();
  updateSunNote();
}

/**
 * Re-fit sky, sun, shadow frustum and fog to the current mesh.
 *
 * Cosmetic only. Called after every mesh rebuild and on every exaggeration
 * change, because both alter the bounds the shadow camera has to cover.
 *
 * @returns {void}
 */
function refreshEnvironment() {
  if (!state.environment || !state.data) return;
  const stats = state.data.meta.statistics || {};
  const span = Number.isFinite(stats.max) && Number.isFinite(stats.min)
    ? stats.max - stats.min
    : 1;
  // Walls shade themselves, so the fill has to know whether any exist.
  state.environment.setWallCompensation(state.walls);
  state.environment.applyScene({
    extentX: (state.gridWidth - 1) * state.spacing || 1,
    extentZ: (state.gridHeight - 1) * state.spacing || 1,
    verticalSpan: span,
    verticalCentre: state.verticalCentre,
    exaggeration: state.exaggeration,
    lighting: state.data.meta.lighting,
    // Haze is measured in metres, so it only applies where metres exist.
    isMetric: Boolean(state.data.meta.is_metric && state.data.meta.pixel_size_m),
  });
}

/**
 * Place the camera so the whole tile is in view.
 *
 * @returns {void}
 */
function resetView() {
  const { meta } = state.data;
  const extent = meshExtent();
  // Look at the terrain's own vertical centre, not at y=0. An absolute DSM
  // sits thousands of metres above the datum -- an alpine scene calibrated
  // against SRTM lands around 2500 m -- so targeting the origin points the
  // camera at empty space below the mesh and the scene renders blank.
  const centre = state.verticalCentre * state.exaggeration;
  // Clip planes must suit the scene's real size: a 25 km alpine scene and a
  // 340 m city tile differ by two orders of magnitude, and a fixed far plane
  // clips one or destroys depth precision on the other.
  state.camera.near = Math.max(extent / 5000, 0.05);
  state.camera.far = extent * 20;
  state.camera.updateProjectionMatrix();
  // Framed so the tile fills most of the viewport at the default 55 degree
  // field of view; a scene that opens as a postage stamp reads as broken.
  state.camera.position.set(extent * 0.28, centre + extent * 0.30, extent * 0.42);
  state.orbit.target.set(0, centre, 0);
  state.orbit.update();
}

/**
 * Point the camera at the horizon, keeping the direction it already faces.
 *
 * The orbit camera looks DOWN at the tile -- that is what orbiting a terrain
 * means -- and first-person mode inherits whatever orientation it is handed.
 * Entering it from a default orbit view therefore put the user on a steep
 * downward tilt, so descending to ground level landed them looking at the
 * surface a few metres ahead instead of at the scene. Levelling on entry is
 * the whole fix: pitch to zero, yaw untouched, so you keep facing whatever you
 * were looking at, from a standing posture.
 *
 * Yaw is taken from the camera's own forward vector rather than from an Euler
 * decomposition, because a camera looking straight down -- reachable by
 * dragging the orbit view to the top -- is gimbal-locked, and the yaw read out
 * of it there is arbitrary. In that one case the orbit rig's azimuth is the
 * meaningful heading, and it is well defined at any polar angle.
 *
 * Roll is zeroed as well. Orbit never introduces any, but a horizon that is
 * not level is the single most obviously "broken-looking" thing a 3D view can
 * do, and it costs nothing to rule out.
 *
 * @returns {void}
 */
function levelCamera() {
  const forward = state.camera.getWorldDirection(new THREE.Vector3());
  const horizontal = Math.hypot(forward.x, forward.z);
  // ~0.06 degrees off vertical. Below that the horizontal component is noise.
  const yaw = horizontal > 1e-3
    ? Math.atan2(-forward.x, -forward.z)
    : state.orbit.getAzimuthalAngle();
  state.camera.quaternion.setFromEuler(new THREE.Euler(0, yaw, 0, 'YXZ'));
}

/**
 * Default flight length in seconds. Around half a minute reads as a tour
 * rather than a fly-past, and matches the clip length the submission needs.
 */
const FLIGHT_SECONDS = 36;

/**
 * Begin the automatic flythrough over the current scene.
 *
 * The path comes from `flythrough.js`, which plans it from the height grid and
 * the land-cover mask without touching Three.js. This function only drives a
 * camera along it.
 *
 * Measurement and pointer lock are suspended for the duration: a click during
 * playback would otherwise log a phantom measurement against a camera the user
 * is not steering, and pointer lock would fight the animation for control.
 *
 * @returns {boolean} Whether a flight started.
 */
function startFlight() {
  if (!state.data || state.flight) return false;
  const { meta, heights } = state.data;
  const plan = planFlight({
    heights,
    width: meta.width,
    height: meta.height,
    spacing: spacingFor(meta, meta.width),
    exaggeration: state.exaggeration,
  }, {
    classMask: state.useMask ? (state.data.classMask || null) : null,
    buildingClass: BUILDING_CLASSES[0],
  });

  state.flightRestore = {
    position: state.camera.position.clone(),
    quaternion: state.camera.quaternion.clone(),
    target: state.orbit.target.clone(),
    mode: state.mode,
    tool: state.tool,
  };
  if (state.mode === 'fly') setMode('orbit');
  if (state.tool !== 'off') setTool('off');
  if (state.fly.isLocked) state.fly.unlock();
  state.orbit.enabled = false;

  state.flight = plan;
  state.flightTime = 0;
  el('fly-play').disabled = true;
  el('fly-stop').disabled = false;
  el('fly-record').disabled = true;
  updateFlightNote();
  applyFlightPose(0);
  return true;
}

/**
 * End the flythrough and put the camera back where it was.
 *
 * Called by Stop, by Esc, by a scene change and at the natural end of the
 * path. It must be safe to call when nothing is playing, because several of
 * those can arrive together.
 *
 * @returns {void}
 */
function stopFlight() {
  if (!state.flight) return;
  state.flight = null;
  state.flightTime = 0;
  const restore = state.flightRestore;
  state.flightRestore = null;
  // Damping keeps a residual rotation in OrbitControls that its next update
  // applies wherever the camera happens to be. Drained with damping off (which
  // zeroes the deltas) *before* the pose is restored, Esc puts the camera back
  // exactly; left in, it landed 4.2 units away from where the flight started.
  const damping = state.orbit.enableDamping;
  state.orbit.enableDamping = false;
  state.orbit.update();
  if (restore) {
    state.camera.position.copy(restore.position);
    state.camera.quaternion.copy(restore.quaternion);
    state.orbit.target.copy(restore.target);
    // Through setMode so the help panel and button states follow, and so a
    // camera left pitched by the flight is levelled on the way back into fly.
    setMode(restore.mode);
    setTool(restore.tool);
    state.orbit.update();
  } else {
    state.orbit.enabled = state.mode === 'orbit' && state.tool === 'off';
  }
  state.orbit.enableDamping = damping;
  el('fly-play').disabled = false;
  el('fly-stop').disabled = true;
  el('fly-record').disabled = false;
  updateFlightNote();
}

/**
 * Put the camera at a point along the flight.
 *
 * @param {number} t Progress, 0..1.
 * @returns {void}
 */
function applyFlightPose(t) {
  const { position, lookAt } = sampleFlight(state.flight, t);
  state.camera.position.set(position[0], position[1], position[2]);
  state.camera.up.set(0, 1, 0);          // no roll, ever
  state.camera.lookAt(lookAt[0], lookAt[1], lookAt[2]);
}

/**
 * Advance the flight by one frame.
 *
 * @param {number} dt Seconds since the last frame.
 * @returns {void}
 */
function stepFlight(dt) {
  state.flightTime += dt;
  const t = state.flightTime / state.flightDuration;
  if (t >= 1) {
    applyFlightPose(1);
    stopFlight();
    return;
  }
  applyFlightPose(t);
}

/**
 * Say what the flight is doing and what it is aimed at.
 *
 * The subject is worth naming because the path is derived rather than chosen:
 * a viewer should be able to see that the camera went to the buildings because
 * a mask said where they were, not because someone pointed it there.
 *
 * @returns {void}
 */
function updateFlightNote() {
  const note = el('fly-note');
  if (state.recorder) {
    note.textContent = 'Recording… the video follows the same path.';
    return;
  }
  if (!state.flight) {
    note.textContent = 'Flies a path derived from this scene. Esc or Stop cancels '
      + 'and restores your camera.';
    return;
  }
  const { focus, clearance } = state.flight;
  note.textContent = `Flying to the ${focus.basis}. `
    + `Camera stays at least ${clearance.toFixed(1)} units above the surface.`;
}

/**
 * The facts that must stay visible in a recorded clip.
 *
 * A recording captures the WebGL canvas alone, so the panels that qualify
 * every number on screen -- units, range, exaggeration, what the error figure
 * is and is not -- would be cropped out of the one artefact most likely to be
 * watched without the app around it. These lines are therefore burned into
 * the frame. Every one of them is read from the live DOM rather than written
 * here, so the video cannot drift from what the viewer says, and so this
 * function cannot become a second place where accuracy claims are authored.
 *
 * @returns {string[]} Caption lines, already plain text.
 */
function overlayLines() {
  const strip = (html) => {
    const d = document.createElement('div');
    d.innerHTML = html;
    return (d.textContent || '').replace(/\s+/g, ' ').trim();
  };
  const picker = el('scene');
  const name = picker.options[picker.selectedIndex]
    ? picker.options[picker.selectedIndex].textContent.trim() : '';
  const units = el('units').textContent.trim();
  const lines = [name];
  lines.push(`Units: ${units}  ·  range ${el('hmin').textContent.trim()} to `
    + `${el('hmax').textContent.trim()}  ·  vertical exaggeration `
    + `${el('exag-value').textContent.trim()}`);
  if (!el('relative-note').hidden) lines.push(strip(el('relative-note').innerHTML));
  if (state.accuracyNote) {
    lines.push(strip(state.accuracyNote));
    // The caption carries the scene's RMSE, so it carries what that number
    // cannot support too. On screen these appear with a measuring tool; in a
    // clip there is no tool to arm, and the figure is on screen regardless.
    sceneCaveats(state.classError, state.data.meta).forEach((c) => lines.push(c));
  }
  if (!el('mask-note').hidden) lines.push(strip(el('mask-note').innerHTML));
  // The same sentence the panel shows, so a clip of an unreferenced scene
  // cannot acquire a date or a clock the viewer never had.
  if (state.sun) lines.push(`Sun: ${sunLabel(state.sun)}`);
  if (state.slopeOn && state.slopeInfo) {
    // A tinted clip has to carry what the tint is and what it is not.
    lines.push(`Slope of the reconstructed surface, computed over ${SMOOTHING_M} m `
      + `of ground${state.slopeThreshold > 0
        ? `, highlighting slopes steeper than ${state.slopeThreshold}°` : ''}.`);
    lines.push(slopeCaveat());
    const recorded = correlationNote(state.data.meta);
    if (recorded) lines.push(recorded);
  }
  if (state.errorOn && state.errorDisplay) {
    // A clip recorded with the tint on carries a colour the viewer must be
    // able to read. The words come with it or the colour means nothing.
    lines.push(state.errorDisplay.provenance);
    state.errorDisplay.caveats.forEach((c) => lines.push(c));
  }
  return lines.filter(Boolean);
}

/**
 * The legend rows to burn into a recording, read off the rendered legend.
 *
 * Taken from the DOM rather than from state for the same reason the caption
 * is: whatever a viewer can read on screen is exactly what the file carries,
 * and there is no second place where the wording could drift.
 *
 * @returns {{label: string, value: string, colour: string}[]} Rows, empty
 *   when the overlay is off.
 */
function overlayLegend() {
  const host = state.slopeOn ? '#slope-legend' : '#err-legend';
  if (!state.errorOn && !state.slopeOn) return [];
  return [...document.querySelectorAll(`${host} .err-row`)].map((row) => ({
    label: row.dataset.label,
    value: row.dataset.value,
    colour: row.dataset.colour ? `rgb(${row.dataset.colour})` : null,
  }));
}

/**
 * Draw the caption onto a recording frame.
 *
 * Bottom-left, over a dark plate, sized relative to the frame so it is as
 * readable at 720p as at 1080p.
 *
 * @param {CanvasRenderingContext2D} ctx Target context.
 * @param {number} w Frame width.
 * @param {number} h Frame height.
 * @param {string[]} lines Caption lines from {@link overlayLines}.
 * @returns {void}
 */
function drawOverlay(ctx, w, h, lines) {
  const size = Math.max(13, Math.round(h / 48));
  const pad = Math.round(size * 0.9);
  const maxWidth = w * 0.52;
  ctx.font = `${size}px -apple-system, Segoe UI, Helvetica, Arial, sans-serif`;
  const wrapped = [];
  lines.forEach((line, index) => {
    ctx.font = `${index === 0 ? '600 ' : ''}${size}px -apple-system, `
      + 'Segoe UI, Helvetica, Arial, sans-serif';
    let current = '';
    line.split(' ').forEach((word) => {
      const next = current ? `${current} ${word}` : word;
      if (ctx.measureText(next).width > maxWidth && current) {
        wrapped.push({ text: current, head: index === 0 });
        current = word;
      } else current = next;
    });
    if (current) wrapped.push({ text: current, head: index === 0 });
  });

  const lh = Math.round(size * 1.38);
  const boxH = wrapped.length * lh + pad * 2;
  const boxW = maxWidth + pad * 2;
  const x = pad;
  const y = h - boxH - pad;
  ctx.fillStyle = 'rgba(12, 16, 22, 0.78)';
  ctx.fillRect(x, y, boxW, boxH);
  ctx.textBaseline = 'top';
  wrapped.forEach((entry, i) => {
    ctx.font = `${entry.head ? '600 ' : ''}${size}px -apple-system, `
      + 'Segoe UI, Helvetica, Arial, sans-serif';
    ctx.fillStyle = entry.head ? '#ffffff' : 'rgba(233, 238, 245, 0.95)';
    ctx.fillText(entry.text, x + pad, y + pad + i * lh);
  });
}

/**
 * Draw the error legend onto a recording frame.
 *
 * Top right, clear of the caption. Swatch, class, figure -- the same three
 * things the panel shows, because a tinted clip without its key is a picture
 * of some colours.
 *
 * @param {CanvasRenderingContext2D} ctx Target context.
 * @param {number} w Frame width.
 * @param {number} h Frame height.
 * @param {{label: string, value: string, colour: string}[]} rows Legend rows.
 * @param {string} title Heading for the plate.
 * @returns {void}
 */
function drawLegend(ctx, w, h, rows, title) {
  if (!rows.length) return;
  const size = Math.max(13, Math.round(h / 52));
  const pad = Math.round(size * 0.9);
  const lh = Math.round(size * 1.5);
  const swatch = Math.round(size * 0.95);

  ctx.font = `600 ${size}px -apple-system, Segoe UI, Helvetica, Arial, sans-serif`;
  let textWidth = ctx.measureText(title).width;
  ctx.font = `${size}px -apple-system, Segoe UI, Helvetica, Arial, sans-serif`;
  rows.forEach((row) => {
    textWidth = Math.max(textWidth,
      swatch + pad + ctx.measureText(`${row.label}   ${row.value}`).width);
  });

  const boxW = textWidth + pad * 2;
  const boxH = (rows.length + 1) * lh + pad * 2;
  const x = w - boxW - pad;
  const y = pad;
  ctx.fillStyle = 'rgba(12, 16, 22, 0.78)';
  ctx.fillRect(x, y, boxW, boxH);
  ctx.textBaseline = 'top';
  ctx.font = `600 ${size}px -apple-system, Segoe UI, Helvetica, Arial, sans-serif`;
  ctx.fillStyle = '#ffffff';
  ctx.fillText(title, x + pad, y + pad);
  ctx.font = `${size}px -apple-system, Segoe UI, Helvetica, Arial, sans-serif`;
  rows.forEach((row, i) => {
    const top = y + pad + (i + 1) * lh;
    if (row.colour) {
      ctx.fillStyle = row.colour;
      ctx.fillRect(x + pad, top + 2, swatch, swatch);
    }
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.strokeRect(x + pad + 0.5, top + 2.5, swatch, swatch);
    ctx.fillStyle = 'rgba(233, 238, 245, 0.95)';
    ctx.fillText(`${row.label}   ${row.value}`, x + pad + swatch + pad * 0.7, top);
  });
}

/**
 * How strongly the error tint covers the photograph.
 *
 * Enough to read the classes apart, little enough that the imagery stays
 * recognisable underneath -- the tint is an annotation of the photograph, not
 * a replacement for it.
 */
const ERROR_TINT_OPACITY = 0.5;

/**
 * Fetch the measured validation results, once per page.
 *
 * A failure is not an error state: the viewer simply has no figures to show
 * and says so. Inventing a fallback here would be the whole thing this
 * feature exists to avoid.
 *
 * @returns {Promise<void>}
 */
async function loadClassError() {
  try {
    const response = await fetch('./data/class_error.json');
    state.classError = response.ok ? await response.json() : null;
  } catch (error) {
    console.warn('No measured class-error file; the overlay stays unavailable.', error);
    state.classError = null;
  }
}

/**
 * Which land-cover classes the loaded scene's mask actually contains.
 *
 * @returns {number[]} Sorted class ids, excluding unlabeled (0).
 */
function classesInScene() {
  const mask = state.data && state.data.classMask;
  if (!mask) return [];
  const seen = new Set();
  // Every 16th pixel: a class covering less than ~6% of one row would be too
  // small to tint legibly anyway, and a full scan of 1M pixels runs on every
  // scene load.
  for (let i = 0; i < mask.length; i += 16) seen.add(mask[i]);
  return [...seen].filter((id) => id > 0).sort((a, b) => a - b);
}

/**
 * Recompute what the expected-error control may offer for this scene.
 *
 * @returns {void}
 */
function refreshErrorDisplay() {
  const meta = state.data ? state.data.meta : null;
  const hasMask = Boolean(state.data && state.data.classMask && state.useMask);
  state.errorDisplay = errorDisplay(meta, state.classError, {
    hasMask, classesPresent: classesInScene(),
  });
  const display = state.errorDisplay;
  el('err-toggle').disabled = !display.available;
  if (!display.available && state.errorOn) setErrorOverlay(false);
  el('err-note').textContent = display.available ? display.provenance : display.reason;
  renderErrorLegend();
  renderSceneErrorCaveat();
  updateClassContext();
}

/**
 * Draw the legend: one row per class in this scene, with its own figure.
 *
 * The legend is per class rather than a continuous bar because the quantity
 * is per class: there is no measured value between "road" and "tree".
 *
 * @returns {void}
 */
function renderErrorLegend() {
  const host = el('err-legend');
  const display = state.errorDisplay;
  if (!display || !display.available || !state.errorOn) {
    host.hidden = true;
    host.innerHTML = '';
    return;
  }
  const rows = display.entries.map((entry) => {
    const tinted = Boolean(entry.colour);
    const swatch = tinted ? `rgb(${entry.colour.join(',')})` : 'transparent';
    const value = tinted
      ? `<b>${entry.rmse.toFixed(2)} m</b>`
      : '<span class="idx">not enough validation data — left untinted</span>';
    const text = tinted ? `${entry.rmse.toFixed(2)} m`
      : 'not enough validation data (left untinted)';
    return `<div class="err-row" data-label="${entry.name}" data-value="${text}"
      data-colour="${tinted ? entry.colour.join(',') : ''}">
        <span class="err-swatch" style="background:${swatch}"></span>
        <span>${entry.name}</span><span class="err-value">${value}</span>
      </div>`;
  }).join('');
  host.hidden = false;
  // The provenance line is already above the legend, on the control itself.
  host.innerHTML = `<div class="err-title">Typical error by land cover</div>${rows}`
    + display.caveats.map((c) => `<div class="idx err-caveat">${c}</div>`).join('');
}

/**
 * State the two things a scene-level RMSE cannot tell you.
 *
 * Shown beside the scene's accuracy figure, in the measured file's own words.
 *
 * @returns {void}
 */
function renderSceneErrorCaveat() {
  const box = el('scene-error-caveat');
  const parts = sceneCaveats(state.classError, state.data ? state.data.meta : null);
  // Shown only when the figure it qualifies is on screen: the accuracy note
  // appears with a measuring tool, and a caveat with nothing to qualify reads
  // as a warning about the scene itself.
  const show = Boolean(state.accuracyNote) && state.tool !== 'off' && parts.length > 0;
  box.hidden = !show;
  box.textContent = show ? parts.join(' ') : '';
}

/**
 * Build the tint texture: one texel per raster pixel, coloured by class.
 *
 * @returns {THREE.DataTexture|null} The texture, or null without a mask.
 */
function buildErrorTexture() {
  const display = state.errorDisplay;
  const mask = state.data && state.data.classMask;
  if (!display || !display.available || !mask) return null;
  const { width, height } = state.data.meta;
  // Only classes with a measured figure are tinted; a withheld class is left
  // showing the photograph, which the legend says in words.
  const colours = new Map(display.entries
    .filter((e) => e.colour).map((e) => [e.id, e.colour]));
  const pixels = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row += 1) {
    // The photo texture is uploaded flipped (the loader's default), so the
    // tint has to be written bottom-up to land on the same ground.
    const src = (height - 1 - row) * width;
    const dst = row * width;
    for (let col = 0; col < width; col += 1) {
      const colour = colours.get(mask[src + col]);
      const o = (dst + col) * 4;
      if (!colour) continue;                 // unlabeled: left fully transparent
      pixels[o] = colour[0];
      pixels[o + 1] = colour[1];
      pixels[o + 2] = colour[2];
      pixels[o + 3] = 255;
    }
  }
  const texture = new THREE.DataTexture(pixels, width, height, THREE.RGBAFormat);
  // Nearest: a class boundary is a boundary, not a gradient, and interpolating
  // between two classes' colours would invent an error value between them.
  texture.magFilter = THREE.NearestFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Add or remove the tinted skin over the terrain.
 *
 * The overlay is a second mesh sharing the terrain's own geometry buffer, so
 * it costs no extra vertices and cannot drift out of alignment with the
 * surface. Nothing about the terrain mesh, its material or its geometry is
 * touched, which is what makes turning the overlay off restore the original
 * view exactly rather than approximately.
 *
 * @returns {void}
 */
function refreshErrorOverlay() {
  if (state.errorOverlay) {
    state.scene.remove(state.errorOverlay);
    for (const material of [state.errorOverlay.material].flat()) {
      if (material.map) material.map.dispose();
      material.dispose();
    }
    state.errorOverlay = null;
  }
  if (!state.errorOn || !state.mesh) return;
  const texture = buildErrorTexture();
  if (!texture) return;

  const skin = new THREE.MeshBasicMaterial({
    map: texture, transparent: true, opacity: ERROR_TINT_OPACITY,
    depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1,
    polygonOffsetUnits: -1, side: THREE.FrontSide,
  });
  // Walls carry the terrain's UVs only incidentally; tinting them would sample
  // the mask at whatever those happen to be. They are left alone, and the
  // group split the terrain mesh already uses makes that a one-line choice.
  const hidden = new THREE.MeshBasicMaterial({ visible: false });
  const groups = state.mesh.geometry.groups.length;
  const overlay = new THREE.Mesh(state.mesh.geometry,
    groups > 1 ? [skin, hidden] : skin);
  overlay.frustumCulled = false;
  overlay.renderOrder = 2;
  overlay.castShadow = false;
  overlay.receiveShadow = false;
  state.errorOverlay = overlay;
  state.scene.add(overlay);
}

/**
 * Turn the expected-error overlay on or off.
 *
 * @param {boolean} on Whether to show it.
 * @returns {void}
 */
function setErrorOverlay(on) {
  state.errorOn = on && Boolean(state.errorDisplay && state.errorDisplay.available);
  if (state.errorOn && state.slopeOn) setSlopeOverlay(false);
  el('err-toggle').setAttribute('aria-pressed', String(state.errorOn));
  el('err-toggle').textContent = state.errorOn
    ? 'Hide expected error' : 'Show expected error';
  refreshErrorOverlay();
  renderErrorLegend();
}

/**
 * Say what land cover a measured point sits on, and what that class's
 * measured error is.
 *
 * This is context for a number the user just took, never a correction to it:
 * the measurement itself is unchanged, and the figure quoted here is a
 * whole-scene average for that class elsewhere.
 *
 * @returns {void}
 */
function updateClassContext() {
  const box = el('class-context');
  const display = state.errorDisplay;
  const mask = state.data && state.data.classMask;
  const last = [...state.measurements].reverse().find((m) => m.tool === 'height');
  const cell = state.pending || (last ? last.b : null);
  if (!display || !display.available || !mask || !cell) {
    box.hidden = true;
    box.innerHTML = '';
    return;
  }
  const { width } = state.data.meta;
  const id = mask[cell.row * width + cell.col];
  const context = measurementContext(display, id);
  box.hidden = false;
  box.innerHTML = `Land cover at this point: <b>${context.name}</b>.`
    + (context.lines.length ? `<br>${context.lines.join('<br>')}` : '');
}

/**
 * Show slope and aspect for the point the user last measured at.
 *
 * Separate from the land-cover context because it is available on scenes
 * that have no mask, and unavailable on scenes that have one but no metres.
 *
 * @returns {void}
 */
function updateSlopeContext() {
  const box = el('slope-context');
  const last = [...state.measurements].reverse().find((m) => m.tool === 'height');
  const cell = state.pending || (last ? last.b : null);
  const lines = cell ? slopeContext(cell) : [];
  box.hidden = lines.length === 0;
  box.innerHTML = lines.length
    ? `${lines.join('<br>')}<br><span class="idx">${slopeCaveat()}</span>` : '';
}

/**
 * How strongly the slope tint covers the photograph.
 *
 * A little lighter than the error overlay's: slope covers every pixel of a
 * scene rather than a few classes of it, so the same opacity would bury the
 * imagery entirely.
 */
const SLOPE_TINT_OPACITY = 0.46;

/**
 * Cells per sample when building the slope field.
 *
 * One: every cell, so the colour painted on a pixel and the angle printed
 * when that pixel is clicked are the same number rather than one sampled a
 * cell away. Subsampling by two was four times faster and put the two up to
 * 1.6 degrees apart, which is a discrepancy a viewer can see and cannot
 * explain.
 *
 * Affordable because it is built lazily: 73 ms for a 1024 scene and 400 ms
 * for a 2500 one, paid the first time the overlay is switched on or a point
 * is measured, not on every scene load.
 */
const SLOPE_SAMPLE_STEP = 1;

/**
 * Recompute what the slope control may offer for the loaded scene.
 *
 * The smoothed copy is built once per scene rather than per toggle: it is
 * the expensive part, and both the overlay and the click readout need it.
 *
 * @returns {void}
 */
function refreshSlope() {
  state.slopeSmoothed = null;
  state.slopeInfo = null;
  const meta = state.data ? state.data.meta : null;
  const verdict = slopeAvailability(meta);
  state.slopeAvailable = verdict.available;
  el('slope-toggle').disabled = !verdict.available;
  el('slope-controls').hidden = true;
  if (!verdict.available) {
    if (state.slopeOn) setSlopeOverlay(false);
    el('slope-note').textContent = verdict.reason;
    renderSlopeLegend();
    return;
  }
  el('slope-note').textContent = `Slope of the reconstructed surface, computed `
    + `over ${SMOOTHING_M} m of ground. ${slopeCaveat()}`;
  renderSlopeLegend();
}

/**
 * Build the smoothed grid and the slope field, once per scene.
 *
 * Lazy because it costs a few hundred milliseconds on a large scene and most
 * demos never open the slope map; scene load stays as quick as it was.
 *
 * @returns {boolean} Whether a field is available.
 */
function ensureSlopeField() {
  if (state.slopeInfo) return true;
  if (!state.slopeAvailable || !state.data) return false;
  const meta = state.data.meta;
  // A copy. The stored heights are what every measurement and export reads.
  state.slopeSmoothed = smoothHeights(state.data.heights, meta);
  state.slopeInfo = slopeField(state.slopeSmoothed, meta, SLOPE_SAMPLE_STEP);
  return true;
}

/**
 * Draw the slope legend, dimming the classes the threshold excludes.
 *
 * @returns {void}
 */
function renderSlopeLegend() {
  const host = el('slope-legend');
  if (!state.slopeOn || !state.slopeInfo) {
    host.hidden = true;
    host.innerHTML = '';
    return;
  }
  const rows = slopeLegend(state.slopeThreshold).map((row) => {
    const swatch = `rgb(${row.colour.join(',')})`;
    return `<div class="err-row${row.dimmed ? ' dim' : ''}" data-label="${row.label}"
      data-value="" data-colour="${row.colour.join(',')}">
        <span class="err-swatch" style="background:${swatch}"></span>
        <span>${row.label}</span></div>`;
  }).join('');
  const recorded = correlationNote(state.data ? state.data.meta : null);
  host.hidden = false;
  host.innerHTML = '<div class="err-title">Slope of the surface</div>'
    + rows + `<div class="idx err-caveat">${slopeCaveat()}</div>`
    + (recorded ? `<div class="idx err-caveat">${recorded}</div>` : '');
}

/**
 * Build the slope tint texture at the current threshold.
 *
 * @returns {THREE.DataTexture|null} The texture, or null when unavailable.
 */
function buildSlopeTexture() {
  if (!state.slopeInfo) return null;
  const { width, height } = state.data.meta;
  const classes = state.slopeInfo.classes;
  const degrees = state.slopeInfo.degrees;
  const pixels = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row += 1) {
    // Written bottom-up: the photo texture is uploaded flipped, so the tint
    // has to land on the same ground. Same convention as the error overlay.
    const src = (height - 1 - row) * width;
    const dst = row * width;
    for (let col = 0; col < width; col += 1) {
      const klass = classes[src + col];
      if (klass < 0) continue;                 // no slope here: leave the photo
      const colour = SLOPE_RAMP[klass];
      const o = (dst + col) * 4;
      pixels[o] = colour[0];
      pixels[o + 1] = colour[1];
      pixels[o + 2] = colour[2];
      pixels[o + 3] = degrees[src + col] >= state.slopeThreshold
        ? HIGHLIGHT_ALPHA : DIMMED_ALPHA;
    }
  }
  const texture = new THREE.DataTexture(pixels, width, height, THREE.RGBAFormat);
  texture.magFilter = THREE.NearestFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Add or remove the slope skin over the terrain.
 *
 * Shares the terrain's geometry buffer, exactly as the error overlay does, so
 * it costs no vertices, cannot drift out of alignment, and leaves the terrain
 * mesh and its material untouched.
 *
 * @returns {void}
 */
function refreshSlopeOverlay() {
  if (state.slopeOverlay) {
    state.scene.remove(state.slopeOverlay);
    for (const material of [state.slopeOverlay.material].flat()) {
      if (material.map) material.map.dispose();
      material.dispose();
    }
    state.slopeOverlay = null;
  }
  if (!state.slopeOn || !state.mesh) return;
  const texture = buildSlopeTexture();
  if (!texture) return;

  const skin = new THREE.MeshBasicMaterial({
    map: texture, transparent: true, opacity: SLOPE_TINT_OPACITY,
    depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1,
    polygonOffsetUnits: -1, side: THREE.FrontSide,
  });
  // Walls are extruded geometry, not ground: their UVs address the roof's
  // texture, so tinting them would paint a wall with the slope of whatever
  // is above it. Slope is a property of the height grid only.
  const hidden = new THREE.MeshBasicMaterial({ visible: false });
  const groups = state.mesh.geometry.groups.length;
  const overlay = new THREE.Mesh(state.mesh.geometry,
    groups > 1 ? [skin, hidden] : skin);
  overlay.frustumCulled = false;
  overlay.renderOrder = 2;
  overlay.castShadow = false;
  overlay.receiveShadow = false;
  state.slopeOverlay = overlay;
  state.scene.add(overlay);
}

/**
 * Turn the slope overlay on or off.
 *
 * The two overlays are mutually exclusive: both tint the same surface, and
 * two tints at once is a colour that means nothing.
 *
 * @param {boolean} on Whether to show it.
 * @returns {void}
 */
function setSlopeOverlay(on) {
  state.slopeOn = on && ensureSlopeField();
  if (state.slopeOn && state.errorOn) setErrorOverlay(false);
  el('slope-toggle').setAttribute('aria-pressed', String(state.slopeOn));
  el('slope-toggle').textContent = state.slopeOn ? 'Hide slope' : 'Show slope';
  el('slope-controls').hidden = !state.slopeOn;
  refreshSlopeOverlay();
  renderSlopeLegend();
}

/**
 * Slope and aspect at a measured point, in the words the scene allows.
 *
 * @param {{col: number, row: number}} cell Raster cell.
 * @returns {string[]} Lines to show, empty when the scene has no slope.
 */
function slopeContext(cell) {
  if (!ensureSlopeField()) return [];
  const meta = state.data.meta;
  const g = slopeAt(state.slopeSmoothed, meta, cell);
  if (!Number.isFinite(g.degrees)) return [];
  const aspect = describeAspect(g.aspectDegrees, meta);
  return [
    `Slope here: <b>${g.degrees.toFixed(1)}°</b> (${g.percent.toFixed(0)}% grade), `
    + `over ${SMOOTHING_M} m of ground.`,
    `Faces <b>${aspect.text}</b>.`,
  ];
}

/** Recording defaults. All three are overridable from the console for a
 *  different cut; they are not exposed in the panel because a judge does not
 *  need a codec dialogue mid-demo. */
const RECORDING = { width: 1920, height: 1080, fps: 30, seconds: 36 };

/**
 * Milliseconds to let the encoder drain before stopping it.
 *
 * Six frame intervals. The capture acknowledgement proves a frame left the
 * track, not that the encoder has taken it, and stopping immediately after
 * the last one cost that frame on roughly one run in three.
 */
const ENCODER_DRAIN_MS = 200;

/**
 * Record the flythrough to a WebM file.
 *
 * **Frame-stepped, not real-time.** The flight is advanced by exactly
 * `1 / fps` per frame and one frame is pushed to the encoder per step via
 * `captureStream(0)` and `requestFrame()`, so every pose on the path lands in
 * the file exactly once. Real-time capture lets the encoder sample whenever it
 * likes, which drops frames on a loaded machine and stutters through exactly
 * the thing we want to show off. Capture timestamps still come from the clock,
 * so the loop paces itself to 1/fps; a machine that cannot keep up stretches
 * the clip a little rather than dropping anything out of it.
 *
 * The canvas is resized to the recording resolution for the duration and put
 * back afterwards, so the clip is 1080p regardless of the window.
 *
 * @returns {Promise<void>} Resolves once the file has been offered.
 */
async function recordFlight() {
  if (state.recorder || state.flight) return;
  const canvas = state.renderer.domElement;
  const frame = document.createElement('canvas');
  if (typeof frame.captureStream !== 'function'
      || typeof window.MediaRecorder === 'undefined') {
    el('fly-note').textContent = 'This browser cannot record from a canvas '
      + '(captureStream or MediaRecorder is missing). Playback still works.';
    return;
  }

  const { width, height, fps, seconds } = RECORDING;
  const previous = {
    w: window.innerWidth,
    h: window.innerHeight,
    ratio: state.renderer.getPixelRatio(),
  };
  // Pinned to 1: with a retina ratio of 2, setSize(1920, 1080) gives a
  // 3840x2160 backing store and the clip is not the resolution it claims.
  state.renderer.setPixelRatio(1);
  state.renderer.setSize(width, height, false);
  state.camera.aspect = width / height;
  state.camera.updateProjectionMatrix();

  if (!startFlight()) {
    state.renderer.setPixelRatio(previous.ratio);
    state.renderer.setSize(previous.w, previous.h);
    return;
  }

  // Recording goes through a compositing canvas, not straight off the WebGL
  // one: the honesty panels are DOM, so a raw canvas capture would quietly
  // drop every qualification from the clip. See overlayLines().
  frame.width = width;
  frame.height = height;
  const ctx = frame.getContext('2d');
  const caption = overlayLines();
  const legend = overlayLegend();
  const legendHost = state.slopeOn ? 'slope-legend' : 'err-legend';
  const legendTitle = (state.errorOn || state.slopeOn)
    ? (el(legendHost).querySelector('.err-title')?.textContent || '') : '';

  // captureStream(0) means "only the frames I ask for", which is what makes
  // the result independent of how fast this machine renders.
  const stream = frame.captureStream(0);
  const track = stream.getVideoTracks()[0];

  // **Acknowledgement, not a deadline.** A requested frame is captured on the
  // compositor's schedule, and asking for the next one before the last has
  // been delivered lets the two coalesce -- which is how a 2500 px scene
  // produced 941, 1065 and 1019 frames on three runs that each asked for
  // 1081. A clone of the capture track read through MediaStreamTrackProcessor
  // yields exactly one frame per requestFrame(), so awaiting that read is a
  // signal that the frame really left the pipeline. The clone is a second
  // sink on the same source, so reading it does not take frames away from the
  // recorder.
  let ackReader = null;
  let ackTrack = null;
  if (typeof window.MediaStreamTrackProcessor === 'function') {
    try {
      ackTrack = track.clone();
      ackReader = new window.MediaStreamTrackProcessor({ track: ackTrack })
        .readable.getReader();
    } catch (error) {
      console.warn('No per-frame capture acknowledgement; pacing by frame '
        + 'callbacks instead, which can drop a frame under load.', error);
      ackReader = null;
    }
  }
  const mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm']
    .find((m) => window.MediaRecorder.isTypeSupported(m)) || 'video/webm';
  const chunks = [];
  const recorder = new window.MediaRecorder(stream, {
    mimeType: mime, videoBitsPerSecond: 12_000_000,
  });
  recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  state.recorder = recorder;
  updateFlightNote();
  // No timeslice: asking for periodic chunks produced a WebM with no
  // duration in its header (ffprobe reports N/A, and a player gets no
  // scrubber length), and the frame counts were already exact without it.
  recorder.start();

  const total = Math.round(fps * seconds);
  const started = performance.now();
  let complete = false;
  let acknowledged = 0;
  try {
    for (let n = 0; n <= total; n += 1) {
      if (!state.flight || !state.recorder) break;      // Stop or Esc
      applyFlightPose(n / total);
      state.renderer.render(state.scene, state.camera);
      // Copied in the same task as the render: a WebGL drawing buffer is
      // cleared once the task yields, so this cannot be deferred (and does
      // not need preserveDrawingBuffer, which costs throughput).
      ctx.drawImage(canvas, 0, 0, width, height);
      drawOverlay(ctx, width, height, caption);
      drawLegend(ctx, width, height, legend, legendTitle);
      if (typeof track.requestFrame === 'function') track.requestFrame();

      // Wait for this frame to be captured before rendering the next. There
      // is no deadline that can overtake it: when a render misses its slot
      // the recording takes longer in wall clock, and the frame still goes
      // in. Dropping was the old behaviour and it is the one thing a
      // frame-stepped recorder must not do.
      // eslint-disable-next-line no-await-in-loop
      if (await awaitCapture(ackReader)) acknowledged += 1;

      // Then, and only then, hold the remaining time of this frame's slot so
      // a fast machine does not compress 36 s of path into 20 s of video:
      // MediaRecorder stamps each frame with the clock, so spacing is what
      // sets playback speed. This can only ever add delay.
      const due = started + ((n + 1) * 1000) / fps;
      const remaining = due - performance.now();
      if (remaining > 0) {
        // eslint-disable-next-line no-await-in-loop
        await new Promise((resolve) => { setTimeout(resolve, remaining); });
      }
    }
    complete = state.flight !== null && state.recorder !== null;
  } finally {
    const elapsed = (performance.now() - started) / 1000;
    // Let the encoder drain before stopping it. The acknowledgement above
    // says the capture track delivered the frame; the encoder may still be
    // holding it, and stop() flushes only what has reached it. Without this
    // the last frame went missing on about one run in three.
    if (complete) {
      // eslint-disable-next-line no-await-in-loop
      await new Promise((resolve) => { setTimeout(resolve, ENCODER_DRAIN_MS); });
    }
    const finished = await new Promise((resolve) => {
      recorder.onstop = () => resolve(chunks.length
        ? new Blob(chunks, { type: mime }) : null);
      if (recorder.state !== 'inactive') recorder.stop();
      else resolve(chunks.length ? new Blob(chunks, { type: mime }) : null);
    });
    state.lastRecording = {
      requested: total + 1, acknowledged, seconds: (performance.now() - started) / 1000,
    };
    track.stop();
    if (ackReader) {
      try {
        await ackReader.cancel();
      } catch (error) {
        console.warn('Capture acknowledgement reader did not close cleanly.', error);
      }
    }
    if (ackTrack) ackTrack.stop();
    state.recorder = null;
    stopFlight();
    state.renderer.setPixelRatio(previous.ratio);
    state.renderer.setSize(previous.w, previous.h);
    state.camera.aspect = previous.w / previous.h;
    state.camera.updateProjectionMatrix();
    // A cancelled recording is discarded rather than saved short: a surprise
    // five-second download is less useful than a clear "nothing was saved".
    // If the loop could not hold its frame budget, the renderer was the
    // bottleneck and MediaRecorder may have dropped frames on its way into
    // the encoder -- the one stage with no signal to wait on. Say so rather
    // than hand over a clip that is quietly short.
    const overrun = elapsed / seconds;
    if (complete && finished) offerDownload(finished, elapsed, overrun);
    else {
      updateFlightNote();
      el('fly-note').textContent = 'Recording cancelled. No file was saved.';
    }
  }
}

/**
 * Wait until the frame just requested has left the capture pipeline.
 *
 * @param {ReadableStreamDefaultReader|null} reader A reader over a clone of
 *   the capture track, or null when the browser cannot provide one.
 * @returns {Promise<boolean>} True if a frame was acknowledged, false if the
 *   fallback was used.
 */
async function awaitCapture(reader) {
  if (reader) {
    const { value, done } = await reader.read();
    // VideoFrames hold GPU memory until closed, and a recording is a
    // thousand of them.
    if (value) value.close();
    return !done;
  }
  // Fallback for a browser with no MediaStreamTrackProcessor: two animation
  // frames, which lets the compositor run at least once between requests.
  // It is a heuristic, not an acknowledgement, and it can still drop a frame
  // under load -- there is no other signal to wait on.
  await new Promise((resolve) => requestAnimationFrame(() => {
    requestAnimationFrame(resolve);
  }));
  return false;
}

/**
 * Hand the recorded clip to the user.
 *
 * The filename carries the scene and the date, because a folder of
 * `video.webm` files is unusable a week later.
 *
 * @param {Blob} blob The recording.
 * @param {number} elapsed Wall-clock seconds the capture actually took.
 * @param {number} overrun Elapsed time as a multiple of the requested
 *   duration. Above one means the renderer could not hold the frame rate.
 * @returns {void}
 */
function offerDownload(blob, elapsed, overrun = 1) {
  const scene = (el('scene').value || 'scene').replace(/[^a-z0-9_-]+/gi, '-');
  const day = new Date().toISOString().slice(0, 10);
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `depthwizard-${scene}-${day}.webm`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  // Revoked on a timer rather than immediately: Chromium cancels an in-flight
  // download if its blob URL is revoked synchronously after the click.
  setTimeout(() => URL.revokeObjectURL(url), 30_000);
  el('fly-note').textContent = `Saved ${link.download} `
    + `(${RECORDING.width}x${RECORDING.height}, ${RECORDING.fps} fps, `
    + `${elapsed.toFixed(1)} s, ${(blob.size / 1e6).toFixed(1)} MB).`
    + (overrun > 1.05
      ? ` This machine took ${overrun.toFixed(1)}x the requested time to render`
        + ` at ${RECORDING.fps} fps, so the clip runs long and the encoder may`
        + ' have dropped frames. Record at a lower fps or mesh resolution for'
        + ' an exact clip.'
      : '');
}

/**
 * Switch between orbit and first-person navigation.
 *
 * @param {string} mode Either 'orbit' or 'fly'.
 * @returns {void}
 */
function setMode(mode) {
  const entering = mode === 'fly' && state.mode !== 'fly';
  state.mode = mode;
  const flying = mode === 'fly';
  // Only on the transition INTO fly: re-levelling a camera the user has
  // already aimed in first-person would throw their view away.
  if (entering) levelCamera();
  state.orbit.enabled = !flying && state.tool === 'off';
  el('mode-orbit').setAttribute('aria-pressed', String(!flying));
  el('mode-fly').setAttribute('aria-pressed', String(flying));
  el('help-orbit').hidden = flying;
  el('help-fly').hidden = !flying;
  if (!flying && state.fly.isLocked) state.fly.unlock();
}

/**
 * Keep the first-person camera inside the world it is meant to be flying over.
 *
 * Two ways to lose the scene entirely, both reachable in a couple of seconds
 * of held keys: descend through the terrain, where the surface is drawn from
 * the back and the view turns into an unlit mess, or run outward until the
 * tile is a speck. Neither is recoverable in front of an audience without
 * pressing R, so movement is bounded rather than trusted.
 *
 * The floor is read from the SOURCE raster under the camera, the same lookup
 * the measuring tools use, then scaled by the current exaggeration — so it
 * tracks the surface actually being drawn, including at 8x on Madrid.
 *
 * @returns {void}
 */
function clampFlyCamera() {
  const position = state.camera.position;

  // The floor is the terrain directly under the camera, read from the SOURCE
  // raster -- the same lookup the measuring tools use -- so it holds at any
  // mesh resolution. Off the edge of the tile, the scene's own minimum stands
  // in for it.
  let floor = state.data.meta.statistics?.min ?? state.verticalCentre;
  const cell = worldToPixel(position.x, position.z, state.data.meta,
    state.gridWidth, state.gridHeight, state.spacing);
  if (cell.inside) {
    const sample = sampleHeight(state.data.heights, state.data.meta, cell.col, cell.row);
    if (sample.status === MEASURE_OK) floor = sample.height;
  }

  const bounded = clampFlyPosition(position, {
    extent: meshExtent(),
    floor: floor * state.exaggeration,
    centre: state.verticalCentre * state.exaggeration,
  });
  position.set(bounded.x, bounded.y, bounded.z);
}

/**
 * Advance first-person movement for one frame.
 *
 * @param {number} dt Seconds since the previous frame.
 * @returns {void}
 */
function stepFly(dt) {
  if (!state.fly.isLocked) return;
  const extent = meshExtent();
  const base = extent * 0.18;
  const speed = base * (state.keys.has('ControlLeft') || state.keys.has('ControlRight') ? 3.5 : 1);
  const forward = (state.keys.has('KeyW') ? 1 : 0) - (state.keys.has('KeyS') ? 1 : 0);
  const strafe = (state.keys.has('KeyD') ? 1 : 0) - (state.keys.has('KeyA') ? 1 : 0);
  const lift = (state.keys.has('Space') ? 1 : 0)
    - (state.keys.has('ShiftLeft') || state.keys.has('ShiftRight') ? 1 : 0);
  if (forward) state.fly.moveForward(forward * speed * dt);
  if (strafe) state.fly.moveRight(strafe * speed * dt);
  if (lift) state.camera.position.y += lift * speed * dt;
  clampFlyCamera();
}

/**
 * Convert a pointer event to a raster cell on the terrain.
 *
 * Raycasts against the displayed mesh to find WHERE the user clicked, then
 * discards the mesh's Y entirely: the height is read from the source raster.
 * That is what makes a measurement independent of vertical exaggeration and of
 * the display mesh resolution.
 *
 * @param {PointerEvent} event The click.
 * @returns {{col: number, row: number}|null} Raster cell, or null if off-terrain.
 */
function pickCell(event) {
  if (!state.mesh) return null;
  const rect = state.renderer.domElement.getBoundingClientRect();
  state.pointer.set(
    ((event.clientX - rect.left) / rect.width) * 2 - 1,
    -((event.clientY - rect.top) / rect.height) * 2 + 1,
  );
  state.raycaster.setFromCamera(state.pointer, state.camera);
  const hit = state.raycaster.intersectObject(state.mesh, false)[0];
  if (!hit) return null;
  const cell = worldToPixel(hit.point.x, hit.point.z, state.data.meta,
    state.gridWidth, state.gridHeight, state.spacing);
  return cell.inside ? { col: cell.col, row: cell.row } : null;
}

/**
 * World position of a raster cell, at its exaggerated display height.
 *
 * Markers must sit on the surface the user can see, so this one DOES apply
 * exaggeration — unlike the measurement itself.
 *
 * @param {{col: number, row: number}} cell Raster cell.
 * @returns {THREE.Vector3} World position.
 */
function cellToWorld(cell) {
  const { meta } = state.data;
  const halfX = ((state.gridWidth - 1) * state.spacing) / 2;
  const halfZ = ((state.gridHeight - 1) * state.spacing) / 2;
  const sample = sampleHeight(state.data.heights, meta, cell.col, cell.row);
  return new THREE.Vector3(
    (cell.col / (meta.width - 1)) * (state.gridWidth - 1) * state.spacing - halfX,
    (sample.height ?? 0) * state.exaggeration,
    (cell.row / (meta.height - 1)) * (state.gridHeight - 1) * state.spacing - halfZ,
  );
}

/**
 * Handle a click while a measurement tool is active.
 *
 * @param {PointerEvent} event The click.
 * @returns {void}
 */
function onMeasureClick(event) {
  // A flight owns the camera; a click during one would log a measurement
  // against a viewpoint the user is not steering.
  if (state.flight) return;
  // Pointer lock ends on Esc, and the hint then says to click the scene to
  // resume. It used to say so without anything listening: the only handler on
  // the canvas was this one, which returns immediately when no measuring tool
  // is active, so the click did nothing at all.
  //
  // Resuming must NOT depend on the measuring tool being off. Measure, then
  // fly, then press Esc -- the order the demo actually runs in -- and the tool
  // is still armed, so a click used to take a measurement instead of giving
  // the mouse back. That left the scene frozen: no pointer lock, and no orbit
  // either, because orbit stays disabled while a tool is armed. The hint said
  // to click, clicking silently logged phantom measurements, and the only way
  // out was a control the hint never mentioned.
  if (state.mode === 'fly' && !state.fly.isLocked) {
    state.fly.lock();
    return;
  }
  // A click with the mouse captured is a look, not a measurement: the pointer
  // is frozen, so its coordinates address wherever the cursor was when lock
  // began, not what is under the crosshair now.
  if (state.fly.isLocked) return;
  if (state.tool === 'off') return;
  const cell = pickCell(event);
  if (!cell) {
    // The ray missed the surface. With the default hole policy, triangles over
    // no-data are not drawn at all, so a click into a gap lands on nothing.
    // Saying so is required: silently ignoring the click looks like the tool
    // is broken, and is not the "refuse or warn" the data honesty rules ask
    // for.
    showPickRefusal();
    return;
  }
  if (!state.pending) {
    state.pending = cell;
    drawMarkers();
    updateReadout();
    updateClassContext();
    updateSlopeContext();
    return;
  }
  const meta = state.data.meta;
  const result = state.tool === 'height'
    ? measureHeight(state.pending, cell, state.data.heights, meta)
    : measureSlope(state.pending, cell, state.data.heights, meta);
  state.measurements.push({ tool: state.tool, a: state.pending, b: cell, result });
  state.pending = null;
  drawMarkers();
  renderMeasurements();
  updateReadout();
  updateClassContext();
  updateSlopeContext();
}

/**
 * Tell the user a click could not be turned into a measurement point.
 *
 * @returns {void}
 */
function showPickRefusal() {
  const box = el('measure-readout');
  box.hidden = false;
  box.classList.add('warn');
  box.innerHTML = '<b>No surface there.</b><br>'
    + '<span class="idx">That point has no elevation data, so it is drawn as a '
    + 'hole. Nothing is measured across a gap — pick a point on the terrain.</span>';
  clearTimeout(state.refusalTimer);
  state.refusalTimer = setTimeout(() => {
    box.classList.remove('warn');
    updateReadout();
  }, 4000);
}

/**
 * Redraw the 3D markers and connecting lines for every measurement.
 *
 * @returns {void}
 */
function drawMarkers() {
  if (state.markerGroup) {
    state.scene.remove(state.markerGroup);
    state.markerGroup.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose();
    });
  }
  const group = new THREE.Group();
  const extent = meshExtent();
  const radius = Math.max(extent * 0.004, 0.5);

  const addPoint = (cell, colour) => {
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(radius, 12, 12),
      new THREE.MeshBasicMaterial({ color: colour, depthTest: false }));
    dot.position.copy(cellToWorld(cell));
    dot.renderOrder = 10;
    group.add(dot);
  };

  for (const m of state.measurements) {
    const ok = m.result.status === MEASURE_OK;
    const colour = ok ? 0x5ac8fa : 0xffb020;
    addPoint(m.a, colour);
    addPoint(m.b, colour);
    const from = cellToWorld(m.a);
    const to = cellToWorld(m.b);
    // A vertical leg from the base up to the top's height makes the quantity
    // being reported visible: it is the height difference, not the slant.
    const corner = new THREE.Vector3(from.x, to.y, from.z);
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([from, corner, to]),
      new THREE.LineBasicMaterial({ color: colour, depthTest: false }));
    line.renderOrder = 10;
    group.add(line);
  }
  if (state.pending) addPoint(state.pending, 0x3ddc97);

  state.markerGroup = group;
  state.scene.add(group);
}

/**
 * Position the floating labels over their measurements.
 *
 * @returns {void}
 */
function updateLabels() {
  const host = el('labels');
  const needed = state.measurements.length;
  while (host.children.length < needed) {
    const div = document.createElement('div');
    div.className = 'm-label';
    // Two elements rather than one string. "1. 3.46 m" read as two numbers at
    // a glance -- the serial number sat in the same size, weight and colour as
    // the measurement, so nothing said which of the two was the answer. The
    // index now sits in its own small dim badge and the value carries the
    // label's full weight, so there is one number in the reading position.
    // Built once here rather than per frame: this runs inside the render loop.
    div.append(Object.assign(document.createElement('span'), { className: 'm-idx' }),
               Object.assign(document.createElement('span'), { className: 'm-val' }));
    host.appendChild(div);
  }
  while (host.children.length > needed) host.lastChild.remove();

  const meta = state.data.meta;
  // The badge only earns its place once there is something to tell apart. With
  // a single measurement on screen there is nothing to match against the side
  // panel, so the label is just the value.
  const numbered = needed > 1;
  state.measurements.forEach((m, index) => {
    const label = host.children[index];
    const mid = cellToWorld(m.a).lerp(cellToWorld(m.b), 0.5);
    const projected = mid.clone().project(state.camera);
    const visible = projected.z < 1;
    label.style.display = visible ? 'flex' : 'none';
    if (!visible) return;
    label.style.left = `${(projected.x * 0.5 + 0.5) * window.innerWidth}px`;
    label.style.top = `${(-projected.y * 0.5 + 0.5) * window.innerHeight}px`;
    label.className = `m-label${m.result.status === MEASURE_OK ? '' : ' warn'}`;
    const [badge, value] = label.children;
    badge.hidden = !numbered;
    badge.textContent = numbered ? String(index + 1) : '';
    // summarise() is unchanged, so the unit stays welded to the number it
    // belongs to -- "3.46 m" on a metric scene, "3.46 rel" on a relative one,
    // never a bare figure.
    value.textContent = summarise(m, meta);
  });
}

/**
 * One-line text for a measurement, or the reason it was refused.
 *
 * @param {object} m Measurement record.
 * @param {object} meta Scene metadata.
 * @returns {string} Display text.
 */
function summarise(m, meta) {
  const { result } = m;
  if (result.status === 'no_data') return 'no data at this point';
  if (result.status === 'out_of_bounds') return 'outside the raster';
  if (result.status === 'zero_run') return 'pick two different points';
  if (m.tool === 'height') return formatMeasurement(result.rise, meta);
  if (!result.pixelSizeKnown) {
    return result.unavailable === 'relative_heights'
      ? 'slope needs metric heights'
      : 'slope needs pixel size';
  }
  return `${result.degrees.toFixed(1)}° · ${result.percent.toFixed(0)}%`;
}

/**
 * Rebuild the measurement list in the side panel.
 *
 * Measurements persist and accumulate so several structures can be compared in
 * one session, which is the usual reason to measure anything at all.
 *
 * @returns {void}
 */
function renderMeasurements() {
  const host = el('measure-list');
  const meta = state.data.meta;
  host.innerHTML = state.measurements.map((m, i) => {
    const ok = m.result.status === MEASURE_OK;
    const detail = m.tool === 'height' && ok
      ? `base ${formatMeasurement(m.result.base, meta)} → top ${formatMeasurement(m.result.top, meta)}`
      : (m.tool === 'slope' && ok && m.result.pixelSizeKnown
        ? `rise ${formatMeasurement(m.result.rise, meta)} over ${m.result.run.toFixed(1)} m`
        : '');
    return `<div class="m-item${ok ? '' : ' warn'}">
        <span class="idx">${i + 1}. ${m.tool}</span>
        <span><b>${summarise(m, meta)}</b><br><span class="idx">${detail}</span></span>
      </div>`;
  }).join('');
  el('measure-clear').hidden = state.measurements.length === 0;
}

/**
 * Update the live single-point readout for the pending click.
 *
 * @returns {void}
 */
function updateReadout() {
  const box = el('measure-readout');
  box.classList.remove('warn');
  if (state.tool === 'off' || !state.pending) {
    box.hidden = state.tool === 'off';
    if (state.tool !== 'off') {
      box.innerHTML = '<span class="idx">'
        + (state.tool === 'height'
          ? 'Click the first point (the base).'
          : 'Click the first point.') + '</span>';
    }
    return;
  }
  const meta = state.data.meta;
  const point = sampleHeight(state.data.heights, meta, state.pending.col, state.pending.row);
  const gradient = localGradient(state.pending, state.data.heights, meta);
  box.hidden = false;
  box.innerHTML = `<b>First point set.</b><br>
    height here: <b>${formatMeasurement(point.height, meta)}</b><br>
    ${gradient.status === MEASURE_OK && gradient.pixelSizeKnown
      ? `local gradient: <b>${gradient.degrees.toFixed(1)}°</b><br>` : ''}
    <span class="idx">Now click the ${state.tool === 'height' ? 'top' : 'second'} point.</span>`;
}

/**
 * Switch measurement tool.
 *
 * @param {string} tool One of 'off', 'height', 'slope'.
 * @returns {void}
 */
function setTool(tool) {
  state.tool = tool;
  state.pending = null;
  for (const name of ['off', 'height', 'slope']) {
    el(`tool-${name}`).setAttribute('aria-pressed', String(name === tool));
  }
  el('help-measure').hidden = tool === 'off';
  const meta = state.data?.meta;
  el('tool-hint').textContent = tool === 'off'
    ? 'Pick a tool, then click two points on the terrain.'
    : (tool === 'height'
      ? 'Click the base of a structure, then its top.'
      : 'Click two points to measure the grade between them.');
  if (tool === 'slope' && meta) {
    const missing = slopeUnavailableReason(meta);
    if (missing === 'no_pixel_size') {
      el('tool-hint').textContent = 'Slope needs the ground sample distance, which this '
        + 'scene does not carry. Export it with --pixel-size to enable slope.';
    } else if (missing === 'relative_heights') {
      // Both legs of the angle have to be in the same unit. This scene has a
      // real horizontal metre and an arbitrary vertical one.
      el('tool-hint').textContent = 'Slope needs metric heights. This scene is relative '
        + 'depth, so an angle between its values and a real distance has no meaning. '
        + 'Height differences are still shown, in relative units.';
    }
  }
  state.orbit.enabled = tool === 'off' && state.mode === 'orbit';
  showAccuracyNote();
  drawMarkers();
  updateReadout();
}

/**
 * What a slope reading may be claimed to mean.
 *
 * Slope accuracy has never been measured against reference data, so saying
 * nothing would leave it as the one number on screen with no stated
 * uncertainty beside it. It is worse than the height error rather than better:
 * a slope is a difference of two heights divided by a horizontal distance, so
 * it carries both heights' error and a short baseline divides it by a small
 * number. Shown only while the slope tool is armed, alongside the scene's
 * height accuracy rather than in place of it.
 */
const SLOPE_UNVALIDATED = '<b>Slope accuracy is unvalidated</b> — it has never '
  + 'been measured against reference data. A slope is a difference of two '
  + 'heights over a horizontal distance, so it carries the error of both and '
  + 'divides it by that distance: over a short baseline that makes the error '
  + 'larger, not smaller.';

/**
 * Show the accuracy note only while a measurement tool is active.
 *
 * The note is about what a *measurement* can be trusted to mean, so it belongs
 * with the measuring. Pinned open it was the loudest thing on the panel before
 * the user had done anything, which made a scene with 1.5 m error read like a
 * warning rather than a good result.
 *
 * @returns {void}
 */
function showAccuracyNote() {
  const note = el('accuracy-note');
  const slope = state.tool === 'slope' ? SLOPE_UNVALIDATED : '';
  if ((!state.accuracyNote && !slope) || state.tool === 'off') {
    note.hidden = true;
    renderSceneErrorCaveat();
    return;
  }
  note.hidden = false;
  note.innerHTML = [state.accuracyNote, slope].filter(Boolean).join('<br><br>');
  renderSceneErrorCaveat();
}

/** Render loop. @returns {void} */
function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  const dt = Math.min((now - state.lastFrame) / 1000, 0.1);
  state.lastFrame = now;

  state.fpsAccum.push(dt);
  if (state.fpsAccum.length > 45) state.fpsAccum.shift();
  const mean = state.fpsAccum.reduce((a, b) => a + b, 0) / state.fpsAccum.length;
  el('fps').textContent = mean > 0 ? (1 / mean).toFixed(0) : '--';

  // While recording, the recorder owns both the pose and the render: it steps
  // in fixed increments so the clip is 30 fps whatever this machine manages.
  if (state.recorder) return;
  if (state.flight) stepFlight(dt);
  else if (state.mode === 'fly') stepFly(dt);
  else if (state.orbit.enabled) state.orbit.update();

  if (state.measurements.length) updateLabels();
  state.environment?.stepFogBlend(dt);
  state.renderer.render(state.scene, state.camera);
}

/**
 * Add an option for a scene the index does not list, and select it.
 *
 * @param {HTMLSelectElement} picker The scene picker.
 * @param {string} dir Scene directory name.
 * @returns {void}
 */
function listUnindexedScene(picker, dir) {
  const option = document.createElement('option');
  option.value = dir;
  option.textContent = `${dir} (this upload)`;
  // Before the optgroups, so a freshly generated scene is the first thing in
  // the list rather than buried under the prepared set.
  picker.insertBefore(option, picker.firstChild);
  picker.value = dir;
}

/**
 * Populate the scene picker from scenes/index.json.
 *
 * @returns {Promise<string>} The directory of the scene to load first.
 */
async function populateScenes() {
  const picker = el('scene');
  try {
    // `no-store`, as the platform page already uses for this same file. The
    // index gains an entry on every upload, and a cached copy is a copy that
    // does not know about the scene the user just made -- which used to mean
    // the viewer quietly showed them the first prepared scene instead.
    const response = await fetch('./scenes/index.json', { cache: 'no-store' });
    if (response.ok) {
      const { scenes } = await response.json();
      // Prepared scenes are grouped away from whatever this server has
      // generated since it started, so a session's worth of uploads cannot
      // bury the curated set in the middle of the list. An index with no
      // `curated` flag anywhere predates it; those stay one flat list.
      const flagged = scenes.some((entry) => entry.curated);
      const groups = flagged
        ? [['Prepared scenes', scenes.filter((e) => e.curated)],
           ['Generated on this server', scenes.filter((e) => !e.curated)]]
        : [[null, scenes]];
      for (const [label, entries] of groups) {
        if (!entries.length) continue;
        const parent = label
          ? picker.appendChild(Object.assign(
            document.createElement('optgroup'), { label }))
          : picker;
        for (const entry of entries) {
          const option = document.createElement('option');
          option.value = entry.dir;
          option.textContent = `${entry.name} (${entry.units})`;
          parent.appendChild(option);
        }
      }
      // An explicitly requested scene is honoured even when the index does not
      // list it. Substituting a different one is the worst failure this viewer
      // has: the terrain, the heights and the units on screen all belong to
      // some other place, and nothing says so -- it reads as a correct result
      // for the image the user just uploaded. If the scene genuinely cannot be
      // loaded, loadScene throws and the error overlay says why, which is the
      // honest outcome. A scene can be missing from the index because the file
      // was served from cache, because it was read mid-rewrite, or because the
      // job that made it never wrote its metadata.
      const requested = new URLSearchParams(location.search).get('scene');
      if (requested) {
        if (scenes.some((entry) => entry.dir === requested)) picker.value = requested;
        else listUnindexedScene(picker, requested);
        return requested;
      }
      return picker.value || scenes[0]?.dir;
    }
  } catch { /* fall through to the URL parameter */ }
  // No index (a scene generated on the fly by the platform, say). Listing the
  // requested scene keeps the picker meaningful instead of blank-and-broken.
  const requested = new URLSearchParams(location.search).get('scene');
  if (requested) listUnindexedScene(picker, requested);
  return requested || '';
}

/**
 * Load a scene and (re)build everything that depends on it.
 *
 * @param {string} dir Scene directory name under scenes/.
 * @returns {Promise<void>} Resolves once the scene is on screen.
 */
async function loadAndShow(dir) {
  // Cancel any flight before the data under it changes: its path was planned
  // from the outgoing scene's height grid, and the clearance guarantee does
  // not transfer.
  stopFlight();
  el('loading').hidden = false;
  el('error').textContent = '';
  const data = await loadScene(`./scenes/${dir}`);
  state.data = data;

  state.texture = await new THREE.TextureLoader().loadAsync(data.textureUrl);
  // Nearest-neighbour magnification keeps the photo pixel grid aligned with
  // the mesh vertex grid; bilinear magnification would blur the exact
  // correspondence this viewer is meant to demonstrate.
  state.texture.magFilter = THREE.NearestFilter;
  state.texture.minFilter = THREE.LinearMipmapLinearFilter;
  state.texture.generateMipmaps = true;
  state.texture.colorSpace = THREE.SRGBColorSpace;
  state.texture.anisotropy = state.renderer.capabilities.getMaxAnisotropy();

  // Per-scene default exposure, from the photo's own brightness. A single
  // global value cannot serve both dark alpine rock and a bright concrete
  // apron; see exposureForTexture.
  state.exposure = exposureForTexture(state.texture.image);
  state.renderer.toneMappingExposure = state.exposure;
  el('exposure').value = String(state.exposure);
  el('exposure-value').textContent = state.exposure.toFixed(2);

  const { meta } = data;
  const stats = heightStats(data.heights);
  // Absolute-elevation scenes carry a large constant offset; everything that
  // frames the view needs to know where the surface actually is.
  state.verticalCentre = stats.mean ?? 0;
  el('dims').textContent = `${meta.width} × ${meta.height}`;
  el('units').textContent = meta.units_label;
  el('hmin').textContent = formatHeight(stats.min, meta);
  el('hmax').textContent = formatHeight(stats.max, meta);
  const invalid = meta.width * meta.height - stats.validCount;
  el('invalid-count').textContent = invalid
    ? `${invalid.toLocaleString()} px (${(100 * invalid / (meta.width * meta.height)).toFixed(1)}%)`
    : 'none';
  el('relative-note').hidden = Boolean(meta.is_metric);

  // A new scene invalidates every previous measurement. All THREE of these
  // have to be cleared: the list, the HTML labels, and the 3-D markers in the
  // scene graph. Dropping the markers was missed, and because they are drawn
  // with depthTest off and in world coordinates, a measurement taken on a
  // 12 m building stayed floating over the next scene loaded -- visible on
  // any scene whose heights happen to pass through it.
  state.measurements = [];
  state.pending = null;
  el('labels').innerHTML = '';
  renderMeasurements();
  drawMarkers();
  updateReadout();

  // Where the figure came from decides what may be claimed for it, and which
  // source it came from is the scene's to say, not this file's. See
  // accuracy.js -- every word of the note, including the source's name, is
  // derived from accuracy_context there.
  state.accuracyNote = accuracyNote(meta.accuracy_context, Boolean(meta.is_metric));
  showAccuracyNote();
  // "not true scale" only means something when there is a true scale.
  el('exag-note').dataset.metric = String(Boolean(meta.is_metric));

  // Per-scene opening exaggeration. Set before the mesh is built so the scene
  // is drawn once, at the scale it will be shown at, and before the note is
  // written so the displayed value and the caveat agree from the first frame.
  state.defaultExaggeration = defaultExaggeration(
    meta, (stats.max ?? 0) - (stats.min ?? 0));
  state.exaggeration = state.defaultExaggeration;
  el('exag').value = String(state.exaggeration);
  updateExaggerationNote();

  // Walls default ON where the scene has a land-cover mask, and stay off where
  // it has none -- a guard-disabled satellite scene renders exactly as before.
  state.walls = Boolean(state.data.classMask);
  state.wallMode = 'footprint';
  el('walls').value = state.walls ? 'footprint' : 'off';
  el('res').value = String(state.resolution);
  // Availability is decided before the mesh is built, so a scene that cannot
  // offer the overlay never builds one -- and the control says why instead of
  // disappearing.
  initSunControl();
  state.errorOn = false;
  state.slopeOn = false;
  refreshErrorDisplay();
  setErrorOverlay(false);
  refreshSlope();
  setSlopeOverlay(false);
  updateSlopeContext();
  rebuildMesh();
  refreshEnvironment();
  updateSunNote();
  updateWallNote();
  updateMaskNote();
  resetView();
  el('loading').hidden = true;
}

/**
 * Restate the current vertical scale, wherever it was set from.
 *
 * Shared by the slider and by scene loading, which is the point: a scene that
 * opens at its own default must say so in exactly the words a hand-dragged
 * slider would use. An earlier version updated this text only on `input`, so a
 * scene opening above 1.0x would have shown the caveat as hidden and the value
 * as stale -- an exaggerated view presenting itself as true scale.
 *
 * @returns {void}
 */
function updateExaggerationNote() {
  const value = state.exaggeration.toFixed(1);
  el('exag-value').textContent = `${value}×`;
  const exaggerated = Math.abs(state.exaggeration - 1) > 1e-6;
  el('exag-note').hidden = !exaggerated;
  if (!exaggerated) return;
  const metric = el('exag-note').dataset.metric !== 'false';
  // Said only while the scene is still at the default it opened with: it
  // explains a number the user did not choose, and stops being true the
  // moment they move the slider.
  const atDefault = Math.abs(state.exaggeration - state.defaultExaggeration) < 1e-6
    && Math.abs(state.defaultExaggeration - 1) > 1e-6;
  const opened = atDefault
    ? ' This scene <b>opens</b> at that scale because its relief is small next'
      + ' to its width; drag the slider to 1.0× for true scale.'
    : '';
  el('exag-note').innerHTML = (metric
    ? `Exaggerated view — vertical scale is <b>${value}×</b>, `
      + 'not true scale. Heights shown are still true values.'
    : `Vertical scale <b>${value}×</b> of an arbitrary unit. `
      + 'These values are unitless, so no setting is "true scale".') + opened;
}

/** Wire up the DOM controls. @returns {void} */
function bindUI() {
  el('scene').addEventListener('change', (e) => {
    loadAndShow(e.target.value).catch(showError);
  });
  el('fly-play').addEventListener('click', () => startFlight());
  el('fly-stop').addEventListener('click', () => stopFlight());
  el('fly-record').addEventListener('click', () => { recordFlight(); });
  el('mode-orbit').addEventListener('click', () => setMode('orbit'));
  el('mode-fly').addEventListener('click', () => {
    setMode('fly');
    state.fly.lock();
  });
  el('exag').addEventListener('input', (e) => {
    state.exaggeration = parseFloat(e.target.value);
    updateExaggerationNote();
    // Height-ramp shading colours by height, so it must be rebuilt; the
    // textured and wireframe paths only need the vertices moved.
    if (state.shading === 'height') rebuildMesh();
    else applyExaggerationInPlace();
    // Exaggeration changes how tall the geometry is, so the shadow frustum
    // fitted to the old height would clip the top off the new one.
    state.environment?.updateForExaggeration(state.exaggeration);
  });
  el('res').addEventListener('change', (e) => {
    state.resolution = parseInt(e.target.value, 10);
    rebuildMesh();
    refreshEnvironment();
  });
  el('invalid').addEventListener('change', (e) => {
    state.invalidPolicy = e.target.value;
    rebuildMesh();
    refreshEnvironment();
  });
  el('exposure').addEventListener('input', (e) => {
    state.exposure = parseFloat(e.target.value);
    state.renderer.toneMappingExposure = state.exposure;
    el('exposure-value').textContent = state.exposure.toFixed(2);
    // Fog is stored pre-tone-map, so its linear value depends on exposure.
    state.environment?.onExposureChanged();
  });
  el('walls').addEventListener('change', (e) => {
    state.walls = e.target.value !== 'off';
    state.wallMode = e.target.value === 'gradient' ? 'gradient' : 'footprint';
    rebuildMesh();
    refreshEnvironment();
    updateWallNote();
  });
  el('shading').addEventListener('change', (e) => {
    state.shading = e.target.value;
    rebuildMesh();
  });
  el('err-toggle').addEventListener('click', () => setErrorOverlay(!state.errorOn));
  el('sun-date').addEventListener('change', () => sunFromClock(false));
  el('sun-time').addEventListener('input', () => sunFromClock(true));
  el('sun-time').addEventListener('change', () => sunFromClock(false));
  for (const id of ['sun-azimuth', 'sun-elevation']) {
    el(id).addEventListener('input', () => sunFromAngles(true));
    el(id).addEventListener('change', () => sunFromAngles(false));
  }
  el('sun-reset').addEventListener('click', () => resetSun());
  el('slope-toggle').addEventListener('click', () => setSlopeOverlay(!state.slopeOn));
  el('slope-threshold').addEventListener('input', (e) => {
    state.slopeThreshold = Number(e.target.value);
    el('slope-threshold-value').textContent = `${state.slopeThreshold}°`;
    refreshSlopeOverlay();
    renderSlopeLegend();
  });

  for (const tool of ['off', 'height', 'slope']) {
    el(`tool-${tool}`).addEventListener('click', () => setTool(tool));
  }
  el('measure-clear').addEventListener('click', () => {
    state.measurements = [];
    state.pending = null;
    updateClassContext();
    updateSlopeContext();
    el('labels').innerHTML = '';
    drawMarkers();
    renderMeasurements();
    updateReadout();
  });
  state.renderer.domElement.addEventListener('pointerdown', onMeasureClick);

  window.addEventListener('keydown', (e) => {
    state.keys.add(e.code);
    // Esc is the way out and has to be checked before anything that a flight
    // suppresses, or the guard below swallows the only escape hatch.
    if (e.code === 'Escape' && state.flight) {
      stopFlight();
      return;
    }
    // While a flight is playing the camera belongs to it. Reset, the
    // measuring tools and the mode toggle would each grab it mid-shot.
    if (state.flight) return;
    if (e.code === 'KeyR') resetView();
    if (e.code === 'KeyH') setTool(state.tool === 'height' ? 'off' : 'height');
    if (e.code === 'KeyG') setTool(state.tool === 'slope' ? 'off' : 'slope');
    if (e.code === 'Escape' && state.pending) {
      state.pending = null;
      drawMarkers();
      updateReadout();
    }
    if (e.code === 'KeyF') {
      const next = state.mode === 'fly' ? 'orbit' : 'fly';
      setMode(next);
      if (next === 'fly') state.fly.lock();
    }
  });
  window.addEventListener('keyup', (e) => state.keys.delete(e.code));
  window.addEventListener('resize', () => {
    if (state.recorder) return;        // the canvas is sized for the clip
    state.camera.aspect = window.innerWidth / window.innerHeight;
    state.camera.updateProjectionMatrix();
    state.renderer.setSize(window.innerWidth, window.innerHeight);
  });
}

/**
 * Show a load failure instead of an empty black screen.
 *
 * @param {Error} error The failure.
 * @returns {void}
 */
function showError(error) {
  el('loading').hidden = false;
  el('error').textContent = `${error.message}\n\n`
    + 'Serve this directory over HTTP (file:// will not work):\n'
    + '  python -m http.server 8000 --directory src/stage3_render\n'
    + 'then open http://localhost:8000/';
  console.error(error);
}

/** Entry point. @returns {Promise<void>} Resolves once the first scene renders. */
async function main() {
  const canvas = el('view');
  state.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  state.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  state.renderer.setSize(window.innerWidth, window.innerHeight);
  state.renderer.outputColorSpace = THREE.SRGBColorSpace;
  // Filmic tone mapping instead of clipping: a lit sky and a sunlit slope both
  // exceed 1.0 in linear light, and clamping them flattens every highlight to
  // the same white. Exposure is a knob because the right value depends on the
  // scene's own albedo -- snow and desert sand are not the same picture.
  state.renderer.toneMapping = THREE.ACESFilmicToneMapping;
  state.renderer.toneMappingExposure = state.exposure;

  state.scene = new THREE.Scene();
  // Sky, sun, shadows and fog. Purely cosmetic and self-contained; see
  // js/environment.js.
  state.environment = new Environment(state.scene, state.renderer);

  state.camera = new THREE.PerspectiveCamera(
    55, window.innerWidth / window.innerHeight, 0.5, 200000);
  state.orbit = new OrbitControls(state.camera, canvas);
  state.orbit.enableDamping = true;
  state.orbit.dampingFactor = 0.08;
  state.raycaster = new THREE.Raycaster();
  state.pointer = new THREE.Vector2();
  state.fly = new PointerLockControls(state.camera, canvas);
  // The way out has to be on screen while the cursor is captured, not only in
  // the controls list: a trapped pointer is the moment someone panics.
  state.fly.addEventListener('lock', () => {
    el('fly-hint').textContent = 'Flying — press Esc to release the mouse.';
  });
  state.fly.addEventListener('unlock', () => {
    if (state.mode === 'fly') el('fly-hint').textContent = 'Click the scene to resume flying.';
  });

  bindUI();
  // Exposed for the headless harness, which measures FPS and verifies that the
  // texture lines up with the mesh.
  window.__viewer = state;
  window.__THREE__ = THREE;  // harness only
  // Harness only: land a frame at an exact point on the path, so screenshots
  // are reproducible rather than whatever the clock happened to reach.
  window.__flyApply = (t) => { if (state.flight) applyFlightPose(t); };
  // Harness only: the caption a recording would burn in, without recording.
  window.__captionLines = () => overlayLines();
  // Harness only: recompute the point readout after poking state.pending.
  window.__slopeRefresh = () => updateSlopeContext();
  window.__record = (opts) => {
    Object.assign(RECORDING, opts || {});
    return recordFlight();
  };
  // Harness only: rebuild after poking state, so a screenshot run can compare
  // wall settings without driving the UI.
  window.__viewer.__rebuild = () => { rebuildMesh(); refreshEnvironment(); updateWallNote(); };

  // Lazily exposed so the headless harness can verify texture alignment
  // without the viewer paying for it on every load.
  window.__alignmentCheck = async (size, maxShift) => {
    const { runAlignmentCheck } = await import('./alignment-check.js');
    return runAlignmentCheck(state, size, maxShift);
  };

  const dir = await populateScenes();
  if (!dir) throw new Error('No scenes found. Export one with tools/export_for_viewer.py.');
  // Fetched before the first scene so the control is right on the first frame
  // rather than after a flicker. A failure leaves it null, which reads as
  // "no measured results available" rather than as a broken feature.
  await loadClassError();
  await loadAndShow(dir);
  animate();
}

main().catch(showError);
