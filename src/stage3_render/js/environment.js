/**
 * Sky, sun, shadows and fog. Cosmetic only.
 *
 * Nothing in this module reads or writes a measured value. It never touches
 * geometry, heights, the measuring tools or anything the UI reports as a
 * number: it adds lights and a sky box to the scene and sets renderer state.
 * The honesty overlays are DOM elements drawn over the canvas and are not
 * affected by anything here.
 *
 * **Everything is derived from scene extent, never hardcoded.** The scenes this
 * viewer opens span two orders of magnitude -- a 338 m city tile against a
 * 25 km alpine scene -- and a shadow frustum, a fog falloff or a sky radius
 * that suits one is useless on the other. Vertical exaggeration compounds it,
 * because it changes how tall the geometry actually is. Every distance below is
 * therefore computed from the scene's own bounds and its current exaggeration.
 *
 * Geometry convention inherited from `heightmap.js`: **+X is east, +Z is
 * south, +Y is up**, since column index grows eastward and row index grows
 * southward from the raster's north edge. That is what lets a real geographic
 * azimuth be pointed correctly.
 */

import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';

/**
 * Sun angle for scenes that have no coordinates -- every GAMUS tile.
 *
 * There is no real answer for imagery that was never georeferenced, so this is
 * an openly invented angle chosen to look good: east-north-east, matching the
 * morning golden hour the georeferenced scenes resolve to, and low enough that
 * building shadows run roughly three times their own height and the roofline
 * reads. East rather than west because the viewer opens looking north-west, so
 * a western sun would open every scene backlit.
 * It is deliberately NOT presented anywhere as a real sun position.
 */
export const FALLBACK_SUN = { azimuthDeg: 75, elevationDeg: 22 };

/** Shadow map resolution. 2048 is the point where terrain edges stop stair-stepping
 *  at these extents without costing a second render pass worth of fill rate. */
const SHADOW_MAP_SIZE = 2048;

/**
 * Ceiling on the low-sun shadow bias multiplier.
 *
 * The 1/sin(elevation) growth that cancels acne at a grazing sun also pushes
 * a shadow away from whatever casts it. Six is where the two meet: enough to
 * keep a five-degree sun clean, little enough that building shadows still
 * touch their buildings.
 */
const MAX_GRAZING_BIAS = 6;

/**
 * Elevation below which the shadow bias starts compensating for the grazing
 * angle, in degrees.
 *
 * Deliberately below every scene's default sun -- the lowest is 22 degrees --
 * so that opening a scene and never touching the sun control renders exactly
 * the frame it rendered before the control existed.
 */
const GRAZING_FROM_DEG = 20;

/** How fast the fog colour closes on a new horizon sample, per second. */
const FOG_BLEND_PER_SECOND = 6;

/**
 * Distance in metres at which haze reaches roughly three-quarters opacity on a
 * scene whose units are real.
 *
 * Atmospheric perspective has a characteristic distance of tens of kilometres,
 * and it is a property of the air rather than of the picture. Deriving the
 * density from scene extent instead -- the first attempt here -- gave every
 * scene the same amount of haze at its own scale, which is right for the 25 km
 * alpine scene and plainly wrong for a 338 m airport tile: it came out milky
 * when across 338 m of real air you would see nothing at all. Holding the
 * distance fixed in metres makes the large scene hazy and the small one clear,
 * which is both what the eye expects and what the physics says.
 */
const FOG_VISIBILITY_M = 40000;

/**
 * Fallback reach as a multiple of scene extent, for scenes with no real units.
 *
 * A relative-depth scene has no metres to measure haze in, so the only
 * available scale is the scene's own size. Kept deliberately long so the fog
 * reads as depth cueing rather than as a claim about distance.
 */
const FOG_REACH_RELATIVE = 2.2;

/**
 * Ceiling on the sampled horizon brightness before it is inverted for the fog.
 *
 * ACES flattens hard as it approaches 1.0, so inverting a saturated sample
 * produces an enormous linear value that tints everything it is mixed into.
 * 0.82 is below where that instability starts and still reads as bright haze.
 */
const MAX_FOG_DISPLAY = 0.82;

/**
 * Hemisphere fill intensity, with and without extruded walls.
 *
 * Walls add vertical occluders that a displaced grid does not have, and a
 * dense city at ground level then sits almost entirely in its own shade:
 * measured at 27/255 mean luminance, which is unreadable. 3.5 recovers it to
 * 84/255.
 *
 * It is **conditional rather than global** because raising it costs the scenes
 * that have no walls to brighten. Measured across the three wall-free scenes at
 * 3.5: nothing clips (0.00% above 250 everywhere), but scene 01's mean rises
 * 131.5 to 168.5 and its directional shading visibly flattens -- the terminal
 * loses form and the apron loses tonal variation. The fill exists to
 * compensate for wall self-occlusion, so tying it to walls is what it was
 * always for.
 */
const FILL_INTENSITY = { walls: 3.5, flat: 0.8 };

/**
 * Convert a geographic azimuth and elevation to a world-space direction.
 *
 * @param {number} azimuthDeg Degrees clockwise from north.
 * @param {number} elevationDeg Degrees above the horizon.
 * @returns {THREE.Vector3} Unit vector pointing from the scene toward the sun.
 */
export function sunDirection(azimuthDeg, elevationDeg) {
  const az = THREE.MathUtils.degToRad(azimuthDeg);
  const el = THREE.MathUtils.degToRad(elevationDeg);
  const horizontal = Math.cos(el);
  // North is -Z and east is +X, so an azimuth measured clockwise from north
  // maps to (sin az, ., -cos az).
  return new THREE.Vector3(
    Math.sin(az) * horizontal,
    Math.sin(el),
    -Math.cos(az) * horizontal,
  ).normalize();
}

/**
 * Pick the sun angle for a scene, falling back when it has no coordinates.
 *
 * @param {object|null|undefined} lighting The scene's `lighting` block.
 * @returns {{azimuthDeg: number, elevationDeg: number, real: boolean}} The angle
 *   and whether it came from the scene's own coordinates.
 */
export function sunAngleFor(lighting) {
  const az = lighting?.sun_azimuth_deg;
  const el = lighting?.sun_elevation_deg;
  if (Number.isFinite(az) && Number.isFinite(el)) {
    // A sun below the horizon would light the scene from underneath. The
    // stored angle is chosen at golden hour so this should not happen, but a
    // scene file is data and data can be wrong.
    if (el > 0.5) return { azimuthDeg: az, elevationDeg: el, real: true };
  }
  return { ...FALLBACK_SUN, real: false };
}


/**
 * Three's ACES filmic tone mapping, in JavaScript, for one channel triple.
 *
 * Mirrors `ACESFilmicToneMapping` in three's `tonemapping_pars_fragment`,
 * including the exposure/0.6 scaling and the RRT+ODT fit, so a colour can be
 * matched to what the shader will actually put on screen. The matrices are
 * written row-wise here; GLSL's `mat3(...)` takes columns, hence the transpose.
 *
 * @param {number[]} rgb Linear-light RGB.
 * @param {number} exposure The renderer's `toneMappingExposure`.
 * @returns {number[]} Display-referred RGB, clamped to 0..1.
 */
export function acesFilmic(rgb, exposure) {
  const IN = [
    [0.59719, 0.35458, 0.04823],
    [0.07600, 0.90834, 0.01566],
    [0.02840, 0.13383, 0.83777],
  ];
  const OUT = [
    [1.60475, -0.53108, -0.07367],
    [-0.10208, 1.10813, -0.00605],
    [-0.00327, -0.07276, 1.07602],
  ];
  const apply = (m, v) => m.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
  const scaled = rgb.map((c) => c * (exposure / 0.6));
  const v = apply(IN, scaled);
  const fit = v.map((x) => {
    const a = x * (x + 0.0245786) - 0.000090537;
    const b = x * (0.983729 * x + 0.4329510) + 0.238081;
    return a / b;
  });
  return apply(OUT, fit).map((c) => Math.min(Math.max(c, 0), 1));
}

/**
 * Find the linear colour that tone maps to a given display colour.
 *
 * A per-channel bisection seeds the answer, then a damped fixed-point pass
 * refines it on all three channels together. The refinement is the part that
 * matters: ACES mixes channels through its input and output matrices, so
 * solving each channel in isolation leaves a visible error -- measured at up to
 * 0.078 in display units, which is a distinctly wrong-coloured horizon.
 *
 * Needed because fog is mixed into a fragment *before* tone mapping while the
 * sky is drawn with tone mapping off. Handing the fog the sky's on-screen
 * colour directly would put that colour through ACES a second time, and the
 * horizon band this is supposed to remove would come back, darker.
 *
 * @param {number[]} displayed Display-referred RGB, 0..1.
 * @param {number} exposure The renderer's `toneMappingExposure`.
 * @returns {number[]} Linear RGB that tone maps to `displayed`.
 */
export function inverseAcesFilmic(displayed, exposure) {
  // Seed: ignore cross-channel terms, which gets within a few percent.
  let linear = displayed.map((target, channel) => {
    let low = 0;
    let high = 64;
    for (let i = 0; i < 32; i += 1) {
      const mid = (low + high) / 2;
      const probe = [0, 0, 0];
      probe[channel] = mid;
      if (acesFilmic(probe, exposure)[channel] < target) low = mid;
      else high = mid;
    }
    return (low + high) / 2;
  });

  // Refine on the full triple. Damped so a channel near the top of the curve,
  // where ACES is almost flat and the ratio explodes, cannot diverge.
  for (let i = 0; i < 60; i += 1) {
    const current = acesFilmic(linear, exposure);
    let worst = 0;
    linear = linear.map((value, c) => {
      const target = displayed[c];
      worst = Math.max(worst, Math.abs(current[c] - target));
      if (current[c] <= 1e-6) return target <= 1e-6 ? value : value + 0.01;
      const ratio = target / current[c];
      return Math.max(value * (1 + 0.5 * (ratio - 1)), 0);
    });
    if (worst < 1e-4) break;
  }
  return linear;
}


/**
 * Choose a default exposure from how bright a scene's own texture is.
 *
 * One exposure does not suit every scene. Tuned by eye on Zermatt -- dark
 * alpine rock -- 1.15 blew the New York apron, bright concrete at midday, into
 * a white sheet and hid the very shadows this pass added. Rather than pick a
 * compromise that suits neither, the default is derived from the texture's own
 * mean luminance so each scene opens near the same apparent brightness. The
 * slider still overrides it.
 *
 * Purely cosmetic: this reads the photo, never the heights, and changes no
 * reported value.
 *
 * @param {HTMLImageElement|ImageBitmap} image The scene's texture.
 * @returns {number} An exposure in the slider's range.
 */
export function exposureForTexture(image) {
  const TARGET_LUMA = 0.34;
  const MIN = 0.45;
  const MAX = 1.6;
  const FALLBACK = 1.0;
  try {
    const size = 32;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) return FALLBACK;
    context.drawImage(image, 0, 0, size, size);
    const { data } = context.getImageData(0, 0, size, size);
    let sum = 0;
    for (let i = 0; i < size * size; i += 1) {
      // Rec. 709 luma on the sRGB values, which is what "looks bright" means
      // here; the eye is judging the encoded image, not linear radiance.
      sum += (0.2126 * data[i * 4] + 0.7152 * data[i * 4 + 1]
        + 0.0722 * data[i * 4 + 2]) / 255;
    }
    const mean = sum / (size * size);
    if (!(mean > 0.01)) return FALLBACK;
    return Math.min(Math.max(TARGET_LUMA / mean, MIN), MAX);
  } catch (error) {
    console.warn('Could not measure texture brightness; using a default exposure.', error);
    return FALLBACK;
  }
}

/** Sky, sun, fill light and fog for the terrain viewer. */
export class Environment {
  /**
   * @param {THREE.Scene} scene Scene to add the sky and lights to.
   * @param {THREE.WebGLRenderer} renderer Renderer whose shadow state is set.
   */
  constructor(scene, renderer) {
    this.scene = scene;
    this.renderer = renderer;

    renderer.shadowMap.enabled = true;
    // Soft percentage-closer filtering. On terrain the alternative is a hard
    // stair-stepped shadow edge that reads as a rendering fault.
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.sky = new Sky();
    // The sky is a box drawn from the inside; it must never be culled or
    // shadowed, and it must not be treated as terrain by the raycaster the
    // measuring tools use.
    this.sky.frustumCulled = false;
    this.sky.castShadow = false;
    this.sky.receiveShadow = false;
    this.sky.raycast = () => {};
    this.sky.userData.isEnvironment = true;
    scene.add(this.sky);

    // Sky.js ends its fragment shader with its own display curve --
    // `pow(texColor, 1/(1.2 + 1.2*vSunfade))` -- and *then* includes
    // <tonemapping_fragment>. Leaving ACES switched on for it applies a tone
    // curve to an already tone-mapped image, which is what turned the sky into
    // a flat featureless grey. Opting this one material out restores the
    // gradient; matchFogToSky() below then compensates for the mismatch that
    // creates between the sky and the fog mixed into the terrain.
    this.sky.material.toneMapped = false;

    const uniforms = this.sky.material.uniforms;
    uniforms.turbidity.value = 2.0;
    uniforms.rayleigh.value = 3.0;
    uniforms.mieCoefficient.value = 0.003;
    uniforms.mieDirectionalG.value = 0.8;

    this.sun = new THREE.DirectionalLight(0xfff2e0, 6.0);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
    this.sun.target.position.set(0, 0, 0);
    scene.add(this.sun);
    scene.add(this.sun.target);

    // Without a fill, shadow interiors go to black and the terrain inside them
    // is unreadable -- which on a scene whose whole point is showing relief is
    // worse than flat lighting. Sky colour above, warm ground bounce below.
    //
    // 0.8 against the sun's 6.0. Both were measured, not guessed: at the first
    // attempt's 2.2 sun and 1.1 fill the cast shadows were there in the depth
    // buffer but invisible on screen, because the fill was nearly as strong as
    // the light it was meant to be filling.
    this.fill = new THREE.HemisphereLight(0xbcd7f5, 0x6a5c49, FILL_INTENSITY.flat);
    scene.add(this.fill);

    this.scene.fog = new THREE.FogExp2(0x9fb8d0, 0.0001);
    // Where the fog colour is heading. Sampling the horizon is too expensive
    // to do on every frame of a drag, so the sample is taken occasionally and
    // the colour eases toward it; snapping it instead put a visible jump in
    // the middle of an otherwise smooth sunrise.
    this.fogTarget = this.scene.fog.color.clone();
    this.angle = { ...FALLBACK_SUN, real: false };
  }

  /**
   * Reconfigure everything for a newly loaded scene.
   *
   * @param {object} opts Scene bounds and lighting.
   * @param {number} opts.extentX World extent along X, in scene units.
   * @param {number} opts.extentZ World extent along Z, in scene units.
   * @param {number} opts.verticalSpan Unexaggerated min-to-max height span.
   * @param {number} opts.verticalCentre Unexaggerated vertical centre.
   * @param {number} opts.exaggeration Current vertical exaggeration.
   * @param {object|null} opts.lighting The scene's `lighting` block, if any.
   * @param {boolean} opts.isMetric Whether the scene's units are real metres,
   *   which decides whether haze can be measured in metres at all.
   * @returns {void}
   */
  applyScene({
    extentX, extentZ, verticalSpan, verticalCentre, exaggeration, lighting, isMetric,
  }) {
    this.angle = sunAngleFor(lighting);
    this.isMetric = Boolean(isMetric);
    this.extentX = extentX;
    this.extentZ = extentZ;
    this.verticalSpan = verticalSpan;
    this.verticalCentre = verticalCentre;

    const direction = sunDirection(this.angle.azimuthDeg, this.angle.elevationDeg);
    this.sky.material.uniforms.sunPosition.value.copy(direction);

    const extent = Math.max(extentX, extentZ) || 1;
    // Large enough to sit beyond the terrain, small enough to stay inside the
    // camera's far plane, which the viewer sets from the same extent.
    this.sky.scale.setScalar(extent * 8);

    this.updateForExaggeration(exaggeration);
    this.matchFogToSky();
  }

  /**
   * Re-fit the sun and its shadow frustum to the current vertical exaggeration.
   *
   * Called on every exaggeration change as well as on load: exaggeration scales
   * the geometry's height, so a frustum fitted at 1.0x clips the top off the
   * same scene at 8.0x and the shadows visibly truncate.
   *
   * @param {number} exaggeration Current vertical exaggeration.
   * @returns {void}
   */
  updateForExaggeration(exaggeration) {
    const centre = this.verticalCentre * exaggeration;
    const span = Math.max(this.verticalSpan * exaggeration, 1e-3);

    // Bounding sphere of the whole mesh, including its exaggerated height. The
    // shadow camera only has to cover this, and fitting it exactly is what
    // keeps depth precision usable across a 25 km scene.
    const radius = 0.5 * Math.hypot(this.extentX, this.extentZ, span);

    const direction = sunDirection(this.angle.azimuthDeg, this.angle.elevationDeg);
    // Stand off far enough that the whole sphere is in front of the light.
    const distance = radius * 2.2;
    this.sun.target.position.set(0, centre, 0);
    this.sun.target.updateMatrixWorld();
    this.sun.position.copy(direction).multiplyScalar(distance)
      .add(new THREE.Vector3(0, centre, 0));

    const shadow = this.sun.shadow.camera;
    shadow.left = -radius;
    shadow.right = radius;
    shadow.top = radius;
    shadow.bottom = -radius;
    shadow.near = Math.max(distance - radius * 1.2, radius * 0.01);
    shadow.far = distance + radius * 1.2;
    shadow.updateProjectionMatrix();

    // Bias in world units, from how much ground one shadow texel covers. A
    // fixed bias either lets acne through on a large scene or detaches shadows
    // from their casters on a small one.
    //
    // Scaled by the sun's elevation below GRAZING_FROM_DEG. One shadow texel
    // spans 1/sin(elevation) of depth across a flat surface, so the depth
    // error that causes acne grows without bound as the sun nears the
    // horizon. The factor is capped so that a low sun does not detach shadows
    // from the buildings casting them, which is the failure in the other
    // direction, and it is exactly 1 at and above GRAZING_FROM_DEG so that
    // every scene's own default sun renders as it did before this existed.
    const texelWorld = (2 * radius) / SHADOW_MAP_SIZE;
    const sinElevation = Math.max(
      Math.sin(THREE.MathUtils.degToRad(this.angle.elevationDeg)), 0.02);
    const grazing = Math.min(MAX_GRAZING_BIAS,
      Math.max(1, Math.sin(GRAZING_FROM_DEG * (Math.PI / 180)) / sinElevation));
    this.sun.shadow.normalBias = texelWorld * 1.5 * grazing;
    this.sun.shadow.bias = -0.00005;
    this.sun.shadow.needsUpdate = true;

    // exp2 fog: density d gives transmittance exp(-(x*d)^2). Solving for a
    // quarter of the light surviving at the reach distance gives this constant.
    const extent = Math.max(this.extentX, this.extentZ) || 1;
    const reach = this.isMetric
      ? FOG_VISIBILITY_M
      : FOG_REACH_RELATIVE * extent;
    this.scene.fog.density = Math.sqrt(Math.log(4)) / reach;
  }

  /**
   * Point the sun somewhere else, and move everything that follows it.
   *
   * Sky, shadow frustum and fog all depend on the sun, so they are updated
   * together in one call: updating them from separate handlers is how a drag
   * ends up with the sky at one time of day and the fog at another.
   *
   * @param {{azimuthDeg: number, elevationDeg: number, real: boolean}} angle
   *   Where to put the sun.
   * @param {number} exaggeration Current vertical exaggeration.
   * @param {boolean} [resampleFog=true] Whether to re-read the horizon colour.
   *   A drag passes false on most frames: the readback is a synchronous GPU
   *   stall, and the fog colour changes slowly enough that sampling it on
   *   every frame costs frame rate for no visible gain.
   * @returns {void}
   */
  setSunAngle(angle, exaggeration, resampleFog = true) {
    this.angle = { ...angle };
    const direction = sunDirection(this.angle.azimuthDeg, this.angle.elevationDeg);
    this.sky.material.uniforms.sunPosition.value.copy(direction);
    this.updateForExaggeration(exaggeration);
    if (resampleFog) this.matchFogToSky();
  }

  /**
   * Set the fog colour to the sky's own colour near the horizon.
   *
   * Renders the sky alone into a small off-screen target and averages it, so
   * distant terrain fades into the sky it is actually in front of rather than
   * into a grey band that reads as a bug.
   *
   * The sample is taken as **displayed** pixels, because the sky opts out of
   * tone mapping, and is then run back through the inverse of ACES. Fog is
   * mixed into a terrain fragment before tone mapping, so the value handed to
   * it has to be the one that *becomes* the sky's colour once ACES has run.
   *
   * Falls back to leaving the fog colour alone if the readback is unavailable.
   * A slightly wrong fog colour is a cosmetic flaw; an exception here would
   * stop the scene loading.
   *
   * @param {boolean} [immediate=true] Apply the new colour at once. False
   *   sets it as a target for {@link stepFogBlend} to ease toward, which is
   *   what a moving sun wants.
   * @returns {void}
   */
  matchFogToSky(immediate = true) {
    const size = 32;
    let target = null;
    const previousTarget = this.renderer.getRenderTarget();
    const parent = this.sky.parent;
    const scale = this.sky.scale.x;
    try {
      target = new THREE.WebGLRenderTarget(size, size, {
        colorSpace: THREE.SRGBColorSpace,
      });
      const camera = new THREE.PerspectiveCamera(75, 1, 0.1, 10);
      camera.position.set(0, 0, 0);

      this.sky.scale.setScalar(5);
      const lone = new THREE.Scene();
      lone.add(this.sky);

      // Bytes are sRGB-encoded; undo that to get the sky's own display-referred
      // value, which is what the inverse tone map expects.
      const toLinear = (v) => (
        v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);

      // Average four azimuths around the horizon rather than one. Sampling
      // only toward the sun reads the glare, which is pure white over a wide
      // solid angle at golden hour, and a fog the colour of the sun's glare
      // tints the whole scene. The terrain fades into all of the horizon, not
      // just the bright part of it.
      const pixels = new Uint8Array(size * size * 4);
      const sum = [0, 0, 0];
      const AZIMUTHS = 4;
      for (let a = 0; a < AZIMUTHS; a += 1) {
        const angle = (a / AZIMUTHS) * Math.PI * 2;
        camera.lookAt(Math.sin(angle), 0.08, -Math.cos(angle));
        this.renderer.setRenderTarget(target);
        this.renderer.render(lone, camera);
        this.renderer.readRenderTargetPixels(target, 0, 0, size, size, pixels);
        for (let i = 0; i < size * size; i += 1) {
          sum[0] += toLinear(pixels[i * 4] / 255);
          sum[1] += toLinear(pixels[i * 4 + 1] / 255);
          sum[2] += toLinear(pixels[i * 4 + 2] / 255);
        }
      }
      const n = size * size * AZIMUTHS;
      // Clamp before inverting. ACES is almost flat approaching 1.0, so the
      // inverse of a saturated sample runs away -- a measured [1.0, 1.0, 1.0]
      // inverted to a linear [0.8, 12.1, 6.7] and washed the whole scene cyan.
      // Capping below saturation keeps the fog bright without that.
      // Scale the triple down together rather than clamping each channel on
      // its own. Independent clamping drives every channel to the same cap
      // once the horizon is bright, which throws the hue away and leaves a
      // neutral grey fog in front of a blue sky -- the exact band this is
      // supposed to remove.
      const mean = sum.map((v) => v / n);
      const peak = Math.max(...mean);
      const displayed = peak > MAX_FOG_DISPLAY
        ? mean.map((v) => v * (MAX_FOG_DISPLAY / peak))
        : mean;
      if (displayed.every(Number.isFinite)) {
        this.horizonDisplayed = displayed;
        const linear = inverseAcesFilmic(
          displayed, this.renderer.toneMappingExposure);
        this.fogTarget.setRGB(...linear, THREE.LinearSRGBColorSpace);
        if (immediate) this.scene.fog.color.copy(this.fogTarget);
      }
    } catch (error) {
      console.warn('Sky sampling unavailable; keeping the previous fog colour.', error);
    } finally {
      this.sky.scale.setScalar(scale);
      if (parent) parent.add(this.sky);
      this.renderer.setRenderTarget(previousTarget);
      if (target) target.dispose();
    }
  }

  /**
   * Ease the fog colour toward its target.
   *
   * Called once per rendered frame. The rate is fast enough that a settled
   * sun looks right within a fifth of a second and slow enough that the
   * catch-up reads as the light changing rather than as a cut.
   *
   * @param {number} dt Seconds since the previous frame.
   * @returns {void}
   */
  stepFogBlend(dt) {
    const colour = this.scene.fog.color;
    if (!this.fogTarget || colour.equals(this.fogTarget)) return;
    const t = Math.min(1, Math.max(0, dt * FOG_BLEND_PER_SECOND));
    colour.lerp(this.fogTarget, t);
  }

  /**
   * Match the fill to whether the scene has walls in it.
   *
   * @param {boolean} wallsEnabled Whether wall extrusion is on.
   * @returns {void}
   */
  setWallCompensation(wallsEnabled) {
    this.fill.intensity = wallsEnabled
      ? FILL_INTENSITY.walls
      : FILL_INTENSITY.flat;
  }

  /**
   * Re-derive the fog colour after an exposure change.
   *
   * The fog's linear value is the inverse tone map of a fixed on-screen colour,
   * so it depends on exposure. Without this, dragging the exposure slider pulls
   * the fog away from the sky and the horizon band reappears.
   *
   * @returns {void}
   */
  onExposureChanged() {
    if (!this.horizonDisplayed) return;
    const linear = inverseAcesFilmic(
      this.horizonDisplayed, this.renderer.toneMappingExposure);
    this.fogTarget.setRGB(...linear, THREE.LinearSRGBColorSpace);
    this.scene.fog.color.copy(this.fogTarget);
  }
}
