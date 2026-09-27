/**
 * Quantitative check that the texture lands where the mesh says it should.
 *
 * "Projection accuracy" is graded, and a half-texel UV error is invisible by
 * eye on a photo of a city yet puts every roof slightly beside its building.
 * So it is measured rather than inspected: flatten the terrain, render it
 * straight down with an orthographic camera covering exactly the mesh extent,
 * and cross-correlate the result against the source texture at a range of
 * pixel shifts. If the UVs are right the correlation peaks at zero shift.
 */

import * as THREE from 'three';

import { buildTerrainGeometry } from './heightmap.js';

/**
 * Render the mesh flat from directly above and correlate it with the texture.
 *
 * @param {object} state The viewer state object.
 * @param {number} [size=256] Resolution of the comparison render.
 * @param {number} [maxShift=3] Largest pixel shift to test in each direction.
 * @returns {Promise<object>} Peak shift, peak correlation, and the shift grid.
 */
export async function runAlignmentCheck(state, size = 256, maxShift = 3) {
  const { heights, meta } = state.data;

  // A flat mesh: any vertical relief would project differently under an
  // orthographic camera and confound the comparison.
  const built = buildTerrainGeometry({
    heights, width: meta.width, height: meta.height,
    resolution: Math.min(meta.width, 512), exaggeration: 0, spacing: 1,
    invalidPolicy: 'flat', flatFill: 0,
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(built.positions, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(built.uvs, 2));
  geometry.setIndex(new THREE.BufferAttribute(built.indices, 1));

  // Unlit, so shading cannot alter the comparison.
  const mesh = new THREE.Mesh(
    geometry, new THREE.MeshBasicMaterial({ map: state.texture, side: THREE.DoubleSide }));
  const scene = new THREE.Scene();
  scene.add(mesh);

  // The mesh spans [-halfX, +halfX]; the camera frustum matches it exactly so
  // that render pixel (i,j) corresponds to mesh position (i,j).
  const halfX = ((built.gridWidth - 1) * 1) / 2;
  const halfZ = ((built.gridHeight - 1) * 1) / 2;
  const camera = new THREE.OrthographicCamera(-halfX, halfX, halfZ, -halfZ, 0.1, 1000);
  camera.position.set(0, 100, 0);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();

  const target = new THREE.WebGLRenderTarget(size, size, {
    minFilter: THREE.LinearFilter, magFilter: THREE.NearestFilter,
  });
  const previousTarget = state.renderer.getRenderTarget();
  state.renderer.setRenderTarget(target);
  state.renderer.render(scene, camera);
  const rendered = new Uint8Array(size * size * 4);
  state.renderer.readRenderTargetPixels(target, 0, 0, size, size, rendered);
  state.renderer.setRenderTarget(previousTarget);

  // Reference: the source texture resampled to the same grid.
  const canvas = document.createElement('canvas');
  canvas.width = size; canvas.height = size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(state.texture.image, 0, 0, size, size);
  const reference = ctx.getImageData(0, 0, size, size).data;

  /**
   * Luminance of a pixel grid, with the render flipped to image order.
   *
   * @param {Uint8Array|Uint8ClampedArray} buffer RGBA bytes.
   * @param {boolean} flipY Whether row 0 is the bottom (WebGL readback).
   * @returns {Float64Array} Luminance values in image row order.
   */
  const luminance = (buffer, flipY) => {
    const out = new Float64Array(size * size);
    for (let y = 0; y < size; y += 1) {
      const srcY = flipY ? size - 1 - y : y;
      for (let x = 0; x < size; x += 1) {
        const i = (srcY * size + x) * 4;
        out[y * size + x] = 0.299 * buffer[i] + 0.587 * buffer[i + 1] + 0.114 * buffer[i + 2];
      }
    }
    return out;
  };

  const a = luminance(rendered, true);
  const b = luminance(reference, false);

  /**
   * Pearson correlation between the render and the texture at a given shift.
   *
   * @param {number} dx Horizontal shift in pixels.
   * @param {number} dy Vertical shift in pixels.
   * @returns {number} Correlation coefficient.
   */
  const correlationAt = (dx, dy) => {
    let n = 0; let sa = 0; let sb = 0; let saa = 0; let sbb = 0; let sab = 0;
    for (let y = maxShift; y < size - maxShift; y += 1) {
      for (let x = maxShift; x < size - maxShift; x += 1) {
        const va = a[y * size + x];
        const vb = b[(y + dy) * size + (x + dx)];
        n += 1; sa += va; sb += vb; saa += va * va; sbb += vb * vb; sab += va * vb;
      }
    }
    const cov = sab / n - (sa / n) * (sb / n);
    const va = saa / n - (sa / n) ** 2;
    const vb = sbb / n - (sb / n) ** 2;
    return va > 0 && vb > 0 ? cov / Math.sqrt(va * vb) : 0;
  };

  const grid = [];
  let best = { dx: 0, dy: 0, r: -2 };
  for (let dy = -maxShift; dy <= maxShift; dy += 1) {
    for (let dx = -maxShift; dx <= maxShift; dx += 1) {
      const r = correlationAt(dx, dy);
      grid.push({ dx, dy, r });
      if (r > best.r) best = { dx, dy, r };
    }
  }

  target.dispose();
  geometry.dispose();
  mesh.material.dispose();
  return {
    size,
    peakShift: { dx: best.dx, dy: best.dy },
    peakCorrelation: best.r,
    zeroShiftCorrelation: grid.find((g) => g.dx === 0 && g.dy === 0).r,
    aligned: best.dx === 0 && best.dy === 0,
    grid,
  };
}
