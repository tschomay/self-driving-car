// Leaves and grass as alpha-cut cards: cheap for a phone, and lit as one soft volume (their normals are set by the plant,
// not by the card). Cut-out textures keep their colour under the transparent pixels, so mipmaps don't grow dark fringes.
import * as THREE from 'three';
import { rng32 } from './track.js';

/** A texture with a clean alpha edge. draw(g, w, h) paints on a clear canvas; rgb is the colour under clear pixels. */
export function cutout(w, h, draw, rgb) {
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
  const g = cv.getContext('2d'); draw(g, w, h);
  const src = g.getImageData(0, 0, w, h).data, out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const a = 4 * (y * w + x), b = 4 * ((h - 1 - y) * w + x), clear = src[a + 3] < 8;
    for (let k = 0; k < 3; k++) out[b + k] = clear ? rgb[k] : src[a + k];
    out[b + 3] = src[a + 3];
  }
  const t = new THREE.DataTexture(out, w, h, THREE.RGBAFormat);
  t.colorSpace = THREE.SRGBColorSpace; t.generateMipmaps = true; t.anisotropy = 4;
  t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.needsUpdate = true;
  return t;
}

/** Both faces of a card use the plant's own normal (three.js would flip it on the back face and darken half the cards). */
export function plantNormals(sh) {
  sh.fragmentShader = sh.fragmentShader.replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\nnormal = normalize(vNormal);')
    .replace('#include <opaque_fragment>', 'outgoingLight += diffuseColor.rgb * 0.16;\n#include <opaque_fragment>');   // a little light through the leaves
}

/** Leaf sprays. needles: a conifer's drooping twigs. */
function leafTexture(needles) {
  return cutout(256, 256, (g) => {
    const rng = rng32(needles ? 91 : 37);
    for (let i = 0; i < (needles ? 420 : 300); i++) {
      const a = rng() * Math.PI * 2, r = Math.sqrt(rng()) * 104, x = 128 + r * Math.cos(a), y = 128 + r * Math.sin(a) * (needles ? 0.7 : 1);
      const l = 52 + 40 * (i / 300) * rng() + (y < 128 ? 6 : 0);           // later leaves sit on top and catch more light
      g.fillStyle = `hsl(${(needles ? 105 : 88) + rng() * 16}, ${22 + rng() * 14}%, ${l}%)`;
      g.beginPath();
      if (needles) g.ellipse(x, y, 16 + rng() * 9, 2.4, Math.PI / 2 + (rng() - 0.5) * 1.5, 0, 7);
      else g.ellipse(x, y, 7 + rng() * 6, 4 + rng() * 3, rng() * 3.2, 0, 7);
      g.fill();
    }
  }, needles ? [96, 122, 92] : [124, 148, 98]);
}

/** Merge n cards into one geometry. place(k) gives { p, n, s: [w, h], q }: position, lighting normal, size, orientation. */
function cards(n, place) {
  const pos = new Float32Array(n * 12), nor = new Float32Array(n * 12), uv = new Float32Array(n * 8), idx = new Uint16Array(n * 6), v = new THREE.Vector3();
  for (let k = 0; k < n; k++) {
    const c = place(k);
    [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]].forEach(([a, b], j) => {
      v.set(a * c.s[0], b * c.s[1], 0).applyQuaternion(c.q).add(c.p).toArray(pos, 12 * k + 3 * j);
      c.n.toArray(nor, 12 * k + 3 * j); uv.set([a + 0.5, b + 0.5], 8 * k + 2 * j);
    });
    idx.set([0, 1, 2, 0, 2, 3].map((i) => i + 4 * k), 6 * k);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); g.setIndex(new THREE.BufferAttribute(idx, 1));
  return g;
}

const UP = new THREE.Vector3(0, 0, 1);
/** A broadleaf crown about 1 m in radius: cards scattered through a few overlapping lobes. */
function crownGeometry() {
  const rng = rng32(11), e = new THREE.Euler(), lobes = [[0, 0, 0.1, 0.72], [0.48, 0.1, -0.12, 0.5], [-0.4, 0.34, -0.05, 0.52], [-0.12, -0.5, -0.1, 0.5], [0.1, 0.1, 0.55, 0.48]];
  return cards(60, (k) => {
    const [lx, ly, lz, lr] = lobes[k % lobes.length], d = new THREE.Vector3(rng() - 0.5, rng() - 0.5, rng() * 1.1 - 0.45).normalize();
    const p = d.clone().multiplyScalar(lr * (0.55 + 0.45 * rng())).add(new THREE.Vector3(lx, ly, lz)), s = 0.62 + rng() * 0.3;
    return { p, n: p.clone().multiplyScalar(0.8).add(d.multiplyScalar(0.5)).addScaledVector(UP, 0.35).normalize(), s: [s, s], q: new THREE.Quaternion().setFromEuler(e.set(rng() * 6, rng() * 6, rng() * 6)) };
  });
}
/** A conifer from z = 0 to 1, base radius 0.3: tiers of drooping sprays. */
function coniferGeometry() {
  const rng = rng32(23), rz = new THREE.Quaternion(), rx = new THREE.Quaternion(), X = new THREE.Vector3(1, 0, 0);
  return cards(54, (k) => {
    const t = k / 54, a = k * 2.4 + rng() * 0.5, r = 0.3 * (1 - t) + 0.015, out = new THREE.Vector3(Math.cos(a), Math.sin(a), 0);
    rz.setFromAxisAngle(UP, a + Math.PI / 2); rx.setFromAxisAngle(X, 1.0 + rng() * 0.3);
    return { p: out.clone().multiplyScalar(r * 0.55).setZ(0.06 + 0.9 * t), n: out.clone().addScaledVector(UP, 0.6).normalize(), s: [r * 1.7 + 0.05, r * 1.3 + 0.09], q: rz.clone().multiply(rx) };
  });
}

/** Trees at the spots [{ x, y, h, conifer }]: a trunk and a leafy crown each, all instanced. Returns a Group. */
export function trees(spots, rng) {
  const g = new THREE.Group(), m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), s = new THREE.Vector3(), col = new THREE.Color();
  const bark = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.55, 1, 1, 7).rotateX(Math.PI / 2).translate(0, 0, 0.5), new THREE.MeshLambertMaterial({ color: 0x8a7056, emissive: 0x1c150e }), spots.length);
  spots.forEach((t, i) => { const r = t.h * 0.03; bark.setMatrixAt(i, m4.compose(p.set(t.x, t.y, -0.05), q.identity(), s.set(r, r, t.h * (t.conifer ? 0.9 : 0.62)))); });
  g.add(bark);
  for (const conifer of [false, true]) {
    const list = spots.filter((t) => !!t.conifer === conifer); if (!list.length) continue;
    const mat = new THREE.MeshLambertMaterial({ map: leafTexture(conifer), alphaTest: 0.4, side: THREE.DoubleSide });
    mat.onBeforeCompile = plantNormals;
    const mesh = new THREE.InstancedMesh(conifer ? coniferGeometry() : crownGeometry(), mat, list.length);
    list.forEach((t, i) => {
      const w = t.h * (conifer ? rng.uniform(0.85, 1.2) : rng.uniform(0.3, 0.4));
      q.setFromAxisAngle(UP, rng() * 6.283);
      mesh.setMatrixAt(i, m4.compose(p.set(t.x, t.y, conifer ? t.h * 0.1 : t.h * 0.66), q, s.set(w, w, conifer ? t.h * 0.95 : w * rng.uniform(0.85, 1.1))));
      if (conifer) col.setHSL(rng.uniform(0.3, 0.37), 0.3, rng.uniform(0.3, 0.45)); else col.setHSL(rng.uniform(0.2, 0.29), rng.uniform(0.3, 0.5), rng.uniform(0.5, 0.68));
      mesh.setColorAt(i, col);
    });
    // no cast shadows: the sun's shadow map only covers a few metres around the car, so a tree's shade would pop in and out
    g.add(mesh);
  }
  g.traverse((o) => { if (o.isInstancedMesh) o.computeBoundingSphere(); });
  return g;
}
