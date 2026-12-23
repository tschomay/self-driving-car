// What stands around the track: advertising boards on the outside of the bends, feather flags by the start, and the
// drivers on their stand. Looks only: the physics knows none of it. Every name on a board is made up.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { canvasTexture } from './terrainart.js';
import { LANE_W, BANK_RUN } from './track.js';
import { wind } from './world.js';

const ADS = [
  ['MINI-PIN TYRES', '#f2c230', '#1a1c1b'], ['SDC RACING', '#c4262e', '#ffffff'], ['LOOP & LAP', '#1c5fb8', '#ffffff'],
  ['CLAY WORKS', '#f3f0e6', '#a8431c'], ['PIT BOARD', '#1f2a24', '#f2c230'], ['FULL SEND', '#16806a', '#ffffff'],
];
const FONT = '"Barlow Condensed", "Arial Narrow", Arial, sans-serif';

/** One texture with every board on it, a row each. */
function adsTexture() {
  return canvasTexture(1024, 128 * ADS.length, (g) => {
    g.textAlign = 'center'; g.textBaseline = 'middle';
    ADS.forEach(([text, bg, fg], k) => {
      const y = 128 * k;
      g.fillStyle = bg; g.fillRect(0, y, 1024, 128);
      g.fillStyle = fg; g.globalAlpha = 0.9;
      for (const x of [34, 74, 926, 966]) { g.beginPath(); g.moveTo(x, y + 128); g.lineTo(x + 38, y); g.lineTo(x + 62, y); g.lineTo(x + 24, y + 128); g.fill(); }   // speed stripes
      g.globalAlpha = 1; g.font = `italic 700 98px ${FONT}`; g.fillText(text, 512, y + 70, 740);
    });
  });
}

export function boards(c, parent) {
  const half = LANE_W / 2 + BANK_RUN, W = 1.7, H = 0.4, spots = [];
  for (let s = 6; s < c.length - 3; s += 1.95) {
    let kap = 0; for (let d = -2; d <= 2; d++) kap += c.kappaAt(s + d) / 5;
    const start = s < 14;                                    // a row along the start straight, then the outside of each bend
    if (!start && Math.abs(kap) < 0.09) continue;
    const side = kap > 0 ? -1 : 1, p = c.pointAt(s, side * (half + 0.75));
    let clear = true;                                        // never on another part of the loop
    for (const u of [-1, 0, 1]) { const q = c.locate(p.x + u * Math.cos(p.heading), p.y + u * Math.sin(p.heading)); if (q && Math.abs(q.d) < half + 0.35) clear = false; }
    if (spots.some((o) => Math.hypot(o.p.x - p.x, o.p.y - p.y) < W + 0.12)) clear = false;
    if (clear) spots.push({ p, side });
  }
  if (!spots.length) return;
  const map = adsTexture(), mat = new THREE.MeshStandardMaterial({ map, roughness: 0.6 });
  ADS.forEach((_, k) => {
    const mine = spots.filter((_, i) => i % ADS.length === k); if (!mine.length) return;
    const geo = new THREE.BoxGeometry(W, 0.03, H), uv = geo.attributes.uv;
    for (let i = 0; i < uv.count; i++) {                     // printed on both sides; the box is z-up, so its +y face (vertices 8-11) needs turning over
      const flip = i >= 8 && i < 12, u = uv.getX(i), v = uv.getY(i);
      uv.setXY(i, flip ? 1 - u : u, 1 - (k + (flip ? v : 1 - v)) / ADS.length);
    }
    const mesh = new THREE.InstancedMesh(geo, mat, mine.length), m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler();
    mine.forEach(({ p, side }, i) => {
      // the face (+y, printed left to right along -x) turns to the lane, leaning back a little
      q.setFromEuler(e.set(0.14, 0, p.heading + (side > 0 ? Math.PI : 0), 'ZYX'));
      mesh.setMatrixAt(i, m4.compose(new THREE.Vector3(p.x, p.y, c.height(p.x, p.y) + H / 2 + 0.05), q, new THREE.Vector3(1, 1, 1)));
    });
    mesh.castShadow = mesh.receiveShadow = true; mesh.computeBoundingSphere();
    parent.add(mesh);
  });
}

export function flags(c, parent) {
  const H = 2.1, W = 0.5, geo = new THREE.PlaneGeometry(W, H, 6, 12).translate(W / 2, H / 2, 0).rotateX(Math.PI / 2), pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) { const v = pos.getZ(i) / H; pos.setX(i, pos.getX(i) * Math.sqrt(Math.max(0, 1 - Math.pow(v, 5))) * (0.72 + 0.28 * v)); }   // a feather's outline
  geo.computeVertexNormals();
  const pole = new THREE.CylinderGeometry(0.008, 0.016, H + 0.35, 6).rotateX(Math.PI / 2).translate(0, 0, (H + 0.35) / 2 - 0.35), dark = new THREE.MeshStandardMaterial({ color: 0x24262b, roughness: 0.5 });
  const off = LANE_W / 2 + BANK_RUN + 0.55, cols = ['#f2c230', '#c4262e'];
  const mats = cols.map((bg, k) => {
    const map = canvasTexture(96, 400, (g) => {
      g.fillStyle = bg; g.fillRect(0, 0, 96, 400);
      g.fillStyle = k ? '#ffffff' : '#1a1c1b'; g.fillRect(0, 372, 96, 28);
      g.translate(44, 200); g.rotate(-Math.PI / 2); g.font = `italic 700 66px ${FONT}`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(k ? 'SDC RACING' : 'DIRT CIRCUIT', 0, 4, 310);
    });
    const m = new THREE.MeshStandardMaterial({ map, roughness: 0.8, side: THREE.DoubleSide });
    m.onBeforeCompile = (sh) => {
      sh.fragmentShader = sh.fragmentShader.replace('#include <map_fragment>', 'diffuseColor *= texture2D(map, gl_FrontFacing ? vMapUv : vec2(1.0 - vMapUv.x, vMapUv.y));');   // readable from both sides
      sh.uniforms.wind = wind;
      sh.vertexShader = 'uniform float wind;\n' + sh.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>
        float fx = position.x * 2.0; transformed.y += fx * (0.07 * sin(wind * 4.2 - position.x * 9.0 + position.z * 2.0 + modelMatrix[3].x) + 0.03 * sin(wind * 9.0 + position.z * 5.0));`);
    };
    return m;
  });
  let k = 0;
  for (const s of [-2.2, 2.2, 5]) for (const side of [1, -1]) {
    const p = c.pointAt(s, side * off), q = c.locate(p.x, p.y);
    if (q && Math.abs(q.d) < off - 0.2) continue;
    const g = new THREE.Group(), f = new THREE.Mesh(geo, mats[k++ % 2]);
    f.castShadow = true; g.add(f, new THREE.Mesh(pole, dark));
    g.position.set(p.x, p.y, c.height(p.x, p.y)); g.rotation.z = p.heading + Math.PI / 2 * -side;
    parent.add(g);
  }
}

/** Four drivers at the rail of the stand (deck at height z), facing +y with their radios: one mesh, coloured by vertex. */
export function drivers(z) {
  const parts = [], m4 = new THREE.Matrix4(), man = new THREE.Matrix4(), e = new THREE.Euler();
  const skin = [0xc68d68, 0x8a5a3c, 0xe0b08c, 0x6b4430], shirt = [0x37b34b, 0xd8dde2, 0xe0b52c, 0x7a4fc4];
  const leg = new THREE.CapsuleGeometry(0.075, 0.68, 3, 8).rotateX(Math.PI / 2), torso = new THREE.CapsuleGeometry(0.165, 0.36, 4, 12).rotateX(Math.PI / 2).scale(1.15, 0.75, 1);
  const arm = new THREE.CapsuleGeometry(0.05, 0.36, 3, 8), head = new THREE.SphereGeometry(0.115, 14, 10), cap = new THREE.SphereGeometry(0.125, 14, 6, 0, 6.3, 0, 1.45).rotateX(Math.PI / 2);
  for (let i = 0; i < 4; i++) {
    man.makeRotationZ([0.12, -0.1, 0.05, -0.2][i]).scale(new THREE.Vector3().setScalar([0.98, 1.03, 0.94, 1][i])).setPosition(-1.28 + i * 0.85, 0.18, z);
    const add = (geo, color, x, y, h, rx = 0, rz = 0) => {
      const g = geo.clone().applyMatrix4(m4.makeRotationFromEuler(e.set(rx, 0, rz)).setPosition(x, y, h)).applyMatrix4(man), c = new THREE.Color(color), n = g.attributes.position.count;
      g.setAttribute('color', new THREE.BufferAttribute(Float32Array.from({ length: 3 * n }, (_, k) => [c.r, c.g, c.b][k % 3]), 3)); parts.push(g);
    };
    add(leg, 0x2b3440, 0.1, 0, 0.42); add(leg, 0x2b3440, -0.1, 0, 0.42); add(torso, shirt[i], 0, 0, 1.12);
    for (const s of [1, -1]) add(arm, shirt[i], s * 0.19, 0.14, 1.12, -0.25, s * 0.35);
    add(new THREE.BoxGeometry(0.2, 0.06, 0.15), 0x17181a, 0, 0.36, 1.1);
    add(head, skin[i], 0, 0.02, 1.55); add(cap, shirt[i], 0, 0.02, 1.57); add(new THREE.BoxGeometry(0.17, 0.14, 0.015), shirt[i], 0, 0.17, 1.585);
  }
  return new THREE.Mesh(mergeGeometries(parts), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85 }));
}
