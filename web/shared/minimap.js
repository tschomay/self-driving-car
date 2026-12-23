// The loop from above on a small canvas, with the cars on it: the game's menu and HUD, and the replay's HUD.
/** dots: [{ x, y, color, lead }], drawn last to first; `lead` gets a white ring. */
export function drawMap(cv, c, dots = []) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2), w = cv.clientWidth, h = cv.clientHeight;
  if (!w || !h) return;
  const g = cv.getContext('2d'), size = `${w}x${h}x${dpr}`;
  // the track itself only changes with the loop or the canvas size: draw it once, then stamp it
  if (cv.mapOf !== c || cv.mapSize !== size) { cv.mapOf = c; cv.mapSize = size; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.base = track(c, w, h, dpr); }
  g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, cv.width, cv.height); g.drawImage(cv.base.img, 0, 0);
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  for (let i = dots.length - 1; i >= 0; i--) {
    const d = dots[i];
    g.beginPath(); g.arc(cv.base.X(d.x), cv.base.Y(d.y), d.lead ? 4.6 : 3.6, 0, 7); g.fillStyle = d.color; g.fill();
    g.strokeStyle = d.lead ? '#fff' : 'rgba(16,20,18,0.85)'; g.lineWidth = d.lead ? 1.8 : 1.2; g.stroke();
  }
}

function track(c, w, h, dpr) {
  const img = document.createElement('canvas'); img.width = Math.round(w * dpr); img.height = Math.round(h * dpr);
  const g = img.getContext('2d'); g.scale(dpr, dpr);
  let lx = Infinity, ly = Infinity, hx = -Infinity, hy = -Infinity;
  for (const p of c.pts) { lx = Math.min(lx, p[0]); hx = Math.max(hx, p[0]); ly = Math.min(ly, p[1]); hy = Math.max(hy, p[1]); }
  const pad = 10, sc = Math.min((w - 2 * pad) / (hx - lx), (h - 2 * pad) / (hy - ly));
  const X = (x) => w / 2 + (x - (lx + hx) / 2) * sc, Y = (y) => h / 2 - (y - (ly + hy) / 2) * sc;
  const css = getComputedStyle(document.documentElement), wd = Math.max(4, 3 * sc);
  const line = (a, b, col, width, cap = 'round') => {
    g.beginPath();
    for (let s = a; s <= b + 1e-6; s += 0.5) { const p = c.pointAt(s); if (s === a) g.moveTo(X(p.x), Y(p.y)); else g.lineTo(X(p.x), Y(p.y)); }
    g.strokeStyle = col; g.lineWidth = width; g.lineCap = cap; g.lineJoin = 'round'; g.stroke();
  };
  line(0, c.length, 'rgba(12,16,14,0.75)', wd + 2.5);
  line(0, c.length, css.getPropertyValue('--map-track'), wd);
  for (const j of c.jumps) line(j.start, Math.max(j.end, j.lip + 1), css.getPropertyValue('--chalk'), wd, 'butt');
  if (c.whoops && c.whoops[1] > c.whoops[0]) line(c.whoops[0], c.whoops[1], css.getPropertyValue('--map-whoops'), wd, 'butt');
  const p0 = c.pointAt(0), nx = -Math.sin(p0.heading), ny = Math.cos(p0.heading), r = 2.4;
  g.beginPath(); g.moveTo(X(p0.x + nx * r), Y(p0.y + ny * r)); g.lineTo(X(p0.x - nx * r), Y(p0.y - ny * r));
  g.strokeStyle = '#fff'; g.lineWidth = 2; g.lineCap = 'butt'; g.stroke();
  return { img, X, Y };
}
