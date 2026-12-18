// Build the race replay into dist/: race.html (the page, with the bundled viewer inline; three.js loads from a
// CDN through an import map) and data/ (manifest.json plus the gzipped recordings from sdc/race/record.py).
//
//   node build.mjs [--data ../runs/race] [--main e5] [--serve]
import { build } from 'esbuild';
import fs from 'fs';
import path from 'path';
import zlib from 'zlib';
import http from 'http';

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const DATA = arg('--data', '../../runs/race');
const THREE_VER = '0.180.0';

// what each recorded car is (keys: the recording's name)
const CARS = {
  teacher: { label: 'Teacher', short: 'Teacher', what: 'the rule-based driver the sensor cars learn from. It reads the sim\'s true state (its place on the track, speed, attitude), which a real car can\'t.' },
  base: { label: 'Base sensor car', short: 'Base', what: 'Phase 4.6\'s sensor-only students (two GRU networks, averaged), driving from the car\'s own sensors.' },
  e4: { label: 'E4 sensor car', short: 'E4', what: 'Phase 4.7 E4\'s sensor-only students (two GRU networks, averaged), copying the re-tuned teacher.' },
  p50e7: { label: 'Phase 4.7 map car (E7 18M)', short: 'P4.7 map', what: 'a test car, not the champion: a sensors-only student of the privileged RL racer (the E7 type, like E7c), trained further with RL, that also reads its own out-lap map of the turns: the curvature 0 to 13 m ahead of its dead-reckoned odometer, re-synced at each kicker. After a crash the marshal does not tell it where it is, so its map can be out of step until the next kicker. On the worn track (truggy3).' },
  p49track2: { label: 'Phase 4.7 racer (track2 12M)', short: 'P4.7 track2', what: 'a test car, not the champion: Phase 4.7\'s two-layer racer (an upper network trained 12M steps on the worn track steering a frozen lower driver), on the full-size truggy with the worn surface (a grippy groove on the racing line, braking bumps). Recorded on its own loops from the selection set, against the teacher on the same surface.' },
  e7c: { label: 'E7c sensor car', short: 'E7c', what: 'the champion: a sensors-only student of the privileged RL racer, trained further with RL on its own (Phase 4.7 E7c), on the full-size truggy with the skid chassis. The first sensor car to beat the teacher.' },
  e7: { label: 'E7 sensor car', short: 'E7', what: 'the final car: a sensors-only student of the privileged RL racer, then trained further with RL on its own (Phase 4.7 E7), on the full-size truggy.' },
  e5: { label: 'E5 sensor car', short: 'E5', what: 'Phase 4.7 E5\'s sensor-only students (two GRU networks, averaged), copying the privileged RL racer.' },
};

const files = fs.readdirSync(DATA).filter((f) => f.endsWith('.json.gz'));
const read = (f) => JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(DATA, f))));
// races: <car>-<loop>.json.gz, or <car>-<loop>-<tag>.json.gz for another condition (e.g. low: a low-grip draw);
// one entry per (loop, tag); the track file is per loop
const loops = {}, tracks = {};
for (const f of files) {
  const m = f.match(/^(.+?)-(\d+)(?:-([a-z]+))?\.json\.gz$/);
  if (!m) continue;
  const [, name, seed, tag = ''] = m;
  if (name === 'track') { const T = read(f); tracks[seed] = { track: f, length: T.length, jumps: T.jumps.length }; continue; }
  const key = `${seed}${tag ? '-' + tag : ''}`;
  loops[key] ??= { seed: +seed, tag, races: {} };
  loops[key].races[name] = f;
}
for (const l of Object.values(loops)) {
  Object.assign(l, tracks[l.seed] ?? {});
  const r = read(Object.values(l.races)[0]);
  l.grip = r.phys?.friction ?? 1.0;                  // the race's tyre-ground friction (1.0 = nominal)
  l.dr = r.dr ?? null;
}
const list = Object.values(loops).filter((l) => l.track && Object.keys(l.races).length).sort((a, b) => (a.tag > b.tag) - (a.tag < b.tag) || a.seed - b.seed);
const names = [...new Set(list.flatMap((l) => Object.keys(l.races)))];
const main = arg('--main', names.find((n) => n !== 'teacher') ?? names[0]);
// loops without the main car (a test car's own loops): the newest test car leads, the others and the teacher are rivals
const PREF = ['p50e7', 'p49track2'];
for (const l of list) if (!l.races[main]) {
  const cand = Object.keys(l.races).filter((n) => n !== 'teacher').sort((a, b) => (PREF.indexOf(a) + 1 || 99) - (PREF.indexOf(b) + 1 || 99));
  l.main = cand[0] ?? 'teacher';
  l.rivals = Object.keys(l.races).filter((n) => n !== l.main).sort((a, b) => (b === 'teacher') - (a === 'teacher'));
}
const sample = read((list.find((l) => l.races[main]) ?? list[0]).races[main] ?? Object.values(list[0].races)[0]);
const lows = list.filter((l) => l.tag === 'low');
const manifest = {
  main, rivals: names.filter((n) => n !== main && list.every((l) => l.races[n] || l.main === n)).sort((a, b) => (b === 'teacher') - (a === 'teacher')), laps: sample.laps, crash_s: sample.crash_s,
  cars: Object.fromEntries(names.map((n) => [n, CARS[n] ?? { label: n, short: n, what: 'a recorded car.' }])),
  loops: list,
  how: `<b>Recorded, not re-simulated.</b> Each race ran in the project's MuJoCo sim (sdc/race/record.py) with ${sample.geom && sample.geom.wheel_r > 0.06 ? 'the full-size 1/8 truggy (380 mm wheelbase, 143 mm tyres)' : 'the Phase 4.7 truggy'}, steering expo 0.4 for the sensor cars, and ${sample.dr === null ? 'nominal physics (normal grip, an average car)' : 'one physics draw from the ' + sample.dr + ' range'} kept for the whole race${lows.length ? ` (the low-grip races: one draw from the gate range with grip ${lows.map((l) => l.grip.toFixed(2)).join(' and ')}; grip bands: low up to 0.78, high above 1.02)` : ''}. Poses, suspension, steering and controls were saved 25 times a second, and this page plays them back. <b>Scoring:</b> total time for ${sample.laps} laps, plus ${sample.crash_s} s for each crash: rolled over, off the lane, stuck, or spun round (facing backwards for half a second). After a crash the car sits out the penalty, then a marshal puts it back on the centre line at the furthest point it reached (or ${9} m before the kicker if it crashed on a jump), and its memory restarts. <b>The ghost</b> replays the fastest lap so far. <b>The rival</b> is a separate recording on the same loop. The two cars never touch. The loops are validation loops ${[...new Set(list.filter((l) => !l.main).map((l) => l.seed))].join(', ')}${list.some((l) => l.main) ? `; the test car${'s'.repeat(new Set(list.filter((l) => l.main).map((l) => l.main)).size > 1)} ran on selection loops ${[...new Set(list.filter((l) => l.main).map((l) => l.seed))].join(', ')} with the worn track (truggy3)` : ''}. <b>Landing into a crash:</b> when a crash follows a jump landing within 4 s, its slow-motion replay starts at the landing, and the timeline marks that landing. The track, terrain and car look come from the rc-racer game.`,
};

fs.mkdirSync('dist/data', { recursive: true });
fs.rmSync('dist/data', { recursive: true, force: true }); fs.mkdirSync('dist/data', { recursive: true });
for (const l of list) for (const f of [l.track, ...Object.values(l.races)])   // base64 text: artifacts serve text, not .gz
  fs.writeFileSync(path.join('dist/data', `${f}.txt`), fs.readFileSync(path.join(DATA, f)).toString('base64'));
fs.writeFileSync('dist/data/manifest.json', JSON.stringify(manifest, null, 1));

const out = await build({ entryPoints: ['src/main.js'], bundle: true, format: 'esm', write: false, minify: true, target: 'es2020', external: ['three', 'three/addons/*'], logLevel: 'warning' });
const js = out.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');
const page = fs.readFileSync('src/page.html', 'utf8');
fs.writeFileSync('dist/race.html', `${page}
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@${THREE_VER}/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@${THREE_VER}/examples/jsm/"}}</script>
<script type="module">${js}</script>
`);
console.log(`dist/race.html (${(js.length / 1024).toFixed(0)} KB js), ${list.length} loops, cars ${names.join(', ')}, main ${main}`);

if (process.argv.includes('--serve')) {   // a static server that wraps race.html in a document, as the artifact host does
  const types = { '.json': 'application/json', '.txt': 'text/plain', '.html': 'text/html' };
  http.createServer((req, res) => {
    let p = decodeURIComponent(req.url.split('?')[0]);
    if (p === '/') { res.setHeader('content-type', 'text/html'); return res.end(`<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><style>*,*::before,*::after{box-sizing:border-box}body{margin:0}[hidden]{display:none!important}</style></head><body>${fs.readFileSync('dist/race.html', 'utf8')}</body></html>`); }
    const f = path.join('dist', p);
    if (!fs.existsSync(f)) { res.statusCode = 404; return res.end(); }
    res.setHeader('content-type', types[path.extname(f)] ?? 'application/octet-stream');
    fs.createReadStream(f).pipe(res);
  }).listen(8124, () => console.log('http://localhost:8124'));
}
