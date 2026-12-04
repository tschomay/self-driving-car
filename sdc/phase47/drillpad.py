"""Phase 4.7 two-layer test, step 1: the drill pad (owner's drills, 2026-11-28) and a lower layer that drives to orders.

The owner's drills for a new car:
  dog bone   "acceleration and braking in the straights, and then tight corners, short tight corners, and a little
             bit more of sustained corners along the wishbone": two straights joined at each end by a teardrop (a
             short kink out, then a long turn back round).
  four cone  "a straightaway on one side of the cones, and then wrap the end, weave back through the next cone, and
             past the next 2 before turning around again into the straightaway": straight, hairpin, an S-bend,
             a short straight, a wider sustained turn back onto the straight.
Both are flat loops (no jumps, banks or roughness) with the race loops' 3 m lane, drawn at random sizes per seed
(DRILL0 + k: even k dog bone, odd k four cone), half of them driven the other way round.

`install()` makes sdc.jumps.loop.make return a drill pad for seeds >= DRILL0, so JumpCar drives them like any loop.
"""

from __future__ import annotations

import numpy as np

from sdc.jumps import course as crs
from sdc.jumps import loop as lp

DRILL0 = 900_000
EVAL_DRILLS = list(range(DRILL0, DRILL0 + 20))          # fixed drill exam (10 of each)
TRAIN_DRILLS = list(range(DRILL0 + 1000, DRILL0 + 3000))
JUMP0 = DRILL0 + 10_000                                 # the same pads with jumps on the straights (combine stage)
EVAL_JUMP = list(range(JUMP0, JUMP0 + 20))
TRAIN_JUMP = list(range(JUMP0 + 1000, JUMP0 + 3000))


def add_jumps(rng, kappa, z, want):
    """A jump (the race loops' kinds and sizes) on each of the `want` longest straights: 10 m run-up, at least 4 m
    flat after. z is the profile, raised in place. None if they do not fit."""
    n = len(kappa)
    x = np.arange(n) * lp.DS
    jumps = []
    for a, k in sorted(lp._runs(np.abs(kappa) < lp.STRAIGHT), key=lambda r: -r[1])[:want]:
        s0, s1 = a * lp.DS, (a + k) * lp.DS
        if a + k > n:                     # the straight that holds the line wraps past the end
            s0, s1 = s0 - n * lp.DS, s1 - n * lp.DS
        pos = s0 + 10.0 + rng.uniform(0, max(s1 - 4.0 - s0 - 10.0 - 12.0, 0.0))
        j = crs.build_jump(rng, x, z, pos, lp.KINDS)
        if j.end > s1 - 3.0 or j.end > n * lp.DS - 6.0:
            return None
        jumps.append(j)
    if len(jumps) < want:
        return None
    return sorted(jumps, key=lambda j: j.start)


def _path(segs, ds=lp.DS):
    """Points along (length, curvature) segments from the origin, heading +x."""
    pts, x, y, th = [], 0.0, 0.0, 0.0
    for length, k in segs:
        for _ in range(max(1, int(round(length / ds)))):
            pts.append((x, y))
            th += k * ds
            x += np.cos(th) * ds
            y += np.sin(th) * ds
    return np.array(pts), np.array([x, y])


def _dogbone(rng):
    L = rng.uniform(18, 30)                # straight
    R = rng.uniform(3.3, 5.0)              # the sustained turn round the end
    rk = rng.uniform(4.0, 8.0)             # the kink out before it
    b = np.deg2rad(rng.uniform(25, 55))
    end = [(rk * b, -1 / rk), (R * (np.pi + 2 * b), 1 / R), (rk * b, -1 / rk)]
    return [(L, 0.0)] + end + [(L, 0.0)] + end


def _fourcone(rng):
    L1 = rng.uniform(22, 32)               # the straightaway
    r1 = rng.uniform(3.2, 3.8)             # wrap the end cone
    rw = rng.uniform(3.5, 5.0)             # weave through the next cone
    g = np.deg2rad(rng.uniform(35, 60))
    weave = [(rw * g, -1 / rw), (rw * 2 * g, 1 / rw), (rw * g, -1 / rw)]
    _, e = _path(weave)
    wx, dy = abs(e[0]), abs(e[1])          # the weave's length along the straight and its sideways shift
    r2 = r1 + dy / 2                       # the wider turn back onto the straight closes the loop
    L2 = L1 - wx
    return [(L1, 0.0), (np.pi * r1, 1 / r1)] + weave + [(L2, 0.0), (np.pi * r2, 1 / r2)]


def make(seed: int) -> lp.LoopCourse:
    """The drill pad for `seed` (>= DRILL0): a flat LoopCourse; from JUMP0, a jump on each straight (dog bone) or on
    the straightaway (four cone)."""
    jumpy = seed >= JUMP0
    k = seed - (JUMP0 if jumpy else DRILL0)
    rng = np.random.default_rng([int(seed), 47])
    for _ in range(500):
        segs = _dogbone(rng) if k % 2 == 0 else _fourcone(rng)
        pts, end = _path(segs)
        if np.linalg.norm(end) > 0.3:      # not closed (should not happen)
            continue
        if rng.random() < 0.5:
            pts = pts[::-1]
        dense, _ = lp._resample(pts, lp.DS)
        dense = lp._blur(dense, 0.4 / lp.DS)   # ease the straight-to-arc steps a little
        center, length = lp._resample(dense, lp.DS)
        got = lp._checked(center)
        if got is None:
            continue
        center, kappa = got
        n = len(center)
        runs = sorted(lp._runs(np.abs(kappa) < lp.STRAIGHT), key=lambda r: -r[1])
        line = (runs[0][0] + int(1.0 / lp.DS)) % n                       # the line: 1 m into the longest straight
        center, kappa = np.roll(center, -line, 0), np.roll(kappa, -line)
        heading, _, _ = lp._geometry(center)
        z = np.zeros(n)
        jumps = []
        if jumpy:
            jumps = add_jumps(rng, kappa, z, 2 if k % 2 == 0 else 1)
            if jumps is None:
                continue
        return lp.LoopCourse(seed=seed, center=center, heading=heading, kappa=kappa, length=n * lp.DS,
                             profile=z, rough=np.zeros(n), bank=np.zeros(n), jumps=jumps, whoops=(0.0, 0.0))
    raise RuntimeError(f"no drill pad for seed {seed}")


_orig = None


def install():
    global _orig
    if _orig is None:
        _orig = lp.make
        lp.make = lambda seed, *a, **kw: make(seed) if seed >= DRILL0 else _orig(seed, *a, **kw)
