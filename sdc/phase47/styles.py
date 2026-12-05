"""Phase 4.7: which recovery style works on this car? Scripted styles on the skill exam's troubles (owner, 2026-12-01:
"Probably best to do some wide experimentation and see what works best").

    SDC_REAL=truggy3 python -m sdc.phase47.styles [--reps 120] [--skills power,fishtail,yawkick,shove]

From the trouble's start to 1.5 s after it ends, a style drives; otherwise FollowOrders. Styles may read the true
slip angle (this asks what works, not what the sensors allow). Speed is the wheel-speed estimate (the slower axle)
for every style, as the net would see it. Snap-back: after the slip first falls under 6 deg, the slip later passes
8 deg the other way.

  follow     FollowOrders: feed-forward plus yaw-rate tracking (gain 0.3), its speed loop
  fast       as follow, yaw-rate gain 0.6 (unwinds faster)
  slow       as follow, yaw-rate gain 0.15
  straight   wheels straight, throttle 0.5, until the slip is under 6 deg ("let go of steering and corner using throttle")
  hard       full opposite lock and throttle 0.5 until the yaw rate turns back toward the path, then follow ("hard
             counter steer plus throttle")
  lift       as follow, throttle held at 0 (a full lift)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from multiprocessing import Pool

import numpy as np

from sdc.phase47 import lower as lo
from sdc.phase47 import skills as sk

STYLES = ("follow", "fast", "slow", "straight", "hard", "lift")
_orig_follow = lo.follow
_orig_begin = sk.Trouble.begin


def _speed(car):
    w = car.d.qvel[car.spin_dof] * car.wheel_r
    return float(min(w[:2].mean(), w[2:].mean()))


def _yaw_follow(car, vs, k, s, gain):
    v = max(_speed(car), 0.5)
    w = float(car.d.qvel[5])
    steer = np.arctan(lo.WHEELBASE * k) / lo.cr.STEER_MAX - gain * (w - v * k)
    thr = 0.8 * (vs - v) + 0.06 * vs
    return np.array([np.clip(steer, -1, 1), np.clip(thr, -1, 1)], np.float32)


def make_follow(style):
    def follow(car, vs, k, s):
        tr = getattr(car, "_tr", None)
        live = tr is not None and tr.start is not None and car.t < tr.end + 75
        if not live:
            return _yaw_follow(car, vs, k, s, 0.3)
        slip = sk._slip(car)
        if style == "follow":
            return _yaw_follow(car, vs, k, s, 0.3)
        if style == "fast":
            return _yaw_follow(car, vs, k, s, 0.6)
        if style == "slow":
            return _yaw_follow(car, vs, k, s, 0.15)
        if style == "lift":
            a = _yaw_follow(car, vs, k, s, 0.3)
            a[1] = 0.0
            return a
        if style == "straight":   # from when the slide passes 6 deg until it is back under 6 deg
            if abs(slip) > np.deg2rad(6):
                car._slid = True
            if getattr(car, "_slid", False) and not getattr(car, "_done", False):
                if abs(slip) > np.deg2rad(6):
                    return np.array([0.0, 0.5], np.float32)
                car._done = True
            return _yaw_follow(car, vs, k, s, 0.3)
        if style == "hard":
            w, v = float(car.d.qvel[5]), max(_speed(car), 0.5)
            excess = w - v * k                      # rotation beyond what the path asks
            if not getattr(car, "_done", False) and abs(excess) > 0.3:
                return np.array([-np.sign(excess), 0.5], np.float32)
            car._done = True
            return _yaw_follow(car, vs, k, s, 0.3)
        raise ValueError(style)
    return follow


def one(args):
    style, skill, k = args
    lo.follow = make_follow(style)
    trace = []

    def begin(self, c):
        _orig_begin(self, c)
        c._tr = self
        cls = type(c)
        if not hasattr(cls, "_style_step"):
            cls._style_step = cls.step

        def step(a, *x, _c=c):
            if _c.t >= self.start and _c.t < self.end + 100:
                trace.append(sk._slip(_c))
            return cls._style_step(_c, a, *x)
        c.step = step
    sk.Trouble.begin = begin
    out = sk.rep(skill, k, None)
    snap = False
    tr = np.array(trace)
    if len(tr):
        i0 = int(np.argmax(np.abs(tr)))
        sign = np.sign(tr[i0])
        calm = np.nonzero(np.abs(tr[i0:]) < np.deg2rad(6))[0]
        if len(calm):
            snap = bool((tr[i0 + calm[0]:] * -sign > np.deg2rad(8)).any())
    out["snap"] = snap
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=120)
    ap.add_argument("--skills", default="power,fishtail,yawkick,shove")
    ap.add_argument("--styles", default=",".join(STYLES))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    skills = a.skills.split(",")
    res = {}
    with Pool(4, maxtasksperchild=20) as p:
        for style in a.styles.split(","):
            for skill in skills:
                rs = p.map(one, [(style, skill, k) for k in range(a.reps)])
                low = [r for r in rs if r["friction"] <= 0.78]
                res[f"{style}/{skill}"] = dict(
                    pass_=round(float(np.mean([r["pass"] for r in rs])), 3),
                    crash=round(float(np.mean([r["crash"] for r in rs])), 3),
                    low_pass=round(float(np.mean([r["pass"] for r in low])), 3) if low else None,
                    snap=round(float(np.mean([r["snap"] for r in rs])), 3))
                print(style, skill, res[f"{style}/{skill}"], flush=True)
    if a.out:
        old = json.load(open(a.out)) if Path(a.out).exists() else {}
        json.dump({**old, **res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
