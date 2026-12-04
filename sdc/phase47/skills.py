"""Phase 4.7 skill exams for the controls layer (owner, 2026-11-30: "start with training very basic and very
specific skills with the goal being just to learn the controls ... Each skill gets its own goal").

    SDC_REAL=truggy3 python -m sdc.phase47.skills [--net runs/p49-lower/ckpt/15237120.pt] [--reps 40]

Each skill: a pad, orders (speed v*, path curvature k*, as the drill layer takes them), a goal and a pass mark, over
`reps` exam reps at gate-range grip and physics (each rep its own pad size and physics draw).

  speed     oval, hold v* (3-9 m/s) along the straight              pass: mean |v - v*| <= 0.3 m/s, no crash
  brake     oval, cruise then stop at a cone (a_brake 2-3.5 m/s^2)   pass: stopped within 0.5 m of the cone
  circle    circle R 3-8 m at a_lat 2-4 m/s^2                       pass: mean |offset| <= 0.3 m after 3 s, no crash
  scurve    a weave (three S-bends), the drill planner's speeds     pass: yaw-rate error RMS <= 0.2 rad/s, no crash
  recovery  trouble made mid-drive (owner: "include dynamics and ask for a recovery"):
            shove    sideways kick of 1.5-2.5 m/s on the straight at speed
            yawkick  yaw-rate kick of 2-4 rad/s on the straight
            fishtail rear grip x0.5 for 1 s and a 1.5 rad/s yaw kick on the straight
            patch    all tyres x0.3-0.5 for 1.5 s on the circle
            push     front tyres x0.3 for 1 s on the circle (understeer)
            power    on the circle: rear wheels spun to 2-3x ground speed, a 1.8-2.8 rad/s yaw push into the turn,
                     and the throttle held full for only 0.16 s, so the car itself chooses how much to lift (owner:
                     "Lift a little bit keep some throttle (maybe 50%) and mostly counter steer, both at the same
                     time"); pass also needs 60% of the speed at the start kept at recovery
            lift     throttle forced to -0.6 for 0.3 s on the circle (lift-off oversteer)
            roll     roll-rate kick of 3-5 rad/s on the circle (a wheel lifts)
            pass: back under control (slip < 6 deg, pointing within 15 deg of the track, within 1 m of the centre
            line, held 0.3 s) within 1 s of the trouble ending, and no crash in the 3 s after.
  air       jump pad (an oval with a jump on each straight, the race loops' kinds and sizes), the jump's design
            speed into each kicker; in the air the order theta* is the slope where the car will land (owner: "generally
            you want to match whatever angle ground you're landing on")
            pass: every landing (0.15 s or more in the air) within 10 deg of the ground's slope, no crash
  skew      jump pad, the air orders; on one kicker's face, about 0.1 s before the lip, a yaw-rate kick of 4-6 rad/s
            (no teleport: the gyro feels it) so the car takes off turned and turning (owner: "If you take
            off at an angle, you can often straighten out in the air with steering and throttle/brake")
            pass: at that landing |yaw vs the track| <= 10 deg and the pitch within the air band, no crash
  Not examined yet (no order for them): intentional slides.
"""

from __future__ import annotations

import argparse
import os
import json
from multiprocessing import Pool

import numpy as np
import torch

from sdc.jumps import env as je
from sdc.jumps import course as crs
from sdc.jumps import loop as lp
from sdc.phase4 import train_rnn as trr
from sdc.phase47 import drillpad as dp
from sdc.phase47 import lower as lo

SKILL0 = 920_000
PADS = ("oval", "circle", "weave", "jump")
SKILLS = ("speed", "brake", "circle", "scurve", "shove", "yawkick", "fishtail", "patch", "push", "power", "lift", "roll", "air", "skew")
PAD_OF = dict(speed="oval", brake="oval", circle="circle", scurve="weave", shove="oval", yawkick="oval",
              fishtail="oval", patch="circle", push="circle", power="circle", lift="circle", roll="circle", air="jump", skew="jump")
AIR_DOWN, AIR_UP = 7.0, 12.0   # air exam band, deg against the ground at touchdown
TROUBLE_ON = dict(shove="oval", yawkick="oval", fishtail="oval", patch="circle", push="circle", power="circle",
                  lift="circle", roll="circle", skew="jump")
SKEW_KICK = (4.0, 6.0)   # skew: yaw-rate kick on the kicker face, rad/s
AIR_YAW = 10.0   # skew exam: |yaw vs the track| at landing, deg


# ---- pads ------------------------------------------------------------------------------------------------------

def _pad(kind, rng):
    if kind in ("oval", "jump"):
        L, R = rng.uniform(32, 40), rng.uniform(5, 7)
        return [(L, 0.0), (np.pi * R, 1 / R), (L, 0.0), (np.pi * R, 1 / R)]
    if kind == "circle":
        R = rng.uniform(3.2, 8.0)
        return [(2 * np.pi * R, 1 / R)]
    rw, g = rng.uniform(4.0, 7.0), np.deg2rad(rng.uniform(30, 50))
    weave = [(rw * g, -1 / rw)] + [(rw * 2 * g, s / rw) for s in (1, -1, 1, -1, 1)] + [(rw * g, -1 / rw)]
    _, e = dp._path(weave)
    r1 = rng.uniform(4.5, 6.0)
    return [(4.0, 0.0)] + weave + [(4.0, 0.0), (np.pi * r1, 1 / r1), (abs(e[0]) + 8.0, 0.0), (np.pi * r1, 1 / r1)]


def seed_of(kind, rep):
    return SKILL0 + 1000 * PADS.index(kind) + rep


def make(seed):
    kind = PADS[(seed - SKILL0) // 1000]
    rng = np.random.default_rng([int(seed), 48])
    for _ in range(200):
        pts, end = dp._path(_pad(kind, rng))
        if kind == "weave" and np.linalg.norm(end) > 0.3:     # close the weave's sideways shift on the far side
            continue
        if rng.random() < 0.5:
            pts = pts[::-1]
        dense, _ = lp._resample(pts, lp.DS)
        dense = lp._blur(dense, 0.4 / lp.DS)
        center, _ = lp._resample(dense, lp.DS)
        got = lp._checked(center)
        if got is None:
            continue
        center, kappa = got
        n = len(center)
        runs = sorted(lp._runs(np.abs(kappa) < lp.STRAIGHT), key=lambda r: -r[1])
        line = (runs[0][0] + int(1.0 / lp.DS)) % n if runs else 0
        center, kappa = np.roll(center, -line, 0), np.roll(kappa, -line)
        heading, _, _ = lp._geometry(center)
        z = np.zeros(n)
        jumps = []
        if kind == "jump":   # one jump on each straight, 10 m run-up, at least 4 m flat after
            x = np.arange(n) * lp.DS
            ok = True
            for a, k in sorted(lp._runs(np.abs(kappa) < lp.STRAIGHT), key=lambda r: -r[1])[:2]:
                s0, s1 = a * lp.DS, (a + k) * lp.DS
                if a + k > n:                     # the straight that holds the line wraps past the end
                    s0, s1 = s0 - n * lp.DS, s1 - n * lp.DS
                pos = s0 + 10.0 + rng.uniform(0, max(s1 - 4.0 - s0 - 10.0 - 12.0, 0.0))
                j = crs.build_jump(rng, x, z, pos, lp.KINDS)
                if j.end > s1 - 3.0 or j.end > n * lp.DS - 6.0:
                    ok = False
                    break
                jumps.append(j)
            if not ok or len(jumps) < 2:
                continue
            jumps.sort(key=lambda j: j.start)
        return lp.LoopCourse(seed=seed, center=center, heading=heading, kappa=kappa, length=n * lp.DS,
                             profile=z, rough=np.zeros(n), bank=np.zeros(n), jumps=jumps, whoops=(0.0, 0.0))
    raise RuntimeError(f"no skill pad for seed {seed}")


_orig = None


def install():
    global _orig
    dp.install()
    if _orig is None:
        _orig = lp.make
        lp.make = lambda seed, *a, **kw: make(seed) if seed >= SKILL0 else _orig(seed, *a, **kw)


# ---- one rep ---------------------------------------------------------------------------------------------------

def _slip(c):
    R = c.d.xmat[1].reshape(3, 3)
    v = c.d.qvel[:3]
    return float(np.arctan2(R[:, 1] @ v, max(abs(R[:, 0] @ v), 0.5)))


def _straight_ahead(course, x, ahead=8.0):
    return all(abs(course.curvature(x + d)) < 0.02 for d in np.arange(0.0, ahead, 1.0))


class Trouble:
    """The mid-drive trouble for one rep: when it starts (on the right part of the pad, at speed) and what it does."""

    def __init__(self, kind, rng):
        self.kind, self.rng = kind, rng
        self.t0 = rng.uniform(4.0, 7.0)   # earliest start, s
        self.start = self.end = None
        self.mu0 = None

    def due(self, c, s):
        if self.start is not None:
            return False
        if self.kind == "skew":   # on a kicker's face, about 0.1 s before the lip
            x = s["x"] % c.course.length
            return any(j.lip - 0.9 <= x <= j.lip - 0.5 for j in c.course.jumps) and not c.airborne
        if c.t * 0.02 < self.t0 or s["v_fwd"] < 3.0:
            return False
        return _straight_ahead(c.course, s["x"]) if TROUBLE_ON[self.kind] == "oval" else True

    def begin(self, c):
        r, k = self.rng, self.kind
        self.start = c.t
        dur = dict(shove=1, yawkick=1, fishtail=50, patch=75, push=50, power=8, lift=15, roll=1, skew=1)[k]
        self.end = c.t + dur
        side = r.choice([-1.0, 1.0])
        R = c.d.xmat[1].reshape(3, 3)
        if k == "shove":
            c.d.qvel[:3] += side * r.uniform(1.5, 2.5) * R[:, 1]
        elif k == "skew":   # a twist on the kicker's face (a rut, a wheel catching): takes off turning and turned
            c.d.qvel[5] += side * r.uniform(*SKEW_KICK)
        elif k == "yawkick":
            c.d.qvel[5] += side * r.uniform(2.0, 4.0)
        elif k == "roll":
            c.d.qvel[3] += side * r.uniform(3.0, 5.0)
        elif k == "fishtail":
            c.d.qvel[5] += side * 1.5
        elif k == "power":   # a power slide already under way: rear axle spinning, the tail stepping out
            turn = np.sign(c.d.qvel[5]) or side
            c.d.qvel[5] += turn * r.uniform(1.8, 2.8)
            v = max(float(R[:, 0] @ c.d.qvel[:3]), 1.0)
            for w in ("rl", "rr"):
                c.d.qvel[c.m.joint(f"{w}_spin").dofadr[0]] = r.uniform(2.0, 3.0) * v / c.wheel_r
            self.v0 = v
        if k in ("fishtail", "patch", "push"):
            self.mu0 = c._mu0.copy()
            f = dict(fishtail=np.array([1, 1, 0.5, 0.5]), push=np.array([0.3, 0.3, 1, 1]),
                     patch=np.full(4, r.uniform(0.3, 0.5)))[k]
            c._mu0 = self.mu0 * f

    def during(self, c):
        return self.start is not None and c.t < self.end

    def finish(self, c):
        if self.mu0 is not None:
            c._mu0 = self.mu0
            self.mu0 = None

    def override(self, a):
        if self.kind == "power":
            a[1] = 1.0
        elif self.kind == "lift":
            a[1] = -0.6
        return a


def _orders_for(skill, course, rng):
    """(speed plan along the pad, extra) for the skill."""
    if skill == "speed":
        vt = rng.uniform(3.0, 9.0)
        return lo._plan(course, 3.0, 3.0, vt), dict(v_target=vt)
    if skill == "brake":
        vt, ab = rng.uniform(5.0, 8.0), rng.uniform(2.0, 3.5)
        v = np.full(len(course.kappa), vt)
        cone = float(rng.uniform(26.0, 30.0))       # along the first straight
        s = np.arange(len(v)) * course.ds
        v = np.minimum(v, np.sqrt(2 * ab * np.clip(cone - s, 0, None)))
        v[s >= cone] = 0.0
        return v, dict(cone=cone, v_target=vt, a_brake=ab)
    if skill in ("circle", "patch", "push", "power", "lift", "roll"):
        R = 1.0 / max(abs(float(np.median(course.kappa))), 1e-3)
        al = rng.uniform(2.0, 4.0) if skill == "circle" else rng.uniform(2.5, 3.5)
        return np.full(len(course.kappa), np.sqrt(al * R)), dict(R=R, a_lat=al)
    if skill == "scurve":
        return lo._plan(course, 3.0, 3.0, 8.0), {}
    if skill in ("air", "skew"):   # each jump's design speed from 6 m before its kicker to its end
        v = lo._plan(course, 3.0, 3.0, 8.0)
        xs = np.arange(len(v)) * course.ds
        for j in course.jumps:
            v[(xs >= j.start - 6.0) & (xs <= j.end)] = j.design_speed
        return v, {}
    return lo._plan(course, 3.0, 3.0, rng.uniform(6.0, 8.0)), {}     # straight-line troubles: 6-8 m/s


class Giver(lo.Orders):
    def __init__(self, v):
        super().__init__(race=False)
        self.v = v


def rep(skill, k, net_path):
    """One exam rep: dict(skill, pass, crash, score, ...)."""
    torch.set_num_threads(1)
    install()
    seed = seed_of(PAD_OF[skill], k)
    b = je.JumpBatch(1, courses=[seed], **dict(lo.drill_env(True), max_steps=1500))
    c = b.cars[0]
    rng = np.random.default_rng([seed, SKILLS.index(skill), 3])
    base = c.reset(x0=0.0)
    v_plan, info = _orders_for(skill, c.course, rng)
    giver = Giver(v_plan)
    net = None
    if net_path:
        net = trr.RecurrentActorCritic(obs_dim=b.obs_dim + lo.N_ORD)
        lo.load_net(net, net_path)
        h, started = net.init_memory(1), torch.ones(1)
    trouble = Trouble(skill, rng) if skill in TROUBLE_ON else None
    T = dict(speed=900, brake=900, circle=600, scurve=1000, air=1000, skew=1000).get(skill, 750)
    skew_land = None
    lands, air_t = [], 0
    ev, er, off, stop_x = [], [], [], None
    rec_t, ok_run, after_end, stopped = None, 0, None, 0
    reason, v_rec = None, None
    for t in range(T):
        vs, kk, s = giver(c)
        if net is not None:
            with torch.no_grad():
                x = lo._t(np.concatenate([base, lo.order_feats(vs, kk, getattr(c, "th_order", 0.0))])[None])
                a_in, _, h = net.step(x, h, started)
                a = np.tanh(net.actor(a_in).numpy()[0])
            started = torch.zeros(1)
        else:
            if os.environ.get("SDC_HONEST"):
                w = c.d.qvel[c.spin_dof] * c.wheel_r
                s = dict(s, v_fwd=float(min(w[:2].mean(), w[2:].mean())))
            a = lo.follow(c, vs, kk, s)
        if trouble is not None:
            if trouble.due(c, s):
                trouble.begin(c)
            if trouble.during(c):
                a = trouble.override(a.copy())
            elif trouble.start is not None and after_end is None:
                trouble.finish(c)
                after_end = c.t
        was_air = c.airborne
        _, te, tr, reason = c.step(a, 0.0, 10**6, 0.0, 0.0)
        base = c.obs()
        s = c.state()
        air_t = air_t + 1 if c.airborne else air_t
        if was_air and not c.airborne:
            if air_t >= 8:   # 0.16 s or more in the air
                lands.append(float(np.rad2deg(s["pitch"] - np.arctan(c.course.slope(s["x"])))))
                if trouble is not None and trouble.kind == "skew" and trouble.start is not None and skew_land is None:
                    skew_land = (float(np.rad2deg(s["yaw"])), lands[-1])
            air_t = 0
        e_v = s["v_fwd"] - vs
        e_r = float(c.d.qvel[5]) - s["v_fwd"] * kk
        straight = _straight_ahead(c.course, s["x"], 4.0) and abs(c.course.curvature(s["x"] - 2.0)) < 0.02
        if skill == "speed" and c.t * 0.02 > 3.0 and straight and abs(vs - info["v_target"]) < 1e-6:
            ev.append(abs(e_v))
        if skill == "brake" and stop_x is None and s["x"] > 5.0 and s["v_fwd"] < 0.2:
            stop_x = s["x"]
        if skill == "circle" and c.t * 0.02 > 3.0:
            off.append(abs(s["y"]))
        if skill == "scurve":
            er.append(e_r * e_r)
        if after_end is not None and rec_t is None:
            ok_run = ok_run + 1 if (abs(_slip(c)) < np.deg2rad(6) and abs(s["yaw"]) < np.deg2rad(15)
                                    and abs(s["y"]) < 1.0) else 0
            if ok_run >= 15:
                rec_t = (c.t - 15 - after_end) * 0.02
                v_rec = s["v_fwd"]
        # laps of the pad go on: past the line the env reports "finished" every step, so crashes are checked here
        if abs(s["y"]) > 1.5 or s["up_z"] < 0.2:
            reason = "off the lane" if abs(s["y"]) > 1.5 else "rolled over"
            break
        if reason == "stuck" and skill != "brake":
            break
        if tr:
            break
        if skill == "brake" and stop_x is not None:
            stopped += 1
            if stopped > 25:
                break
        if after_end is not None and c.t - after_end > 150:
            break
    crash = reason in ("off the lane", "rolled over") or (reason == "stuck" and skill != "brake")
    out = dict(skill=skill, rep=k, crash=bool(crash), reason=reason, friction=round(float(c.phys.friction), 3))
    if skill == "speed":
        out["score"] = float(np.mean(ev)) if ev else float("nan")
        out["pass"] = bool(ev) and out["score"] <= 0.3 and not crash
    elif skill == "brake":
        out["score"] = abs(stop_x - info["cone"]) if stop_x is not None else float("nan")
        out["signed"] = float(stop_x - info["cone"]) if stop_x is not None else float("nan")
        out["pass"] = stop_x is not None and out["score"] <= 0.5 and not crash
    elif skill == "circle":
        out["score"] = float(np.mean(off)) if off else float("nan")
        out["pass"] = bool(off) and out["score"] <= 0.3 and not crash
    elif skill == "skew":
        out["score"] = abs(skew_land[0]) if skew_land else float("nan")
        out["pass"] = (skew_land is not None and abs(skew_land[0]) <= AIR_YAW
                       and -AIR_DOWN <= skew_land[1] <= AIR_UP and not crash)
    elif skill == "air":
        out["score"] = float(np.max(np.abs(lands))) if lands else float("nan")
        out["landings"] = [round(v, 1) for v in lands]
        out["pass"] = bool(lands) and all(-AIR_DOWN <= v <= AIR_UP for v in lands) and not crash
    elif skill == "scurve":
        out["score"] = float(np.sqrt(np.mean(er)))
        out["pass"] = out["score"] <= 0.2 and not crash
    else:
        out["score"] = rec_t if rec_t is not None else float("nan")
        out["started"] = trouble.start is not None
        out["pass"] = trouble.start is not None and rec_t is not None and rec_t <= 1.0 and not crash
        if skill == "power" and trouble.start is not None:   # recovered while still driving, not by stopping
            out["kept"] = round(v_rec / trouble.v0, 3) if v_rec is not None else float("nan")
            out["pass"] = out["pass"] and v_rec >= 0.6 * trouble.v0
    out.update({k2: round(float(v2), 3) for k2, v2 in info.items()})
    return out


def _job(args):
    return rep(*args)


def exam(net_path=None, reps=40, procs=4, skills=SKILLS):
    jobs = [(s, k, net_path) for s in skills for k in range(reps)]
    with Pool(procs) as p:
        res = p.map(_job, jobs, chunksize=1)
    summary = {}
    for s in skills:
        r = [x for x in res if x["skill"] == s]
        sc = [x["score"] for x in r if np.isfinite(x["score"])]
        summary[s] = dict(pass_=round(float(np.mean([x["pass"] for x in r])), 3),
                          crash=round(float(np.mean([x["crash"] for x in r])), 3),
                          median=round(float(np.median(sc)), 3) if sc else None,
                          low_pass=round(float(np.mean([x["pass"] for x in r if x["friction"] <= 0.78] or [np.nan])), 3))
    return summary, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="runs/p49-lower/ckpt/15237120.pt")
    ap.add_argument("--follow", action="store_true", help="FollowOrders (the hand-written controller) instead")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--skills", default=",".join(SKILLS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    summary, res = exam(None if a.follow else a.net, a.reps, a.procs, a.skills.split(","))
    for s, v in summary.items():
        print(s, v, flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(summary=summary, reps=res), f, default=float)


if __name__ == "__main__":
    main()
