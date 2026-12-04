"""Phase 4.7 two-layer test, step 1: the lower layer learns car control on the drill pad (sdc/phase47/drillpad.py).

    SDC_REAL=truggy3 python -m sdc.phase47.lower --out runs/p49-lower [--hours 12] [--set key=value ...]

Owner (2026-11-28): "the teacher is doing certain skills and drills ... and the RL learner is applying that basic
driving capability to the track". The lower layer takes orders and works the controls; an upper layer (later)
races the track by giving the orders.

  orders   target speed v* and target path curvature k* (turn rate = speed x k*). On the drill pad an order giver
           that sees the true state draws them: k* = the curve 0.15 s ahead plus a pull back to the lane centre;
           v* = a speed plan from a cornering budget, braking and top speed drawn per episode (some above what
           the grip allows, so the car has to learn when an order can't be met). On the race loops (the test) the
           same k*, and v* is the teacher's target speed (LoopExpert: jump speeds, corner speeds).
  inputs   the sensors-only car's inputs (parts sensors, attitude, angled ToF; nothing about grip) plus the two
           orders. Its own GRU memory, as the students'.
  reward   per step 0.1 - 0.03 (v - v*)^2 - 0.3 (yaw rate - v k*)^2 (at least -1); a crash (off the lane, rolled
           over, stuck) -10 and ends the drill. A drill is 30 s; a lap of the pad is not an ending.
  car      truggy3 without the worn-track surface (the pad is flat and even): the motor's rotor and centre diff,
           4WD, skids, size8. Grip from the training range, so the memory has to feel it.
  learning (1) copy an order-following controller (the teacher's speed and steering loops without the lane
           feedback: FollowOrders) with DAgger, then (2) PPO, the owner's GAE and losses, with a critic that sees
           the true state and grip (training only), as E7.
  scores   every eval_every steps: the drill exam (20 fixed pads, gate range, fixed order plans: crashes and
           tracking errors) and the track test (the 150 selection runs on truggy3, the teacher's orders, gate
           range; in the air the teacher's air control drives, since the pad has no jumps). Race time as the
           phase goal (20 x median lap + 20 x crash rate x 7 s) against the teacher's 579.5 s on truggy3.
"""

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sdc.jumps import car as cr
from sdc.jumps import env as je
from sdc.jumps import real as rl
from sdc.jumps.driver import landing_slope
from sdc.phase1 import my_ppo as owner
from sdc.phase4 import my_gru
from sdc.phase4 import train_rnn as trr
from sdc.phase46 import common as cm
from sdc.phase46.bc_loop import student_env
from sdc.phase46.teacher import WHEELBASE, LoopExpert
from sdc.phase47 import drillpad as dp
from sdc.phase47 import e2_prep
from sdc.phase47 import racer as rc
from sdc.phase47.train_residual import REAL, env_kw

CFG = dict(workers=3, cars=64, n_steps=256, n_seq_batch=64, n_epochs=4, lr=1e-4, bc_lr=3e-4, critic_lr=3e-4,
           gamma=0.99, lam=0.95, clip=0.2, max_grad_norm=0.5, std=0.15, bc_steps=3_000_000, critic_warmup=500_000,
           eval_every=3_000_000, crash_pen=10.0, w_v=0.03, w_r=0.3, alive=0.1, drill_s=30.0,
           skills=0, trouble_p=0.5, init="", track=1, coach=0.0, trouble_w="", coach_lift=0, coach_power=1.0, coach_honest=0, w_land=10.0, land_down=2.0, pad_w="", coach_raw=0, coach_brake=0)
# skills=1 (owner, 2026-11-30: skills first, each with its own goal; "include dynamics and ask for a recovery"):
# half the cars on skill pads (sdc/phase47/skills.py: oval, circle, weave) with a skill's orders (hold a speed, stop at
# a cone, a circle, S-curves), half on the drill pads; trouble_p of episodes get one of the exam's mid-drive troubles.
# Steps where the trouble overrides the throttle are not the policy's and are left out of the policy loss. init: a
# coach: weight of a copy loss toward FollowOrders on recovery steps only (from a trouble's start to 1.5 s after it
# ends), alongside PPO: the scripted follower recovers from low-grip slides the net crashes in (p49-skills2 at 6.1M).
# coach_lift: the coach's throttle is 0 on recovery steps while the slip is over 6 deg (the lift style won in
# sdc/phase47/styles.py). Lifting through the whole window taught a lift in plain driving (p49-skills5: speed 2.5%).
# coach_power: the coach's weight on power-slide recovery steps is multiplied by this (own == 3 marks them).
# coach_honest: the coach reads speed from the wheel speeds, not the true speed, so its action is a function of
# what the net senses (its true-speed throttle could not be fitted from the sensors after a power slide); in the air
# it reads pitch and pitch rate from the attitude filter and gyro (the true-pitch air coach could not be fitted).
# Air (jump pad, skill "air"): the order theta* while airborne, the air coach on airborne steps (own 2) and a
# touchdown penalty w_land * (pitch - theta*)^2, times land_down when nose-down (owner: "better to land nose up
# than nose down").
# coach_raw: the coach loss before the actor's tanh, toward atanh of the coach's action clipped to +-0.95. In tanh
# space a target at the clip (the air coach's full throttle) loses its gradient as the net nears it (air3: 0.9).
# pad_w: extra practice on a skill pad, e.g. "jump:3" (each of its seeds listed that many times).
# coach_brake: on the oval brake drill, the coach teaches the stop (own 2) while the order is below the speed
# (the net overshot the cone by a median 0.4 m with RL alone; the wheel-speed coach passes 93%).
# trouble_w: extra practice for weak troubles, e.g. "power:3" (weights over the kinds, default 1 each).
# resume.pt (net and critic) to continue from, skipping the copy. Scores: the skill exam and the drill exam (track=0
# drops the track test).
SKILL_ORDERS = ("speed", "brake", "circle", "scurve")
K_Y, K_PSI, LOOK, K_MAX = 1.33, 2.0, 0.15, 0.45    # the order giver's lane pull (the teacher's, in curvature units)
N_ORD = 3          # v*, k*, and in the air theta* (the pitch to land at; 0 on the ground)
OBS_SENSORS = 80
AIR_KP, AIR_KD = 6.0, 2.0   # kp as the truggy teacher; kd 2 (0.5 overshot to 38 deg nose-down off the kicker; sweep 2026-12-01)
PRIV_DIM = 16
CRASHES = ("off the lane", "rolled over", "stuck")
TEACHER_BAR = 579.5                                  # the teacher's race time on truggy3 (p49 racer docs)


def drill_env(val=False):
    """The student's car on the pad: truggy3 without the worn-track surface."""
    real = sorted(rl.switches(REAL) - set(rl.SURFACE_SWITCHES))
    return student_env(False, val=val, real=real, expo=0.4)


def _plan(course, a_lat, a_brake, v_top):
    v = np.minimum(np.sqrt(a_lat / np.maximum(np.abs(course.kappa), 1e-6)), v_top)
    ds = course.ds
    for _ in range(2):
        for i in range(len(v) - 1, -1, -1):
            v[i] = min(v[i], np.sqrt(v[(i + 1) % len(v)] ** 2 + 2 * a_brake * ds))
    return v


class Orders:
    """The order giver for one car. drill: a speed plan drawn per episode; race: the teacher's target speed."""

    def __init__(self, race=False):
        self.race = race
        self.teacher = LoopExpert(**rc.TEACHER) if race else None
        self.v = None

    def reset(self, car, rng):
        if self.race:
            self.v = self.teacher.corner_speed(car.course)
        else:
            self.v = _plan(car.course, rng.uniform(2.0, 5.5), rng.uniform(2.0, 4.5), rng.uniform(6.0, 10.0))

    def speed(self, car, s, x):
        c = car.course
        i = int((x % c.length) / c.ds) % len(c.center)
        if not self.race:
            return float(self.v[i])
        t = self.teacher
        xm = x % c.length
        near = any(j.start - 6.0 <= xm <= j.end for j in c.jumps)
        target = t.jump_speed(car, s) if near else t.v_cruise
        return float(min(target, self.v[i]))

    def __call__(self, car):
        s = car.state()
        v = max(s["v_fwd"], 0.5)
        k = float(car.course.curvature(s["x"] + LOOK * v)) - K_Y * s["y"] - K_PSI * s["yaw"]
        # theta*: in the air, land matching the ground (owner: "generally you want to match whatever angle ground
        # you're landing on"); the racing layer will give it, here the ballistic landing point's slope
        car.th_order = landing_slope(car.course, s)[0] if car.airborne else 0.0
        return self.speed(car, s, s["x"]), float(np.clip(k, -K_MAX, K_MAX)), s


def order_feats(vs, k, th=0.0):
    return np.array([vs / 10.0, k * 3.0, th * 3.0], np.float32)


def pad_orders(sd):
    """A lower-layer state dict from before the air order (2 orders): add a zero input column for theta*, so the
    net acts exactly as before on the ground."""
    old = OBS_SENSORS + 2
    out = {}
    for k, v in sd.items():
        if v.dim() == 2 and v.shape[1] in (old, old + 64) and (k.startswith("cells.") or k.startswith(("actor.0", "critic.0"))):
            v = torch.cat([v[:, :old], torch.zeros(v.shape[0], 1, dtype=v.dtype), v[:, old:]], 1)
        out[k] = v
    return out


def load_net(net, sd_or_path):
    sd = torch.load(sd_or_path) if isinstance(sd_or_path, (str, Path)) else sd_or_path
    if sd["cells.0.p.Wz.weight"].shape[1] == OBS_SENSORS + 2:
        sd = pad_orders(sd)
    net.load_state_dict(sd)
    return net


OBS_PITCH, OBS_GYRO_Y, OBS_GYRO_Z = 76, 4, 5   # attitude filter pitch (/0.5), gyro pitch and yaw axes (/5) in the obs
AIR_KY, AIR_KR = 8.0, 1.0   # air yaw: steer toward the track's heading (owner: "Probably track"); sweep 2026-12-02


def sensed_pitch(car, s):
    """s with the pitch and pitch rate as the car's own sensors give them (attitude filter, gyro)."""
    o = car.obs()
    return dict(s, pitch=float(o[OBS_PITCH]) * 0.5, pitch_rate=-float(o[OBS_GYRO_Y]) * 5.0,
                yaw_rate=float(o[OBS_GYRO_Z]) * 5.0)


def air_control(car, th, s):
    """The air coach (Phase 4.5's ExpertDriver): throttle about the one at takeoff, more to lift the nose, less (or
    brake) to drop it, toward theta*; steering turns the body toward the track's heading (yaw vs the track)."""
    if getattr(car, "_u0", None) is None:
        car._u0 = float(car.last_act[1])
    thr = car._u0 + AIR_KP * (th - s["pitch"]) - AIR_KD * s["pitch_rate"]
    # yaw: steered spinning wheels turn the body (with throttle on); straighten to the track's heading
    steer = AIR_KY * s["yaw"] + AIR_KR * s["yaw_rate"] if AIR_KY else 0.0
    return np.array([np.clip(steer, -1, 1), np.clip(thr, -1, 1)], np.float32)


def follow(car, vs, k, s):
    """FollowOrders: the teacher's speed loop and curve feed-forward plus yaw-rate tracking (no lane feedback).
    In the air: air_control toward the car's theta* order."""
    if car.airborne:
        return air_control(car, getattr(car, "th_order", 0.0), s)
    car._u0 = None
    v = max(s["v_fwd"], 0.5)
    w = float(car.d.qvel[5])
    steer = np.arctan(WHEELBASE * k) / cr.STEER_MAX - 0.3 * (w - v * k)
    thr = 0.8 * (vs - s["v_fwd"]) + 0.06 * vs
    if thr > 0:   # traction control, as the teacher (tc 0.5)
        spin = float(car.d.qvel[car.spin_dof].mean()) * car.wheel_r - s["v_fwd"]
        if spin > 0.5:
            thr *= float(np.clip(1.0 - (spin - 0.5) / 0.5, 0.0, 1.0))
    if getattr(car, "expo", 0.0):
        steer = je.expo_inverse(float(np.clip(steer, -1, 1)), car.expo)
    return np.array([np.clip(steer, -1, 1), np.clip(thr, -1, 1)], np.float32)


def priv_obs(car, vs, k, s, orders):
    c = car.course
    x = s["x"]
    return np.array([vs / 10, k * 3, s["v_fwd"] / 10, float(car.d.qvel[5]) / 3, s["y"], s["yaw"],
                     c.curvature(x) * 3, c.curvature(x + 3) * 3, c.curvature(x + 6) * 3,
                     orders.speed(car, s, x + 5) / 10, car.phys.friction, car.phys.mass, car.phys.motor,
                     car.last_act[0], car.last_act[1], float(car.airborne)], np.float32)


def step_reward(car, vs, k, cfg):
    s = car.state()
    ev = s["v_fwd"] - vs
    er = float(car.d.qvel[5]) - s["v_fwd"] * k
    return max(cfg["alive"] - cfg["w_v"] * ev * ev - cfg["w_r"] * er * er, -1.0), ev, er


def _t(x):
    return torch.as_tensor(np.clip(x, -10, 10), dtype=torch.float32)


# ---- workers: cars on the drill pad ------------------------------------------------------------------------------

def _worker(conn, seed, n, cfg):
    torch.set_num_threads(1)
    from sdc.phase47 import skills as sk
    sk.install()
    rng = np.random.default_rng(seed)
    courses = list(rng.permutation(dp.TRAIN_DRILLS))
    if cfg["skills"]:    # skill pads (train reps 100-999; the exam uses 0-39) interleaved with drill pads
        pw = {k: int(v) for k, v in (x.split(":") for x in cfg["pad_w"].split(",") if x)}
        pads = [sk.seed_of(k, r) for k in sk.PADS for r in range(100, 1000) for _ in range(pw.get(k, 1))]
        pads = list(rng.permutation(pads))[:len(courses)]
        courses = [x for pair in zip(courses, pads) for x in pair]
    trouble = [None] * n
    tw = {k: float(v) for k, v in (x.split(":") for x in cfg["trouble_w"].split(",") if x)}
    own = np.ones(n, np.int8)     # 0: the trouble drove; 1: the policy's step; 2: the policy's, recovering
    b = je.JumpBatch(n, seed=seed, courses=courses, **dict(drill_env(False), max_steps=int(cfg["drill_s"] / cr.DT)))
    ords = [Orders() for _ in range(n)]
    cur = [None] * n          # (v*, k*, state) for each car's next action
    base = [None] * n

    def reset(i, c):
        base[i] = c.reset(x0=float(rng.uniform(-0.3, 0.3)))
        ords[i].reset(c, rng)
        trouble[i] = None
        c._skill = None
        if cfg["skills"]:
            if c.course.seed >= sk.SKILL0:
                kind = sk.PADS[(c.course.seed - sk.SKILL0) // 1000]
                skill = dict(oval=rng.choice(["speed", "brake"]), circle="circle", weave="scurve", jump="air")[kind]
                ords[i].v = sk._orders_for(skill, c.course, rng)[0]
                c._skill = skill
            if rng.random() < cfg["trouble_p"]:
                kinds = list(sk.TROUBLE_ON)
                w = np.array([tw.get(k, 1.0) for k in kinds])
                trouble[i] = sk.Trouble(str(rng.choice(kinds, p=w / w.sum())), rng)
                if sk.TROUBLE_ON[trouble[i].kind] == "circle":   # on any pad: when turning, not only on a circle
                    trouble[i].due = functools.partial(_due_turning, trouble[i])
        cur[i] = ords[i](c)

    def ob(i):
        return np.concatenate([base[i], order_feats(cur[i][0], cur[i][1], getattr(b.cars[i], 'th_order', 0.0))])

    def pv(i, c):
        return priv_obs(c, cur[i][0], cur[i][1], cur[i][2], ords[i])

    def expert(i, c):
        if cfg["coach_honest"]:   # the coach's speed from the wheels (the slower axle), as the net senses it
            w = c.d.qvel[c.spin_dof] * c.wheel_r
            s_h = dict(cur[i][2], v_fwd=float(min(w[:2].mean(), w[2:].mean())))
            a = follow(c, cur[i][0], cur[i][1], sensed_pitch(c, s_h) if c.airborne else s_h)
        else:
            a = follow(c, *cur[i])
        tb = trouble[i]
        if cfg["coach_lift"] and tb is not None and tb.start is not None and c.t < tb.end + 75:
            R = c.d.xmat[1].reshape(3, 3)
            v = c.d.qvel[:3]
            if abs(np.arctan2(R[:, 1] @ v, max(abs(R[:, 0] @ v), 0.5))) > np.deg2rad(6):
                a[1] = 0.0          # lift only while sliding
        return a

    for i, c in enumerate(b.cars):
        reset(i, c)
    while True:
        cmd, act = conn.recv()
        if cmd == "close":
            return
        if cmd == "obs":
            conn.send((np.stack([ob(i) for i in range(n)]), np.stack([pv(i, c) for i, c in enumerate(b.cars)]),
                       np.stack([expert(i, c) for i, c in enumerate(b.cars)])))
            continue
        rew = np.zeros(n, np.float32)
        term, trunc = np.zeros(n, bool), np.zeros(n, bool)
        tpriv = np.zeros((n, PRIV_DIM), np.float32)
        eps = []
        own[:] = 1
        for i, c in enumerate(b.cars):
            vs, k = cur[i][0], cur[i][1]
            a = act[i]
            tb = trouble[i]
            if tb is not None:
                if tb.due(c, cur[i][2]):
                    tb.begin(c)
                if tb.during(c):
                    a2 = tb.override(np.array(a, np.float32).copy())
                    own[i] = (3 if tb.kind == "power" else 2) if np.array_equal(a2, a) else 0
                    a = a2
                elif tb.start is not None:
                    tb.finish(c)
                    if c.t - tb.end < 75:
                        own[i] = 3 if tb.kind == "power" else 2
            was_air, th = c.airborne, getattr(c, "th_order", 0.0)
            if was_air and own[i] == 1:
                own[i] = 2              # the air coach (air_control) teaches the air
            if (cfg["coach_brake"] and c._skill == "brake" and own[i] == 1
                    and (vs < cur[i][2]["v_fwd"] - 0.2 or vs < 0.05)):
                own[i] = 2              # the coach teaches the stop at the cone (owner, 2026-12-04)
            _, te, tr, reason = c.step(a, 0.0, b.max_steps, 0.0, 0.0)
            base[i] = c.obs()
            r, ev, er = step_reward(c, vs, k, cfg)
            if was_air and not c.airborne:   # touchdown: pitch against the order
                e = c.state()["pitch"] - th
                r -= cfg["w_land"] * (cfg["land_down"] if e < 0 else 1.0) * e * e   # nose-down misses cost more
            ep = c.__dict__.setdefault("_err", [0.0, 0.0, 0])
            ep[0] += ev * ev
            ep[1] += er * er
            ep[2] += 1
            if te and reason == "finished":        # a lap of the pad: the drill goes on (bootstrapped from here)
                te, tr = False, True
            if te and reason == "stuck" and vs < 0.5:   # stopped as ordered (brake): not a crash
                te, tr = False, True
            if te and reason in CRASHES:
                r -= cfg["crash_pen"]
            cur[i] = ords[i](c)
            rew[i], term[i], trunc[i] = r, te, tr
            if te or tr:
                tpriv[i] = pv(i, c)
                eps.append(dict(crash=bool(te), l=int(c.t), friction=float(c.phys.friction),
                                ev=float(np.sqrt(ep[0] / ep[2])), er=float(np.sqrt(ep[1] / ep[2]))))
                c._err = [0.0, 0.0, 0]
                if trouble[i] is not None:
                    trouble[i].finish(c)
                reset(i, c)
        obs = np.stack([ob(i) for i in range(n)])
        priv = np.stack([pv(i, c) for i, c in enumerate(b.cars)])
        exp = np.stack([expert(i, c) for i, c in enumerate(b.cars)])
        conn.send((obs, priv, rew, term, trunc, tpriv, eps, exp, own.copy()))


def _due_turning(tb, c, s):
    if tb.start is not None or c.t * 0.02 < tb.t0 or s["v_fwd"] < 3.0:
        return False
    return abs(c.course.curvature(s["x"])) > 0.1


class Vec:
    def __init__(self, workers, cars, seed, cfg):
        ctx = mp.get_context("fork")
        self.pipes, self.procs = [], []
        for w in range(workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, seed * 100 + w, cars, cfg), daemon=True)
            p.start()
            self.pipes.append(a)
            self.procs.append(p)
        self.n = workers * cars

    def obs(self):
        for p in self.pipes:
            p.send(("obs", None))
        r = [p.recv() for p in self.pipes]
        return tuple(np.concatenate([x[i] for x in r]) for i in range(3))

    def step(self, act):
        k = len(act) // len(self.pipes)
        for w, p in enumerate(self.pipes):
            p.send(("step", act[w * k:(w + 1) * k]))
        r = [p.recv() for p in self.pipes]
        cat = [np.concatenate([x[i] for x in r]) for i in range(6)]
        return (*cat, [e for x in r for e in x[6]], np.concatenate([x[7] for x in r]),
                np.concatenate([x[8] for x in r]))

    def close(self):
        for p in self.pipes:
            p.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)


# ---- the policy for scoring: lower layer + an order giver ------------------------------------------------------

class Driver:
    """policy(batch) for driver.run: the lower layer (or FollowOrders when net is None) on the given orders.
    race=True: the teacher's orders on the race loops, and the teacher's air control in the air."""

    def __init__(self, net, race):
        self.net, self.race = net, race
        self.rng = np.random.default_rng(0)
        self.ords, self.h, self.started, self.stats = None, None, None, None

    def reset(self, n):
        self.ords = [Orders(self.race) for _ in range(n)]
        self.h = self.net.init_memory(n) if self.net is not None else None
        self.started = torch.ones(n)
        self.stats = [[0.0, 0.0, 0] for _ in range(n)]

    def __call__(self, b):
        if self.ords is None or len(self.ords) != b.n:
            self.reset(b.n)
        cur, x = [], []
        for i, c in enumerate(b.cars):
            if c.t == 0:
                self.ords[i].reset(c, np.random.default_rng([c.course.seed, 7]))
            vs, k, s = self.ords[i](c)
            cur.append((vs, k, s))
            x.append(np.concatenate([b.obs()[i], order_feats(vs, k, getattr(c, 'th_order', 0.0))]))
            if c.t > 0:
                st = self.stats[i]
                st[0] += (s["v_fwd"] - vs) ** 2
                st[1] += (float(c.d.qvel[5]) - s["v_fwd"] * k) ** 2
                st[2] += 1
        if self.net is not None:
            with torch.no_grad():
                a_in, _, self.h = self.net.step(_t(np.stack(x)), self.h, self.started)
                acts = np.tanh(self.net.actor(a_in).numpy())
            self.started = torch.zeros(b.n)
        else:
            acts = np.stack([follow(c, *cur[i]) for i, c in enumerate(b.cars)])
        if self.race:
            for i, c in enumerate(b.cars):
                if c.airborne:
                    acts[i] = self.ords[i].teacher.act(c)
                else:   # the teacher's air control takes the throttle at takeoff as its reference
                    self.ords[i].teacher._u0[id(c)] = None
        return acts


def _make(path, obs_dim, race):
    torch.set_num_threads(1)
    if path is None:
        return Driver(None, race)
    net = trr.RecurrentActorCritic(obs_dim=obs_dim)
    load_net(net, path)
    return Driver(net, race)


_POL = None


def _init_exam(make_policy):
    global _POL
    dp.install()
    _POL = make_policy()


def _exam_job(seed):
    from sdc.jumps import driver as drv
    ep = drv.run(_POL, [seed], starts=(0.0,), **dict(drill_env(True), max_steps=int(CFG["drill_s"] / cr.DT)))[0]
    st = _POL.stats[0]
    n = max(st[2], 1)
    return dict(seed=seed, crash=ep["reason"] in CRASHES, reason=ep["reason"], l=ep["l"],
                friction=ep["phys"]["friction"], ev=float(np.sqrt(st[0] / n)), er=float(np.sqrt(st[1] / n)))


def drill_exam(path, obs_dim, procs=4):
    """The 20 exam pads, gate range, fixed order plans: crashes and RMS speed (m/s) and yaw-rate (rad/s) errors."""
    from multiprocessing import Pool
    with Pool(procs, initializer=_init_exam, initargs=(functools.partial(_make, path, obs_dim, False),)) as p:
        eps = p.map(_exam_job, dp.EVAL_DRILLS, chunksize=1)
    return dict(crash=round(float(np.mean([e["crash"] for e in eps])), 3),
                ev=round(float(np.mean([e["ev"] for e in eps])), 3), er=round(float(np.mean([e["er"] for e in eps])), 3),
                low_crash=round(float(np.mean([e["crash"] for e in eps if e["friction"] <= 0.78] or [np.nan])), 3))


def race_time(eps):
    fin = [e for e in eps if e["finished"]]
    cr_ = 1 - len(fin) / len(eps)
    lap = float(np.median([e["l"] * 0.02 for e in fin])) if fin else float("nan")
    return round(20 * lap + 20 * cr_ * 7, 1), round(lap, 2), len(fin)


def track_test(path, obs_dim, procs=4):
    """The 150 selection runs (truggy3, gate range) on the teacher's orders."""
    courses = json.loads(e2_prep.OUT.read_text())["split"]["select"]
    eps = cm.prun(functools.partial(_make, path, obs_dim, True), courses, procs=procs, **env_kw(val=True))
    race, lap, fin = race_time(eps)
    return dict(finished=fin, runs=len(eps), lap_s=lap, race_s=race)


# ---- training ----------------------------------------------------------------------------------------------------

def actor_step(net, obs, h, started):
    a_in, _, h = net.step(obs, h, started)
    return net.actor(a_in), h


def train(out, seed=0, hours=12.0, **over):
    cfg = {**CFG, **over}
    out = Path(out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    dp.install()
    obs_dim = je.JumpBatch(1, courses=[dp.DRILL0], **drill_env(False)).obs_dim + N_ORD
    net = trr.RecurrentActorCritic(obs_dim=obs_dim)
    critic = owner.mlp(PRIV_DIM, 1, hidden=(256, 256))
    with torch.no_grad():
        net.log_std.fill_(float(np.log(cfg["std"])))
    a_params = list(net.cells[0].parameters()) + list(net.actor.parameters()) + [net.log_std]
    opt = torch.optim.Adam([dict(params=a_params, lr=cfg["bc_lr"]),
                            dict(params=critic.parameters(), lr=cfg["critic_lr"])], eps=1e-5)
    log = dict(cfg=cfg, seed=seed, obs_dim=obs_dim, evals=[], updates=[])
    steps, next_eval = 0, cfg["bc_steps"]
    if cfg["init"] and not (out / "resume.pt").exists():   # continue a trained drill layer: no copy phase
        r0 = torch.load(cfg["init"], weights_only=False)
        load_net(net, r0["net"])
        critic.load_state_dict(r0["critic"])
        log["init"] = dict(path=cfg["init"], steps=r0["steps"])
        cfg["bc_steps"], next_eval = 0, 0
        cfg["critic_warmup"] = min(cfg["critic_warmup"], 250_000)
    if (out / "resume.pt").exists():
        r = torch.load(out / "resume.pt", weights_only=False)
        net.load_state_dict(r["net"])
        critic.load_state_dict(r["critic"])
        opt.load_state_dict(r["opt"])
        log, steps, next_eval = r["log"], r["steps"], r["next_eval"]
        t0 -= r["wall"]
        print("resumed", steps, flush=True)
    if not log["evals"] and not cfg["init"]:   # the reference: FollowOrders itself on the exam and the track
        log["follow"] = dict(drill=drill_exam(None, obs_dim, cfg["workers"]), track=track_test(None, obs_dim, cfg["workers"]))
        print("follow", log["follow"], flush=True)

    def evals(p, at, wall):
        e = dict(steps=at, wall_s=wall, drill=drill_exam(p, obs_dim, cfg["workers"]))
        if cfg["skills"]:
            from sdc.phase47 import skills as sk
            e["skills"] = {k: v["pass_"] for k, v in sk.exam(str(p), 40, cfg["workers"])[0].items()}
        if cfg["track"]:
            e["track"] = track_test(p, obs_dim, cfg["workers"])
        return e

    def save():
        torch.save(dict(net=net.state_dict(), critic=critic.state_dict(), opt=opt.state_dict(), log=log, steps=steps,
                        next_eval=next_eval, wall=time.perf_counter() - t0), out / "resume.pt")
        (out / "log.json").write_text(json.dumps(log, default=float))

    vec = Vec(cfg["workers"], cfg["cars"], seed + steps, cfg)
    owner.POLICY_LOSS_VARIANT = "textbook"
    L, T, B = my_gru.CONFIG["seq_len"], cfg["n_steps"], vec.n
    obs, priv, exp = vec.obs()
    h = net.init_memory(B)
    started = torch.ones(B)
    drive = torch.zeros(B, dtype=torch.bool)       # DAgger: which cars the student drives this episode
    ep_hist = []
    while time.perf_counter() - t0 < hours * 3600:
        bc = steps < cfg["bc_steps"]
        if not bc and steps >= next_eval:
            p = out / "ckpt" / f"{steps}.pt"
            torch.save(net.state_dict(), p)
            log["evals"].append(evals(p, steps, round(time.perf_counter() - t0)))
            print("eval", log["evals"][-1], flush=True)
            next_eval = steps + cfg["eval_every"]
            save()
        if not bc and opt.param_groups[0]["lr"] != cfg["lr"]:
            opt.param_groups[0]["lr"] = cfg["lr"]
        beta = min(1.0, steps / max(0.5 * cfg["bc_steps"], 1.0))       # share of cars the student drives, rising over BC
        buf = {k: [] for k in ("obs", "act", "logp", "rew", "done", "val", "h", "start", "priv", "exp", "own")}
        with torch.no_grad():
            for _ in range(T):
                x, xp = _t(obs), _t(priv)
                buf["h"].append(h)
                buf["start"].append(started)
                mu, h = actor_step(net, x, h, started)
                d = torch.distributions.Normal(mu, net.log_std.exp())
                act = d.sample()
                if bc:
                    drive = torch.where(started.bool(), torch.rand(B) < beta, drive)
                    a_env = np.where(drive.numpy()[:, None], np.tanh(mu.numpy()), exp)
                else:
                    a_env = np.tanh(act.numpy())
                v = critic(xp).squeeze(-1)
                buf["exp"].append(torch.as_tensor(exp))
                obs, priv, rew, term, trunc, tpriv, eps, exp, own = vec.step(a_env)
                buf["own"].append(torch.as_tensor(own))
                rew = rew.copy()
                if trunc.any():
                    rew[trunc] += cfg["gamma"] * critic(_t(tpriv[trunc])).squeeze(-1).numpy()
                ep_hist += eps
                done = torch.as_tensor((term | trunc).astype(np.float32))
                for k, val in (("obs", x), ("priv", xp), ("act", act), ("logp", d.log_prob(act).sum(-1)),
                               ("rew", torch.as_tensor(rew)), ("done", done), ("val", v)):
                    buf[k].append(val)
                started = done
                steps += B
            last = critic(_t(priv)).squeeze(-1)
        rew, done, vals = (torch.stack(buf[k]) for k in ("rew", "done", "val"))
        adv = owner.compute_advantages(rew, vals, done, last, cfg["gamma"], cfg["lam"])     # owner
        ret = adv + vals
        O, A, LP, ST, P, EX, OWN = (torch.stack(buf[k]) for k in ("obs", "act", "logp", "start", "priv", "exp", "own"))
        Hs = torch.stack(buf["h"])
        warm = not bc and steps <= cfg["bc_steps"] + cfg["critic_warmup"]
        seqs = [(c, i) for c in range(T // L) for i in range(B)]
        bc_err = []
        for _ in range(cfg["n_epochs"]):
            perm = np.random.permutation(len(seqs))
            for s0 in range(0, len(seqs), cfg["n_seq_batch"]):
                idx = [seqs[k] for k in perm[s0:s0 + cfg["n_seq_batch"]]]
                cs = torch.as_tensor([c for c, _ in idx])
                ii = torch.as_tensor([i for _, i in idx])
                tt = (cs[:, None] * L + torch.arange(L)[None]).reshape(-1)
                i2 = ii[:, None].expand(-1, L).reshape(-1)
                loss = 0.5 * owner.value_loss(critic(P[tt, i2]).squeeze(-1), ret[tt, i2])           # owner
                if not warm:
                    hh = Hs[cs * L, :, ii].transpose(0, 1)
                    mus, logps = [], []
                    for t in range(L):
                        tk = cs * L + t
                        mu, hh = actor_step(net, O[tk, ii], hh, ST[tk, ii])
                        mus.append(mu)
                        if not bc:
                            d = torch.distributions.Normal(mu, net.log_std.exp())
                            logps.append(d.log_prob(A[tk, ii]).sum(-1))
                    if bc:   # copy FollowOrders' action (DAgger: on the states the student reached too)
                        e = (torch.tanh(torch.stack(mus, 1)) - EX[cs[:, None] * L + torch.arange(L)[None], ii[:, None]])
                        bce = e.pow(2).mean()
                        bc_err.append(float(bce))
                        loss = loss + bce
                    else:
                        a = adv[tt, i2]
                        a = (a - a.mean()) / (a.std() + 1e-8)
                        m = OWN[tt, i2] > 0          # steps the trouble drove are not the policy's
                        loss = loss + owner.policy_loss(torch.stack(logps, 1).reshape(-1)[m], LP[tt, i2][m], a[m],
                                                        cfg["clip"])   # owner
                        rec = OWN[tt, i2] >= 2
                        if cfg["coach"] > 0 and bool(rec.any()):   # the follower coaches recoveries only
                            mu = torch.stack(mus, 1).reshape(-1, mus[0].shape[-1])
                            if cfg["coach_raw"]:   # before the tanh: a target at the clip (full throttle) keeps its pull
                                e = mu - torch.atanh(EX[tt, i2].clamp(-0.95, 0.95))
                            else:
                                e = torch.tanh(mu) - EX[tt, i2]
                            wt = 1.0 + (cfg["coach_power"] - 1.0) * (OWN[tt, i2] == 3).float()
                            bce = (e[rec].pow(2).mean(-1) * wt[rec]).mean()
                            bc_err.append(float(bce))
                            loss = loss + cfg["coach"] * bce
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(a_params + list(critic.parameters()), cfg["max_grad_norm"])
                opt.step()
        with torch.no_grad():
            net.log_std.clamp_(max=float(np.log(cfg["std"])))
        recent = ep_hist[-300:]
        log["updates"].append(dict(steps=steps, wall_s=round(time.perf_counter() - t0), bc=bc, beta=round(beta, 2),
                                   warm=warm, crash=round(float(np.mean([e["crash"] for e in recent])), 3) if recent else None,
                                   ev=round(float(np.mean([e["ev"] for e in recent])), 3) if recent else None,
                                   er=round(float(np.mean([e["er"] for e in recent])), 3) if recent else None,
                                   bc_mse=round(float(np.mean(bc_err)), 4) if bc_err else None,
                                   std=round(float(net.log_std.exp().mean()), 3)))
        ep_hist = ep_hist[-600:]
        if len(log["updates"]) % 5 == 0:
            print("update", log["updates"][-1], flush=True)
            save()
    p = out / "ckpt" / f"{steps}.pt"
    torch.save(net.state_dict(), p)
    log["evals"].append(evals(p, steps, round(time.perf_counter() - t0)))
    print("eval", log["evals"][-1], flush=True)
    save()
    vec.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()

    def val(v):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    train(a.out, a.seed, a.hours, **{k: val(v) for k, v in (kv.split("=", 1) for kv in a.set)})


if __name__ == "__main__":
    main()
