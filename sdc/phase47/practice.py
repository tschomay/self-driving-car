"""Phase 4.7, practice laps (owner, 2026-11-28): "Practice lap, free, with memory carried into the race."

A session is K practice laps then one race lap, on the same loop with the same physics (the start's physics draw is
seeded by course and start, so a reset to the same start redraws the same grip). The car's memory carries through
the whole session. On practice laps:

  free     a crash costs nothing: the car is put back at the start and the next lap begins.
  flag     an input says "practice lap", so the car can learn to drive it differently.
  kicks    scripted throttle kicks (the owner's grip test: "the throttle is just meant to make the wheels slide"):
           on a straight (|steering| < KICK_STEER) between KICK_V speeds, at least KICK_GAP s after the last one, the
           throttle is held at full for KICK_S while the car keeps its own steering.
  notebook each kick is read from the car's own sensors: wheelspin = rise in motor speed - rise in ground speed
           (the accelerometer integrated over the kick). The notebook keeps the mean reading and the kick count,
           and both are inputs for the rest of the session, race lap included.

Extra inputs appended to the sensor car's: [practice flag, mean launch wheelspin / 6 m/s, median kick wheelspin /
3 m/s, kicks so far / 10]. Calibration (E7c driving, 40 train loops): the launch reading falls from 6.5 m/s at grip
< 0.75 to 3.4 m/s above 1.05 (correlation with grip -0.77); mid-lap kicks are noisier (-0.31).

    python -m sdc.phase47.practice calibrate [--runs 60]    # wheelspin reading vs the run's grip, with E7c driving
    python -m sdc.phase47.practice where [--ckpt ... --k 2]  # race laps in where.py's format -> runs/p48-where-p48e7p.pkl
"""

from __future__ import annotations

import argparse
import json

import numpy as np

KICK_STEER, KICK_V, KICK_S, KICK_GAP = 0.25, (2.0, 8.0), 0.3, 2.0
START_S = 0.5          # every practice lap opens with a full-throttle launch from rest: the cleanest kick
DT = 0.02
N_EXTRA = 4
LAUNCH_SCALE, SPIN_SCALE, COUNT_SCALE = 6.0, 3.0, 10.0


class Session:
    """Practice-lap bookkeeping for one car: lap count, kicks, notebook."""

    def __init__(self):
        self.k, self.lap = 0, 0
        self.reads, self.starts = [], []
        self.kick, self.next_kick = None, 0.0

    def start(self, k):
        """A new session with k practice laps (memory and notebook start empty)."""
        self.k, self.lap, self.reads, self.starts = k, 0, [], []
        self.new_lap()

    def new_lap(self):
        self.kick, self.t, self.next_kick = None, 0.0, 1.0

    @property
    def practice(self):
        return self.lap < self.k

    def extra(self):
        launch = float(np.mean(self.starts)) if self.starts else 0.0
        spin = float(np.median(self.reads)) if self.reads else 0.0
        return np.array([float(self.practice), launch / LAUNCH_SCALE, spin / SPIN_SCALE,
                         min(len(self.reads), COUNT_SCALE) / COUNT_SCALE], np.float32)

    def priv(self):
        """The coach's extra inputs: practice flag, practice laps left / 3."""
        return np.array([float(self.practice), max(self.k - self.lap, 0) / 3.0], np.float32)

    def act(self, a, obs):
        """The action applied this step (a kick overrides the throttle) and whether it is the policy's own."""
        a = np.array(a, np.float32)
        if not self.practice:
            return a, True
        spd = float(obs[6]) * 10.0
        if self.t == 0.0:
            self.kick = dict(n=0, spd0=spd, ground=0.0, air=False, len=START_S, start=True)
        if self.kick is None and self.t >= self.next_kick and abs(a[0]) < KICK_STEER and KICK_V[0] <= spd <= KICK_V[1]:
            self.kick = dict(n=0, spd0=spd, ground=0.0, air=False, len=KICK_S, start=False)
        if self.kick is not None:
            a[1] = 1.0
            return a, False
        return a, True

    def after(self, obs):
        """Read the sensors after a step (obs = the new observation)."""
        self.t += DT
        if self.kick is None:
            return
        kk = self.kick
        acc = obs[:3] * 9.81
        kk["ground"] += float(acc[0]) * DT
        kk["air"] |= bool(np.linalg.norm(acc) < 0.3 * 9.81)       # free fall: a hop, not a kick
        kk["n"] += 1
        if kk["n"] >= int(round(kk["len"] / DT)):
            if not kk["air"]:
                r = (float(obs[6]) * 10.0 - kk["spd0"]) - kk["ground"]
                (self.starts if kk["start"] else self.reads).append(r)
            self.kick, self.next_kick = None, self.t + KICK_GAP

    def lap_over(self):
        """A lap ended (finished or crashed). True if the session goes on (another lap: practice or the race)."""
        self.lap += 1
        self.new_lap()
        return self.lap <= self.k


# ---- widening trained networks for the new inputs (zero weights: the car drives exactly as before) -------------

def widen_actor(net, old_dim, n_extra=N_EXTRA):
    """A RecurrentActorCritic with n_extra more inputs, appended after the old ones; their weights start at zero."""
    import torch

    from sdc.phase4 import train_rnn as trr
    new = trr.RecurrentActorCritic(obs_dim=old_dim + n_extra)
    sd = net.state_dict()
    out = {}
    for k, v in new.state_dict().items():
        o = sd[k]
        if o.shape == v.shape:
            out[k] = o
        else:   # an input layer: obs columns first (then memory, for the heads)
            w = torch.zeros_like(v)
            w[:, :old_dim] = o[:, :old_dim]
            w[:, old_dim + n_extra:] = o[:, old_dim:]
            out[k] = w
    new.load_state_dict(out)
    return new


def widen_critic(critic, n_extra=2):
    """The coach's MLP with n_extra more inputs at the end (zero weights)."""
    import torch
    lin = critic[0]
    new = torch.nn.Linear(lin.in_features + n_extra, lin.out_features)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :lin.in_features] = lin.weight
        new.bias.copy_(lin.bias)
    critic[0] = new
    return critic


# ---- scoring: K practice laps, then the race lap ---------------------------------------------------------------

_NET = None


def _init(path, obs_dim):
    global _NET
    import torch

    from sdc.phase47 import e7
    torch.set_num_threads(1)
    _NET = e7.load_actor(path, obs_dim)


def _job(args):
    import os

    import torch

    from sdc.jumps import env as je
    from sdc.phase47 import e7
    from sdc.phase47.lap_chaos import NOISE
    course, starts, k, kw, rep = args[:5]
    record = len(args) > 5 and args[5]
    rng = np.random.default_rng(rep * 1000 + os.getpid())
    b = je.JumpBatch(1, courses=[course], **kw)
    car = b.cars[0]
    out = []
    for x0 in starts:
        se = Session()
        se.start(k)
        base = car.reset(course, x0=x0)
        h, started = _NET.init_memory(1), torch.ones(1)
        crashes = 0
        trace, takeoffs, was_air = [], [], False
        while True:
            obs = np.concatenate([base, se.extra()])
            with torch.no_grad():
                mu, h = e7.actor_step(_NET, e7._t(obs[None]), h, started)
            started = torch.zeros(1)
            a = np.clip(np.tanh(mu.numpy()[0]) + rng.normal(0, NOISE, 2), -1, 1).astype(np.float32)
            a, _ = se.act(a, base)
            if record and not se.practice:
                _record(car, a, trace, takeoffs, was_air)
                was_air = car.airborne
            _, term, trunc, reason = car.step(a, 0.0, b.max_steps, 0.0, 0.0)
            base = car.obs()
            se.after(base)
            if term or trunc:
                if se.practice:
                    crashes += reason != "finished"
                    se.lap_over()
                    base = car.reset(course, x0=x0)
                    continue
                ep = car.summary(reason)
                ep.update(practice_laps=k, practice_crashes=crashes, launch=list(se.starts), kicks=len(se.reads))
                if record:
                    ep = dict(who="p48e7p", rep=rep, course=course, start=x0, ep=ep, takeoffs=takeoffs,
                              trace=np.array(trace, np.float32))
                out.append(ep)
                break
    return out


def _record(car, a, trace, takeoffs, was_air):
    """where.py's per-step record: takeoffs and a 0.1 s trace (the race lap only)."""
    from sdc.phase47.where import STRIDE
    st = car.state()
    if car.airborne and not was_air:
        takeoffs.append(dict(t=car.t, x=round(st["x"], 2), v=round(st["v_fwd"], 3),
                             pitch=round(float(np.degrees(st["pitch"])), 2),
                             pitch_rate=round(float(np.degrees(st["pitch_rate"])), 1), jump=car.course.jump_at(st["x"])))
    if car.t % STRIDE == 0:
        trace.append((car.t, st["x"], st["y"], st["yaw"], st["v_fwd"], st["pitch"], st["up_z"], st["kappa"],
                      float(car.airborne), float(a[0]), float(a[1])))


def collect_where(path, obs_dim, out, k=2, passes=5, procs=4):
    """The race lap after k practice laps, recorded in where.py's format (who = "p48e7p"), for where.analyse."""
    import pickle
    from multiprocessing import get_context
    from pathlib import Path

    from sdc.phase47 import e2_prep, where
    from sdc.phase47.train_residual import env_kw
    courses = json.loads(e2_prep.OUT.read_text())["split"]["select"]
    jobs = [(c, where.STARTS, k, env_kw(val=True), r, True) for r in range(passes) for c in courses]
    with get_context("fork").Pool(procs, initializer=_init, initargs=(str(path), obs_dim)) as p:
        runs = [e for es in p.map(_job, jobs, chunksize=1) for e in es]
    Path(out).write_bytes(pickle.dumps(runs))
    print(len(runs), "runs ->", out)


def score(path, obs_dim, k=2, procs=4, passes=2, courses=None, starts=(0.0, -0.3, 0.3), split="select"):
    """The race lap after k practice laps, on the selection runs (gate range, tiny action noise)."""
    from multiprocessing import get_context

    from sdc.phase47 import e2_prep
    from sdc.phase47.train_residual import env_kw
    courses = courses or json.loads(e2_prep.OUT.read_text())["split"][split]
    eps_all, fin, laps = [], [], []
    for r in range(passes):
        jobs = [(c, starts, k, env_kw(val=True), r) for c in courses]
        with get_context("fork").Pool(procs, initializer=_init, initargs=(str(path), obs_dim)) as p:
            eps = [e for es in p.map(_job, jobs, chunksize=1) for e in es]
        eps_all += eps
        fin.append(int(sum(bool(e["finished"]) for e in eps)))
        laps += [e["l"] * 0.02 for e in eps if e["finished"]]
    return dict(finished_per_pass=fin, mean=float(np.mean(fin)), lap_s=round(float(np.median(laps)), 2)), eps_all


def calibrate(runs=60, k=1):
    """E7c drives k practice laps with kicks on train loops; each kick's reading against the run's grip."""
    import torch

    from sdc.jumps import env as je
    from sdc.phase47 import e2_prep, e7
    from sdc.phase47.train_residual import env_kw
    torch.set_num_threads(1)
    courses = [int(c) for c in json.loads(e2_prep.OUT.read_text())["split"]["train"]][:runs]
    kw = env_kw(val=False)
    b = je.JumpBatch(1, courses=courses, **kw)
    net = e7.load_actor("runs/p48-e7c/model.pt", b.obs_dim)
    rows = []
    for ci, cs in enumerate(courses):
        car = b.cars[0]
        obs = car.reset(cs, x0=0.0)
        se = Session()
        se.start(k)
        h, started = net.init_memory(1), torch.ones(1)
        while se.practice:
            with torch.no_grad():
                mu, h = e7.actor_step(net, torch.as_tensor(obs[None]), h, started)
            started = torch.zeros(1)
            a, _ = se.act(np.tanh(mu.numpy()[0]), obs)
            _, term, trunc, reason = car.step(a, 0.0, b.max_steps, 0.0, 0.0)
            obs = car.obs()
            se.after(obs)
            if term or trunc:
                rows.append(dict(course=cs, grip=car.phys.friction, reads=list(map(float, se.reads)),
                                 starts=list(map(float, se.starts)), phys=vars(car.phys), reason=reason))
                break
        g, r = rows[-1]["grip"], rows[-1]["reads"]
        print(cs, round(g, 3), np.round(rows[-1]["starts"], 2).tolist(), len(r), np.round(r, 2).tolist(),
              rows[-1]["reason"], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "where"])
    ap.add_argument("--runs", type=int, default=60)
    ap.add_argument("--ckpt", default="runs/p48-e7p/ckpt/21102592.pt")
    ap.add_argument("--out", default="runs/p48-where-p48e7p.pkl")
    ap.add_argument("--k", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "where":
        from sdc.jumps import env as je
        from sdc.phase47.train_residual import env_kw
        od = je.JumpBatch(1, courses=[0], **env_kw(val=True)).obs_dim + N_EXTRA
        return collect_where(a.ckpt, od, a.out, k=a.k)
    rows = calibrate(a.runs)
    g = np.array([r["grip"] for r in rows])
    m = np.array([np.median(r["reads"]) if r["reads"] else np.nan for r in rows])
    ok = ~np.isnan(m)
    st = np.array([r["starts"][0] if r["starts"] else np.nan for r in rows])
    mo = np.array([r["phys"]["motor"] / r["phys"]["mass"] for r in rows])
    k2 = ~np.isnan(st)
    print("corr(grip, launch wheelspin)", round(float(np.corrcoef(g[k2], st[k2])[0, 1]), 3),
          " corr(motor/mass, launch)", round(float(np.corrcoef(mo[k2], st[k2])[0, 1]), 3))
    for lo, hi in ((0, 0.75), (0.75, 0.9), (0.9, 1.05), (1.05, 2)):
        s = k2 & (g > lo) & (g <= hi)
        print(f"grip {lo}-{hi}: n={s.sum()} launch wheelspin {np.nanmean(st[s]):.2f} +- {np.nanstd(st[s]):.2f}")
    print("kicks per lap", np.mean([len(r["reads"]) for r in rows]))
    print("corr(grip, mean wheelspin)", round(float(np.corrcoef(g[ok], m[ok])[0, 1]), 3))
    for lo, hi in ((0, 0.75), (0.75, 0.9), (0.9, 1.05), (1.05, 2)):
        s = ok & (g > lo) & (g <= hi)
        print(f"grip {lo}-{hi}: n={s.sum()} wheelspin {np.nanmean(m[s]):.2f} +- {np.nanstd(m[s]):.2f}")


if __name__ == "__main__":
    main()
