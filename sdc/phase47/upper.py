"""Phase 4.7 two-layer test, step 2: the upper layer races the track by giving orders to the frozen lower layer.

    SDC_REAL=truggy3 python -m sdc.phase47.upper --out runs/p49-upper [--hours 12] [--set key=value ...]

Owner (2026-11-29): "I thought it was meant to learn controls so the upper layer can give others like the speed
since that level of control was learned in the lower layer." The lower layer (runs/p49-lower, 15.2M steps) follows
speed and turn orders on the drill pad without crashing; on the track, on the teacher's orders, it races 593 s
(teacher 579.5 s): the orders cap it. The upper layer learns the orders.

  upper    the sensors-only car's inputs (no grip, no map), its own GRU memory. Two outputs, a in [-1, 1]^2:
           on the ground the orders, turn k* = 0.45 a0 (1/m) and speed v* = 6 (1 + a1) (m/s), passed to the lower
           layer; in the air (the pad had no jumps) the controls themselves, steering a0 and throttle a1.
  lower    frozen; sees its sensors and the two orders, as on the pad; its memory runs all lap, air included.
  reward   as E7: metres of progress, CRASH_PEN on a crash, FINISH_BONUS for a finished lap.
  learning (1) copy the teacher's orders (the drill exam's race order giver: the teacher's target speed and its
           curve-ahead and lane-centre pull) and, in the air, the teacher's air control, with DAgger; then (2) PPO
           (the owner's GAE and losses) with a critic on the racer's privileged inputs (training only).
  score    every eval_every steps: the 150 selection runs, gate range, greedy; race time against the teacher's
           579.5 s.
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

from sdc.jumps import env as je
from sdc.phase1 import my_ppo as owner
from sdc.phase4 import my_gru
from sdc.phase4 import train_rnn as trr
from sdc.phase46 import common as cm
from sdc.phase47 import drillpad as dp
from sdc.phase47 import e2_prep
from sdc.phase47 import lower as lo
from sdc.phase47 import racer as rc
from sdc.phase47.train_residual import env_kw

CFG = dict(workers=3, cars=64, n_steps=256, n_seq_batch=64, n_epochs=4, lr=1e-4, bc_lr=3e-4, critic_lr=3e-4,
           gamma=0.995, lam=0.95, clip=0.2, max_grad_norm=0.5, std=0.15, bc_steps=3_000_000, critic_warmup=500_000,
           eval_every=3_000_000, crash_pen=200.0, finish_bonus=50.0, lower="runs/p49-lower/ckpt/15237120.pt",
           pads=0, coach_w=0.0, coach_fade=6_000_000, air=0, init="", preview=0)
# Combine stage (owner, 2026-12-04: "Move on" to putting the skills together on drill pads with jumps, then racing):
# pads=1: train on the dog bone and four cone pads with jumps (drillpad.TRAIN_JUMP), scored on the 20 exam pads
#   (EVAL_JUMP, 3 starts, gate range) against the teacher there; the lower layer flies the air itself on its theta*
#   order (the ground's slope at the landing), the upper's output is ignored while airborne.
# coach_w: a fading teacher (no copy phase, bc_steps=0): the teacher's ground orders as a copy loss beside PPO, weight
#   coach_w, falling linearly to 0 by coach_fade steps.
# air=1: on the track too, the lower flies the air on theta* (pads=1 implies it).
# init: a resume.pt (upper and critic) to start from, e.g. the combine run's, to race the track from there.
# preview (2026-12-17, after the corner profiles: the sensors-only racing layer orders its turn about 3 m into the
#   corner and swerves the wrong way before most corners; the privileged racer moves inside 10 m early): extra inputs
#   for the upper only, the track's curvature at je.TURN_LOOK (0-13 m) ahead, x je.TURN_SCALE.
#   1 = the true track (a test: does the racing layer learn a line once it can see where the track goes?)
#   2 = the car's own out-lap map read at its own odometer (env turn_map; sensors only, as E3)
#   An init from an upper without these inputs gets zero weights on them.
K_SCALE, V_MID = lo.K_MAX, 6.0
BASE_OBS = 80
LOWER_OBS = BASE_OBS + lo.N_ORD
MAPS = {k: f"runs/p50-maps-{k}.json" for k in ("train", "select")}   # preview=2: truggy3 out-lap maps (p50_maps.py)


def preview_feats(c):
    """preview=1: the true curvature at TURN_LOOK metres ahead of the car, scaled as the turn map."""
    s = float(c.state()["x"])
    return c.course.curvature(s + np.asarray(je.TURN_LOOK)) * je.TURN_SCALE


def upper_obs(cars, base, preview):
    """The upper's inputs: the sensors (base), plus the true curvature ahead for preview=1. With preview=2 the map
    inputs are already the last len(TURN_LOOK) entries of base."""
    base = np.asarray(base)
    if preview == 1:
        return np.concatenate([base, np.stack([preview_feats(c) for c in cars])], 1).astype(np.float32)
    return base


def expand_init(net, sd, old_dim):
    """Load an upper trained on old_dim inputs into net (more inputs, appended): zero weights on the new inputs."""
    new_sd = net.state_dict()
    extra = net.cells[0].p["Wz"].in_features - old_dim
    for k, v in sd.items():
        w = new_sd[k]
        if w.shape == v.shape:
            new_sd[k] = v
        elif k.startswith("cells") and w.dim() == 2:        # GRU input weights (H, obs)
            new_sd[k] = torch.cat([v, torch.zeros(v.shape[0], extra)], 1)
        else:                                               # a head's first layer: input is [obs, memory]
            new_sd[k] = torch.cat([v[:, :old_dim], torch.zeros(v.shape[0], extra), v[:, old_dim:]], 1)
    net.load_state_dict(new_sd)


def to_orders(a):
    """Upper output -> (v*, k*)."""
    return V_MID * (1.0 + float(a[1])), K_SCALE * float(a[0])


def from_orders(vs, k):
    return np.array([np.clip(k / K_SCALE, -1, 1), np.clip(vs / V_MID - 1.0, -1, 1)], np.float32)


def load_lower(path):
    net = trr.RecurrentActorCritic(obs_dim=LOWER_OBS)
    lo.load_net(net, path)
    net.eval()
    return net


class Lower:
    """The frozen lower layer for n cars: upper outputs -> the car's controls (raw upper outputs in the air)."""

    def __init__(self, net, n, air=False):
        self.net, self.h, self.started, self.air = net, net.init_memory(n), torch.ones(n), air

    def reset(self, i):
        self.started[i] = 1.0

    def __call__(self, cars, base, ups):
        x = []
        for i, c in enumerate(cars):
            vs, k = to_orders(ups[i])
            if self.air:
                c.th_order = lo.landing_slope(c.course, c.state())[0] if c.airborne else 0.0
            x.append(np.concatenate([base[i][:BASE_OBS], lo.order_feats(vs, k, getattr(c, 'th_order', 0.0))]))
        with torch.no_grad():
            a_in, _, self.h = self.net.step(lo._t(np.stack(x)), self.h, self.started)
            acts = np.tanh(self.net.actor(a_in).numpy())
        self.started = torch.zeros(len(cars))
        for i, c in enumerate(cars):
            if c.airborne and not self.air:
                acts[i] = np.clip(ups[i], -1, 1)
        return acts.astype(np.float32)


class Coach:
    """The teacher's orders on the ground and its air control in the air, as upper outputs (the copy target)."""

    def __init__(self):
        self.o = lo.Orders(race=True)
        self.seed = None

    def __call__(self, c, air=False):
        if self.seed != (c.course.seed, id(c)) or c.t == 0:
            self.o.reset(c, None)
            self.seed = (c.course.seed, id(c))
        if c.airborne and air:
            return np.full(2, np.nan, np.float32)      # the lower flies; nothing to copy
        if c.airborne:
            return self.o.teacher.act(c)
        self.o.teacher._u0[id(c)] = None
        vs, k, _ = self.o(c)
        return from_orders(vs, k)


# ---- workers -----------------------------------------------------------------------------------------------------

def _worker(conn, seed, n, courses, cfg):
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    if cfg["pads"]:
        dp.install()
    b = je.JumpBatch(n, seed=seed, courses=list(rng.permutation(courses)), **_env(cfg, False))
    low = Lower(load_lower(cfg["lower"]), n, air=bool(cfg["pads"] or cfg["air"]))
    coach = [Coach() for _ in range(n)]
    base = [None] * n

    def reset(i, c):
        # preview=2: the out-lap maps are keyed by start, made at p50_maps.TRAIN_STARTS
        x0 = float(rng.choice([-0.3, 0.0, 0.3])) if cfg["preview"] == 2 else float(rng.uniform(-0.3, 0.3))
        base[i] = c.reset(x0=x0)
        low.reset(i)

    for i, c in enumerate(b.cars):
        reset(i, c)

    def out():
        return (upper_obs(b.cars, np.stack(base), cfg["preview"]), np.stack([rc.priv_obs(c) for c in b.cars]), np.stack([coach[i](c, bool(cfg["pads"] or cfg["air"])) for i, c in enumerate(b.cars)]))

    while True:
        cmd, ups = conn.recv()
        if cmd == "close":
            return
        if cmd == "obs":
            conn.send(out())
            continue
        acts = low(b.cars, base, ups)
        rew = np.zeros(n, np.float32)
        term, trunc = np.zeros(n, bool), np.zeros(n, bool)
        tpriv = np.zeros((n, rc.OBS_DIM), np.float32)
        eps = []
        for i, c in enumerate(b.cars):
            r, te, tr, reason = c.step(acts[i], 0.0, b.max_steps, 0.0, cfg["finish_bonus"])
            base[i] = c.obs()
            if te and reason != "finished":
                r -= cfg["crash_pen"]
            rew[i], term[i], trunc[i] = r, te, tr
            if te or tr:
                tpriv[i] = rc.priv_obs(c)
                ep = c.summary(reason)
                eps.append(dict(finished=bool(ep["finished"]), l=int(ep["l"]), reason=reason))
                reset(i, c)
        conn.send((*out(), rew, term, trunc, tpriv, eps))


class Vec:
    def __init__(self, workers, cars, seed, courses, cfg):
        ctx = mp.get_context("fork")
        self.pipes, self.procs = [], []
        for w in range(workers):
            a, b = ctx.Pipe()
            # each worker keeps its own share of the loops: a worn track takes 0.45 s to build and surface.py
            # caches 64, so a worker cycling all 181 would rebuild one on every reset
            p = ctx.Process(target=_worker, args=(b, seed * 100 + w, cars, courses[w::workers], cfg), daemon=True)
            p.start()
            self.pipes.append(a)
            self.procs.append(p)
        self.n = workers * cars

    def _cat(self, r, k):
        return [np.concatenate([x[i] for x in r]) for i in range(k)]

    def obs(self):
        for p in self.pipes:
            p.send(("obs", None))
        return tuple(self._cat([p.recv() for p in self.pipes], 3))

    def step(self, ups):
        k = len(ups) // len(self.pipes)
        for w, p in enumerate(self.pipes):
            p.send(("step", ups[w * k:(w + 1) * k]))
        r = [p.recv() for p in self.pipes]
        return (*self._cat(r, 7), [e for x in r for e in x[7]])

    def close(self):
        for p in self.pipes:
            p.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)


# ---- scoring -----------------------------------------------------------------------------------------------------

class Racer:
    """policy(batch) for driver.run: upper (greedy) -> frozen lower."""

    def __init__(self, upper, lower, air=False, preview=0):
        self.up, self.lnet, self.air, self.preview = upper, lower, air, preview
        self.n = None

    def __call__(self, b):
        if self.n != b.n:
            self.n, self.h, self.started, self.low = b.n, self.up.init_memory(b.n), torch.ones(b.n), Lower(self.lnet, b.n, self.air)
        base = b.obs()
        for i, c in enumerate(b.cars):
            if c.t == 0:
                self.started[i] = 1.0
                self.low.reset(i)
        with torch.no_grad():
            mu, self.h = lo.actor_step(self.up, lo._t(upper_obs(b.cars, base, self.preview)), self.h, self.started)
        self.started = torch.zeros(b.n)
        return self.low(b.cars, base, np.tanh(mu.numpy()))


def _make(path, obs_dim, lower, air=False, preview=0):
    torch.set_num_threads(1)
    up = trr.RecurrentActorCritic(obs_dim=obs_dim)
    up.load_state_dict(torch.load(path))
    return Racer(up, load_lower(lower), air, preview)


def _env(cfg, val):
    """The track (truggy3, worn surface) or, with pads=1, the drill pad's car (truggy3 without the surface)."""
    if not cfg["pads"]:
        kw = env_kw(val=val)
        if cfg.get("preview") == 2:
            kw = dict(kw, turn_map=MAPS["select" if val else "train"])
        return kw
    return dict(lo.drill_env(val), max_steps=int(90.0 / lo.cr.DT))


def _make_teacher(seed):
    import os
    return rc.Noisy(rc.LoopExpert(**rc.TEACHER), seed * 1000 + os.getpid())


def pad_test(path, obs_dim, lower, procs=3):
    """The 20 exam pads with jumps, 3 starts, gate range: race time by the race formula (20 laps), as on the track."""
    dp.install()
    make = functools.partial(_make, path, obs_dim, lower, True) if path else functools.partial(_make_teacher, 0)
    eps = cm.prun(make, dp.EVAL_JUMP, procs=procs, **_env(dict(pads=1), True))
    race, lap, fin = lo.race_time(eps)
    return dict(finished=fin, runs=len(eps), lap_s=lap, race_s=race)


def track_test(path, obs_dim, lower, procs=3, air=False, preview=0):
    courses = json.loads(e2_prep.OUT.read_text())["split"]["select"]
    eps = cm.prun(functools.partial(_make, path, obs_dim, lower, air, preview), courses, procs=procs,
                  **_env(dict(pads=0, preview=preview), True))
    race, lap, fin = lo.race_time(eps)
    return dict(finished=fin, runs=len(eps), lap_s=lap, race_s=race)


# ---- training ----------------------------------------------------------------------------------------------------

def train(out, seed=0, hours=12.0, **over):
    cfg = {**CFG, **over}
    out = Path(out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    if cfg["pads"]:
        dp.install()
        courses = list(dp.TRAIN_JUMP)
    else:
        courses = [int(c) for c in json.loads(e2_prep.OUT.read_text())["split"]["train"]]
    obs_dim = je.JumpBatch(1, courses=courses[:1], **_env(cfg, False)).obs_dim + (len(je.TURN_LOOK) if cfg["preview"] == 1 else 0)
    net = trr.RecurrentActorCritic(obs_dim=obs_dim)
    critic = owner.mlp(rc.OBS_DIM, 1, hidden=(256, 256))
    with torch.no_grad():
        net.log_std.fill_(float(np.log(cfg["std"])))
    a_params = list(net.cells[0].parameters()) + list(net.actor.parameters()) + [net.log_std]
    opt = torch.optim.Adam([dict(params=a_params, lr=cfg["bc_lr"]),
                            dict(params=critic.parameters(), lr=cfg["critic_lr"])], eps=1e-5)
    log = dict(cfg=cfg, seed=seed, obs_dim=obs_dim, evals=[], updates=[])
    steps, next_eval = 0, cfg["bc_steps"]
    if (out / "resume.pt").exists():
        r = torch.load(out / "resume.pt", weights_only=False)
        net.load_state_dict(r["net"])
        critic.load_state_dict(r["critic"])
        opt.load_state_dict(r["opt"])
        log, steps, next_eval = r["log"], r["steps"], r["next_eval"]
        t0 -= r["wall"]
        print("resumed", steps, flush=True)
    elif cfg["init"]:
        r = torch.load(cfg["init"], weights_only=False)
        old = r["log"]["obs_dim"]
        if old != obs_dim:
            expand_init(net, r["net"], old)
        else:
            net.load_state_dict(r["net"])
        critic.load_state_dict(r["critic"])
        print("init from", cfg["init"], r["steps"], flush=True)

    def save():
        torch.save(dict(net=net.state_dict(), critic=critic.state_dict(), opt=opt.state_dict(), log=log, steps=steps,
                        next_eval=next_eval, wall=time.perf_counter() - t0), out / "resume.pt")
        (out / "log.json").write_text(json.dumps(log, default=float))

    def evaluate():
        p = out / "ckpt" / f"{steps}.pt"
        torch.save(net.state_dict(), p)
        if cfg["pads"]:
            res = pad_test(p, obs_dim, cfg["lower"], cfg["workers"])
        else:
            res = track_test(p, obs_dim, cfg["lower"], cfg["workers"], bool(cfg["air"]), cfg["preview"])
        log["evals"].append(dict(steps=steps, wall_s=round(time.perf_counter() - t0), track=res))
        print("eval", log["evals"][-1], flush=True)

    vec = Vec(cfg["workers"], cfg["cars"], seed + steps, courses, cfg)
    owner.POLICY_LOSS_VARIANT = "textbook"
    L, T, B = my_gru.CONFIG["seq_len"], cfg["n_steps"], vec.n
    obs, priv, exp = vec.obs()
    h = net.init_memory(B)
    started = torch.ones(B)
    drive = torch.zeros(B, dtype=torch.bool)
    ep_hist = []
    while time.perf_counter() - t0 < hours * 3600:
        bc = steps < cfg["bc_steps"]
        if not bc and steps >= next_eval:
            evaluate()
            next_eval = steps + cfg["eval_every"]
            save()
        if not bc and opt.param_groups[0]["lr"] != cfg["lr"]:
            opt.param_groups[0]["lr"] = cfg["lr"]
        beta = min(1.0, steps / (0.5 * cfg["bc_steps"])) if cfg["bc_steps"] else 1.0
        buf = {k: [] for k in ("obs", "act", "logp", "rew", "done", "val", "h", "start", "priv", "exp")}
        with torch.no_grad():
            for _ in range(T):
                x, xp = lo._t(obs), lo._t(priv)
                buf["h"].append(h)
                buf["start"].append(started)
                mu, h = lo.actor_step(net, x, h, started)
                d = torch.distributions.Normal(mu, net.log_std.exp())
                act = d.sample()
                if bc:
                    drive = torch.where(started.bool(), torch.rand(B) < beta, drive)
                    a_env = np.where(drive.numpy()[:, None], np.tanh(mu.numpy()), exp)
                else:
                    a_env = np.tanh(act.numpy())
                v = critic(xp).squeeze(-1)
                buf["exp"].append(torch.as_tensor(exp))
                obs, priv, exp, rew, term, trunc, tpriv, eps = vec.step(a_env)
                rew = rew.copy()
                if trunc.any():
                    rew[trunc] += cfg["gamma"] * critic(lo._t(tpriv[trunc])).squeeze(-1).numpy()
                ep_hist += eps
                done = torch.as_tensor((term | trunc).astype(np.float32))
                for k, val in (("obs", x), ("priv", xp), ("act", act), ("logp", d.log_prob(act).sum(-1)),
                               ("rew", torch.as_tensor(rew)), ("done", done), ("val", v)):
                    buf[k].append(val)
                started = done
                steps += B
            last = critic(lo._t(priv)).squeeze(-1)
        rew, done, vals = (torch.stack(buf[k]) for k in ("rew", "done", "val"))
        adv = owner.compute_advantages(rew, vals, done, last, cfg["gamma"], cfg["lam"])     # owner
        ret = adv + vals
        O, A, LP, ST, P, EX = (torch.stack(buf[k]) for k in ("obs", "act", "logp", "start", "priv", "exp"))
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
                        mu, hh = lo.actor_step(net, O[tk, ii], hh, ST[tk, ii])
                        mus.append(mu)
                        if not bc:
                            d = torch.distributions.Normal(mu, net.log_std.exp())
                            logps.append(d.log_prob(A[tk, ii]).sum(-1))
                    if bc:   # copy the teacher's orders (and its air control) on the states the student reached too
                        e = torch.tanh(torch.stack(mus, 1)) - EX[cs[:, None] * L + torch.arange(L)[None], ii[:, None]]
                        bce = e.pow(2).mean()
                        bc_err.append(float(bce.detach()))
                        loss = loss + bce
                    else:
                        a = adv[tt, i2]
                        a = (a - a.mean()) / (a.std() + 1e-8)
                        loss = loss + owner.policy_loss(torch.stack(logps, 1).reshape(-1), LP[tt, i2], a, cfg["clip"])   # owner
                        w = cfg["coach_w"] * max(0.0, 1.0 - steps / cfg["coach_fade"])
                        if w > 0:   # the fading teacher: its ground orders (air steps carry nan: the lower flies)
                            ex = EX[cs[:, None] * L + torch.arange(L)[None], ii[:, None]]
                            ok = ~torch.isnan(ex).any(-1)
                            if ok.any():
                                e = torch.tanh(torch.stack(mus, 1))[ok] - ex[ok]
                                bce = e.pow(2).mean()
                                bc_err.append(float(bce.detach()))
                                loss = loss + w * bce
                opt.zero_grad()
                loss.backward()
                # clipped apart: the new critic's errors (a crash is -200) would otherwise take the whole norm and
                # leave the actor almost nothing (runs/p49-upper-a: the copy drifted to a constant left turn)
                nn.utils.clip_grad_norm_(a_params, cfg["max_grad_norm"])
                nn.utils.clip_grad_norm_(critic.parameters(), cfg["max_grad_norm"])
                opt.step()
        with torch.no_grad():
            net.log_std.clamp_(max=float(np.log(cfg["std"])))
        recent = ep_hist[-300:]
        fin = [e for e in recent if e["finished"]]
        log["updates"].append(dict(steps=steps, wall_s=round(time.perf_counter() - t0), bc=bc, beta=round(beta, 2),
                                   warm=warm, finished=round(len(fin) / len(recent), 3) if recent else None,
                                   lap_s=round(float(np.median([e["l"] * 0.02 for e in fin])), 2) if fin else None,
                                   bc_mse=round(float(np.mean(bc_err)), 4) if bc_err else None,
                                   std=round(float(net.log_std.exp().mean()), 3)))
        ep_hist = ep_hist[-600:]
        if len(log["updates"]) % 5 == 0:
            print("update", log["updates"][-1], flush=True)
            save()
    evaluate()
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
