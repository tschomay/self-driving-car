# Phase 4.7 — Beyond the teacher: drills and residual reinforcement learning

- **Status:** in progress
- **Goal:** the car learns to handle itself from outcomes, not only by copying, and ends up better than the teacher it was copied from. Phase 4.6's copied car is kept frozen; reinforcement learning (the owner's PPO) learns a small correction on top of it, first in drills (short episodes started in hard states), then on full laps.
- **Gate (set at entry, 2026-11-19):** on the test loops (46000–46019 × 3 starts, gate-range physics, truggy physics, timed lap only), the car beats the re-tuned teacher on the same 60 runs (teacher: 52 / 60 at the 4.6 gate retry) in **either** way (owner: "either option counts as success"):
  - **(a) more reliable:** more laps finished than the teacher, with a median lap no slower than the teacher's; or
  - **(b) faster:** at least as many laps finished as the teacher, with a faster median lap.
- **Code:** `sdc/phase47/` (to come); base car `sdc/phase46/bc_loop.py` + `ensemble.py`; rebuild in a fresh container with `bash sdc/phase46/rebuild.sh`.
- **How to reproduce the gate:** to come.

## Entry decisions (2026-11-19)

1. **Phase:** a new phase 4.7, not a 4.6 stretch (4.6's gate passed; this is a new method). Owner agreed.
2. **Success:** either more finishes than the teacher, or the same finishes with faster laps (gate above). Owner's choice: either counts.
3. **First drills:** too-fast corner entries and bad takeoffs, the base car's main ways of failing (off the lane, rolled over). Mid-slide drills later. Owner agreed.
4. **Compute:** the container (4 CPUs). Modal can't be reached from cloud sessions: its client uses gRPC, which the sandbox proxy doesn't carry (tested 2026-11-19 with the token and an unrestricted network). A 1M-step run is about 2 h on one core; 4 at once.

## Why reinforcement learning failed before, and what changes

- Phases 4 and 4.5 fine-tuned the **whole copied network** with PPO. It drifted: it traded landings for speed (Phase 4), or lost 10–15 points within 50k steps (Phase 4.5); a finish bonus slowed the slide but didn't stop it. Checkpoints were picked on noisy 20-course scores.
- Changes: (1) the copy is **frozen**; PPO learns only an additive **residual**, which starts at zero and is capped, so the car can't forget how to drive; (2) **drills** start the car where mistakes happen, so a run sees hundreds of near-crashes instead of about one crash per 7 laps; (3) a crash penalty and finish bonus on full laps; (4) checkpoints picked on 60 validation runs.

## Plan

0. **Build (agent):** rebuild the base car (E10 arm B, the averaged expo pair: 52 / 60 on validation, teacher 55). Drill generator: the base car drives practice loops (training-range physics) while snapshots are taken (physics, sensors, filter, and both students' memories; `sdc/phase46/hard.py`). Drill starts: 1 s before a corner with speed raised 10–40%; 1 s before a kicker with speed changed ±25% and the nose pitched up or down; 1–3 s before the base car's own crashes. Residual wrapper around the env, so the owner's PPO core (`sdc/phase1/my_ppo.py`) is used unchanged.
1. **E1 — Drills alone.** Residual trained only on drills (3 s each: metres along the lane, −50 for a crash), scored on full validation laps.
2. **E2 — Drills, then full laps.** E1's residual continued on full practice laps mixed with drills: progress, finish bonus, crash penalty.
3. **E3 — Speed** (if E1–E2 make it more reliable but not faster): a lap-time reward, or drills at higher target speeds.
4. **E4 — Mid-slide drills** (if useful): starts in a held slide.

Every experiment gets the owner's prediction before it runs.

## Experiments

### E1 — Drills alone

- **Prediction (owner, before the run):** "54 and a little slower" (validation laps finished of 60; base car 52, teacher 55).
- **Setup:** frozen base car (E10 arm B pair, averaged); residual = the owner's Phase 1 network (two 64-unit layers) on sensors + the base car's action, output capped ±0.3, starting at zero; owner's PPO core. Drills only (3 s; +1 per metre along the lane, −50 for a crash, small cost on the residual): too-fast corner entries, bad takeoffs, and starts 1–3 s before the base car's own crashes, on practice loops at training-range physics. 1M steps, seeds 0–1; checkpoint kept by 60 validation runs (gate range) every 100k steps.
- **Run:** 2026-11-19, `bash sdc/phase47/e1_runs.sh` (after `sdc/phase46/rebuild.sh`; base car rebuilt at 52 / 60 on validation, as before), about 2 h per seed on one core. Harvest per seed: 80 practice laps, 75 finished; drill starts: about 1,050 corners, 310 takeoffs, 11–14 crashes. Then `python -m sdc.phase47.check` (fresh loops 47000–47033 × 3 starts, 102 runs, never used before) and `python -m sdc.phase47.e1_report`.
- **Result:** [report](https://claude.ai/artifact/Ef5njcHVMDfGpWyw3zjxNU).

  | Car | Validation (60) | Fresh loops (102) | Median lap (fresh) |
  |---|---|---|---|
  | Teacher | 55 | 95 | 31.2 s |
  | Base car (step 0) | 52 | 84 | 31.5 s |
  | Seed 0, kept (400k) | 54 | 85 | 30.8 s |
  | Seed 1, kept (800k) | 54 | 78 | 31.1 s |
  | Seed 0, end (1M) | 53 | 82 | 30.6 s |
  | Seed 1, end (1M) | 46 | 81 | 31.1 s |

  - Validation jumped 46–54 between checkpoints with no trend; the kept checkpoint is the best of six, so its 54 is mostly selection luck. The fresh loops show no reliable gain in finishes.
  - What holds on both sets: laps 0.4–0.9 s faster, more jumps landed (fresh: 85% → 86–89%), more runs off the lane.
  - Drills taught little: corner drills crashed 2–4% even at the start (the base car already copes with 10–40% too fast); crash drills came from only 11–14 real crashes. Drill crash rates fell slightly (takeoff 11–15% → 9–11%), partly because exploration noise shrinks.
  - Prediction vs. result: 54 and a little slower predicted; 54 on validation (not confirmed on fresh loops), a little faster.
- **Explanation (owner, after the run):** "It seems like the drills weren't hard enough, but the extra training and variation helped it find a faster line or just faster technique." Wants to see more learning.
- **Takeaway:** a frozen base plus a capped residual is safe (no collapse, unlike Phases 4–4.5), but drills this easy give little to learn; 60 validation runs can't tell 52 from 54.

### E2 — Harder drills, and a drill exam

- **Why (owner, after E1):** the drills weren't hard enough and it didn't learn much; wants to see more learning. Full laps (the old E2) move to E3.
- **Setup:** E1's residual recipe (frozen base, residual capped ±0.3 from zero, owner's PPO core), with:
  - **Difficulty calibrated per drill kind** so the base car alone crashes about 40% of the time (binary search on a strength setting over 100 drills).
  - **New kinds:** *edge* (a sideways push toward the nearer bank) and *slide* (a yaw-rate burst), alongside *corner* (too fast) and *takeoff* (wrong speed and a pitch kick off the lip).
  - **More crash starts:** harvest with noise on the base car's actions, so it crashes far more often (1–3 s before each crash).
  - **Drill exam:** 300 drills from loops never used for training, fixed perturbations, driven with no noise every 100k steps: the crash rate shows learning directly. Base car about 40% by construction.
  - **Checkpoint picks** on 150 practice-loop runs (50 loops × 3 starts, gate range) instead of 60 validation runs; the fresh loops (47000–47033, 102 runs) stay the final check.
  - 1M steps, seeds 0–1.
- **Prediction (owner, before the run):** "25%. 90" (drill-exam crash rate at the end; fresh runs finished of 102: base 84, teacher 95).
- **Prep** (`python -m sdc.phase47.e2_prep`; practice loops split 181 train / 50 selection / 30 calibration / 30 exam): teacher on the 150 selection runs 141 finished. Calibration harvest (noisy base, 30 loops): 13 crashes, 36 crash starts. Strengths at about 40% base crashes: corner 0.64 (speed up to ×2), takeoff 0.58, edge 0.84 (push up to 5.9 m/s), slide 0.50 (yaw burst up to 8 rad/s).
- **Base car on the exam: 31% crashed, not 40%** (corner 33%, takeoff 53%, edge 38%, slide 25%, crash drills 7%). The crash drills aren't calibrated: their starts came from the noisy car's crashes, and the base car without noise recovers from most of them. The owner's 25% prediction was made against an expected 40%.

- **Result** (report: `reports/phase47-e2.html`; `bash sdc/phase47/e2_runs.sh`, then `python -m sdc.phase47.e2_report`):

  | Car | Exam crashed (300) | Selection (150) | Fresh loops (102) | Median lap (fresh) |
  |---|---|---|---|---|
  | Teacher | — | 141 | 95 | 31.2 s |
  | Base car (step 0) | 31% | 124 | 84 | 31.5 s |
  | Seed 0, kept (600k) | 31% | 133 | 83 | 31.0 s |
  | Seed 1, kept (400k) | 29% | 135 | 86 | 32.0 s |
  | Seed 0, end (1M) | 31% | 129 | 81 | 31.3 s |
  | Seed 1, end (1M) | 30% | 128 | 81 | 32.0 s |

  - **The exam stayed flat:** 29–34% at every checkpoint on both seeds, against 31% for the base car. One standard error on 300 drills is about 2.7 points, and on 60 drills of one kind about 6 points. No drill kind trended down on both seeds.
  - **Selection gains didn't carry over:** the kept checkpoints scored 133 and 135 of 150 against the base car's 124, but 83 and 86 of 102 on the fresh loops against its 84. As in E1, best-of-six picking flatters the kept checkpoint.
  - **E1's faster laps didn't come back:** seed 0 was 0.4 s faster on the fresh loops, and seed 1 was 0.5 s slower.
  - **Prediction vs. result:** predicted 25% and 90; got 29–31% and 83–86. Both are within noise of the base car.
- **Explanation (owner):** "That was my gut reaction too - is it possible to recover? We seem to be in a situation where we're having a number of busts again." (reacting to the flat exam: the drills taught little, which led to the recoverability check below)

### After E2 — Can these crashes be recovered at all? (agent, owner's request)

- **Question (owner):** is it possible to recover from these drills? If the check isn't a slam dunk, research before the next step.
- **Recoverability** (`python -m sdc.phase47.recoverable`, E2's 300 exam drills): the teacher, reading the true state, crashed 29% (base car 31%). The base car plus one fixed full-strength correction (9 options: steer and throttle each −0.3/0/+0.3, held 1 s): every option crashed 31–41% overall, but some option avoided the crash on 62 of the base car's 94 crashed drills, each option saving different drills and crashing others.
- **Chaos on drills** (`python -m sdc.phase47.chaos`): the base car drove each exam drill 5 times with tiny action noise (std 0.02, about 1% of full range):

  | Outcome over 5 runs | Drills |
  |---|---|
  | Never crashed | 178 (59%) |
  | Sometimes crashed | 65 (22%) |
  | Always crashed | 57 (19%) |

  39% of the base car's exam crashes disappear with a 1% wiggle. Of the 57 always-crash drills, 24 were saved by neither the teacher nor any fixed correction. Takeoff drills are the most chaotic (38% mixed).
- **Chaos on full laps** (`python -m sdc.phase47.lap_chaos`, 150 selection runs × 3 noisy repeats):

  | Driver | Finished per repeat | Always finished | Sometimes | Never |
  |---|---|---|---|---|
  | Base car | 130, 126, 128 | 102 | 44 | 4 |
  | Teacher | 137, 143, 138 | 122 | 27 | 1 |

- **What this means:**
  - The base car almost never fails a run every time: 4 of its ~22 failures per pass are certain; the rest are runs it finishes on other tries. The teacher's edge is fewer coin-flip runs (27 vs 44), not runs only it can handle.
  - One pass of 150 runs swings about ±3 laps from chance alone, about the size of every E1 and E2 "effect" (E1 validation 46–54; E2 fresh 81–86 vs base 84). Single-pass scores can't separate cars that close.
  - A residual trained on single crash/no-crash outcomes gets mostly chance as its signal. The literature names this the "curse of chaos": in systems sensitive to small differences, policy-gradient estimates become very noisy (Parmas et al., PIPPS, arXiv 1902.01240).
- **Takeaway:** the car doesn't need new recoveries; it needs a lower crash probability at many risky moments, mostly jumps. To see that, scores must be probabilities (repeated noisy runs), not single passes.

### After E2 — Where the coin flips happen (agent, owner: "go for it")

- **Run:** `python -m sdc.phase47.where collect` then `analyse`. The base car and the teacher each drove the 150 selection runs 5 times with tiny action noise (std 0.02), with traces, takeoffs and landings recorded (about 35 min). Each run keeps its physics on every repeat. Base finished 127, 133, 135, 126, 131; teacher 139, 136, 141, 127, 142.
- **Where they fail** (all 5 passes; "after landing" = off the lane 1–3 s after touching down, a fish-tail):

  | Place | Base car | Teacher |
  |---|---|---|
  | Corner | 35 | 2 |
  | Landing (within 1 s) | 16 | 26 |
  | After landing (1–3 s) | 34 | 35 |
  | Elsewhere | 13 | 2 |
  | **All** | **98** | **65** |

- **Corners are the whole gap.** 35 corner failures in 5 passes is 7 a pass, about the teacher's lead (137 vs 130 a pass).
  - The base car enters sharp turns (> 0.15 /m) 0.5 m/s faster than the teacher at the same corner, at every grip level.
  - The teacher slows more for sharper turns (4.19 → 3.95 m/s); the base car doesn't (4.53 → 4.66 m/s).
  - It only crashes when grip is low: base car failures by grip quarter 24%, 11%, 7%, 10% (teacher 5%, 10%, 9%, 11%).
  - Why: the base car (E10 arm B) has sensors only and copies a teacher that plans its braking from the true track. It can't see a sharp turn coming early enough to brake as the teacher does: Phase 4.5's lesson again.
- **Landings are where the teacher itself fails:** 61 of its 65 failures, mostly rollovers on touchdown and spins 1–3 s after. The base car fails there about as often (50). Its pitch at touchdown is further off the landing slope (doubles: −30° on landings it survived, −41° on failures; teacher −12°), but both cars mostly fail on doubles taken 1.6–2 m/s under design speed.
- **Takeaway:** two separate problems. Catching up to the teacher is a corner-speed problem (knowledge the student lacks), not a recovery problem. Beating the teacher needs better landings and post-landing stability, the one place the teacher fails.

### E3 — A map of the turns, so the student can brake where the teacher does

- **Why:** the base car's whole gap to the teacher is corners: it can't see a sharp turn coming and carries 0.5 m/s too much into it (see above).
- **Setup:**
  - E10 arm B's recipe (DAgger, 16 rounds, truggy physics, expo 0.4, seeds 0–1, averaged) plus the out-lap map of the turns as input (Phase 4.6 E3: 9 mapped curvatures ahead of the car's own odometer).
  - The teacher plans its corner speeds from the same map (`LoopExpert(use_turn_map=True)`), so it only knows what the student can know.
  - The maps are rebuilt on the truggy physics (`python -m sdc.phase47.e3_maps`; Phase 4.6's were on the old physics).
  - Scoring: 5 noisy passes (std 0.02) of the 150 selection runs, as above (`python -m sdc.phase47.where e3`). The map-following teacher is scored the same way, as the new ceiling.
  - `bash sdc/phase47/e3_runs.sh`.
- **Prediction (owner, before the run):** "133 and no time change" (selection runs finished per pass: base car about 130, teacher about 137).

- **Result** (`runs/p47-e3-where.json`; scores pooled with the earlier base/teacher passes):

  | Driver | Finished per pass (of 150) | Mean | Corner failures (5 passes) | Corner entry speed | Median lap |
  |---|---|---|---|---|---|
  | Base car | 127, 133, 135, 126, 131 | 130 | 35 | 4.59 m/s | 30.7 s |
  | Teacher (true track) | 139, 136, 141, 127, 142 | 137 | 2 | 4.12 m/s | 30.8 s |
  | **Map car (E3)** | 113, 108, 106, 99, 102 | **106** | 123 | 4.17 m/s | 30.5 s |
  | Teacher reading the map | 126, 126, 129, 128, 125 | 127 | 71 | 4.18 m/s | 30.6 s |

  - **The map car is much worse: 106 a pass, 24 below the base car.** Its corner failures went up from 35 to 123, even though it now slows for corners like the teacher (4.17 m/s at sharp turns, against the base car's 4.59).
  - **The map itself is the problem, not the student:** the teacher planning from the same map drops from 137 to 127 a pass, and its corner failures go from 2 to 71.
  - **10 of the 150 runs have no map** (their out-lap didn't finish). On those the map car finished 8% of the time and the map teacher 28%: with an empty map the car sees a straight road.
  - **On runs with a map:** base car 87%, teacher 91%, map teacher 89%, map car 75%.
  - **Odometer drift** (`python -m sdc.phase47.map_align`, map teacher, 12 selection loops, one run each): the map is read at the car's own odometer, which re-syncs only at kickers.
    - On the 8 laps it finished, the mapped curvature lined up with the true one (correlation 0.74–0.97, best shift within 1 m).
    - On the 3 laps it left the lane, the odometer was 8–15 m off by the end (one had no map at all).
    - _Corrected after the quick test below:_ this drift is not clearly the cause. Some of it builds up after the car has already left the lane (wheels spinning), and some laps finish with 13–16 m of drift.
  - Lap times differ by under 0.3 s. Medians are over the laps each car finished, so they aren't directly comparable.
  - **Prediction vs. result:** predicted 133 per pass and no time change. Got 106 (99–113) and about the same lap time.
- **Explanation (owner):** "A map only hurts if it's inaccurate."

### After E3 — Complete and accurate maps: the quick test (owner: "A map only hurts if it's inaccurate. Go ahead with that quick test")

- **Re-sync at turns:** I tried correcting the odometer at turns as well as kickers, by sliding the last 12 m of the car's own curvature along the map. On the 20 loops checked (map teacher, no noise), the match passed the confidence threshold almost nowhere, so the fix never fired. Where the map is wrong, the car's own curvature over 12 m is too noisy to place it. Not kept.
- **Missing maps:** 10 of the 150 runs had no map because their slow mapping lap failed (7 rolled over, 2 left the lane, 1 got stuck).
  - Driving the mapping lap again, at a jump speed of 3.5, then 3.0, 4.5, then 5.0 m/s (default 4.0) until it finished, gave all 10 a map.
  - The map car and the map-reading teacher then drove the 8 affected loops again (5 noisy passes); their other runs keep their E3 results (`python -m sdc.phase47.full_maps`).

  | Driver | Finished per pass (of 150) | Mean | On the 10 re-mapped runs |
  |---|---|---|---|
  | Base car | 127, 133, 135, 126, 131 | 130 | — |
  | Teacher (true track) | 139, 136, 141, 127, 142 | 137 | — |
  | Teacher reading the map, E3 maps | 126, 126, 129, 128, 125 | 127 | 1–4 of 10 |
  | **Teacher reading the map, complete maps** | 133, 133, 134, 135, 132 | **133** | 8–10 of 10 |
  | Map car, E3 maps | 113, 108, 106, 99, 102 | 106 | — |
  | **Map car, complete maps** (not retrained) | 117, 116, 112, 105, 111 | **112** | 6–9 of 10 |

- **What it shows:**
  - With complete maps, the teacher planning only from what the car can know gets within 4 a pass of the teacher that sees the true track. The map is good enough.
  - The map car is still 18 a pass below the base car with complete maps. Its gap is in the copying, not the map. The teacher reading the map loses 4 a pass on mapped runs; the student loses 17.


### E3b — Map students retrained on complete maps (owner: "Try both in parallel now")

- **Setup:** E3's recipe (`bc_loop --truggy --rounds 16 --expo 0.4 --map`, 2 seeds averaged), with every failed mapping lap in the practice and validation loops driven again as in the quick test (5 validation, 23 practice). Scored on the 150 selection runs with complete maps (`python -m sdc.phase47.where e3b`).
  - Not directly comparable to E3's training: up to 22 practice loops that had no map now take part, and they are among the harder loops. Validation scores during training also differ from E3's for the same reason.
- **Prediction:** none given (owner asked to run both overnight).
- **Result:**

  | Driver | Finished per pass (of 150) | Mean | Corner failures (5 passes) | Doubles landed | Median lap |
  |---|---|---|---|---|---|
  | Base car | 127, 133, 135, 126, 131 | 130 | 35 | 91.6% | 30.7 s |
  | Teacher | 139, 136, 141, 127, 142 | 137 | 2 | 94.6% | 30.8 s |
  | Map car E3, complete maps (not retrained) | 117, 116, 112, 105, 111 | 112 | — | — | — |
  | **Map car E3b (retrained on complete maps)** | 120, 117, 116, 119, 115 | **117** | 80 | 83.1% | 30.6 s |

  - Retraining on complete maps gained 5 a pass over E3 with complete maps (112 → 117), but the map car is still 13 below the base car.
  - Corner failures fell from 123 (E3) to 80, still more than twice the base car's 35. Doubles also got worse (83% landed against the base car's 92%).
  - On runs both finished, lap times match the base car's (median difference 0.0 s).
- **Explanation (owner):** "I don't know why 3b and 4 aren't helping."

### E4 — A teacher re-tuned for landings, copied by the base recipe (owner: "Try both in parallel now")

- **Step 1, tune the teacher** (`python -m sdc.phase47.e4_tune`): 7 settings, each driven 4 times over 150 practice runs (50 practice loops × 3 starts, never used for scoring). A setting replaces the current teacher only if it beats it by more than 3 a pass.

  | Setting | Finished per pass (of 150) | Mean | Median lap |
  |---|---|---|---|
  | Current (doubles at the general 6.8 m/s target) | 129, 130, 135, 136 | 132.5 | 30.8 s |
  | **Doubles at 7.4 m/s** | 138, 136, 134, 140 | **137.0** | 30.8 s |
  | Doubles at 8.0 m/s | 128, 135, 125, 129 | 129.3 | 30.7 s |
  | Doubles at 8.6 m/s | 115, 121, 123, 119 | 119.5 | 30.7 s |
  | Faster steering response (k_rate 0.5) | 133, 136, 133, 136 | 134.5 | 31.4 s |
  | Doubles at 8.0 + k_rate 0.5 | 123, 127, 121, 126 | 124.3 | 31.1 s |
  | Each jump at its design speed | 136, 133, 134, 133 | 134.0 | 31.0 s |

  - Chosen: doubles at 7.4 m/s, a little faster than before. Going faster still loses runs.
- **Step 2, check it on the selection runs** (`python -m sdc.phase47.where e4teacher`; training only starts if it beats the current teacher):

  | Driver | Finished per pass (of 150) | Mean | Doubles landed | Double take-off vs design speed | Median lap difference on shared runs |
  |---|---|---|---|---|---|
  | Base car | 127, 133, 135, 126, 131 | 130 | 91.6% | −1.31 m/s | — |
  | Teacher | 139, 136, 141, 127, 142 | 137 | 94.6% | −1.14 m/s | — |
  | **Re-tuned teacher** | 136, 144, 142, 142, 144 | **142** | 97.0% | −0.61 m/s | −0.10 s against the teacher, −0.08 s against the base car |

  - The re-tuned teacher finishes 5 more a pass than the old one and is no slower. Landing failures (rolled over or off the lane) fell from 26 to 20 over 5 passes, and "other" failures from 37 to 19.
- **Step 3, train the students:** base recipe with the re-tuned teacher (`bc_loop --truggy --rounds 16 --expo 0.4 --teacher-json runs/p47-e4-teacher.json`, 2 seeds averaged). Final validation: 53/60 and 49/60. Scored with `python -m sdc.phase47.where e4`.
- **Prediction:** none given (owner asked to run both overnight).
- **Result:**

  | Driver | Finished per pass (of 150) | Mean | Failures (5 passes): corner / landing / other | Doubles landed | Corner entry speed | Median lap difference on shared runs |
  |---|---|---|---|---|---|---|
  | Base car | 127, 133, 135, 126, 131 | 130 | 35 / 16 / 47 | 91.6% | 4.59 m/s | — |
  | Teacher | 139, 136, 141, 127, 142 | 137 | 2 / 26 / 37 | 94.6% | 4.12 m/s | — |
  | **E4 car** | 120, 127, 125, 125, 123 | **124** | 47 / 40 / 43 | 94.4% | 4.75 m/s | −0.50 s against the base car |

  - **Fewer finishes than the base car: 124 a pass against 130.** Not a success: the goal needs more finishes with no slower lap, or the same finishes with a faster lap.
  - **Faster:** on runs both finished, its laps are 0.5 s quicker than the base car's and the teacher's.
  - It lands doubles as often as the teacher (94.4%), but fails more at landings overall (40 against 16), mostly by rolling over (28 against 12), and enters corners faster than the base car (4.75 m/s against 4.59). Corner failures rose from 35 to 47.
- **Explanation (owner):** "I don't know why 3b and 4 aren't helping." The owner asked to step back: research what would really move the needle toward a good racer, rather than chase small gains (see "Stepping back" below).

### After E4 — A lower speed limit for the E4 students (owner: "Sure")

- **Question:** the E4 students are 0.5 s a lap faster than the base car but finish 6 fewer a pass. Does a lower speed limit trade that time back for finishes? If it got back to 130 with a faster median lap, it would meet the goal's second half.
- **Setup:** the E4 students with forward throttle scaled to 95% and to 90% (braking and steering unchanged), no retraining, scored on the 150 selection runs (`python -m sdc.phase47.where e4cap`).
- **Prediction (owner):** "I predict it won't help."
- **Result:**

  | Driver | Finished per pass (of 150) | Mean | Corner entry speed | Median lap difference vs base car (shared runs) |
  |---|---|---|---|---|
  | Base car | 127, 133, 135, 126, 131 | 130 | 4.59 m/s | — |
  | E4 car | 120, 127, 125, 125, 123 | 124 | 4.75 m/s | −0.50 s |
  | E4 car, throttle 95% | 113, 118, 125, 127, 127 | 122 | 4.73 m/s | −0.32 s |
  | E4 car, throttle 90% | 107, 126, 121, 120, 127 | 120 | 4.70 m/s | −0.06 s |

  - It didn't help: less throttle gave back the lap time but no finishes (122 and 120, within noise of 124 or slightly worse).
  - Corner entry speed barely moved (4.75 → 4.70 m/s): the extra corner speed doesn't come from too much throttle, so a throttle limit can't remove it.
  - **Prediction vs. result:** predicted it won't help; it didn't.
- **Explanation (owner):** _pending_

## Stepping back (owner: "Take a step back… Are we putting too many restrictions in place? Are we stuck in a narrow paradigm?")

The owner asked for research on what would really move the needle toward a good racer, instead of chasing small gains. Up to a day of the agent's own work before reporting back.

### What the literature does (`docs/research/beyond-the-teacher-literature.md`)

- Every system in the review that beat its baseline driver (GT Sophy, Swift drone racing, an F1TENTH car that beat expert human drivers, legged robots on rough terrain) trained by RL on a **dense progress reward** with **privileged information** (true state, track ahead).
  - Where the deployed car had only sensors, that privileged policy was then distilled into it, or trained it through a critic that sees the true state.
  - None capped itself by copying a hand-written driver. A copied teacher is a ceiling.
- **Budget:** those runs used about 10^8 steps with 80k–150k steps per update. Every RL run in this project so far: 10^6 steps, 2,048 steps per update, one core.

### Speeding up the sim

- Profiling showed a third of the sim's time went to one small numpy call: the cross product in each tire's slip speed, run 40 times per control step.
- Written out by hand, it gives bit-identical results and about 1.4× the speed.

### Headroom: how fast can a driver that knows the track go? (`python -m sdc.phase47.headroom`)

- **Setup:** the re-tuned teacher (E4) driven more aggressively on 50 practice loops × 3 starts, gate range, tiny action noise, 2 passes each. Jump approach speeds were left unchanged.
  - "Corners" = the cornering and braking limit the teacher plans with (default 2.5 m/s²).
  - "Cruise" = the speed away from jumps (default 7.4 m/s).

  | Setting | Finished per pass (of 150) | Median lap | Lap vs teacher (shared runs) |
  |---|---|---|---|
  | Teacher (E4) | 135, 134 | 30.8 s | — |
  | Cruise 9 | 134, 135 | 30.4 s | −0.4 s |
  | Cruise 11 | 135, 132 | 30.3 s | −0.4 s |
  | **Corners 3.5** | 135, 131 | **28.2 s** | **−2.6 s** |
  | Corners 4.5 | 127, 125 | 26.9 s | −3.9 s |
  | Corners 6 | 108, 105 | 26.3 s | −4.7 s |
  | Corners 3.5, cruise 9 | 127, 133 | 27.4 s | −3.4 s |
  | Corners 4.5, cruise 11 | 94, 92 | 25.7 s | −5.2 s |
  | Corners 6, cruise 13 | 55, 46 | 24.9 s | −5.4 s |

- **What it shows:**
  - The teacher, and so every car copied from it, corners far below the tires' limit.
  - Cornering at 3.5 m/s² is 2.6 s a lap faster (8%) at about the same finishes (133 against 134.5 a pass).
  - Every car in Phases 4.6–4.7 has lapped in 30.5–31 s. All of them were copying this caution.
  - Cruise speed matters little: the straights are short.
- **What follows:** beating this teacher on time is easy for a driver that knows the track. Doing it from sensors alone is the hard part, because sharp corners are where the sensor car already fails (E3 analysis).

### Pilot: an RL racer with privileged information (`python -m sdc.phase47.racer`)

- **Question:** given the true state, the track ahead and the physics, and a reward for progress, does RL find driving better than the best hand-coded teacher?
- **Setup:**
  - **Inputs:** true state, curvature and height 30 m ahead, the next jump, grip, mass and motor.
  - **Reward:** metres of progress, −50 for a crash, +50 for a finish.
  - **Start:** a copy (4 DAgger rounds) of the teacher with 3.5 m/s² corners.
  - **Training:** the critic first, then PPO with the owner's GAE and losses on 128 cars across 4 processes, 32k steps per update, 181 practice loops, training-range physics. 9 h.
  - **Scoring:** every 3M steps on the 150 selection runs, 2 noisy passes.
- **Prediction:** none asked (agent's research step, owner away).
- **Result:** stopped at 9M steps (3.6 h). PPO finds speed the teacher can't, but it spends finishes to get it. The teacher's own trade-off on the same 150 selection runs is measured by making it corner harder (`runs/p47-frontier-select.json`).

  | Driver | Finished per pass | Median lap |
  |---|---|---|
  | Teacher, corners 3.5 (the pilot's start) | 136 | 28.0 s |
  | Teacher, corners 4.0 | 130 | 27.3 s |
  | Teacher, corners 4.5 | 127.5 | 27.0 s |
  | Teacher, corners 5.0 | 112.5 | 26.6 s |
  | RL, copy of the teacher (0 steps) | 132.5 | 28.1 s |
  | RL, 3M steps | 129 | 27.2 s |
  | RL, 6M steps | 124.5 | 26.0 s |
  | RL, 9M steps | 113 | 25.0 s |

  - At 6M steps RL is 0.6 s faster than the teacher at corners 5.0 and finishes 12 more runs per pass. At 9M it finishes as often as that teacher and is 1.6 s faster. No teacher setting gets near 25 s at any finish rate (headroom table above).
  - So the frontier moved outward. But the reward let RL pick a point on it the goal doesn't want: a crash cost 50 m of progress, about 7 s of driving.
- **Crash price 200** (from the 6M checkpoint, `runs/p47-racer-s1`): 3M steps gave 130.5 at 25.9 s; 6M gave 120.5 at 25.3 s. Finishes came back at first, then the driver drifted toward speed again.
- **Crash price 500, horizon about 20 s (γ 0.999)** (from s1's 3M checkpoint, `runs/p47-racer-s2`): 3M steps gave 125.5 at 25.4 s; 6M gave 121.5 at 25.1 s. Same drift. Stopped.
- **Best driver, 5 passes** (s1 at 3M): 133, 137, 131, 135, 128, mean **132.8** at **25.9 s**. Against the teacher (137 at 30.8 s): 4 fewer finishes per pass, about 5 s faster. Not a success under the goal.
- **Where it loses** (`python -m sdc.phase47.by_grip`, 1 pass):
  - Not on low grip. On runs with friction 0.55–0.7, below anything seen in training, RL finished 20/25 and the teacher 22/25.
  - Failures look like the teacher's, mostly off the lane (RL 9 off the lane, 3 rolled; teacher 10 and 4).
- **Reading (agent):** speed pays a little on every step. A crash is rare and partly chaotic, so its cost reaches the learner as a weak, noisy signal, and a bigger price or a longer horizon didn't fix that.
- **Next (running):** a dense warning instead of only the rare crash. A small cost on every step the car is more than 1.0 m off the centre line (the lane is 1.5 m each side). `--set margin=0.5 --set crash_pen=200`, from s1 at 3M (`runs/p47-racer-s3`).
  - 3M steps: 129, 131, mean 130.0 at 25.5 s. Finishes flat, laps a little faster. Every reward tried so far (crash 50, 200, 500 with long horizon, lane margin) settles near 130 finishes per pass. Still running.

### Owner's answers after the RL pilot

- **Which car would you race?** "The faster one. The slow ones probably wins more but it isn't as exciting. And crashes are common in rc racing."
- **What limits finishes?** "Crashing is a matter of luck and random chance at some point. Better driving can't prevent it."
- **What survives on sensors?** "We would lose some route planning. But I'm thinking that driving is more dependent on ability to react rather than plan. It never learned or needed a racing line. I think it'll be a little less reliable on the jumps"

### New goal (owner, after the RL pilot)

- **Owner:** "Let's do total time for a 20 lap race. Crashes cost 7 seconds."
- **Scoring:** race time = 20 × median lap + 20 × crash rate × 7 s, from the 5 noisy passes of the 150 selection runs (each run counts as one lap). Lower is better; success is a sensors-only car with a lower race time than the teacher.
- **What it means (agent):** 1 s per lap is worth 20 s, about 3 crashes. A car can crash on 14 more laps in 100 for each second it gains per lap and still break even.

  | Driver | Crashes per lap | Race |
  |---|---|---|
  | Base car | 0.133 | 633 s |
  | Teacher | 0.087 | 628 s |
  | Re-tuned teacher | 0.053 | 622 s |
  | E4 students | 0.173 | 628 s |
  | Teacher, corners 5.0 | 0.250 | 567 s |
  | Best RL racer (privileged) | 0.115 | 534 s |
  | RL racer, 9M steps (privileged) | 0.247 | 535 s |

### E5 — Copy the RL racer onto sensors

- **Setup:** the base recipe (`bc_loop --truggy --rounds 16 --expo 0.4`, 2 seeds averaged), with the privileged RL racer as the teacher (`--teacher-racer runs/p47-racer-s1/ckpt/3014656.pt`; `bash sdc/phase47/e5_runs.sh`).
  - The racer was trained without steering expo. On the expo car it sees its last steering as the servo angle it asked for, and its steering goes through the expo inverse, as the hand-coded teacher's does (`racer.ExpoDriver`).
  - Check, 1 pass on the selection runs with expo: 135 finished at 25.8 s (without expo, 5 passes: 132.8 at 25.9 s).
  - Scoring: 5 noisy passes of the 150 selection runs, racer and students (`python -m sdc.phase47.where e5`).
- **Prediction (owner):** "a little less reliable on the jumps"; driving depends more on reacting than planning, so most of the speed should carry over.
- **Result:** a success under the owner's race rule. The sensors-only E5 car beats the teacher by 53 s over 20 laps. It keeps nearly all of the racer's speed, but crashes on 4 laps in 10. Scored over 5 passes × 150 selection runs; laps are paired against the teacher (`runs/p47-e5-where.json`).

  | Driver | Finished per pass | Crashes per lap | Median lap | Lap vs teacher | 20-lap race |
  |---|---|---|---|---|---|
  | Base car | 127, 133, 135, 126, 131 | 0.131 | 30.7 s | −0.06 s | 633 s |
  | Teacher | 139, 136, 141, 127, 142 | 0.087 | 30.8 s | — | 628 s |
  | Re-tuned teacher | 136, 144, 142, 142, 144 | 0.056 | 30.5 s | −0.10 s | 618 s |
  | E4 students | — (mean 124) | 0.173 | 30.4 s | −0.49 s | 631 s |
  | RL racer (privileged) | 132, 136, 134, 130, 138 | 0.107 | 25.8 s | −4.92 s | 531 s |
  | **E5 students** | 97, 89, 87, 89, 99 | 0.385 | 26.1 s | −4.78 s | **575 s** |

  - **Speed carried over** almost whole: −4.78 s against the racer's −4.92 s.
  - **Reliability did not.** E5 finished 92 per pass against the racer's 134. Its 289 failures (5 passes):
    - 198 in corners (off the lane)
    - 48 elsewhere off the lane
    - 38 on landings
  - **Jumps:** E5 landed 94.3% of all jumps (racer 96.3%, teacher 97.5%). Doubles were *better* (98.8%; racer 94.8%), drops worse (87.2%; racer 95.5%), tables about the same (97.9%; racer 98.3%).
  - **Corner entry:** E5 enters corners at 6.12 m/s, faster than the racer it copies (5.77). E4's students did the same against their teacher (4.75 against 4.12).
  - Validation (60 runs, start 0 and others): 40/60 and 31/60, against E4's 53 and 49.
  - Owner's prediction: speed survives ("driving is more dependent on ability to react rather than plan"): **right**. "A little less reliable on the jumps": **partly**. It is less reliable, but by far more than a little, and mostly in corners rather than on jumps.
- **Explanation (owner):**
  1. "The sensor car doesn't know to brake in time because it can't see the corner coming. It's luck that it is still able to make corners, either by drastic maneuvers or because the teacher left some on the table. It also must learn to brake randomly after a long period of relative straight and acceleration. Or just to arbitrarily got the brakes sometimes."
  2. "The sensor driver can't see through the corner, so it doesn't know how sharp or long the corner is."
  3. "I like the idea of skipping the teacher, but we've always found that transfer learning from the teacher works better. Maybe a bigger network and more training would work? But yes having the teacher match the students knowledge send likely to help so that the student has clear reasons for actions."

### After E5 — Checking the owner's explanation against the traces (`python -m sdc.phase47.corners`)

Every sharp turn (|curvature| > 0.15 /m) each driver reached, from where.py's 0.1 s traces (5 passes × 150 selection runs). "Brake" means a command below −0.2.

| | Teacher | Base | E4 | RL racer | E5 |
|---|---|---|---|---|---|
| Turns reached | 4728 | 4618 | 4510 | 4633 | 3902 |
| Speed 8 m before (m/s) | 7.11 | 6.27 | 6.46 | 7.52 | 7.37 |
| Speed at turn start (m/s) | 4.13 | 4.62 | 4.78 | 5.79 | 6.16 |
| Slowest in turn (m/s) | 3.35 | 3.47 | 3.52 | 4.57 | 4.77 |
| Braking starts (m before turn) | 0.1 | 2.3 | 2.7 | 2.6 | 1.8 |
| Turns with no braking | 90% | 25% | 22% | 5% | 16% |
| Entry speed, mild turns (peak ≤ 0.3 /m) | 4.15 | 4.61 | 4.77 | 5.83 | 6.11 |
| Entry speed, sharp turns (peak > 0.3 /m) | 3.99 | 4.68 | 4.86 | 5.61 | 6.39 |
| Run ended in a mild / sharp turn | 0.0% / 0.0% | 0.6% / 1.3% | 1.1% / 0.5% | 0.5% / 0.2% | 4.9% / 4.4% |
| Largest steering in turn (median) | 0.44 | 0.60 | 0.62 | 0.30 | 0.46 |
| Braking with no sharp turn in the next 15 m | 0% | 7.6% | 7.0% | 2.5% | 7.7% |
| Braking with a sharp turn within 4 m | 97% | 87% | 87% | 96% | 90% |

- **"Doesn't know to brake in time":** supported. E5 starts braking later than the racer (1.8 m before the turn against 2.6 m), skips braking three times as often (16% of turns against 5%), and enters 0.4 m/s faster.
- **"Drastic maneuvers":** supported. E5 steers about 50% harder in turns (0.46 against 0.30).
- **"Brake randomly / arbitrarily":** supported, but small. 7.7% of E5's braking has no sharp turn in the next 15 m, against the racer's 2.5%. The base car and E4 do the same (7–8%), so every sensor car does it. Most braking is still near turns.
- **"Doesn't know how sharp the corner is":** supported for speed. Every driver that sees the track enters sharp turns slower than mild ones (racer −0.22 m/s, teacher −0.16). Every sensor car enters them *faster* (E5 +0.28, E4 +0.09, base +0.07), so they don't adjust to sharpness at all. But E5 doesn't crash more in sharp turns (4.4%) than in mild ones (4.9%): its corner crashes come from too much speed everywhere, not mainly in the sharp ones.
- **The racer's braking:** 96% of it happens with the turn already within 4 m, inside the sensors' range. It brakes late and hard, knowing what's coming.

### E6a — A teacher that sees only as far as the sensors

- **Question:** how much of the racer's speed comes from seeing the track ahead? A teacher that sees only what the student can would give the student "clear reasons for actions" (owner).
- **Setup:** the pilot's recipe (copy of the teacher, then PPO, crash cost 200, 9 h, `runs/p47-e6a`). The driver sees the track only 4 m ahead (`--set preview=4.0`): curvature at 0, 2 and 4 m, heights to 4 m, and the next jump only within 4 m. Beyond that the track reads as flat and straight. It keeps the true state and the physics.
- **Prediction (owner):** "a little slower and a little safer. It's only fast now because it doesn't know to prepare for corners (ie it's reckless)"
- **Result:** seeing 4 m instead of 30 m cost almost nothing. Training ran like the pilot's first run, eval for eval (2 passes each):

  | Steps | E6a (sees 4 m) | Pilot s0 (sees 30 m) |
  |---|---|---|
  | 0 (copy of the teacher) | 136.5 at 28.1 s | 132.5 at 28.1 s |
  | 3M | 126.0 at 27.1 s | 129.0 at 27.2 s |
  | 6M | 123.0 at 26.0 s | 124.5 at 26.0 s |
  | 9M | 114.0 at 25.2 s | 113.0 at 25.0 s |

  - 5 passes, 6M checkpoint: 124.0 finished per pass (124, 123, 121, 126, 126) at 25.87 s, race **541.7 s**. The best full-sight racer: 134 at 25.82 s, race 531.3 s. Same speed, 10 more crashes in 1,000 laps, 10 s slower over 20 laps.
  - Training was stopped after the 9M eval: like the full-sight runs, it was drifting toward speed and losing finishes.
- **Next:** E6, copy E6a onto sensors (below).

### E6 — Copy the 4 m racer onto sensors

- **Setup:** as E5, with E6a's 6M checkpoint as the teacher (`bash sdc/phase47/e6_runs.sh`; `bc_loop --teacher-racer runs/p47-e6a/ckpt/6029312.pt --teacher-preview 4.0`), then `where e6`.
- **Prediction (owner):** not given before the result came in.
- **Result:** worse than E5. A teacher that sees only what the sensors see did not make it easier to copy.

  | Car | Finished per pass | Crashes per lap | Median lap | Race |
  |---|---|---|---|---|
  | Teacher (hand-coded) | 137 | 0.087 | 30.78 s | 627.7 s |
  | E5 (copies the 30 m racer) | 92.2 | 0.385 | 26.06 s | 575.1 s |
  | E6 (copies the 4 m racer) | 78.8 (77, 83, 73, 81, 80) | 0.475 | 26.35 s | 593.5 s |

  - Failures (5 passes): corners off the lane 251 (E5 198), other off the lane 54 (48), landings 50 (38).
  - Students at the end of training (60 runs): E6 29 and 34 finished; E5 40 and 31.
  - Still beats the teacher's race by 34 s, but E5 remains the best sensor car.
- **Explanation (owner),** asked why copying loses crashes but hardly any speed: "Is there something in the setup? Like what you do now impacts how likely you are to crash a few moves ahead? I still haven't determined if we should be working towards a clean racing line that plans ahead or a scrappy racer that is good at reacting. I think we've tried both and neither has helped. Maybe we found the happy medium? I find that hard to believe."

### E7 — Train the sensor car itself, with a coach that sees the whole track

- **Question:** most of the loss is in the copying (racers crash on 11–17% of laps, their students on 39–48%). Can RL on the student's own driving win it back?
- **Setup:** `python -m sdc.phase47.e7 --out runs/p47-e7` (9 h).
  - Actor: E5's seed-0 student (GRU, sensors only), trained by PPO on 64-step sequences from its own memory.
  - Critic: a separate network on the racer's privileged inputs, started from the racer's critic and warmed for 1M steps before the actor changes. It is used only in training.
  - Reward as the racer (progress, crash 200, finish 50). Student env (truggy, expo 0.4), E2's train loops. Scored every 3M steps on the 150 selection runs (2 passes); best checkpoint then scored over 5 passes.
- **Prediction (owner):** "Crash more but go faster. Won't beat e5."
- **Result:** stopped on the old car, before its first score, when the owner switched to the full-size truggy (next section). Rerun there as E7 below.

## The full-size truggy (`SDC_REAL=truggy2`; `docs/phases/air-control.md`, `docs/phases/truggy-size.md`)

The owner saw too little air control in renders, and a chassis riding about 4 cm too high. Fixes: wheel spin inertia that couples to the body in the air (`wheels`), no rollover end while airborne (`groundroll`), and a full-size 1/8 truggy body, wheels, springs and motor (`size8`). Owner: "A, go with the full-size truggy." Everything after this section runs on it.

- **Teacher retune** (`python -m sdc.phase47.air_teacher`): the old gains still work best; the double-jump speed goes from 7.4 to 7.8 m/s.
- **RL racer** (`runs/p48-racer`, 9 h, crash price 200), 2-pass race estimates: 585 s at start, 553 at 9M, 538 at 15M, 560 at 18M, 535 at the end (19.7M, chosen).
- **Sensor cars** (`runs/p48-e5-s0/s1`): the E5 recipe copying the chosen racer.

Race over 5 noisy passes of the 150 selection runs (`python -m sdc.phase47.where p48 ...`, `runs/p48-race.json`):

| Driver | Finished | Crash rate | Median lap | Race |
|---|---|---|---|---|
| Teacher | 672/750 | 10.4% | 28.41 s | 582.8 s |
| RL racer (privileged) | 531/750 | 29.2% | 24.96 s | 540.1 s |
| Sensor cars (E5 recipe) | 335/750 | 55.3% | 25.48 s | 587.1 s |
| E7 (RL on the sensor car, below) | 362/750 | 51.7% | 24.56 s | **563.6 s** |

The sensor cars lose to the teacher by 4.3 s. They lap only 0.5 s slower than the racer but crash almost twice as often (55% against 29%). On the old car the gap was 39–48% against 11–17%.

### E7 on the full-size truggy (`sdc/phase47/p48_runs.sh e7`)

Same setup as E7 above: actor `runs/p48-e5-s0`, critic from the chosen racer, 9 h.

- 2-pass race estimates: 600 s at start, 601 at 3M, 588 at 6M, 591 at 9M, 579 at 12M, 571 at 15M, 568 at 18M, 561 at 21.1M (chosen; `runs/p48-e7`).
- **Result:** over 5 noisy passes, 362/750 finished (crash rate 51.7%), median lap 24.56 s, **race 563.6 s**: 19.2 s ahead of the teacher (582.8 s) and 23.5 s ahead of the E5-recipe cars (587.1 s). **A sensors-only car beats the teacher.**
- It wins on pace: it laps 3.85 s faster than the teacher and as fast as the RL racer (24.96 s), but still crashes on half its laps (teacher 10%, racer 29%).
- **Caveat: grip.** Each run draws its own grip (gate range, friction 0.55–1.25), so the 563.6 s averages over grip. Split by grip third (same formula), E7 wins at mid and high grip but loses badly at low grip:

  | Grip (friction) | Teacher | RL racer | E7 |
  |---|---|---|---|
  | 0.55–0.79 | 593 s (crash 18%) | 565 s (38%) | 620 s (80%) |
  | 0.79–0.96 | 582 s (9%) | 531 s (30%) | 552 s (43%) |
  | 0.96–1.25 | 574 s (4%) | 521 s (20%) | 525 s (32%) |

  The replay session's full 20-lap races (one grip for the whole race) agree: at grip 0.58–0.70, E7 crashed 38–65 times per race, the teacher 0–14. The formula also counts at most one crash per lap; in full races E7 sometimes crashed 3 times in one lap.
- Weights on the `car-weights` branch: `runs/p48-e7` (and `runs/p48-e5-s0/s1`). Run with `SDC_REAL=truggy2`.

### Owner's answers after E7 (2026-11-28)

- "it's being less safe because crashes don't cost much time. If it can crash on half the laps and still beat the teacher, maybe 7 seconds isn't long enough for the corner marshall."
- "I'm up for trying the gate after we address the traction issue. We could tweak all day but it appears we finally succeeded in using RL to improve the driving."
- "Probably win on average is sufficient, but we should think more about of there's a way to adapt to the conditions."
- "is the car still estimating traction? Or does it just drive for some average condition. It might not be responding to grip because it doesn't sense it at all"

What the code says about grip:
- **Sensor car (E5, E7 actor):** no grip input. It gets the IMU, gyro, front and rear wheel speeds, rays and its last action. Grip could only be inferred from slip (wheel speed against what the IMU says the car is doing), through the GRU's memory. Nothing in training asks for that.
- **RL racer and E7's critic:** see the true friction (`priv_obs` ends with friction, mass, motor). So the racer can drive faster on high grip and slower on low grip, and the student copies the result without the cause.
- **Teacher:** doesn't know grip either (`teacher.py`: "A_LAT is one fixed number, not the car's true grip"). It survives low grip because its corner budget (3.5 m/s²) is cautious for every grip.

### E7b — E7 with a grip head (option B), against a control (owner, 2026-11-28: "We already tried C and it didn't help. A seems similar, so let's try B.")

- **Physics change first (owner: "any ground contact from the chassis give an immediate stop. That's not realistic - momentum means it will slide"):** the chassis box caught the heightfield's prism walls and had tyre grip (1.0), so a slam stopped the car from 7 m/s in 40 ms. New switch `skid` (in `truggy2`): the box collides through three rounded capsules with plastic-on-dirt friction 0.4 (scaled with the episode's grip). A 5 m/s slam now keeps about 3 m/s and slides on. All earlier full-size scores were on the old chassis (`runs/old-chassis/`).
- **Setup:** two E7 runs from `runs/p48-e5-s0`, 12 h, 2 workers each, new chassis. `runs/p48-e7b`: `grip_coef=1.0`, a head on the actor's memory predicts the episode's true grip and its squared error joins the loss. `runs/p48-e7c`: control, the same head trained on a detached memory (a probe: does the memory already know grip?).
- **Prediction (owner):** "Intuitively, grip sensing is important and will help a lot. If E7b doesn't win over the control, I think it means we are still missing something. So I hope it does win, but I feel like we've tried similar enough things in the past that I'm not convinced it'll help."
- **Teacher on the new chassis** (5 passes): 671/750 finished, median lap 27.50 s, **race 564.7 s** (was 582.8 s on the old chassis): the new bar.
- **Result at 3M steps (2 noisy passes):**

| Run | Finished /150 | Lap | Race estimate | Grip error (MSE) |
|---|---|---|---|---|
| Both at step 0 | 59.5 / 56.5 | 24.22 / 24.54 s | ~569 s | — |
| E7b (grip head trained) | 34.0 | 24.95 s | ~608 s | 0.040 |
| E7c (control, probe only) | 53.0 | 24.30 s | ~577 s | 0.147 (still falling) |
| E7c at 6M | 58.5 | 23.46 s | ~555 s | 0.052 |
| E7c at 9M | 65.5 | 24.08 s | ~560 s | 0.034 (below the 0.041 average guess) |
| E7c at 12M | 72.5 | 23.72 s | ~547 s | 0.025 |

Owner, on how a driver senses grip: "I get grip info throughout. Moreso at the start and less later. But I know how the car should handle from previous driving and pretty quickly realize when it fits that and when it doesn't."

Correction (owner caught it): the truggy is 4WD, not rear-drive. One motor drives all four wheels through limited-slip diffs (`car.py`: `drive`, `lsd`), so front and rear wheel speeds give almost no slip contrast.

Owner, on testing grip: "I do kind of goose the throttle early. So I'll start with a slower lap but add some throttle kicks to see how it responds while still leaving room to recover. Later in the race I tune that understanding based on how it slides when driven at the limit and on feedback from going too hard and crashing."

4WD check (`truggy2`, full throttle from rest, flat ground): the one `motor` actuator puts the same torque on all four wheels (0.91 N·m each at 0.1 s, 0.48 at 1.2 s). At 1.2 s the car does 5.9 m/s while the wheels turn at 8.1–8.8 m/s: full throttle spins all four. Simplification: the motor gives each wheel equal torque whatever the others do. In a real open diff a wheel in the air takes almost no torque and its partner loses drive too; here the grounded wheels keep theirs (closer to a heavily oiled diff, as racing truggies run).

Correction after research ([truggy diffs](../research/truggy-diffs.md)): equal torque to every wheel, with motor speed = mean wheel speed, is exactly three ideal open diffs, so the claim above was wrong. In a real car a lifted wheel starves the others only through the motor: back-EMF (modelled) and rotor inertia (missing). Stock 1/8 truggy oils are about 10k front, 10k centre, 5k rear (Tekno 20k/20k/10k, Associated 10k/10k/5k). Estimated wheel-referred damping: axle diffs about 0.002 N·m·s/rad (nearly open; our 0.002/0.001 match), centre about 0.04 (ours 0.03), stiffer because it sits behind the 4.4:1 ring and pinion. New opt-in switch `rotor`: the motor's rotor as a body about the long axis, 14:1 to the mean wheel speed (1.5e-3 kg·m² at the wheels, replacing `heavy`'s per-wheel drivetrain armature), centre damping 0.04. Check: the ratio holds at 14.00; same acceleration (5.86 m/s at 1.2 s against 5.85); the wheels spin up more slowly off the line (4.4 against 5.6 m/s at 0.2 s). Not in `truggy2` yet, so running experiments stay comparable.

Owner, on the test method: "I prefer the throttle test of you think it could work. Earlier we measured acceleration, but when I do this test the throttle is just meant to make the wheels slide but my feedback comes from how the car responds along with how easy it was to make them slide (because I have a reference for how hard it should be). Maybe that give us a method - drive the car on a few known surfaces (or roughly known) as part of training and build that expectation into memories. Or just simulate that from knowing torque and friction coefficients"

Owner, on surfaces: "grip requires a grip map since it isn't uniform through the track. I'm not sure we ever fully settled that". In the Phase 4+ jump sim, grip is one number per run (`dr="gate"`: friction 0.55–1.25); Phase 3.5's dirt patches were not carried over.

Straight-line tests on `truggy2` (flat, one run per grip). Brake: full brake from 7 m/s. Throttle: full throttle for 0.3 s from 3 m/s; wheelspin = wheel speed − car speed at the end.

| Grip | Brake decel | Throttle accel | Wheelspin after kick |
|---|---|---|---|
| 0.55 | 4.3 m/s² | 4.0 m/s² | 3.9 m/s |
| 0.75 | 6.0 | 6.1 | 1.2 |
| 0.90 | 7.0 | 6.6 | 0.5 |
| 1.05 | 7.1 | 6.8 | 0.2 |
| 1.25 | 7.2 | 6.9 | 0.2 |

Both tests read grip up to about 1.0, then saturate: the brake (capped at 0.65 of motor torque) and the motor can't break the tyres loose any more. Wheelspin is the clearest reading (20× from 0.55 to 0.9), the owner's "how easy it was to make them slide".

  Guessing the average grip every time gives an MSE of 0.041 (the variance of grip drawn evenly from 0.55–1.25). E7b reached 0.040, so its memory learned no grip at all; only the head's bias moved. Making the memory carry that target cost driving: finishes fell from 59.5 to 34. E7b was stopped at 3M to give E7c the CPU. E7c's probe is still above the average-guess level, so it shows no grip in the memory either.

**E7c, 5-pass score** (`where p48 p48e7c`, the 15M checkpoint, picked by its 2-pass race estimate of 533 s; 750 runs):

| Driver | Finished /750 | Crash rate | Median lap | Race time |
|---|---|---|---|---|
| Teacher | 671 | 10.5% | 27.50 s | 564.7 s |
| **E7c** | 390 | 48.0% | 23.78 s | **542.8 s** |

E7c beats the teacher: the first sensor car to do it on `truggy2`. It is 3.7 s a lap faster and crashes about half the time.

By grip (run friction; low ≤ 0.78, high > 1.02):

| Grip | Runs | Teacher crash / race | E7c crash / race |
|---|---|---|---|
| Low | 245 | 19% / 577.1 s | 74% / 587.7 s |
| Mid | 320 | 8% / 561.3 s | 39% / 532.6 s |
| High | 185 | 4% / 553.1 s | 30% / 507.2 s |

It wins on mid and high grip and loses on low grip, where it crashes three times in four: it doesn't slow down enough when grip is low.

**Worn-track bar** (`truggy3`, teacher, 5 passes): 607/750 finished, 19.1% crashes, 27.64 s lap, **579.5 s**, against 564.7 s on `truggy2`. The worn track costs the teacher mostly in crashes (low grip 31%, mid 16%, high 8%).

Replay session, 20-lap races at nominal physics: E7c's clean laps are 3–4 s faster than the teacher's, but it leaves the lane at the same few corners about once every 2–3 laps (loop 10001: 12 crashes, 10003: 10, 10002: 2; the teacher had none).

Owner, on what tells them to back off before crashing on a slick day: "Other drivers saying "wow it's slick out there". Observations (e.g. the track looks smooth and hard pack or has gravel/mud balls on the surface). A slow practice lap. Or maybe an accidentally fast one where I crash but it doesn't count for anything"

Owner's pick: "Practice lap, free, with memory carried into the race. But we've tried that before. What makes it successful now? Let's also keep the other two on deck - they seem like reasonable hints" (the other two: a noisy track report from other drivers, and a rough look at the surface).

Owner, on practice laps and notes: "I'd even be fine with 10 practice laps if that helps. Racers never hit a track cold. And we make mental notes like "hit the big table a little outside because the lip is better there". We've tried similar memory before, but this only requires jump count, not an actual map."

**Prediction (owner, before the practice-lap test):** "I think it should help. If it hurts high grip then we need to train better to learn the difference"

### E7p — Practice laps with a notebook (`sdc/phase47/practice.py`, `e7.py --set practice=3`)

- **Setup:** each training run is 1–3 practice laps, then the race lap, on the same loop with the same physics. Memory carries through.
  - **Practice laps are free:** progress reward only. A crash restarts the next lap.
  - **An input flags practice.**
  - **Scripted kicks:** every practice lap opens with a 0.5 s full-throttle launch from rest. On straights at 2–8 m/s, 0.3 s kicks follow at least 2 s apart. Kick steps are left out of the policy loss.
  - **Notebook inputs, from the car's own sensors:** mean launch wheelspin (motor-speed rise minus the integrated accelerometer), median kick wheelspin, kick count. They persist into the race lap.
  - **Starting point:** E7c (actor and trained coach). New input weights start at zero.
  - 16 h on 2 workers. Evaluated with 2 practice laps.
- **Calibration** (E7c driving, 40 train loops): launch wheelspin is 6.5 m/s at grip < 0.75, 4.9 at 0.75–0.9, 3.5 at 0.9–1.05 and 3.4 above (correlation with grip −0.77). Mid-lap kicks are noisy (−0.31): the car is rarely slow on a straight, and slopes fool the accelerometer.
- 2-pass race estimates (2 practice laps): 538 s at start, 535 at 3M, 533 at 6M, 532 at 9M, 539 at 12M, 536 at 15M, 528 at 18M, 524 at 21.1M, 536 at 24M, 536 at 28M (end). In training the grip probe's error fell from 0.59 to 0.015.
- **Result, 21.1M checkpoint, 5 passes, 2 practice laps:** 453/750 finished (crash 39.6%), lap 23.56 s, **race 526.6 s**: 16 s ahead of E7c and 38 s ahead of the teacher. Practice laps crash 56% of the time (they are free).

  | Grip | E7c crash / race | E7p crash / race |
  |---|---|---|
  | Low (≤ 0.78) | 74% / 587.7 s | 71% / 580.4 s |
  | Mid | 39% / 532.6 s | 30% / 512.4 s |
  | High (> 1.02) | 30% / 507.2 s | 15% / 485.8 s |

  Not the predicted pattern: low grip barely moved; the gain is at mid and high grip. E7p also trained 16 h more than E7c, so part of the gain may be training, not practice. The grip probe reads grip well, so the car knows it is slick but doesn't drive differently enough.
- **Owner, on what to change first on a slick track:** "Probably throttle first, then speed in corners. Typically a slick track just means to be light on the throttle, especially in corners"
- **Prediction (owner, before measuring where E7p crashes):** "That seems easy to learn so I think the car is doing it right and it isn't enough. We should quantify where crashes are happening and maybe watch the car race a bit. I wouldn't be surprised if it's having a hard time recovering from jumps or something else where it relies on being able to correct rather than drive smoothly."
- **18M checkpoint, 5 passes, 2 practice laps:** 461/750 finished (crash 38.5%), lap 23.54 s, **race 524.7 s** (low grip 66% / 569.0 s, mid 29% / 512.5 s, high 18% / 491.0 s). The best E7p car. With 10 practice laps (21M) it scores 531.2 s against 526.6 s with 2: it trained on 1–3, and 2 already fill the notebook.
- **Where it crashes** (`python -m sdc.phase47.practice where` → `runs/p48-where-p48e7p.pkl`, 18M, 2 practice laps; failures per 100 race laps):

  | Place | Teacher low / all | E7c low / all | E7p low / all |
  |---|---|---|---|
  | In the air or < 1 s after touchdown | 0.4 / 1.2 | 8.2 / 5.8 | 8.2 / 6.4 |
  | 1–3 s after touchdown | 9.0 / 5.5 | 31.8 / 15.3 | 34.3 / 14.9 |
  | Corner | 5.7 / 1.9 | 28.2 / 22.9 | 18.4 / 12.3 |
  | Other | 4.1 / 2.0 | 5.3 / 3.9 | 8.2 / 6.0 |
  | **Total** | 19.2 / 10.5 | 73.5 / 48.0 | 69.0 / 39.6 |

  E7p's gain over E7c is corners (22.9 → 12.3); landings didn't move. On low grip, 20% of E7p's landings end in a crash within 3 s (teacher 3%).
- **What those after-landing crashes are** (low grip, medians): not the teacher's kind. The teacher's are spins on a straight (yaw 96° at the end, 1.9 s after touchdown). E7p's come 2.5 s and 16 m after touchdown, with the car only 14° off the lane direction, at 8.8 m/s, and 93% have a sharp turn (median 0.26 /m) just ahead: it lands, keeps accelerating (throttle 0.66 vs the teacher's 0.51 after touchdown) and runs wide at the next corner. It takes off 0.8 m/s faster than the teacher and lands 0.3 m off centre (teacher 0.1).
- **Owner, on a slick jump that lands into a tight corner:** "Land and brake right away, lighter on throttle. Generally I let off throttle rather then brake. This is a scenario where I'd brake"
- **What the cars do there** (touchdowns with a turn sharper than 0.2 /m within 20 m; throttle per 0.25 s after touchdown):
  - E7p drives the same on low and high grip: throttle 0.77–0.81 for the first second, braking starts about 1.5 s after touchdown, speed peaks at 8.3–8.4 m/s. Crashes 27% of these on low grip, 3% on high.
  - The teacher is lighter (peak throttle 0.65 low / 0.79 high), peaks at 7.1 m/s, and brakes at about the same time. Crashes 3% low, 1% high.
  - So E7p reads grip (the probe) but its landing-to-corner driving doesn't use it.
- **Why it might not have learned:** training draws grip from 0.7–1.1 (`real.RANGES["train"]`); the test draws 0.55–1.25. Grip below 0.7, a third of the low-grip test runs, never happens in training, and a slick landing into a tight corner is rare.
- **Owner's pick:** "Go with 1" (train with low grip drawn more often, over a drill or a braking reward). **Prediction (owner):** "I think it learns to brake after landing"
- **E7s** (`runs/p48-e7s`, `e7.py --set slick=1 --set start=runs/p48-e7p/ckpt/18087936.pt`): E7p's 18M car continued on `real.RANGES["slick"]`: the train range, but half the runs draw grip from 0.55–0.8 (56% of runs at ≤ 0.78, against 33% in the test). Starts from the 18M actor with E7p's final coach and grip probe. 12 h, 2 workers.
- **E7q** (`runs/p48-e7q`): the control. The same start and length on the usual train range, so extra training alone can be told apart from more slick runs.
- 2-pass race estimates (E7s / E7q): start 531 / 529, 3M 531 / 534, 6M 531 / 534, 9M **519** / 534, 12M 526 / 527, 15M 529 / 527, 18M 527 / 538, end (20.9M / 21.1M) 525 / 532. E7s stayed at 87–99 finished from 6M on; E7q swung 75–90.
- 5-pass scores (2 practice laps), crash rate and race time by grip:

| Car | Finished | Lap | Race | Low grip | Mid | High |
|---|---|---|---|---|---|---|
| E7p 18M (start) | 461/750 | 23.54 s | 524.7 s | 66% / 569.0 s | 29% / 512.5 s | 18% / 491.0 s |
| E7s 9M | 466/750 | 23.56 s | 524.2 s | 67% / 572.5 s | 27% / 511.3 s | 18% / 488.8 s |
| E7s end (20.9M) | 417/750 | 23.56 s | 533.4 s | 74% / 586.8 s | 32% / 516.2 s | 27% / 502.2 s |
| E7q end (21.1M) | 422/750 | 23.48 s | 530.8 s | 71% / 580.6 s | 35% / 519.0 s | 23% / 491.0 s |

- **Result:** drawing low grip more often did not cut low-grip crashes. The best E7s checkpoint is the start car again (524.2 vs 524.7 s, within noise); 12 more hours made both runs worse on every grip, E7s slightly more than the control.
- **Did it learn to brake after landing?** No. On low-grip landings into a tight corner, E7s 9M uses E7p's throttle (0.75–0.80 for the first second, braking from about 1.5 s, speed peak 8.2 m/s), the same as on high grip. Those landings crash 22% (E7p 27%, teacher 3%). Crashes per 100 low-grip laps after landing (1–3 s): teacher 9.0, E7p 34.3, E7s 32.2.
- **Low grip in the viewer** (replay session, PR #98): grip chip, damp track, landing-to-crash replays. Low-grip races (grip 0.60): loop 10001 E7c 797.0 s, 43 crashes (25 within 4 s of a landing), teacher 592.1 s, 11 (8); loop 10002 E7c 767.8 s, 32 (10), teacher 718.8 s, 16 (12).
- **Owner, after watching:** "It's definitely happening in the corners and has nothing to do with landing. It's the same observation - the cast only turns when it says oh shoot I missed that corner. But on low grip it can't make up in time. Also sometimes it gets squirrelly in the straight and doesn't let off the throttle to recover. That's the case where the training you described could help. The teacher knows when it's on low grip and adjusts to it, right? But does it tell the cars that's why it adjusted? Does the car get that connection to say oh I'm going slower because it's slick?"
- **Does the teacher know the grip?** No. `LoopExpert` (`sdc/phase46/teacher.py`) uses one fixed cornering limit (`A_LAT`) for every grip and is cautious everywhere; it reacts to slides through traction control and yaw-rate damping. The RL coach and the critic see friction; the student never gets told why, only a side task (the grip probe) asks its memory to guess grip.
- **Owner:** "Earlier we talked about the late corner issue. I think you suggested giving the teacher a racing line or teaching skills then layering on racing. We're still chasing grip, but maybe we should return to those ideas first?"
- **Prediction (owner, before the drills):** "I think it can learn to do both drills but it won't transfer that to the track."
- Throttle in sharp turns barely changes with grip for any driver (E7p 0.22 low / 0.21 high; speed 6.6 / 6.8 m/s; teacher 4.6–4.7 m/s at every grip).

### Two layers, step 1: the lower layer on the drill pad (`runs/p49-lower`, `SDC_REAL=truggy3`)

- **Pad** (`sdc/phase47/drillpad.py`): flat loops with the race loops' 3 m lane, random sizes per seed, half driven the other way. Dog bone: two 18–30 m straights, each end a short kink out then a 3.3–5 m turn back round. Four cone: a 22–32 m straightaway, a 3.2–3.8 m hairpin, an S-bend, a short straight and a wider turn back onto the straightaway.
- **Lower layer** (`sdc/phase47/lower.py`): the sensors-only car's inputs plus two orders, target speed and target path curvature. GRU memory as the students; nothing tells it the grip. Car: truggy3 without the worn surface (rotor and centre diff in). Grip from the training range.
- **Orders on the pad:** curvature = the curve 0.15 s ahead plus a pull back to the lane centre; speed = a plan from a cornering budget (2–5.5 m/s²), braking (2–4.5 m/s²) and top speed (6–10 m/s) drawn per drill, some beyond the grip.
- **Reward:** 0.1 − 0.03 × speed error² − 0.3 × yaw-rate error² per step; a crash −10 and the drill ends.
- **Learning:** copy FollowOrders (the teacher's speed loop and curve feed-forward, tracking the yaw rate, no lane feedback) for 3M steps (DAgger), then PPO with a critic that sees the true state and grip. 12 h, 3 workers × 64 cars.
- **Scores:** a drill exam (20 fixed pads, gate range) and a track test (the 150 selection runs on truggy3, the teacher's orders, the teacher's air control in the air).
- **FollowOrders itself:** exam 0 crashes, speed error 1.37 m/s, yaw-rate error 0.38 rad/s. Track test 114/150 finished, lap 27.88 s, race 591.2 s (teacher 579.5 s).

| Steps | Drill crashes | Speed err (m/s) | Yaw-rate err (rad/s) | Track finished | Lap (s) | Race (s) |
|---|---|---|---|---|---|---|
| FollowOrders | 0 | 1.37 | 0.38 | 114/150 | 27.88 | 591.2 |
| 3.0M (after copying) | 0 | 1.69 | 0.42 | 140/150 | 33.35 | 676.3 |
| 6.1M (RL) | 0 | 1.44 | 0.18 | 132/150 | 28.94 | 595.6 |
| 9.1M (RL) | 0 | 1.41 | 0.16 | 119/150 | 28.02 | 589.3 |
| 12.2M (RL) | 0 | 1.41 | 0.14 | 121/150 | 28.54 | 597.9 |
| 15.2M (RL) | 0 | 1.41 | 0.14 | 126/150 | 28.55 | 593.4 |

Stopped at 15.2M (owner: "Agreed, you can stop now"): both tests flat since 12M. The owner's prediction held: it learned both drills (no exam crashes, low grip included; yaw-rate tracking 0.38 → 0.14 rad/s) but on the track, on the teacher's orders, it races 589–598 s, no better than the controller it copied.

### Two layers, step 2: the upper layer gives the orders (`runs/p49-upper`, `sdc/phase47/upper.py`, `SDC_REAL=truggy3`)

- **Upper:** sensors only, its own GRU memory. On the ground it outputs the orders (turn k* within ±0.45/m, speed v* 0–12 m/s) to the frozen lower layer (15.2M). In the air, which the pad never had, it outputs steering and throttle itself.
- **Reward:** as E7: progress, −200 for a crash, +50 for a finished lap.
- **Learning:** copy the teacher's orders and air control for 3M steps (DAgger), then PPO with a privileged critic. 12 h, 3 workers × 64 cars, E2's 181 training loops.
- **Score:** the 150 selection runs every 3M steps. Reference, the teacher's orders through the same wiring: 124/150, lap 28.65 s, race 597.3 s (teacher 579.5 s).

Owner, on what to look for first as a sign of a racing line: "Earlier turn in seems more direct and reliable". Measure: the shift that best lines steering up with the track's curvature at the car (teacher 0.1 s early, E7 0.1 s late), for the upper layer against the teacher's-orders reference.

First try (`runs/p49-upper-a`) failed in the copy: with the copy driving more of the cars, finished laps fell from 75% (340k steps) to 0% (1.7M) and the copy error rose (0.016 → 0.23); it had settled on a steady left turn (mean turn-order error +0.47 of full scale, even with the teacher driving). Likely cause: the actor's and the new critic's gradients were clipped together, and the critic's (a crash is −200) took nearly all of the norm. Restarted with them clipped apart. Each worker now keeps its own third of the training loops: a worn track takes 0.45 s to build and only 64 are cached, so cycling all 181 rebuilt one on every reset (145 → 366 steps/s).

Restart, copy phase: at 1.7M steps (the copy driving every car) 24% of laps finished, copy error 0.078 and flattening; no collapse. With the teacher driving, the copy's orders are close (turn error 0.14 of full scale); with the copy driving, 0.51: it drifts and can't recover.

### Owner: a skill curriculum, maybe three layers (2026-11-30)

"It sounds like this proves the process could work, but it also sounds like we don't get a good driver out of it. I'm curious about the drills. The dog bone and four cone tracks are good test beds for putting skills together, but I think we need to start with training very basic and very specific skills with the goal being just to learn the controls. Start plain simple then build up.  Things like straight line acceleration, braking, constant circle, s curves, slide recovery, intentional slides, jumps , control in the air, corner entry, hitting the apex, bad position recovery, etc. Build a full repertoire of driving skills. Practice each one until it's perfect under varying conditions. Each skill gets its own goal that it trains against. Then some step to teach it how to put the skills together (perhaps our dog bone and four cone tracks with jumps added). That all together builds the lower layer. Maybe it's even three layers - low to figure out controls at all, mid to align controls to specific scenarios (like listed above), high to race our track? What do you think?"

Owner, on what the layers are for: "Here's the thing, if we teach these basic controls separately, training the track should be quicker so we can iterate faster and start from a stable set of car controls. Is that right? Also, the goal here is to eliminate the teacher teaching it a bad line. Having all these skills built in means we have flexibility - either eliminate the teacher on the track or lower it's influence. Right?"

On pass marks: ""Perfect" is probably an over statement. But there are too many tests for me to define criteria. You decide." And: "We're trying to teach the car to drive separately from the track. Once it knows how to drive, we can let it learn the best way to take the track. ... We're trying to fix the problem that the trainer favors the center line, which means the student reacts late to corners and never learned to race (how I can beat it driving myself). Solution: use the trainer to teach skills and how to drive. Then apply those skills with RL to figure out a track."

**Notes: the idea, as it has run through this phase.**

- **The problem (2026-11-28):** the teacher holds the centre line, so its copies turn late ("oh crap I'd better turn") and never learn a racing line. The owner, driving, beats it by entering wide, turning early and hitting the apex.
- **The idea (2026-11-28):** the teacher teaches car control through skills and drills; RL learns how to apply them on the track. What is fixed is how to work the controls; what varies is how to use them in each situation.
- **Owner's prediction (2026-11-28):** a better way to teach, but the first try won't work well; the handoff between skills and racing will need tweaking.
- **Step 1 (`p49-lower`):** the drill layer follows speed and turn orders: no drill crashes, low grip included. On the track with the teacher's orders it races 589–598 s, no better than the teacher's plan allows. The owner predicted "it can learn to do both drills but it won't transfer that to the track."
- **Step 2 (`p49-upper`, stopped):** the upper layer copied the teacher's orders before RL. That brings the centre line back in, which is what this is meant to remove. Stopped at the owner's message above. The pieces stay for reuse: the frozen lower under an order-giving top, and the per-worker loop split.
- **Plan (2026-11-30):**
  - **Skills:** a repertoire of skills, simple first, each with its own drill, goal and pass mark, under varying grip and physics, taught by a scripted teacher on that skill and polished by RL.
  - **Combining:** dog bone and four cone, with jumps, to put the skills together.
  - **The track:** RL with the teacher removed, or its weight small.
  - **Possibly three layers:** controls, skills for situations, racing.

**Draft skill plan (2026-11-30, for the owner's review).** Each skill: a drill, a scripted teacher for that skill only (it may see the true state), a goal it is scored on, a pass mark (share of 40 exam reps inside the target, grip and physics across the gate range).

| Layer | Skill | Order / goal | Pass mark |
|---|---|---|---|
| Controls | straight-line speed | reach and hold v* | within 0.3 m/s, 95% |
| Controls | braking to a mark | stop or slow to v* by a cone | within 0.5 m of the cone, 95% |
| Controls | constant circle | radius R at v* | within 0.3 m, 95% |
| Controls | S-curves | follow changing turn orders | yaw-rate error under 0.2 rad/s, no crashes |
| Controls | intentional slide | hold slip angle β* (new order) | within 5°, 90% |
| Controls | slide recovery | start sliding, straighten out | straight within 1 s, in lane, 95% |
| Controls | jumps | take off at v*, land straight | landed within 15° yaw, 95% |
| Controls | air control | pitch at landing θ* (new order) | within 10°, 90% |
| Situations | corner entry | start wide, turn in early | exit speed vs the teacher's, in lane |
| Situations | hitting the apex | inside edge at the apex | within 0.4 m of the apex, 90% |
| Situations | bad-position recovery | start off line or crooked | back in lane, no crash, 95% |
| Combine | dog bone, four cone, + jumps | lap time | no crashes, 95% |
| Race | the track | race time, RL only | beat the teacher's 579.5 s |

Speed, braking, circle and S-curves are mostly the drill layer already (p49-lower): they get their own exams first. New work starts with the slide and air orders.

Owner: "Let's try learning them racing but keep a note that we can move them to skills if they are weak. Also, there might be more skill to flesh out your lists. Things like slide recovery. Not just starting in a bad position, but include dynamics and ask for a recovery"

- **Situation skills** (corner entry, apex, bad-position recovery): learned by the racing layer on the drills and the track, not as their own layer. **Note:** move them into skills if the racer is weak at them.
- **Recovery skills, with the trouble made mid-drive** (not just a bad start):
  - Grip and slides:
    - power oversteer: too much throttle in a turn;
    - lift-off oversteer: lifting mid-corner;
    - understeer push: the front washes out, so lift and unwind;
    - a low-grip patch mid-corner;
    - a fishtail that builds (tank-slapper).
  - Knocks and bumps:
    - a sideways shove at speed, as from a car or a rut;
    - a bump that unsettles it mid-corner;
    - a wheel lifting (near roll-over).
  - Landings:
    - landing crooked, or with yaw rate;
    - landing nose-high or nose-low;
    - landing on low grip.

  In each drill the car is driving to orders when the trouble is applied: a shove or yaw kick on the chassis, a grip drop for a stretch, a bump. It is scored on getting back to its orders, how long that takes, and staying in the lane.

### Skill exams, baseline (`sdc/phase47/skills.py`, `runs/p49-skills-*.json`)

40 reps per skill at gate-range grip and physics; low grip = friction ≤ 0.78. Pass marks are in the module docstring. A recovery passes when the car is back under control within 1 s of the trouble ending: slip under 6°, pointing within 15° of the track, within 1 m of the centre line, held 0.3 s.

| Skill | FollowOrders pass | low grip | Drill layer (15.2M) pass | low grip |
|---|---|---|---|---|
| speed | 98% | 93% | 75% | 73% |
| brake | 95% | 100% | 15% | 0% |
| circle | 100% | 100% | 100% | 100% |
| scurve | 15% | 46% | 100% | 100% |
| shove | 100% | 100% | 98% | 93% |
| yawkick | 95% | 93% | 82% | 73% |
| fishtail | 92% | 100% | 82% | 67% |
| patch | 90% | 71% | 88% | 64% |
| push | 95% | 93% | 100% | 100% |
| power | 52% | 0% | 40% | 7% |
| lift | 100% | 100% | 100% | 100% |
| roll | 98% | 93% | 100% | 100% |

The drill layer fails:
- **Braking to a cone:** it rarely stops; the drill orders never went below about 2 m/s.
- **Power oversteer:** low grip especially.
- **Yaw kick and fishtail:** on low grip.
- **Holding speed:** 75%; it sits about 0.2 m/s off.

FollowOrders fails S-curves (it lags the turn orders) and power oversteer. Not examined yet, no order for them: intentional slides, jumps, air control.

### Skill training (`runs/p49-skills`, `SDC_REAL=truggy3`)

The drill layer trained on the skills by PPO, starting from its 16.2M checkpoint, with no copy phase. Half of the episodes are on skill pads and half on drill pads, and half of all episodes get a mid-drive trouble. Throttle-override steps are left out of the policy loss. 10 h. Exam pass rates (40 reps):

| Skill | 0 | 3.0M | 6.1M |
|---|---|---|---|
| speed | 75% | 85% | 88% |
| brake | 10% | 80% | 98% |
| circle | 100% | 100% | 100% |
| scurve | 100% | 100% | 100% |
| shove | 98% | 95% | 95% |
| yawkick | 85% | 85% | 88% |
| fishtail | 78% | 72% | 72% |
| patch | 85% | 90% | 92% |
| push | 100% | 100% | 100% |
| power | 42% | 48% | 48% |
| lift | 100% | 100% | 100% |
| roll | 100% | 100% | 100% |

Drill exam unchanged at 3.0M and 6.1M: no crashes, error 0.14.

Owner, on what they do in a power slide on corner exit: "Lift a little bit keep some throttle (maybe 50%) and mostly counter steer, both at the same time"

The power trouble held the throttle full for 0.4 s, so the car could not lift until the slide was large. Changed: the slide starts already under way (rear wheels spun to 2-3x ground speed, a 1.8-2.8 rad/s yaw push into the turn), the throttle is held full for only 0.16 s, and a pass also needs 60% of the starting speed kept at recovery. New power exam (40 reps): FollowOrders 95% (low grip 86%), drill layer 15.2M 72% (21%), skills 6.1M 78% (36%).

Stopped at 6.1M and restarted from there with the new power trouble: `runs/p49-skills2` (seed 2, 10 h).

| Skill | 0 | 3.0M |
|---|---|---|
| speed | 88% | 80% |
| brake | 98% | 98% |
| circle | 100% | 100% |
| scurve | 100% | 100% |
| shove | 95% | 98% |
| yawkick | 85% | 88% |
| fishtail | 75% | 78% |
| patch | 92% | 90% |
| push | 100% | 98% |
| power (new) | 80% | 85% |
| lift | 100% | 100% |
| roll | 98% | 100% |

Drill exam unchanged: no crashes, error 0.14. With 40 reps, one rep is 2.5%; changes under about 10% are noise.

6.1M: speed 90%, brake 98%, shove 92%, yawkick 82%, fishtail 80%, power 80%, the rest 92-100%. Recoveries flat since the restart.

Failures at 6.1M (40 reps each), net against the scripted follower (FollowOrders) on the same reps:

| Skill | Net fails | on low grip | crashes | Follower fails | crashes |
|---|---|---|---|---|---|
| power | 8 | 8 | 5 | 2 | 0 |
| fishtail | 8 | 5 | 7 | 3 | 1 |
| yawkick | 7 | 4 | 6 | 2 | 2 |

The net loses these mostly by leaving the lane, mostly on low grip, where the follower holds on. Low-grip recoveries are rare in training (half of reps get a trouble, one of eight kinds, about a third on low grip), so PPO sees few of them.

Change (`coach`): on recovery steps only (from a trouble's start to 1.5 s after it ends), a copy loss toward the follower's action, weight 1.0, alongside PPO. The trainer teaches the skill; the track is not involved. Restarted from skills2 at 6.1M: `runs/p49-skills3` (seed 3, 10 h). Copy error on recovery steps 0.069, then 0.051.

skills3 at 3.0M (40 reps): speed 95%, brake 92%, yawkick 88%, fishtail 82%, power 80%, the rest 90-100%; drill exam no crashes. Training crash rate 1.7% → 0.7%, copy error 0.036.

The 40-rep exam can't see a few points, so the three recoveries again with 120 reps (pass / crash / low-grip pass; reps 100-119 share pad shapes with training):

| Skill | skills2 6.1M (before coach) | skills3 3.0M |
|---|---|---|
| power | 76% / 11% / 38% | 76% / 17% / 38% |
| fishtail | 90% / 9% / 80% | 92% / 7% / 86% |
| yawkick | 84% / 12% / 64% | 87% / 8% / 68% |

What the cars do in a power slide on low grip (14 reps each of the 40; t from the end of the forced full throttle; mean throttle, mean |slip|):

| t | Follower throttle | slip | Net (skills3 3.0M) throttle | slip |
|---|---|---|---|---|
| 0.00 s | −0.11 | 15° | −0.65 | 16° |
| +0.10 s | −0.32 | 16° | −0.22 | 20° |
| +0.20 s | −0.25 | 12° | +0.04 | 23° |
| +0.40 s | +0.06 | 8° | +0.18 | 24° |
| +0.70 s | +0.26 | 5° | +0.26 | 27° |

Passed: follower 12 of 14, net 6 of 14. The net snaps off the throttle hard, then is back on it by 0.2 s while the slide is still growing; the follower eases off to light braking for 0.3 s and returns to throttle as the slip falls. Neither keeps the owner's ~50% throttle.

skills3 at 6.1M (40 reps): power 90%, fishtail 80%, yawkick 88%, speed 98%, brake 90%, the rest 92-100%; drill exam no crashes; copy error 0.028. With 120 reps: power 80% / 16% crash / 47% low grip, fishtail 92% / 6% / 86%, yawkick 87% / 7% / 68%. Power slide on low grip: 10 of 14 passed; the throttle trace is unchanged (−0.66, −0.24, +0.04, +0.20, +0.25) but slip peaks at 22° at 0.2-0.4 s and falls to 20° by 0.7 s (it grew to 27° at 3.0M): the gain so far is in the steering, not the throttle.

skills3 at 9.1M: 120 reps power 78% / 18% crash / 42% low grip, fishtail 97% / 2% / 93%, yawkick 92% / 8% / 80%, brake 92% / 0% / 93%; drill exam no crashes; copy error 0.019. Power-slide throttle trace unchanged (−0.70, −0.28, +0.06, +0.21, +0.26; slip 25° at 0.7 s, 8 of 14 low-grip passed). The coach fixed fishtail and yaw kick; power slides on low grip are about 1 in 50 reps, too few.

Stopped at 9.1M. `runs/p49-skills4` (seed 4, 8 h) from there: power troubles 3x as likely (`trouble_w=power:3`), coach weight 2.0.

skills4 at 3.0M (120 reps): power 82% / 15% crash / 51% low grip, fishtail 96% / 3% / 93%, yawkick 91% / 7% / 77%; drill exam no crashes.

Why the power-slide throttle never changed:
- **Wheel speeds lie at the handover.** At the end of the forced throttle all four wheels read about 7.4 m/s against a true 4.7 m/s (the centre diff shares the spin), so the net brakes hard (−0.65) on a false over-speed. They agree again by 0.2 s. The follower reads the true speed.
- **But that is not what fails.** A follower that may only use the wheel speeds (the lower axle's average as its speed; its traction control then never acts) still passes 92% / 0% crash / 87% low grip with 120 reps. The task can be done from the sensors.
- **The steering is what differs** (low grip, steering toward the turn, + into it, − counter-steer):

| t | Follower steer | throttle | slip | Net (skills4 3.0M) steer | throttle | slip |
|---|---|---|---|---|---|---|
| −0.02 s | −0.86 | +1.00 | 14° | −0.74 | +1.00 | 15° |
| 0.00 s | −0.83 | −0.11 | 15° | −0.76 | −0.63 | 16° |
| +0.10 s | −0.36 | −0.32 | 16° | −0.72 | −0.26 | 19° |
| +0.20 s | −0.01 | −0.25 | 12° | −0.60 | +0.01 | 20° |
| +0.40 s | +0.27 | +0.06 | 8° | −0.44 | +0.17 | 19° |
| +0.70 s | +0.26 | +0.26 | 5° | −0.20 | +0.25 | 20° |

Both catch the slide with full opposite lock. The follower unwinds it within 0.2 s, as the yaw rate falls, and is turning into the corner again by 0.4 s. The net holds the counter-steer for most of a second, so the car runs wide and stays sideways.

Owner, on when to unwind the counter-steer: "I think it's rate of rotation. I typically have to be pretty quick to back off the counter steer. Honestly the way most of my cars have handled, once I get into a power slide I can let go of steering (I.e., straight) and corner using throttle. If I hit something or land poorly that causes a slide, something hard counter steer plus throttle pull me out of it. But you have to be really careful about the snap back because that's often worse than the initial slide. This really depends on the car, surface, and scenario. Probably best to do some wide experimentation and see what works best."

### Recovery styles (`sdc/phase47/styles.py`, `runs/p49-styles.json`)

Six scripted styles drive from a trouble's start to 1.5 s after it ends (FollowOrders otherwise); speed from the wheel speeds (the slower axle) for all, true slip allowed. 120 reps per cell: pass / crash / low-grip pass / snap-back (after settling under 6°, the slip passes 8° the other way).

| Style | power | fishtail | yawkick | shove |
|---|---|---|---|---|
| follow (yaw-rate unwind, gain 0.3) | 93 / 0 / 89 / 0 | 97 / 2 / 98 / 12 | 90 / 6 / 80 / 11 | 92 / 0 / 77 / 8 |
| fast (gain 0.6) | 95 / 0 / 93 / 0 | 91 / 6 / 95 / 18 | 88 / 5 / 75 / 20 | 96 / 0 / 89 / 2 |
| slow (gain 0.15) | 73 / 19 / 38 / 1 | 78 / 19 / 61 / 12 | 78 / 13 / 48 / 10 | 92 / 2 / 80 / 2 |
| straight (wheels straight, throttle 0.5, until slip < 6°) | 58 / 23 / 13 / 0 | 72 / 6 / 45 / 25 | 71 / 26 / 39 / 5 | 98 / 0 / 93 / 2 |
| hard (full opposite lock + throttle 0.5 until the extra rotation stops) | 91 / 0 / 87 / 2 | 91 / 7 / 91 / 16 | 91 / 6 / 80 / 19 | 92 / 0 / 77 / 8 |
| lift (follow's steering, throttle 0) | 92 / 1 / 87 / 0 | 100 / 0 / 100 / 2 | 99 / 0 / 98 / 6 | 96 / 0 / 89 / 0 |

- Unwinding slowly fails, as the owner said ("pretty quick to back off").
- Wheels straight on throttle fails here, except after a shove. The exam asks for the car back near the centre line within 1 s, which a throttle-steered slide may not meet; it may still be a racing tool.
- Hard counter-steer works about as well as the yaw-rate unwind, with more snap-back.
- A full lift with a quick yaw-rate unwind is best on three of four, with the least snap-back. This runs against the owner's experience ("Lift a little bit keep some throttle"), and the lift-off trouble passes 100% for every driver: the sim may under-model lift-off oversteer.

skills4 at 6.1M (resumed at 3.9M after a container restart): 40 reps all skills 88-100% (power 92%, fishtail 100%, yawkick 92%, brake 88%); drill exam no crashes. 120 reps: power 86% / 12% crash / 62% low grip, fishtail 100% / 0% / 100%, yawkick 92% / 8% / 80%, shove 96% / 2% / 89%. Power on low grip: 38% (skills3 9.1M) → 51% (skills4 3.0M) → 62%.

Owner, on lifting mid-corner on loose dirt and keeping a slide: "It can but not too much. I don't doubt your results that letting off throttle ends the slide. My comment was more about if you can control it in a corner it can pay off to keep the slide. But on these cars that stable slide around a corner might be a really small window, in which case recover then continue is a good policy"

Taken: mild lift-off oversteer in the sim is plausible. Recovering (lift, quick unwind) is the controls layer's skill; holding a slide through a corner is a racing choice, for the intentional-slide order and the racing layer. The coach changes to the lift style.

Stopped skills4 at 6.9M. `runs/p49-skills5` (seed 5, 8 h) from there: as skills4, plus `coach_lift=1` (the coach's throttle is 0 on recovery steps).

Owner, on setting the state directly: "do you need to create these scenarios with car controls like you've described or can you just place a car at a specified position and velocity vector and then let the student take over? I suppose the car leverages history in its training. But it should learn how to handle these scenarios regardless of how it got there. Any ideas to incorporate that better?"

Ideas offered: teleport mid-drive into a random state; a state sweep over slip, yaw rate, speed, wheel spin, offset and heading; more practice where it fails.

Owner, on teleporting mid-drive: "Would #1 result in the car thinking normal plain driving could result in suddenly being wildly out of control? I'm not saying that these things come out of the blue, they often result from pushing too hard to being in a bad position (sometimes due to other cars that you need to navigate). Couple that with bumps and small random variance. I don't want to lead you astray here. You only need to include this if you think it's a good idea"

Decision: no mid-drive teleport. The run-up to a slide (getting loose, pushing too hard) is information the car should learn to read, and a slide out of nowhere teaches it that history means nothing and that calm driving is risky. Swept states, if used, start an episode (empty memory, as every episode starts). Slides from pushing too hard come from the racing layer's own RL, on a track with bumps and grip noise.

### Worn-track racer (`runs/p49-racer`, `SDC_REAL=truggy3`)

The RL racer retrained on `truggy3`. Its privileged inputs gain the groove's grip under each tyre, the offset from the race line at 0–20 m ahead, and the track state. 16 h on 2 workers, running alongside E7p.

- 2-pass race estimates: 584 s after copying the teacher, 555 at 3M, 540 at 6M, 528 at 9M, 523 at 12M, 524 at 15M, **512 at 15.8M** (end: 119/150 finished, lap 24.14 s), against the teacher's 579.5 s bar on the worn track. The end checkpoint is the coach for the `truggy3` sensor cars.

### Owner on racing lines (2026-11-28)

"Watching the replay I see two behaviors that mean I could race better than this car. First, it seems to aim for the center line. Sometimes it makes big corrections to get there. I think that's what the teacher does and it makes sense because it maximizes buffer of track space. But a human driver would aim for more of a racing line - enter corners wide, turn early, hit the apex, etc. Rarely do I actually aim for the the center line. I almost always want to be near an edge. Perhaps related, I see the car turning late instead of early. Like it's well into the corner and goes oh crap I'd better turn! My hope was that the teacher would teach it to get around the track and use its controls. And then RL would get it finding these tricks for how to really race. I don't think we've gotten there. Although I did say that it finally looks more like racing. I think that's because there are corners where I see it slide and counter steer. And it appears to be attacking the track a little more."

Measured on the old-chassis traces (first 300 runs each; lane is 3 m wide; "inside" = offset toward the corner's centre where |curvature| > 0.1/m; steering lag = the shift that best lines steering up with the track's curvature at the car):

| Driver | Mean distance from centre line | Inside offset in corners | Steering vs curvature |
|---|---|---|---|
| Teacher | 0.07 m | −0.03 m | 0.1 s early |
| RL racer | 0.39 m | −0.02 m | on time |
| E7 | 0.35 m | −0.09 m | 0.1 s late |

The teacher holds the centre line. RL moves off it, but not into a racing line: no inside bias in corners (slightly outside). E7 turns 0.1 s after the curve starts.

Owner, on how far ahead they look: "I think I setup for the next corner immediately after leaving the previous one. But sensors can't see well for a long distance. 6m might be all we can hope for"

Owner, on surfaces (2026-11-28): "On a real track, grip is mostly uniform apart from two things - areas that are bumpy and areas where cars have either made the dirt smooth or loose. We added some bumps already, but maybe need more right surface through out to be realistic? And we don't model track wear. Any ideas to add that? Or is it too complex and we should just cheat with a little grip noise rate than a map"

Ideas offered: a per-tyre grip field (groove +10% on the common line, loose −15% off it and outside corners; each tyre's grip is already set every step for `slide`), braking bumps before corners and after landings, track wear over laps (later). Owner, on where the groove comes from: "The RL racer's line, since it's actually faster and where cars will race. But the ideal racing line plus some noise would work, too."

**Prediction (owner, before the surface change):** "Grooves will add bumps for both cars, but they should interfere more with the RL car. However, traction should help the RL car more. I think the net effect will benefit the RL car. And I think that's true to reality - the track can work against you if you get off line." Go-ahead given, with an independent realism review first. Plan: [surface-plan.md](surface-plan.md).

### Owner: drills for car control, RL for racing (2026-11-28)

"While that's running I have a wild idea that I'm curious about.  we've talked about changing the teacher to follow a good racing line but I'm wondering if we're thinking about that wrong and we should be leveraging the teacher to generally train the car how to drive but using reinforcement learning to train it how to race on a track.  maybe that means the teacher is doing certain skills and drills or something like that and the RL learner is applying that basic driving capability to the track. What do you think, is there a way to apply some scheme like that so the what fixed is teaching at the controls of the car but what's variable is teaching it how to apply those the situation it finds itself in. Is there a steam like that that might work and might even do better than having the teacher sit on the actual track?"

Scheme offered: two layers. A lower layer learns car control on drills over a range of known grips, taking orders like target speed and turn rate. An upper layer learns to race the track with RL by giving those orders, plus small direct corrections so it can still ask for a slide. First test: the lower layer alone, driven by the pure-pursuit teacher's targets.

Owner's drills: "given an open area, I would typically use a wishbone course to test out a new car. So there's some acceleration and braking in the straights, and then tight corners, short tight corners, and a little bit more of sustained corners along the wishbone. That gives a feel for all of the control. My alternate track is just 4 cones in a straight line, where you do a straightaway on one side of the cones, and then wrap the end, weave back through the next cone, and then past the next 2 before turning around again into the straightaway. Same thing, you get some longer corners and some tighter corners with a back and forth in there, and a straightaway as well. And you have plenty of space on the outside corners of the straightaway to feel the grip and cornering ability. The entrance to it, you're going slower and can feel kind of a slide while you're under throttle entering the straightaway. And the back end of the straight, you're braking and can feel cornering coming down from a high speed."

Go-ahead: run it after the current queue, on whichever car and setup gives the best read for the cost. Chosen: `truggy2` (the drill pad is cheap; earlier setups lack the 4WD, skid and grip range; the bars are on `truggy2`).

Owner's correction: "It's probably called a dog bone rather than a wishbone, but I think you understood anyway."

**Prediction (owner, before the two-layer test):** "My prediction is that this is a better way to teach it, but our first attempt won't be so successful. I think we're going to need some tweaking because of the handoff between skills and racing. And so the RL learner might not pick up enough off the bat. This seems like we're asking a lot from it, and every time we've done that, we lose driving capability. So my prediction is the first pass will not work very well, but we'll get some ideas to make it better, and this will be the way forward."

#### skills5 at 3M: the lift coach broke plain driving

| Skill | skills4 3M | skills5 3M |
|---|---|---|
| speed | 95% | 2.5% |
| brake | 88% | 0% |
| power | 88% | 80% |
| fishtail / yaw kick / shove | 90 / 93 / 95% | 100 / 98 / 100% |

The net held speeds about 15% under the order. It stopped short of the cone. Cause: the coach asked for throttle 0 for the whole 1.5 s after the trouble, when the car already looks like it is driving normally. The net cannot tell those steps from plain driving, so it learned to lift everywhere.

Fix: the coach lifts only while the slip is over 6°. skills5 was stopped, and **p49-skills6** (seed 6, 8 h) starts again from skills4 at 6.88M with the fixed coach.

Owner, 2026-12-01, on lifting only during the slide: "No, that makes sense to only cut during the slide"

#### skills6 at 3M (lift coach only while sliding)

40-rep eval: speed 92.5%, brake 85%, so plain driving is back. scurve fell to 77.5%.

120 reps, pass / low-grip pass:

| Skill | skills4 6.1M | skills6 3M |
|---|---|---|
| power | 86 / 62% | 85 / 62% |
| fishtail | — | 98 / 96% |
| yaw kick | 92 / 80% | 92 / 80% |
| shove | — | 97 / 91% |
| scurve | — | 83 / 97% |

No gain on power yet; it is level with skills4.

#### skills6 at 6.1M

40-rep eval: speed 95%, brake 82.5%, scurve 82.5%, power 92.5%.

120 reps, pass / low-grip pass:

| Skill | skills6 3M | skills6 6.1M |
|---|---|---|
| power | 85 / 62% | 82 / 56% |
| fishtail | 98 / 96% | 98 / 96% |
| yaw kick | 92 / 80% | 92 / 80% |
| shove | 97 / 91% | 97 / 91% |
| scurve | 83 / 97% | 83 / 97% |

Power steering trace on low grip (40 reps, 14 low grip). Steer is in the direction of the turn; negative is counter-steer.

| t after trouble | follower steer | net steer | follower slip | net slip |
|---|---|---|---|---|
| 0.0 s | −0.83 | −0.78 | 15° | 16° |
| 0.1 s | −0.36 | −0.65 | 16° | 19° |
| 0.2 s | −0.01 | −0.47 | 12° | 17° |
| 0.4 s | +0.27 | −0.36 | 8° | 16° |
| 0.7 s | +0.26 | −0.04 | 5° | 14° |

The net still holds counter-steer for about 0.5 s longer than the follower, the same fault as skills3. The lift coach did not change it. The container restarted at 6.14M; training resumed.

Owner, 2026-12-01, on what tells them to come off the counter-steer: "There is some amount of sound and the amount of debris kicked up that help, but mostly it's just the angle of the car vs the direction of travel."

#### Can the net see the slip? (probe on skills6 6.1M)

Ridge regression from the net's state to the true slip angle, on power reps (80 reps; 60 train, 20 test; steps from the trouble to 1 s after it):

| Input | signed slip R² | rmse | \|slip\| R² | \|slip\| rmse |
|---|---|---|---|---|
| GRU memory | 0.89 | 5.2° | 0.21 | 5.5° |
| this step's sensors | 0.86 | 5.9° | 0.27 | 5.3° |
| both | 0.90 | 4.8° | 0.55 | 4.2° |

The \|slip\| column comes from an earlier 40-rep run on absolute values, so it is a rougher measure.

The net knows which way it is sliding but only roughly how far: about 5° off, when the unwind decision lies between 15° and 6°. The scripted follower does not read the slip, though. It tracks yaw rate against the path, which the gyro gives directly, and its wheel-speed-only version passed 92.5%. So the sensors suffice for that strategy. The fault is more likely training than sensing.

Test: **p49-skills7** (seed 7, 6 h) starts from skills6 at 6.64M with the coach on power recoveries weighted 4× (coach_power=4).

#### skills7 at 3M (coach 4× on power recoveries)

40-rep eval: speed 92.5%, brake 77.5%, scurve 85%, power 92.5%, other recoveries 92–100%.

120-rep power: 84% / 58% low grip, no better than skills6 (82 / 56%).

Low-grip steering trace: −0.62 at 0.1 s, −0.39 at 0.2 s, −0.35 at 0.4 s, −0.07 at 0.7 s. That is nearly the same as skills6. A 4× coach did not pull the unwind earlier. The copy error on recovery steps stays high (bc_mse 0.043 weighted). The follower's steering is a simple function of what the net senses (curve feed-forward minus 0.3 × (gyro − speed × curvature)), yet the net does not fit it on these steps.

#### Can the net fit the coach? (offline, skills7 3M)

The net drove 48 power reps; the coach's action was recorded on every step. A copy was fine-tuned on the coach loss alone, recovery steps only, 36 reps train and 12 held out:

| | steer mse | throttle mse |
|---|---|---|
| start | 0.0063 | 0.028 |
| after 8 epochs | 0.0039 | 0.015 |

Steering already matches the coach on the net's own states (rms 0.08). The net's long counter-steer is what the coach itself asks for once the slip has grown. The gap is in the throttle (rms 0.17 at the start, and it fits slowly). The coach's throttle uses the true speed. After a power slide the wheel speeds read far above it (7.4 against 4.7 m/s), so the sensors cannot tell the net what the coach's throttle will be. The honest follower, with speed from the wheels, passed power 92.5% (87% low grip).

Change: **p49-skills8** (seed 8, 6 h) starts from skills7 with coach_honest=1. The coach reads its speed from the wheel speeds, so its action is a function of what the net senses. Other settings as skills7.

#### skills8 at 3M (honest coach)

40-rep eval: speed 95%, brake 77.5%, scurve 77.5%, power 92.5%, other recoveries 92–100%.

120-rep power: 85% / 60% low grip. No change.

| Run (all at 3M unless noted) | power pass / low grip |
|---|---|
| skills4 6.1M (coach) | 86 / 62% |
| skills6 (lift only while sliding) | 85 / 62% |
| skills7 (coach 4× on power) | 84 / 58% |
| skills8 (honest coach) | 85 / 60% |
| honest follower (scripted) | 92.5 / 87% |

Power on low grip has sat at about 60% through four coach changes.

Owner, 2026-12-01, on the power plateau: "We tried estimating speed in the past from history of the current spatial sensors. I think it worked but didn't help. I'm ok with trying 1 and maybe add that estimator as a 1.5 if it isn't enough."

Decision: accept power recovery at about 85% (60% low grip) and move on to the next skills. If power slides cost crashes once racing, add the speed estimator from history of the spatial sensors (1.5).

Owner, 2026-12-01, on the pitch at landing: "Depends if you're on the down slope or past it, but generally you want to match whatever angle ground you're landing on. Maybe a separate step, but we should add yaw control too. If you take off at an angle, you can often straighten out in the air with steering and throttle/brake. Typically you do some amount of both"

#### Can the car turn itself in the air? (sim check)

The car was lifted 1.2 m with its wheels spinning at 8 m/s. One action was held for 0.4 s, and the table gives the change over that time. Positive yaw is to the left. Scratch script airyaw.py.

| Action | yaw | pitch | roll |
|---|---|---|---|
| coast | +0.5° | +26° | −3° |
| steer left | −1° | +27° | +8° |
| steer right | +2° | +27° | −14° |
| throttle | +4° | −22° | −6° |
| brake | 0° | +55° | −1° |
| left + throttle | −11° | −18° | +21° |
| left + brake | 0° | +55° | 0° |

Pitch control is strong: throttle drops the nose and brake lifts it. Steering alone mostly rolls the car. Steering with throttle gives some yaw, about 11° in 0.4 s, with a lot of roll. Steering with the brake does nothing, because the wheels stop. The coast pitch drift (+26°) likely comes from the test setup, where the wheels were spun up instantly.

Owner, 2026-12-01, on yaw in the air: "Not much yaw, maybe 10-20 deg on a big jump. 2:1 sounds about right"

So the sim's air yaw (about 11° in 0.4 s, with about 2° of roll per degree of yaw) matches the owner's car. Air control plan: one air order with a pitch target first (match the landing ground's slope). A yaw target (line up with the direction of travel, up to 10-20°) comes as a second step.

### Air control: the pitch order

- **Order θ\*:** the pitch to land at, given only while airborne (0 on the ground). For now it is the slope where the ballistic arc meets the ground (the owner's "match whatever angle ground you're landing on"). Later the racing layer gives it. The lower net takes a third order input. Older nets load with a zero column for it (`lo.load_net`), so they act exactly as before on the ground.
- **Jump pad:** an oval (straights 32-40 m) with one jump on each straight, the race loops' kinds (double, table, drop) and sizes. The speed order is each jump's design speed from 6 m before the kicker.
- **Exam `air`:** one lap, two jumps. A pass needs every landing (0.16 s or more in the air) within 10° of the ground's slope at touchdown, and no crash.
- **Air coach (`lo.air_control`, FollowOrders in the air):** Phase 4.5's air control, with wheels straight and throttle u0 + kp(θ\* − pitch) − kd·pitch rate, where u0 is the throttle at takeoff. With the teacher's kp 6 and kd 0.5 it overshot. The car leaves a kicker about 30° nose up while already rotating nose down at about 2 rad/s, so the coach braked hard and the car landed up to 38° nose down. Gain sweep, 24 reps, FollowOrders:

| kp \ kd | 1 | 2 | 3 |
|---|---|---|---|
| 2 | 71% (err +3.5 ± 5.4°) | 25% | 13% |
| 4 | 88% (−1.4 ± 4.0°) | 67% | 21% |
| 6 | 83% (−3.3 ± 3.7°) | 88% (+2.4 ± 2.6°, all within 10°) | 75% |

Taken: kp 6, kd 2. On 40 reps it passes 92.5%, and its 3 failures are running off the lane after a good landing. The air coach teaches every airborne step (own 2). At touchdown the reward gets −10·(pitch − θ\*)².

**p49-air1** (seed 9, 8 h) starts from skills8 at 3.69M with the skills8 settings plus the jump pad. At step 0: air 0%, everything else as before.

#### air1 at 3M

40-rep eval: air 45% (0% at the start). The other skills held: speed 95%, brake 75%, scurve 85%, power 95%, the other recoveries 92–100%.

Air detail (40 reps): no crashes. 69% of landings are within 10°, error −4.2 ± 9.5° (nose low). The scripted coach scores +2.4 ± 2.6°.

Owner, 2026-12-02, on takeoff and landing: "Nothing on take off. Best to keep steady throttle. Also no rush to get to the right angle. It's generally pretty smooth in the air. I would say it's better to land nose up than nose down."

Read: the coach already holds the takeoff throttle as its reference, and kd 2 keeps it smooth. Nose-up is the safer miss. The coach lands +2.4° on average, but the net misses nose-low (−4.2°). Planned for the next restart: a landing penalty twice as heavy for nose-down errors.

Owner, 2026-12-02, on an uneven band for the air exam: "Uneven for the exam is a good idea"

Changed: a landing passes from 7° nose-down to 12° nose-up of the ground (`AIR_DOWN, AIR_UP`). Training: nose-down landing misses cost twice as much (`land_down=2`). Both take effect from the next restart; air1's own evals still use ±10°.

#### air1 at 6.1M

40-rep eval (old ±10° band): air 57.5%, the other skills as at 3M (speed 97.5%, brake 75%, scurve 82.5%, power 95%).

On the new band (−7° to +12°), 40 reps:

| | pass | crash | landing error | in band |
|---|---|---|---|---|
| net 6.1M | 57.5% | 2.5% | −0.8 ± 8.4° | 76% |
| coach | 92.5% | 7.5% | +2.4 ± 2.8° | 100% |

The bias is gone; the spread is the problem.

**p49-air2** (seed 10, 8 h) starts from air1 at 6.14M with nose-down misses costing 2× (`land_down=2`). It also gets 3× the jump pads (`pad_w=jump:3`, a new option), because air steps are a small share of practice.

#### air2 at 3M

40-rep eval: air 70% (new band). Other skills: speed 97.5%, brake 80%, scurve 75%, power 92.5%, other recoveries 92.5–100%.

Air detail: 5% crash, landing error +1.2 ± 6.9°, 85% of landings in band (air1 6.1M: −0.8 ± 8.4°, 76%).

#### air2 at 6.1M

40-rep eval: air 75%. Other skills: speed 95%, brake 77.5%, scurve 90%, power 92.5%, other recoveries 92.5–100%.

Air detail: no crashes, landing error +0.7 ± 7.8°, 85% of landings in band.

| Jump kind | landings | error | in band |
|---|---|---|---|
| double | 30 | −1.4 ± 9.8° | 83% |
| table | 24 | +3.0 ± 5.6° | 92% |
| drop | 26 | +0.6 ± 6.4° | 81% |

Can the net see its pitch error in the air? Ridge probe for pitch − θ\* on airborne steps (60 reps train, 20 test):

| Input | R² | rmse |
|---|---|---|
| GRU memory | 0.96 | 2.2° |
| this step's sensors | 0.97 | 1.8° |
| both | 0.98 | 1.7° |

The spread is 7.8°, the coach's 2.8°. The sensors give the pitch error to about 2°, so the spread is not a sensing limit. It is control, as with power. Air is still rising (45% → 57.5% → 70% → 75%), so air2 runs on.

#### air2 at 9.1M: why air stalls

40-rep eval: air 75% (new band). Landing error +1.9 ± 10.3°, 87% in band, 2.5% crash. Other skills unchanged.

**Net against the coach** on the net's own airborne steps (40 reps, 4715 steps): the throttle rms difference is 0.43 and the correlation 0.53. The net holds about 0.75 whatever the pitch:

| pitch − θ\* | net throttle | coach throttle |
|---|---|---|
| < −10° | 0.68 | 1.00 |
| −10 to −3° | 0.72 | 1.00 |
| −3 to +3° | 0.76 | 0.84 |
| +3 to +10° | 0.78 | 0.80 |
| > +10° | 0.73 | 0.55 |

**Offline fit** (as for power, on airborne steps): steering mse 0.024 → 0.002, throttle mse 0.161 → 0.147. The throttle does not fit.

**Which part is hidden?** Ridge regression from the net's inputs and memory:

| Part | R² | rmse |
|---|---|---|
| pitch − θ\* | 0.97 | 0.030 rad |
| pitch rate | 0.98 | 0.059 rad/s |
| takeoff throttle u0 | 0.67 | 0.048 |
| coach throttle before clipping | 0.91 | 0.23 |
| coach throttle as clipped | 0.44 | 0.31 |

Every part is visible. The coach's gains (6 on pitch, 2 on rate) multiply the small sensing errors into about ±0.23 of throttle, and the coach sits at the clip much of the time. To the net, the coach's throttle is noisy, and it learns the average. The owner: "no rush to get to the right angle. It's generally pretty smooth in the air". Next: a gentler coach, swept on the new band.

#### A coach the net can copy

Gentler coaches on the new band (FollowOrders, 40 reps):

| kp, kd | pass | crash | landing error | in band |
|---|---|---|---|---|
| 2, 0.5 | 47.5% | 2.5% | −4.2 ± 7.2° | 72% |
| 2, 1 | 82.5% | 2.5% | +3.6 ± 6.0° | 90% |
| 3, 0.5 | 45% | 7.5% | −4.9 ± 5.6° | 72% |
| 3, 1 | 75% | 7.5% | +0.8 ± 4.7° | 91% |
| 4, 1 | 75% | 7.5% | −1.1 ± 4.0° | 88% |
| 6, 2 | 92.5% | 7.5% | +2.4 ± 2.8° | 100% |

Gentle is worse. The kick off the lip needs a firm answer.

Sensed coach: the same law on the car's own attitude-filter pitch (obs 76) and gyro (obs 4):

| kp, kd | pass | crash | landing error | in band |
|---|---|---|---|---|
| 6, 2 | 90% | 7.5% | +2.7 ± 3.4° | 99% |
| 4, 1 | 77.5% | 7.5% | −0.1 ± 3.9° | 93% |

The sensed coach is nearly as good as the true-state one, and its throttle is a function of what the net sees. With coach_honest=1 the coach now uses it in the air (`lo.sensed_pitch`).

**p49-air3** (seed 11, 8 h) starts from air2 at 9.83M, with the air2 settings and the sensed air coach.

#### air3 at 3M

40-rep eval: air 80%. Other skills: speed 95%, brake 70%, scurve 85%, power 92.5%, other recoveries 92.5–100%.

Air detail: 2.5% crash, landing error +2.4 ± 7.1°, 89% in band.

The net still does not copy the sensed coach's throttle in the air: correlation 0.50, rms 0.38. It holds 0.65-0.78 while the coach goes from 0.65 to 1.0. An offline fit on the sensed coach is running, to tell a coach that cannot be fitted from training that does not fit it.

#### Why the air throttle would not fit: the tanh

The offline fit on the sensed coach also fits slowly: held-out throttle mse 0.187 → 0.154. One jump, step by step (air3 3M, rep 3): the coach asks for +1.00 for most of the flight, because the nose is dropping fast and the rate term saturates it. The net gives 0.80-0.92 and lands −9° and −8°. The copy loss is taken after the actor's tanh. A target at the clip can only be reached at infinity, and the loss's pull fades as the net nears it. So the net stops short of full throttle exactly when the coach wants full throttle.

Fix: `coach_raw=1` takes the coach loss before the tanh, toward atanh of the coach's action clipped to ±0.95. This applies to every coached step, the recoveries included.

**p49-air4** (seed 12, 8 h) starts from air3 at 3.44M, with the air3 settings plus coach_raw=1.

#### air4 at 3M (coach loss before tanh)

40-rep eval: air 82.5%, power 95%. Others: speed 97.5%, brake 77.5%, scurve 80%, other recoveries 90–100%.

Air detail (40 reps): 2.5% crash, landing error +2.7 ± 8.8°, 92% in band. The net now follows the coach's air throttle better: rms 0.38 → 0.30, correlation 0.50 → 0.66.

**Power, 120 reps: 93% pass / 6% crash / 82% low grip.** Before: skills4 6.1M 86 / 62%, skills8 3M 85 / 60%. The same tanh fault held back the power recovery coaching. The coach's counter-steer and lift sit near the clip, and the net could not reach them.

#### air4 at 6.1M: air passes

40-rep eval: **air 90%** (the pass mark), power 95%, yaw kick 97.5%. Others: speed 95%, brake 72.5%, scurve 82.5%, other recoveries 90–100%.

Air detail (40 reps): no crashes, landing error +2.8 ± 7.2°, 94% in band, 87.5% low-grip pass.

120 reps:

| Skill | pass | crash | low-grip pass | before (skills8 3M) |
|---|---|---|---|---|
| power | 94% | 4% | 87% | 85 / 60% |
| yaw kick | 95% | 4% | 89% | 92 / 80% |

Power now equals the honest scripted follower (92.5 / 87%). The weak skill is now braking to a cone: 72.5%, against 98% at p49-skills 6.1M.

Brake detail (40 reps): no crashes. Stop errors have a median of 0.38 m. The 11 misses are mostly just over the 0.5 m mark (0.51–0.67 m), with three at 0.8–1.3 m. The braking is a little loose rather than broken.

Owner, 2026-12-02, on what to straighten to in the air: "Probably track but it could be either or somewhere in between"

Read: the yaw order ψ\* is a heading at landing, measured against the track there. The default is 0 (straight down the track). The racing layer may later give anything from the track direction to the direction of travel.

### Air control: yaw

**Can the car straighten itself in the air?** A scripted test (scratch script airyaw2.py): at the first airborne step the body is turned 10-20° about the vertical, with the velocity kept. The pitch coach drives, and steering in the air is ky·yaw + kr·yaw rate (yaw against the track). 20 reps, about 40 landings each:

| ky, kr | \|skew\| | \|yaw at landing\| | kept |
|---|---|---|---|
| 0 (wheels straight) | 15.0° | 13.7° | 0.99 |
| 4, 0.5 | 14.2° | 6.9° | 0.61 |
| 6, 0.5 | 14.7° | 6.8° | 0.52 |
| 8, 1.0 | 14.8° | 5.6° | 0.43 |
| 12, 1.0 | 14.8° | 6.3° | 0.44 |

The opposite steering sign makes it worse (19-28°). About 9° of the skew comes out, as the owner's "maybe 10-20 deg on a big jump". Taken: ky 8, kr 1. The air coach now steers in the air toward the track's heading, using the gyro's yaw axis (obs 5) for the rate.

- **Trouble `skew`:** at a takeoff on the jump pad, the body is turned 10-20° (velocity kept).
- **Exam `skew`:** at that landing, \|yaw against the track\| ≤ 10° (`AIR_YAW`), the pitch within the air band, and no crash.

FollowOrders, 40 reps:

| Coach | skew pass | air pass |
|---|---|---|
| with the yaw coach | 67.5% | 95% |
| wheels straight | 10% | 92.5% |

With the yaw coach, 85% of landings are within 10° of yaw. Some skews on small jumps cannot be undone in the time available.

**p49-air5** (seed 13, 8 h) starts from air4 at 6.64M with the yaw coach and skew troubles (trouble_w power:3, skew:6). Other settings as air4. At step 0: air 82.5%, skew 5%.

#### air5 at 3M, and the skew redone without a teleport

air5 at 3M: air 87.5%, skew 27.5% (yaw at landing: median 12.8°, 13% within 10°). scurve fell to 67.5%.

Probe: the net's inputs and memory give the yaw against the track in the air only to 3.7° (R² 0.93). At ky 8 that is about ±0.5 of steering noise, the same fault as the true-pitch coach. A sensed coach on a linear yaw readout from the obs (held-out rmse 5.3°) was worse: skew 27.5%, and air fell to 60%.

The deeper fault was in the trouble. It turned the body at takeoff by teleport, so the gyro never felt the turn. That breaks the earlier "no mid-drive teleport" decision. Redone: **skew is a yaw-rate kick on the kicker's face, about 0.1 s before the lip**, so the car takes off turned and still turning, and the gyro feels all of it. Kick size, FollowOrders, 40 reps:

| Kick (rad/s) | coach | skew pass | crash | yaw ≤ 10° | median yaw |
|---|---|---|---|---|---|
| 2-3.5 | yaw coach | 87.5% | 5% | 97% | 1.7° |
| 2-3.5 | wheels straight | 82.5% | 2.5% | 82% | 4.8° |
| 4-6 | yaw coach | 52.5% | 17.5% | 65% | 4.2° |
| 4-6 | wheels straight | 32.5% | 12.5% | 33% | 14.2° |
| 6-9 | yaw coach | 20% | 62.5% | 25% | 13.0° |
| 6-9 | wheels straight | 7.5% | 57.5% | 10% | 25.5° |

Taken: 4-6 rad/s (`SKEW_KICK`). Without steering, the car lands about 14° off, the owner's "10-20 deg on a big jump", and the yaw coach takes most of it out. The coach's 52.5% is the reference for this exam, not 90%.

air5 was stopped. **p49-air6** (seed 14, 8 h) starts from air4 at 6.64M with the new skew (the yaw coach steers on the true yaw). At step 0: air 82.5%, skew 47.5%.

#### air6 at 3M

40-rep eval: air 95%, skew 47.5%. Brake fell to 55% and scurve to 65%. Others: speed 97.5%, power 95%, other recoveries 87.5–100%.

Skew detail (40 reps): 20% crash, median landing yaw 9.0°, 53% within 10°, 0% low-grip pass. The coach's reference is 52.5% pass, 17.5% crash, median 4.2°.

Brake has slid from 98% (p49-skills 6.1M) to 75% and now 55%. With jump:3 the oval pad (speed and brake) is 1/6 of skill practice, where it was 1/3. A container restart stopped air6 at 3.19M. **p49-air7** (seed 15, 8 h) continues from there, with the oval and weave pads weighted back up: `pad_w=jump:3,oval:2,weave:2`.

#### air7 at 3M

40-rep eval: brake 70%, scurve 57.5%, air 95%, skew 45%, power 95%. Others 92.5–100%.

120-rep check on the noisy ones:

| Skill | Pass | Crash | Median score | Low-grip pass |
|---|---|---|---|---|
| brake | 70.8% | 0% | 0.36 | 72.7% |
| scurve | 65.8% | 0% | 0.17 | 72.2% |
| skew | 51.7% | 16.7% | 8.3° | 26.2% |

Brake is up from 55% (air6 at 3M), still well short of 98%. Skew matches the coach's 52.5% / 17.5% crash, though its median landing yaw (8.3°) is wider than the coach's 4.2°. Low-grip skew passes for the first time (26%, was 0%).

#### air7 at 6M

40-rep eval: brake 70%, scurve 52.5%, air 95%, skew 50%. Others 90–100%.

| Skill (120 reps) | 3M | 6M |
|---|---|---|
| brake | 70.8% | 71.7% |
| scurve | 65.8% | 54.2% |
| skew | 51.7% (16.7% crash) | 54.2% (15% crash, low grip 36%) |

Brake stopped climbing. The exam now records the signed stop error (stop − cone). Every brake miss is an overshoot (60 reps):

| Driver | Pass | Stop error p10 / p50 / p90 |
|---|---|---|
| FollowOrders (coach) | 93% | +0.11 / +0.18 / +0.36 m |
| air4 6.6M (air6 step 0) | 58% | +0.24 / +0.42 / +0.90 m |
| air7 6M | 72% | +0.20 / +0.41 / +0.88 m |

The slide happened during the air4 run, before the pad rebalance. Braking to a stop is learned by RL alone (the coach only steps in on trouble and in the air). The net now brakes late, while the coach stops a bit long but within 0.5 m.

Owner's choice (2026-12-04), from the options offered: coach the braking ("Coach braking"), over more RL-only oval practice or a reward change.

The coach on wheel speeds (as the net senses it) brakes as well as the true-speed one: 93% pass, stop error +0.12 / +0.20 / +0.38 m (60 reps). New option `coach_brake=1`: on the oval brake drill, steps where the order is below the speed (or a stop) are coached (own 2). air7 had run to 6.39M when a worker restart stopped it. **p49-air8** (seed 16, 8 h) continues from there with the same settings plus `coach_brake=1`.

#### air8 at 3M

40-rep eval: **brake 90%**, scurve 60%, air 95%, skew 42.5%. Others 90–100%.

| Skill (120 reps) | air7 6M | air8 3M |
|---|---|---|
| brake | 71.7% | **94.2%** (low grip 95.5%) |
| scurve | 54.2% | 69.2% |
| skew | 54.2% | 46.7% (15% crash) |

Brake stop error is now +0.10 / +0.20 / +0.42 m (p10 / p50 / p90), the coach's own spread. Coaching the stop fixed it.

The same fix will not work for S-curves: the wheel-speed coach passes only 10% there (yaw-rate error median 0.35 rad/s, 60 reps). The net reached 100% early by RL, so S-curve tracking is the net's own skill, and it is slipping as practice moves to the jump pad.

#### air8 at 6M

40-rep eval: brake 90%, scurve 65%, air 95%, skew 40%. Others 90–100%.

| Skill (120 reps) | air8 3M | air8 6M |
|---|---|---|
| brake | 94.2% | 95.0% (low grip 97.7%) |
| scurve | 69.2% | 71.7% |
| skew | 46.7% | 47.5% (17.5% crash, median yaw 8.1°) |

Brake holds. S-curves climb slowly, below 80%. **p49-air9** (seed 17, 8 h) continues from air8 at its last update with the weave pad doubled again: `pad_w=jump:3,oval:2,weave:4`.

#### air9 at 3M

40-rep eval: brake 87.5%, scurve 57.5%, air 87.5%, skew 47.5%. Others 90–100%.

| Skill (120 reps) | air8 6M | air9 3M |
|---|---|---|
| brake | 95.0% | 89.2% |
| scurve | 71.7% | 65.0% |
| air | — | 90.0% (5.8% crash) |

More weave practice did not help S-curves. The yaw-rate error spread is the same (p10 / p50 / p90: 0.13 / 0.17 / 0.28 rad/s at air8 6M, 0.14 / 0.18 / 0.29 at air9 3M). Failures grow with grip (120 reps by friction): 86% pass below 0.6, 70% at 0.6–0.9, 62% at 0.9–1.2, 29% above 1.2. On high grip the planner's speeds are higher and the bends come faster.

Owner on what limits a real truggy through an S-bend on high grip: "Depending how tight the s is, it's Probably my reaction time and precision. The car can go faster than I can. But the truggy is pretty heavy so I do expect momentum to become as issue at some point and it'll slide until it hits a bump and flips. Not really sure though; that's probably higher than realistic grip"

The race gate draws grip 0.55–1.25, so friction above 1.2 is the top edge of the range. The pass line (yaw-rate error RMS ≤ 0.2 rad/s) is the same at every speed, so it is stricter on high grip, where the planner's speeds and yaw rates are higher. By the owner's account the limit there is the driver's precision, which here is the net's.

Owner's choice (2026-12-04), from the options offered: "Move on, track S": keep S-curves as a watched skill and move to combining skills on drill pads with jumps, then the racing layer. On the S-curve pass line: "In reality I would allow down to something I could do, which the car might learn in race training"

The lower layer for what follows is air8 at 6.09M (brake 95%, scurve 72%, skew 47.5%, air 95% on 40 reps). air9 was stopped. The intentional-slide order (β*) from the skill plan is not done; it is noted here to come back to if the racer needs it.

### Combine: the racing layer on drill pads with jumps (`runs/p49-combine`, `sdc/phase47/upper.py --set pads=1`)

- **Pads:** the dog bone and four cone pads (`drillpad.py`) with jumps: one on each dog-bone straight, one on the four-cone straightaway, the race loops' kinds and sizes (`drillpad.add_jumps`, shared with the skill jump pad). Training on 2000 seeds (`TRAIN_JUMP`); the exam is 20 fixed pads × 3 starts, gate range, scored by the race formula (20 × median lap + 20 × crash rate × 7 s).
- **Upper (racing layer):** sensors only, its own GRU memory; on the ground it gives the speed and turn orders. In the air the lower layer flies itself on its θ* order (the ground's slope at the landing); the upper's output is ignored there.
- **Lower:** air8 at 6.09M, frozen.
- **Learning:** PPO from the start (no copy phase), reward as E7 (progress, crash −200, finish +50). The teacher fades: its ground orders as a copy loss beside PPO, weight 1 falling to 0 by 6M steps.

References on the 20 exam pads (60 runs):

| Driver | Finished | Median lap | Race |
|---|---|---|---|
| Teacher (truggy3, noisy as in the race gate) | 58 | 17.39 s | 352.5 s |
| Lower (air8 6M) on the teacher's orders | 59 | 17.34 s | 349.1 s |

The skill layer already matches the teacher on the teacher's own orders. The racing layer has to find better orders than the teacher's.

#### combine at 3M

Exam: 23/60 finished, median lap 18.6 s, race 458.3 s (teacher 352.5 s). Training laps finished went 0% (to 1.5M) → 15% (2.7M) → 32% (2.95M); the copy error on the teacher's orders fell 0.30 → 0.09. The teacher's weight is now 0.5.

#### combine at 6M (teacher faded out)

Exam: **51/60 finished, median lap 16.82 s** (teacher 17.39 s), race 357.4 s (teacher 352.5 s). The racing layer laps 0.57 s faster than the teacher but crashes 15% of runs (teacher 3%), which costs it the race. All 9 crashes are off the lane, most 12–17 s into the lap, at grip 0.56–1.23. Two four-cone pads hold 5 of them (910007: 3 starts, 910015: 2). Training laps finished: 66% at 3.9M, 89% at 4.9M, 91% at 5.9M.

#### combine at 9.1M: beats the teacher on the pads

Exam: **52/60 finished, median lap 16.37 s, race 346.1 s** (teacher 58/60, 17.39 s, 352.5 s). Faster by 1.0 s a lap, with 13% crashes against the teacher's 3%. Training laps finished 88%.

On the race track, unchanged (the 150 selection runs, gate range, lower flying the air): **40/150 finished, median lap 30.35 s, race 709.7 s** (teacher 579.5 s). 109 runs went off the lane. The pads do not carry over to the track on their own: the owner's prediction for step 1 ("it can learn to do both drills but it won't transfer that to the track") holds for the racing layer too.

Next, as planned (2026-11-30, "the track: RL with the teacher removed, or its weight small"): race the track by RL from the combine run's racing layer, no teacher. New options in `upper.py`: `init` (start from a resume.pt) and `air=1` (the lower flies the air on the track too).

#### combine at 12.2M

Exam: 48/60 finished, median lap 15.72 s, race 342.4 s (teacher 352.5 s). Faster again (1.7 s a lap under the teacher), with 20% crashes. Stopped here.

### Track: the racing layer learns the track by RL (`runs/p49-track`)

From the combine run at 12.2M (upper and critic), no teacher (`coach_w=0`), the lower (air8 6M) flying the air (`air=1`), on the race loops' training split, scored on the 150 selection runs against the teacher's 579.5 s. 12 h.

| Track run | Finished (of 150) | Median lap | Race |
|---|---|---|---|
| step 0 (combine 12.2M) | 28 | 29.72 s | 708.3 s |
| 3M | 58 | 30.25 s | 690.9 s |

Training laps finished: 13% at 1.2M, 20% at 2.5M, 28% at 2.9M. Learning, slowly; crashes are the whole gap (teacher 579.5 s).
| 6M | 108 | 33.41 s | 707.4 s |

At 6M the racer crashes far less (28% of runs, from 61%) but has slowed down to stay on (lap 33.4 s). Training laps finished: 71%. The usual RL order: first survive, then speed up.
| 9M | 123 | 34.58 s | 716.8 s |

At 9M the racer finishes as often as the teacher (82%, teacher 81%) but laps 7 s slower (34.6 s, teacher 27.6 s). The reward prices a crash far above the race formula: crash −200 m of progress, about 28 s of driving, where the race formula charges 7 s per crash (and 20 s per second of lap). **p49-track2** (seed 3, 12 h) continues from the track run at its last save with `crash_pen=50`, about 7 s of driving at race speed.

| Track2 run (`crash_pen=50`) | Finished (of 150) | Median lap | Race |
|---|---|---|---|
| step 0 (track 9M) | 123 | 34.58 s | 716.8 s |
| 3M | 106 | 31.89 s | 678.9 s |

At 3M the cheaper crash trades as intended: laps 2.7 s faster, crashes up from 18% to 29%, race 38 s better (678.9 s, teacher 579.5 s). Training laps: 71% finished, 32.3 s.
| 6M | 83 | 29.86 s | 659.7 s |

At 6M laps are 2 s faster again and crashes up again (45% of runs). Race 659.7 s, 19 s better; teacher 579.5 s. Training laps: 48% finished, 30.5 s.

Track2 6M on the 150 runs, how runs end: 83 finished, 64 off the lane, 2 time limit, 1 stuck. No flips: the cheaper crash makes it run wide.
| 9M | 91 | 30.60 s | 667.1 s |

At 9M no gain: race 667.1 s (6M 659.7 s). Crashes ease a little (39%), lap a little slower. Track RL looks flat at about 660–680 s, 80–100 s behind the teacher. Training laps: 67% finished, 30.4 s.
| 12M | 103 | 30.92 s | 662.3 s |

At 12M still flat: race 662.3 s, crashes down to 31%, lap 30.9 s. Training laps: 65% finished, 30.6 s.

The 12M racer went to the viewer (`car-weights`, `runs/p49-track2-12m`; loops D–F, "P4.7 track2"). Track2 ran on to 12.3M and stopped with a container restart.

## Review: why the racing layer isn't racing (2026-12-17)

**Owner, after watching track2 12M:** "Looking at the replay it appears that our car is all over the road. It often gives a sharp correction the wrong way just before or in the corner. Our goal of this work was to use skills to teach the car basic controls and then the track to teach it how to apply those basic controls to race fast and efficient. It seens that the second part isn't happening and we've iterated a ton on it. Can you review where we're at and why it isn't working? Leave me out of the loop for up to the next three days and run whatever experiments you'd like. Try to get a better racer, then teach me what you learned. Remember, a good racer should have smooth controls and a nice racing line. Not because you forced it to, but because it learned that's the best way around a track."

### Measurements (50 Hz traces, 20 selection loops × 3 starts, greedy, truggy3)

Tools: `traces.py`, `analyse.py`, `cprof.py`, `wander.py` (agent scratch; the numbers are recorded here).

| | Teacher | RL racer (privileged, `p49-racer` 15.8M) | Two layers (track2 12M) |
|---|---|---|---|
| Finished (of 60) | 46 | 47 | 38 |
| Median lap | 27.57 s | 24.70 s | 31.04 s |
| Big swerves per second (0.2 s-averaged steering from < −0.25 to > +0.25 or back within 0.6 s) | 0.06 | 0.06 | **0.84** |
| Corners with a sustained wrong-way steer in the 1 s before the apex | 36% | 20% | **78%** (its turn orders: 72%) |
| Steering change per 50 Hz step (mean) | 0.095 | 0.049 | 0.160 |
| Steering reversals per second (swing > 0.15) | 8.4 | 5.4 | 12.8 |
| Across the lane, toward the inside of the turn: 5 m before / at the apex / 5 m after | 0.00 / −0.03 / −0.01 m | **0.37 / 0.51 / −0.29 m** | 0.02 / 0.10 / −0.11 m |
| Speed 5 m before / at the apex | 6.4 / 4.6 m/s | 8.0 / 5.8 m/s | 5.9 / 5.5 m/s |

Average path through a corner (sign-normalised so + is the inside; d = metres from where the turn starts):

| d (m) | −15 | −10 | −5 | −2 | 0 | +2 | +5 | +8 |
|---|---|---|---|---|---|---|---|---|
| Teacher, across the lane | 0.01 | −0.04 | 0.03 | 0.03 | 0.01 | −0.06 | −0.09 | −0.03 |
| RL racer | −0.05 | −0.04 | 0.30 | 0.49 | 0.55 | 0.43 | −0.04 | −0.27 |
| Two layers | −0.08 | −0.06 | 0.02 | 0.10 | 0.15 | 0.05 | −0.38 | −0.19 |
| Two layers, turn order (a0) | 0.07 | −0.01 | −0.10 | 0.07 | 0.26 | 0.41 | 0.42 | −0.16 |
| Teacher, steering | 0.06 | 0.01 | −0.04 | 0.04 | 0.27 | 0.32 | 0.10 | −0.07 |
| RL racer, steering | 0.05 | −0.01 | −0.02 | 0.05 | 0.14 | 0.17 | 0.09 | −0.01 |

**Is sawing at the wheel costly in the sim?** The teacher with a ±0.2 saw added to its steering every step (49 reversals a second): 45/60 finished (46 without), lap 27.68 s (27.57 s). With ±0.4: 32/60, 27.94 s. A small saw is almost free: the servo's speed limit smooths it before the tyres feel it.

### What this says

1. **The racing line is a knowledge problem, and RL does solve it when it has the knowledge.** The privileged RL racer, which sees the track ahead, moves to the inside 10 m before the turn, holds it to the apex and lets the car run out on the exit. Nobody told it to; it came from progress reward alone. (It does see where the worn track's groove runs: `surface.race_line`, a minimum-curvature line, 0–20 m ahead.) The racing layer sees only its sensors: 1.5–4 m of time-of-flight depth, about half a second at race speed. It cannot know which way the next turn goes, or how sharp it is, until it is in it. It holds the centre line (the safest spot when you don't know which way the road goes), orders its turn after the corner starts (peak at +2 to +5 m), and runs wide on the exit (−0.38 m).
2. **The wrong-way swerves come from the racing layer's orders, not the skill layer.** Before 72% of corners its turn order points the wrong way first. A car that only learns about a corner as it arrives has learned to swing out and then turn.
3. **The skill layer saws (12.8 reversals a second), and nothing in the sim makes it stop.** Its drill reward scored only how well it followed orders, and a saw costs almost no time here. Part of it is the racing layer's own jittery orders, which the skill layer follows faithfully.
4. **The skills did their job.** On the teacher's orders the skill layer races about as the teacher does. The racing layer's failure is not about car control.

### Experiment P1: the racing layer with look-ahead (`runs/p50-preview`)

- **Question:** given the track ahead, does the racing layer learn a line and stop swerving, through the same skill layer?
- **Setup:** track2's racing layer at 12.3M (zero weights on the new inputs), with the true curvature of the track at 0, 1, 2, 3, 4.5, 6, 8, 10 and 13 m ahead (`upper.py --set preview=1`). Everything else as track2: skill layer air8 6M flying the air, no teacher, crash 50, 2 workers, 20 h.
- **If it works,** P2 gives the same look-ahead the sensors-only way: the car's own out-lap map read at its own odometer, as in E3 (`--set preview=2`, maps from `python -m sdc.phase47.p50_maps`). A race is 20 laps of one loop, and a driver learns the track in practice.

**Running two runs at once ran out of memory** (two P1 restarts): a 64-car worker on the worn track holds about 3.4 GB (each car's track model and surface). Both runs now use 2 workers × 32 cars, and `SDC_SURF_CACHE=16` (new: surfaces kept per process, default 64, no change in behaviour).

| P1 (true look-ahead) | Finished (of 150) | Median lap | Race |
|---|---|---|---|
| step 0 (track2 12.3M) | 102 | 30.34 s | 651.6 s |
| 3M | 95 | 28.64 s | 624.1 s |

At 3M laps are 1.7 s faster and race 27 s better, but the corner profile (60 traces) is unchanged: still the centre line in (+0.08 m at the turn), still wide on the exit (−0.43 m at +6 m), the turn order still peaks after the turn starts, swerves 0.71 a second (0.84 before). It drives faster everywhere rather than using the look-ahead to place the car.

**P2 (own map, `runs/p50-map`)** at 3M: 87/150, 29.48 s, 648.4 s (start 651.6 s). Stopped at 4.9M to free its cores: it repeats P1 with a noisier map and is behind it.

### P3: copy the RL racer onto a sensors-only car that knows the track (`runs/p50-copy-s0`)

- **Why:** the RL racer (privileged) already found a smooth line by itself (table above). E5 copied an RL racer onto sensors and kept its speed but not its corners, because the copy couldn't see a corner coming. Now the copy gets its own out-lap map, so it has what it needs to place the car before the turn.
- **Setup:** E5's recipe (`bc_loop --truggy --rounds 16 --expo 0.4`) with `--map` (truggy3 out-lap maps for the 181 training loops at start 0 and the 20 validation loops: `python -m sdc.phase47.p50_maps`; 59 of 60 validation out-laps finished) and `--teacher-racer runs/p49-racer/ckpt/15794176.pt`. The 50 selection loops stay out of training.
- **Then:** E7 (RL on the copy itself, privileged critic from the racer) with the map (`e7.py --set map=1`, new), crash 50.
- **Copy result:** 36/60 validation runs finished, greedy, after 16 rounds (E5's copies: 40 and 31 on `truggy2`). Copy error 0.038.
- **E7 with the map (`runs/p50-e7`, seed 0, 24 h, 2 workers × 32 cars):** at step 0 (the copy itself, 2 noisy passes of 150 selection runs) 74 and 92 finished, lap **24.2 s**, race estimate **546.5 s**, against the teacher's 579.5 s and P1's best 624 s. It keeps the racer's speed. It finishes 55% of runs (the racer about 80%).

**The copy's line (60 traces, greedy, same runs as the review table):**

| | Teacher | RL racer (privileged) | Two layers (track2 12M) | **P3 copy (sensors + map)** |
|---|---|---|---|---|
| Finished (of 60) | 46 | 47 | 38 | 42 |
| Median lap | 27.57 s | 24.70 s | 31.04 s | **24.43 s** |
| Swerves a second | 0.06 | 0.06 | 0.84 | 0.17 |
| Sustained wrong-way steer before a turn | 36% | 20% | 78% | 37% |
| Steering change a step | 0.095 | 0.049 | 0.160 | 0.084 |
| Steering reversals a second | 8.4 | 5.4 | 12.8 | 8.5 |
| Toward the inside at entry / apex / exit (m) | 0.00 / −0.03 / −0.01 | 0.37 / 0.51 / −0.29 | 0.02 / 0.10 / −0.11 | 0.31 / 0.51 / −0.36 |

Corner profile (mean over 253 turns, metres toward the inside): the copy moves in from 9 m before the turn, peaks 0.58 m inside at the turn, and is 0.33 m out at +8 m. The racer: 0.55 m and 0.27 m out, on the same distances. Speed into the turn: 7.35 m/s at −7 m, 5.63 at +3 m (racer 7.46, 5.48).

- **What it shows:** a sensors-only car drives the racing line once it knows where the turns are. Its line is the line the privileged racer found by RL from progress reward alone. The two-layer car's racing layer never saw a turn before it was in it, so it held the centre.
- It is smoother than the teacher (steering changes 0.084 a step against 0.095) and swerves a fifth as often as the two-layer car. It is not yet as smooth as the racer (0.049).

**P1 at 6M:** 72/150, lap 26.73 s, race 607.4 s (best yet for the two-layer car, but it finishes fewer runs). Traces (60): 26 finished, lap 26.79 s, swerves 0.59 a second, wrong-way steer before a turn 66% (orders 54%). The turn order now starts rising 2 m *before* the turn (it peaked 2–5 m after at 3M), and the car swings 0.18 m out at −13 m. So it has begun to use the look-ahead, but it still has no inside line (+0.06 m at the turn) and runs 0.43 m wide on the exit. Paused at 6.4M (`resume.pt` kept) to free cores for the control below.

**Control: the same copy without the map (`runs/p50-copy-nomap`):** same recipe, same racer, seed 0, no `--map`. If the map is what lets a sensors car drive the line, this copy should drive the centre like E5.
- **Control result:** copy error 0.064 at round 15 (with the map 0.038). Final check: 19/60 finished (with the map 36/60). Traces (60, greedy): **14 finished** (with the map 42), lap 25.39 s, swerves 0.17 a second, wrong-way 37%. Corner profile (132 turns, metres toward the inside):

  | Distance to the turn | −10 m | −5 m | 0 | +3 m | +7 m |
  |---|---|---|---|---|---|
  | RL racer | −0.04 | 0.30 | 0.55 | 0.29 | −0.23 |
  | Copy with the map | −0.05 | 0.31 | 0.58 | 0.28 | −0.31 |
  | Copy without the map | −0.01 | 0.13 | 0.37 | 0.10 | −0.47 |

  Without the map the copy tries the same line but starts it only once the turn is in sight. It is late in, short of the apex, and wide on the exit, and it leaves the lane on most runs. **The map is what lets a sensors-only car drive the line.**

**Smoothness at the wheels** (same traces, on the ground; the servo's slew already filters the orders):

| | Order change a step | Wheel-angle change a step | Wheel reversals a second | Yaw-rate change a step |
|---|---|---|---|---|
| Teacher | 0.092 | 0.023 | 9.9 | 0.218 |
| RL racer | 0.050 | 0.018 | 10.0 | 0.188 |
| Two layers, track2 12M | 0.160 | 0.039 | 17.0 | 0.225 |
| Two layers, P1 6M | 0.168 | 0.040 | 17.9 | 0.228 |
| Copy with the map | 0.082 | 0.020 | 11.4 | 0.198 |
| Teacher + ±0.2 saw | 0.387 | 0.076 | 39.1 | 0.242 |

At the wheels the copy sits between the racer and the teacher. The two-layer car moves its wheels twice as much as either.

**A container restart (2026-12-18)** stopped E7 at 5.2M and P1 at 8.6M. Both resumed from their last saves.

- **E7 with the map at 6M:** 82 and 84 finished, lap 23.64 s, **race 535.3 s** (step 0: 546.5; 3M: 542.0). RL makes it faster; it doesn't yet crash less.
- **P1 at 9M:** 69/150, lap 26.42 s, race 604.0 s.
- **Where the copy crashes** (60 traces, before RL): 10 off the lane in turns, 6 on straights, 1 in the air, 1 stuck. In the turns it leaves the lane on the inside as often as on the outside (4 and 7), at 4–5.5 m/s. The racer crashed 13 times, 5 of them in the air.
- **Is it the map's error?** The same copy given a perfect map (the true curvature ahead of its true position, in place of its own map) finished **32/60** (own map 42/60), lap 24.69 s, same line. It has learned to read its own map, lag and smoothing included, so a better map alone doesn't help. Its crashes come from the copying, as with every copy before it.
- **P1 stopped at 9.5M** for good. It learns to use the look-ahead, slowly (604 s at 9M), and the copy route is 70 s ahead.
- **More copying (`runs/p50-copy32-s1`):** the copy error was still falling at round 16 (0.038). Same recipe with 32 rounds, seed 1.
- **E7 with the map at 9M:** 92 and 84 finished, lap 23.35 s, **race 524.9 s**: 54.6 s ahead of the teacher on the worn track, 13 s behind the privileged racer (512). Crashes now ease a little too (finished 88 a pass, step 0 83).
- **Explainer for the owner:** `docs/explainers/racing-line.html` (https://claude.ai/artifact/Q8EQH6YFc93qP5JxeS3NY7).
- **32-round copy (`runs/p50-copy32-s1`):** copy error 0.029 at round 31 (16 rounds: 0.038). Final check 36/60, as the 16-round copy. Scored like E7 (2 noisy passes of 150): 89 and 85 finished, lap 24.19 s, **542.6 s** (16 rounds: 546.5). More copying helps a little; it doesn't close the gap to the racer.
- **E7 on the 32-round copy (`runs/p50-e7-c32`, seed 1, 20 h):** a second RL run, from the slightly better copy.
- **E7 with the map at 12M:** 86 and 83 finished, lap 23.00 s, **race 521.1 s** (racer 512). E7 on the 32-round copy, step 0: 84 and 90, 24.05 s, 539.8 s.
- **E7 12M traces (60):** 38 finished, lap 23.04 s. **RL changed the line:** the car holds 0.1 m out until 6 m before the turn, then turns in late and deep, 0.80 m inside at +1 m (copy 0.58 m at the turn), and carries 6.35 m/s through the slowest point (copy 5.63). Exit 0.30 m out. **It got rougher:** wheel-angle change 0.029 a step (copy 0.020, racer 0.018), yaw-rate change 0.244 (copy 0.198), swerves 0.30 a second (copy 0.17), wrong-way steer 41%.
- **What this says:** the race formula pays for speed and charges nothing for rough steering, because in this sim rough steering costs almost nothing (the saw test). So RL buys speed with smoothness. Tracing 3M, 6M and 9M to see the trade along the way.

**E7 along the way (60 traces each, greedy):**

| | Finished | Lap | Wheel-angle change a step | Swerves a second | Toward the inside at −5 m / 0 / +7 m |
|---|---|---|---|---|---|
| Copy (step 0) | 42 | 24.43 s | 0.020 | 0.17 | 0.31 / 0.58 / −0.31 |
| 3M | 29 | 23.84 s | 0.022 | 0.24 | 0.26 / 0.60 / −0.30 |
| 6M | 38 | 23.65 s | 0.025 | 0.23 | 0.17 / 0.75 / −0.15 |
| 9M | 40 | 23.11 s | 0.027 | 0.27 | 0.09 / 0.66 / −0.09 |
| 12M | 38 | 23.04 s | 0.029 | 0.30 | 0.04 / 0.73 / −0.09 |

Two things change together. **The line:** RL moves the turn-in later and the apex deeper, and the car runs out less on the exit (−0.31 m → −0.09 m at +7 m): a later apex, which is what drivers use to get on the power sooner. Nobody asked for it. **The steering:** wheel movement rises steadily (+45% by 12M) and swerves nearly double.

The sim already randomises the things that make rough steering costly on a real car: servo speed (0.06–0.2 s per 60° in the race range), command delay (0–45 ms) and sensor noise, and races are scored across that range. Test under way: the 12M car with its steering low-passed at race time (`a = α·a_new + (1−α)·a_prev`, α 0.5 and 0.3). If it loses no time, the roughness is noise RL never had a reason to remove. If it loses time, the car is using it.
- **Low-pass result (12M, 60 traces):**

  | Steering filter | Finished | Lap | Wheel-angle change a step | Swerves a second |
  |---|---|---|---|---|
  | none | 38 | 23.04 s | 0.029 | 0.30 |
  | α 0.5 | 29 | 23.06 s | 0.017 | 0.38 |
  | α 0.3 | 28 | 23.39 s | 0.011 | 0.39 |

  The car uses its quick corrections. Smoothing them adds lag to its feedback, and it crashes more and swerves *more*. It drives at the edge of grip on a deeper line and holds it there with fast small corrections, the way a driver on the limit does. Smoothness can't be bolted on afterwards. It would have to be learned with the car, and only pays if something in the physics or the race makes rough steering cost time.
- **E7 with the map at 15M:** 87 and 84 finished, lap 22.72 s, **race 514.6 s**: 64.9 s ahead of the teacher, 2.6 s behind the privileged racer (512), with sensors and its own map only. E7 on the 32-round copy at 3M: 74 and 76, 23.81 s, 546.2 s (step 0 539.8; the early dip E7 s0 also had).
- **E7 15M traces (60):** 37 finished, lap 22.86 s. Same line as 12M (0.79 m inside at +1 m, −0.13 m at +7 m) and faster through it: 7.51 m/s at the turn (12M 7.34), 6.47 m/s at the slowest point (12M 6.35). Wheel-angle change 0.029 a step, as at 12M (copy 0.020): the steering stopped getting rougher. Swerves 0.39 a second (12M 0.30), wrong-way steer 45%.
- **E7 at 18M:** 83 and 84 finished, lap 22.64 s, **race 514.9 s** (15M 514.6): the lap still drops, crashes rose a little; flat within noise. **E7 on the 32-round copy at 6M:** 79 and 93, 23.45 s, **528.7 s**, ahead of the first run at 6M (535.3).
- **E7 on the 32-round copy at 9M:** 83 and 75 finished, lap 23.25 s, **531.3 s** (6M 528.7; the first run at 9M 524.9). Lap still drops; crashes up.
- **E7 at 21M:** 101 and 85 finished, lap 22.77 s, **race 508.6 s**: ahead of the privileged racer (512) on this score, though the two passes differ by 16 finishes, so 15M–21M need a longer score to rank.
- **E7 final (22.77M, 24 h):** 77 and 86 finished, 22.66 s, 517.1 s.
- **Longer score, 6 passes of the 150 selection runs (the 2-pass scores above wobble by ±5 s):**

  | E7 checkpoint | Finished a pass (6 passes) | Lap | Race |
  |---|---|---|---|
  | 15M | 83 82 75 77 89 76 (80.3) | 22.76 s | 520.2 s |
  | **18M** | 88 80 82 81 83 80 (82.3) | 22.63 s | **515.8 s** |
  | 21M | 80 82 87 79 74 85 (81.2) | 22.64 s | 517.0 s |
  | 22.8M | 73 78 78 88 81 74 (78.7) | 22.62 s | 519.0 s |

  RL plateaued from about 15M: lap 22.6–22.8 s, finishing 79–82 of 150, race 516–520 s. The 2-pass 508.6 s at 21M was a lucky draw. **Best car: 18M, 515.8 s**, 63.7 s ahead of the teacher (579.5) and about 4 s behind the privileged racer (512, a 2-pass score). Sent to car-weights as `runs/p50-e7-18m` (bd306df) with the select and val maps. The replay session has the map car's needs, and a note that `sdc/race/record.py` drops the map after a crash reset (`c.reset(seed, x0=<track position>)` misses the map key and restarts the odometer).
- **E7 18M traces (60):** 34 finished, lap 22.81 s. Deepest apex yet (0.84 m inside at +1 m; −0.02 m at −5 m: the latest turn-in), 6.57 m/s at the slowest point. Wheel-angle change 0.029, swerves 0.39 a second, wrong-way steer 44%: the same roughness as 12M–15M.
- **E7 on the 32-round copy at 12M:** 87 and 98 finished, lap 23.28 s, **519.3 s** (2 passes).
- **Map car in the race viewer (PR #101, replay session):** Loops D, E and F ("P4.7 map"). 20-lap races on truggy3, nominal physics, against the teacher: 100200 447.2 s with 3 crashes (teacher 533.7), 100215 476.9 s with 6 (543.7), 100230 426.6 s with 3 (509.1). Best laps 19.8–20.9 s. Crash resets: the recorder keeps the start's map, and sets the odometer to its reading at the car's furthest point on the lane, minus how far the marshal set the car back. Keeping the reading from the crash itself (off-lane wheelspin counts metres not travelled) gave 76 crashes on 100215. Training never sees a mid-race reset; the game needs the same rule once it has dead reckoning and the kicker resync.
- **E7 on the 32-round copy at 15M** (resumed at 14.17M after a container restart): 91 and 85 finished, lap 22.91 s, **516.1 s** (2 passes).
- **Container replaced (2026-12-19), `runs/` lost.** `runs/` is git-ignored, so the new container has none of it. The second E7 run (`runs/p50-e7-c32`) died at about 15M steps; its last score was 516.1 s on 2 passes, level with the best car, so it isn't being re-run. Also gone: the privileged racer (`runs/p49-racer/ckpt/15794176.pt`), the copies (`p50-copy-s0`, `p50-copy32-s1`, `p50-copy-nomap`), the other E7 checkpoints, P1, and the full map files including `p50-maps-train.json`. **Kept on `car-weights`:** the best car `runs/p50-e7-18m` with its select and val maps, and the skill layer (p49-air8 at 6.1M) as `runs/p49-track2-12m/lower.pt`. Any further work on the map car starts by retraining the racer (`sdc.phase47` racer, about a day) and rebuilding the maps (`sdc/phase47/p50_maps.py`). Lesson: push to `car-weights` any checkpoint that later runs depend on, not only the finished cars.
