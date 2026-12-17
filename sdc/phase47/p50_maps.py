"""Out-lap maps of the turns on the worn track (truggy3), for the racing layer's preview=2 (upper.py).

    SDC_REAL=truggy3 python -m sdc.phase47.p50_maps     -> runs/p50-maps-{train,select}.json

E3's recipe (sdc/phase46/maps.py): the stand-in drives one slow lap at the run's own physics, the owner's dead
reckoning turns its sensor log into a map of the turns. Every failed out-lap is driven again at other jump speeds
(full_maps.LADDER), as a person would. Train maps are made at the three starts the racing layer trains from.
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import torch

from sdc.jumps import driver as dr
from sdc.phase46 import common as cm
from sdc.phase46 import laps
from sdc.phase46.maps import make_map
from sdc.phase46.teacher import OUTLAP_TRUGGY, OutLapDriver
from sdc.phase47 import e2_prep
from sdc.phase47.full_maps import LADDER

OUT = {k: Path(f"runs/p50-maps-{k}.json") for k in ("train", "select", "val")}
TRAIN_STARTS = (-0.3, 0.0, 0.3)


def _job(args):
    course, x0, d = args
    torch.set_num_threads(1)
    log = None
    for vj in (None, *LADDER):
        kw = dict(OUTLAP_TRUGGY) if vj is None else {**OUTLAP_TRUGGY, "v_jump": vj}
        log = laps.record(OutLapDriver(**kw), course, x0, dr=d, phys_seed=0, max_steps=6000, real="truggy3")
        if log["reason"] == "finished":
            break
    return f"{course}|{x0:.2f}", make_map(log)


def main(procs=2):
    split = json.loads(e2_prep.OUT.read_text())["split"]
    for name, courses, starts, d in (("select", split["select"], dr.STARTS, "gate"),
                                     ("train", split["train"], TRAIN_STARTS, "train"),
                                     ("val", cm.VAL_SEEDS, dr.STARTS, "gate")):   # bc_loop's per-round scores
        if OUT[name].exists():
            continue
        with Pool(procs) as p:
            maps = dict(p.map(_job, [(int(c), x0, d) for c in courses for x0 in starts], chunksize=1))
        tmp = OUT[name].with_suffix(".tmp")
        tmp.write_text(json.dumps(maps))
        tmp.replace(OUT[name])
        print(name, len(maps), "maps;", sum(m["reason"] == "finished" for m in maps.values()), "finished", flush=True)


if __name__ == "__main__":
    main()
