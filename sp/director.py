"""The director: plays the same recipe on N seeds without rendering, scores the drama of each take (the format's
`score()`: outcome at the right moment, build-up, no dead time) and keeps the best one. If none passes, it adjusts
the mechanics (the format's `correct()`) and plays again.

Memory: each worker process writes its full recording to disk (`seeds/<seed>.pkl.gz`) and returns only the score
and a light summary (no per-frame states, no collisions), so 24 recordings of 400 balls never sit in memory at once.
The winner is read back from disk as is: nothing is simulated again.
"""
from __future__ import annotations

import copy
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .recording import Recording
from .recipe import module

LIGHT_EVENTS = ("rebond", "contact")


def _play(args):
    fmt, recipe, seed, folder = args
    mod = module(fmt)
    enr = mod.simulate(recipe, seed)
    sc = mod.score(enr, recipe)
    path_to = Path(folder) / f"{seed}.pkl.gz"
    enr.save(path_to)
    leger = Recording(enr.fps, enr.duration,
                           [{"en_jeu": f.get("en_jeu", 0)} for f in enr.frames],
                           [e for e in enr.events if e.type not in LIGHT_EVENTS], dict(enr.meta))
    return seed, sc, leger, str(path_to)


def direct_take(recipe, n=24, round_count=6, threshold=None, workers_count=None, log_fn=print, folder=None):
    fmt = recipe["format"]
    mod = module(fmt)
    threshold = getattr(mod, "THRESHOLD", 30.0) if threshold is None else threshold
    workers_count = workers_count or min(8, os.cpu_count() or 4)
    seeds_dir = Path(folder) / "seeds" if folder else Path(tempfile.mkdtemp(prefix="sp-seeds-"))
    seeds_dir.mkdir(parents=True, exist_ok=True)
    best_take = None
    try:
        for turn_i in range(round_count):
            t0 = time.time()
            base = recipe.get("graine_recette", 0) * 1000 + turn_i * n
            with ProcessPoolExecutor(workers_count) as ex:
                res = list(ex.map(_play, [(fmt, recipe, base + k, str(seeds_dir)) for k in range(n)]))
            res.sort(key=lambda x: -x[1])
            seed, sc, _, path_to = res[0]
            log_fn(f"  round {turn_i + 1}: {n} seeds in {time.time() - t0:.0f} s, best score {sc} (seed {seed}), "
                    f"top scores {[r[1] for r in res[:5]]}")
            if best_take is None or sc > best_take[1]:
                if best_take:
                    Path(best_take[2]).unlink(missing_ok=True)
                best_take = (seed, sc, path_to, copy.deepcopy(recipe["mecanique"]))
            for r in res:                       # only the best take stays on disk
                if r[3] != best_take[2]:
                    Path(r[3]).unlink(missing_ok=True)
            if sc >= threshold:
                break
            if hasattr(mod, "correct"):
                note = mod.correct(recipe, [r[2] for r in res])
                log_fn(f"  correction: {note}")
        seed, sc, path_to, mec = best_take
        recipe["mecanique"] = mec          # the mechanics this seed played, not the ones corrected afterwards
        enr = Recording.load_saved(path_to)
    finally:
        shutil.rmtree(seeds_dir, ignore_errors=True)
    enr.meta["score"] = sc
    recipe["seed"] = seed
    recipe["score"] = sc
    return enr
