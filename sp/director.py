"""The director: plays the same recipe on N seeds without rendering, scores the drama of each take (the format's
`score()`: outcome at the right moment, build-up, no dead time) and keeps the best one. If none passes, it adjusts
the mechanics (the format's `corriger()`) and plays again.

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

from .recording import Enregistrement
from .recipe import module

LEGERS = ("rebond", "contact")


def _jouer(args):
    fmt, recette, seed, dossier = args
    mod = module(fmt)
    enr = mod.simuler(recette, seed)
    sc = mod.score(enr, recette)
    chemin = Path(dossier) / f"{seed}.pkl.gz"
    enr.sauver(chemin)
    leger = Enregistrement(enr.fps, enr.duree,
                           [{"en_jeu": f.get("en_jeu", 0)} for f in enr.frames],
                           [e for e in enr.evenements if e.type not in LEGERS], dict(enr.meta))
    return seed, sc, leger, str(chemin)


def realiser(recette, n=24, tours=6, seuil=None, travailleurs=None, journal=print, dossier=None):
    fmt = recette["format"]
    mod = module(fmt)
    seuil = getattr(mod, "SEUIL", 30.0) if seuil is None else seuil
    travailleurs = travailleurs or min(8, os.cpu_count() or 4)
    seeds_dir = Path(dossier) / "seeds" if dossier else Path(tempfile.mkdtemp(prefix="sp-seeds-"))
    seeds_dir.mkdir(parents=True, exist_ok=True)
    meilleur = None
    try:
        for tour in range(tours):
            t0 = time.time()
            base = recette.get("graine_recette", 0) * 1000 + tour * n
            with ProcessPoolExecutor(travailleurs) as ex:
                res = list(ex.map(_jouer, [(fmt, recette, base + k, str(seeds_dir)) for k in range(n)]))
            res.sort(key=lambda x: -x[1])
            seed, sc, _, chemin = res[0]
            journal(f"  round {tour + 1}: {n} seeds in {time.time() - t0:.0f} s, best score {sc} (seed {seed}), "
                    f"top scores {[r[1] for r in res[:5]]}")
            if meilleur is None or sc > meilleur[1]:
                if meilleur:
                    Path(meilleur[2]).unlink(missing_ok=True)
                meilleur = (seed, sc, chemin, copy.deepcopy(recette["mecanique"]))
            for r in res:                       # only the best take stays on disk
                if r[3] != meilleur[2]:
                    Path(r[3]).unlink(missing_ok=True)
            if sc >= seuil:
                break
            if hasattr(mod, "corriger"):
                note = mod.corriger(recette, [r[2] for r in res])
                journal(f"  correction: {note}")
        seed, sc, chemin, mec = meilleur
        recette["mecanique"] = mec          # the mechanics this seed played, not the ones corrected afterwards
        enr = Enregistrement.charger(chemin)
    finally:
        shutil.rmtree(seeds_dir, ignore_errors=True)
    enr.meta["score"] = sc
    recette["seed"] = seed
    recette["score"] = sc
    return enr
