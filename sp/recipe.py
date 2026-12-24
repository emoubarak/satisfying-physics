"""Recipes: everything that defines a video, in one JSON file (recipe.json). Drawn from each format's design space.

Two kinds of axes:
- **major** (they change what the viewer experiences: format, outcome, number of balls, sound mode, melody, hook,
  duration): change 1 or 2 of them ON PURPOSE per video (`--test`), keep the rest;
- **cosmetic** (palette, background, trail, instrument...): drawn at random and recorded in the recipe.
Changing only the palette of the same video is repetitive content for TikTok and YouTube: always change a major axis.
"""
from __future__ import annotations

import os

import copy
import importlib
import json
import random
from datetime import date
from pathlib import Path

from . import config, recipe_keys

RACINE = config.ROOT
RENDUS = config.renders()
FORMATS = ["escape", "arena", "merge", "pendulums", "metronomes", "dominoes", "galton",
           "race", "territory", "duel", "chaos", "sand"]
# the French names of the original engine stay accepted everywhere a format name comes in (--format, old recipes)
ALIASES = {"evasion": "escape", "arene": "arena", "fusion": "merge", "pendules": "pendulums", "dominos": "dominoes",
           "course": "race", "territoire": "territory", "sable": "sand", "ring-escape": "escape", "colour-war": "territory",
           "color-war": "territory", "domino": "dominoes", "pendulum": "pendulums"}


def nom_format(fmt):
    """Canonical (English) format name: accepts the French names of the original engine and a few spellings."""
    f = str(fmt).strip().lower()
    return ALIASES.get(f, f)


FORMATS_ACTIFS = [f for f in FORMATS if (Path(__file__).parent / "formats" / f"{f}.py").exists()]
# two families: "escalade" (intensity must build up to a final peak) and
# "ordre" (the pleasure comes from order emerging: pendulums, metronomes), which skip the density build-up check
FORMATS_ESCALADE = {"escape", "arena", "merge", "dominoes", "galton", "duel", "territory", "sand", "race", "chaos"}
def _poids():
    """Default draw: every format equally likely (`--format` picks one). SP_FORMAT_WEIGHTS='{"pendulums": 0.34, "arena": 0.33}'
    sets the weights (a format that is not listed is never drawn); anything unusable falls back to equal weights."""
    raw = os.environ.get("SP_FORMAT_WEIGHTS", "").strip()
    if raw:
        try:
            w = json.loads(raw)
            p = {f: float(w.get(f, 0.0)) for f in FORMATS}
            if any(p[f] > 0 for f in FORMATS_ACTIFS):
                return p
        except (ValueError, TypeError, AttributeError):
            pass
    return {f: 1.0 for f in FORMATS}


POIDS_FORMATS = _poids()


def _vcsl():
    """Recorded VCSL instruments (CC0) when downloaded (`./sim samples download`), counted twice (more natural)."""
    try:
        from .audio.samples import disponibles
        return disponibles() * 2
    except Exception:
        return []


COSMETIQUES = {
    # "mono" (black and white) is left out of the random draw: it gives grey videos; use --fix style.palette=mono
    "style.palette": ["neon", "pastel", "sunset", "ocean", "arcenciel", "creme"],
    "style.motif": ["degrade", "degrade", "points", "grille"],
    "style.trainee": [0, 6, 10, 16],
    "style.teinte0": [0.0, 0.15, 0.3, 0.55, 0.75],
    "style.etendue": [0.35, 0.6, 0.85, 1.0],
    "son.instrument": ["marimba", "glass", "kalimba", "cloche", "pluck"] + _vcsl(),
    "son.reverb": [0.12, 0.2, 0.28],
    "texte.style": ["contour", "etiquette", "simple"],
}

MAJEURS = {
    "duree": [62, 65, 68, 72],
    "son.mode": ["melodie", "melodie", "melodie", "harmonie", "combo"],
    "son.melodie": ["fur_elise", "roi_montagne", "korobeiniki", "ode_joie", "marche_turque", "menuet_sol",
                    "petite_musique", "entertainer", "twinkle", "shchedryk", "jingle_bells"],
    "son.progression": ["canon", "clair_lune_sonate", "pentatonique"],
    "son.teaser": [0, 5, 9],                     # teased melody: a motif of n notes, the full tune at the finale
}


def module(fmt):
    return importlib.import_module(f"sp.formats.{nom_format(fmt)}")


def poser(d, chemin, val):
    ks = chemin.split(".")
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = val


def lire(d, chemin, defaut=None):
    for k in chemin.split("."):
        if not isinstance(d, dict) or k not in d:
            return defaut
        d = d[k]
    return d


def _valeur(txt):
    try:
        return json.loads(txt)
    except (json.JSONDecodeError, TypeError):
        return txt


# formats whose hits play a tune: son.melodie, son.mode, son.teaser and son.progression apply to them only
MELODIQUES = {"escape", "arena", "merge", "galton"}
DOCUMENTES = {"son.melodie", "son.mode", "son.teaser", "son.progression", "son.instrument", "son.reverb", "style.palette",
              "style.motif", "texte.style", "texte.accroche", "duree"}


def _verifier_fixe(fixe, r):
    """Refuse an unknown value of an enumerated axis (otherwise the mixer crashes minutes later, after the director) and
    warn about an axis the recipe does not have (it would be recorded and ignored)."""
    import sys
    from .audio.melodies import MELODIES, PROGRESSIONS
    from .audio.synth import INSTRUMENTS
    from .audio.samples import disponibles
    from .style import PALETTES
    choix = {"son.melodie": sorted(MELODIES), "son.progression": sorted(PROGRESSIONS),
             "son.mode": ["melodie", "harmonie", "combo", "montee"], "style.palette": sorted(PALETTES),
             "texte.style": ["contour", "etiquette", "simple"],
             "son.instrument": sorted(INSTRUMENTS) + sorted(disponibles())}
    for ax, v in (fixe or {}).items():
        val = str(_valeur(v))
        if ax in choix and val not in choix[ax]:
            aide = " Recorded instruments need ./sim samples download first." if val.startswith("vcsl_") else ""
            raise ValueError(f"{recipe_keys.path_to_file(ax)}={val}: unknown value.{aide} Valid values: {', '.join(choix[ax])}")
        if ax not in DOCUMENTES and lire(r, ax) is None:
            meca = ", ".join(sorted(recipe_keys.MECHANICS.get(k, k) for k in r.get("mecanique", {}) if not k.startswith("_")))
            print(f"warning: {recipe_keys.path_to_file(ax)} is not a setting of the {r['format']} format, it will probably have no effect "
                  f"(mechanics of this format: {meca})", file=sys.stderr)


def _mode_pour(fixe, son, rng):
    """A melody (or a chord progression) asked for without a sound mode: switch to the mode that plays it, otherwise
    the drawn mode (harmony or combo, 2 times out of 5) would silently ignore it."""
    if "son.mode" in fixe:
        return
    if "son.melodie" in fixe or "son.teaser" in fixe:
        if son.get("mode") != "melodie":
            son["mode"] = "melodie"
            son.setdefault("teaser", rng.choice(MAJEURS["son.teaser"]))
    elif "son.progression" in fixe and son.get("mode") != "harmonie":
        son["mode"] = "harmonie"


def tirer(fmt, graine, fixe=None, tester=None):
    """A complete recipe. fixe: {"path.axis": value} imposed by the user. tester: major axes changed on purpose."""
    rng = random.Random(graine)
    fixe = {recipe_keys.path_to_engine(k): v for k, v in (fixe or {}).items()} or None
    tester = [recipe_keys.path_to_engine(k) for k in tester or []]
    fmt = nom_format(fmt)
    mod = module(fmt)
    r = {
        "format": fmt, "graine_recette": graine, "fps": 60,
        "duree": rng.choice(MAJEURS["duree"]),
        "mecanique": mod.espace(rng),
        "style": {"anneaux": "degrade", "balle": "#ffffff", "lueur": True},
        "son": {"declencheurs": ["rebond"], "mode": "melodie", "melodie": rng.choice(MAJEURS["son.melodie"])},
        "texte": {"langue": "en"},
    }
    for ax, vals in COSMETIQUES.items():
        poser(r, ax, rng.choice(vals))
    r["son"]["mode"] = rng.choice(MAJEURS["son.mode"])
    r["son"]["acceleration"] = 0.6 if fmt in FORMATS_ESCALADE else 0.0
    _verifier_fixe(fixe, r)
    if fmt in MELODIQUES:
        _mode_pour(fixe or {}, r["son"], rng)
    if r["son"]["mode"] == "melodie":
        r["son"].setdefault("teaser", rng.choice(MAJEURS["son.teaser"]))
    if r["son"]["mode"] == "harmonie":
        r["son"]["progression"] = rng.choice(MAJEURS["son.progression"])
    for ax, v in (fixe or {}).items():
        poser(r, ax, _valeur(v))
    _finaliser(r, rng, fixe or {})
    r["axes_testes"] = list(tester or [])
    r["axes_fixes"] = sorted((fixe or {}).keys())
    r["legende"], r["hashtags"] = legende(r)
    return r


def _finaliser(r, rng, fixe, accroche_parent=None):
    """What depends on the mechanics: format settings, duration, hook (refused if it copies a known hook)."""
    mod = module(r["format"])
    if hasattr(mod, "ajuster"):
        mod.ajuster(r, rng)
    for ax, v in fixe.items():                  # values fixed by the user win over the format's own settings
        poser(r, ax, _valeur(v))
    if hasattr(mod, "normaliser"):              # values that depend on a fixed value (geometry, rule)
        mod.normaliser(r, fixe, rng)
    if hasattr(mod, "valider"):
        mod.valider(r)
    _sans_echantillons(r, fixe)
    ch = lire(r, "mecanique.chrono")
    if ch and "duree" not in fixe:
        r["duree"] = ch + 2.5          # the outcome lands 2 s before the timer ends: a 4 to 5 s ending, no more
    if "texte.accroche" in fixe:
        if not accroche_libre(r["texte"]["accroche"]):
            raise ValueError(f"hook refused, it copies a known hook from data/blocked-hooks.txt: {r['texte']['accroche']!r}")
        return
    acc = [a for a in mod.accroches(r["mecanique"], rng) if accroche_libre(a)]
    if not acc:
        raise ValueError(f"every hook of {r['format']} copies a blocked hook: write your own with --fix text.hook=...")
    # a variant keeps its parent's hook when it still describes the video, otherwise it takes a correct one
    r["texte"]["accroche"] = accroche_parent if accroche_parent in acc else rng.choice(acc)


SUBSTITUTS = {"vcsl_glock": "glass", "vcsl_marimba": "marimba", "vcsl_kalimba": "kalimba", "vcsl_xylo": "marimba"}


def _sans_echantillons(r, fixe):
    """Recorded instruments that are not downloaded are replaced by their synthesized counterpart, everywhere in
    the recipe (a format may pick one for its own sounds); one the user fixed by hand is an error instead."""
    dispo = set(_vcsl())

    def parcourir(d, prefixe):
        for k, v in list(d.items()):
            ch = f"{prefixe}{k}"
            if isinstance(v, dict):
                parcourir(v, ch + ".")
            elif isinstance(v, str) and v.startswith("vcsl_") and v not in dispo:
                if ch in fixe:
                    raise ValueError(f"recorded instrument {v} is not downloaded: run ./sim samples download first")
                d[k] = SUBSTITUTS.get(v, "marimba")

    for cle in ("mecanique", "son"):
        if isinstance(r.get(cle), dict):
            parcourir(r[cle], cle + ".")


def _norm(t):
    import re
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def _textes_concurrents():
    """Hooks the generator must never reuse: data/blocked-hooks.txt (overused hooks) plus
    blocked-hooks.txt in the work folder (add your own, one per line; lines starting with # are ignored)."""
    out = set()
    for f in (RACINE / "data" / "blocked-hooks.txt", config.home() / "blocked-hooks.txt"):
        if f.exists():
            out |= {_norm(l) for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")}
    return out


def accroche_libre(a):
    """True if the hook is neither identical to nor contained in (or containing) a blocked hook."""
    n = _norm(a)
    for c in _textes_concurrents():
        if n == c or (len(c) > 12 and c in n) or (len(n) > 12 and n in c):
            return False
    return True


def legende(r):
    mod = module(r["format"])
    base = mod.legende(r) if hasattr(mod, "legende") else r["texte"]["accroche"]
    tags = ["#satisfying", "#physics", "#simulation"]
    if r["son"].get("mode") == "melodie":
        tags.append("#guessthesong")
    tags += getattr(mod, "HASHTAGS", ["#bouncingball"])
    vus = []
    for t in tags:
        if t not in vus:
            vus.append(t)
    return base, vus[:5]


def nouvel_id():
    j = date.today().isoformat()
    RENDUS.mkdir(parents=True, exist_ok=True)
    # highest existing number + 1 (never a count: after a deletion a count would reuse a folder)
    nums = [int(p.name.rsplit("-", 1)[1]) for p in RENDUS.glob(f"{j}-*") if p.is_dir() and p.name.rsplit("-", 1)[1].isdigit()]
    n = max(nums, default=0) + 1
    d = RENDUS / f"{j}-{n:03d}"
    d.mkdir(parents=True, exist_ok=False)       # fail rather than overwrite
    return d.name


def sauver(r, dossier):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "recipe.json").write_text(json.dumps(recipe_keys.to_file(r), ensure_ascii=False, indent=1))
    return dossier / "recipe.json"


def charger(dossier):
    f = Path(dossier) / "recipe.json"
    if not f.exists() and (Path(dossier) / "recette.json").exists():
        f = Path(dossier) / "recette.json"     # render folders made before version 1.0.0
    return recipe_keys.to_engine(json.loads(f.read_text()))      # English keys, or the French ones of 1.0


def variante(r, changements):
    """Remake a winner with one or two axes changed. New seed (the same images would be repetitive content), hook,
    duration and format settings computed again; a change of format starts from a new recipe that keeps the
    parent's sound and style."""
    import random as _r
    changements = {recipe_keys.path_to_engine(k): v for k, v in changements.items()}
    graine = _r.SystemRandom().randrange(1, 10 ** 6)
    rng = _r.Random(graine)
    fmt = nom_format(changements.get("format", r["format"]))
    if fmt != nom_format(r["format"]):
        garder = ("son.mode", "son.melodie", "son.instrument", "son.teaser", "son.progression", "style.palette",
                  "texte.style")
        fixe = {k: lire(r, k) for k in garder if lire(r, k) is not None}
        if fixe.get("son.mode") not in ("melodie", "harmonie", "combo", "montee"):
            fixe.pop("son.mode", None)          # sound mode of the old format (dominoes, metronome...): not copied
        fixe.update({k: v for k, v in changements.items() if k != "format"})
        if "son.mode" not in changements and ("son.melodie" in changements or "son.teaser" in changements):
            fixe["son.mode"] = "melodie"            # the parent's harmony mode must not swallow the asked melody
        elif "son.mode" not in changements and "son.progression" in changements:
            fixe["son.mode"] = "harmonie"
        v = tirer(fmt, graine, fixe={k: json.dumps(x) if not isinstance(x, str) else x for k, x in fixe.items()},
                  tester=list(changements))
    else:
        v = copy.deepcopy(r)
        for k in ("seed", "score", "id"):
            v.pop(k, None)
        v["graine_recette"] = graine
        fixe = dict(changements)
        _verifier_fixe(fixe, v)
        if nom_format(v["format"]) in MELODIQUES:
            _mode_pour(fixe, v["son"], rng)
        for ax, val in fixe.items():
            poser(v, ax, _valeur(val))
        _finaliser(v, rng, fixe, accroche_parent=r["texte"]["accroche"])
        v["axes_testes"] = list(changements)
        v["legende"], v["hashtags"] = legende(v)
    v["parent"] = r.get("id")
    return v
