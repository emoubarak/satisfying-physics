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

ROOT_DIR = config.ROOT
RENDERS = config.renders()
FORMATS = ["escape", "arena", "merge", "pendulums", "metronomes", "dominoes", "galton",
           "race", "territory", "duel", "chaos", "sand"]
# the French names of the original engine stay accepted everywhere a format name comes in (--format, old recipes)
ALIASES = {"evasion": "escape", "arene": "arena", "fusion": "merge", "pendules": "pendulums", "dominos": "dominoes",
           "course": "race", "territoire": "territory", "sable": "sand", "ring-escape": "escape", "colour-war": "territory",
           "color-war": "territory", "domino": "dominoes", "pendulum": "pendulums"}


def format_name(fmt):
    """Canonical (English) format name: accepts the French names of the original engine and a few spellings."""
    f = str(fmt).strip().lower()
    return ALIASES.get(f, f)


ACTIVE_FORMATS = [f for f in FORMATS if (Path(__file__).parent / "formats" / f"{f}.py").exists()]
# two families: "escalade" (intensity must build up to a final peak) and
# "ordre" (the pleasure comes from order emerging: pendulums, metronomes), which skip the density build-up check
ESCALATING_FORMATS = {"escape", "arena", "merge", "dominoes", "galton", "duel", "territory", "sand", "race", "chaos"}
def _weights():
    """Default draw: every format equally likely (`--format` picks one). SP_FORMAT_WEIGHTS='{"pendulums": 0.34, "arena": 0.33}'
    sets the weights (a format that is not listed is never drawn); anything unusable falls back to equal weights."""
    raw = os.environ.get("SP_FORMAT_WEIGHTS", "").strip()
    if raw:
        try:
            w = json.loads(raw)
            p = {f: float(w.get(f, 0.0)) for f in FORMATS}
            if any(p[f] > 0 for f in ACTIVE_FORMATS):
                return p
        except (ValueError, TypeError, AttributeError):
            pass
    return {f: 1.0 for f in FORMATS}


FORMAT_WEIGHTS = _weights()


def _vcsl():
    """Recorded VCSL instruments (CC0) when downloaded (`./sim samples download`), counted twice (more natural)."""
    try:
        from .audio.samples import available
        return available() * 2
    except Exception:
        return []


COSMETICS = {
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

MAJOR_AXES = {
    "duree": [62, 65, 68, 72],
    "son.mode": ["melodie", "melodie", "melodie", "harmonie", "combo"],
    "son.melodie": ["fur_elise", "roi_montagne", "korobeiniki", "ode_joie", "marche_turque", "menuet_sol",
                    "petite_musique", "entertainer", "twinkle", "shchedryk", "jingle_bells"],
    "son.progression": ["canon", "clair_lune_sonate", "pentatonique"],
    "son.teaser": [0, 5, 9],                     # teased melody: a motif of n notes, the full tune at the finale
}


def module(fmt):
    return importlib.import_module(f"sp.formats.{format_name(fmt)}")


def put_path(d, path_to, val):
    ks = path_to.split(".")
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = val


def read_path(d, path_to, fallback=None):
    for k in path_to.split("."):
        if not isinstance(d, dict) or k not in d:
            return fallback
        d = d[k]
    return d


def _value_of(txt):
    try:
        return json.loads(txt)
    except (json.JSONDecodeError, TypeError):
        return txt


# formats whose hits play a tune: son.melodie, son.mode, son.teaser and son.progression apply to them only
MELODIC = {"escape", "arena", "merge", "galton"}
DOCUMENTED = {"son.melodie", "son.mode", "son.teaser", "son.progression", "son.instrument", "son.reverb", "style.palette",
              "style.motif", "texte.style", "texte.accroche", "duree"}


def _check_fixed(fixed, r):
    """Refuse an unknown value of an enumerated axis (otherwise the mixer crashes minutes later, after the director) and
    warn about an axis the recipe does not have (it would be recorded and ignored)."""
    import sys
    from .audio.melodies import MELODIES, PROGRESSIONS
    from .audio.synth import INSTRUMENTS
    from .audio.samples import available
    from .style import PALETTES
    choices = {"son.melodie": sorted(MELODIES), "son.progression": sorted(PROGRESSIONS),
             "son.mode": ["melodie", "harmonie", "combo", "montee"], "style.palette": sorted(PALETTES),
             "texte.style": ["contour", "etiquette", "simple"],
             "son.instrument": sorted(INSTRUMENTS) + sorted(available())}
    for ax, v in (fixed or {}).items():
        val = str(_value_of(v))
        if ax in choices and val not in choices[ax]:
            help_text = " Recorded instruments need ./sim samples download first." if val.startswith("vcsl_") else ""
            raise ValueError(f"{recipe_keys.path_to_file(ax)}={val}: unknown value.{help_text} Valid values: {', '.join(choices[ax])}")
        if ax not in DOCUMENTED and read_path(r, ax) is None:
            meca = ", ".join(sorted(recipe_keys.MECHANICS.get(k, k) for k in r.get("mecanique", {}) if not k.startswith("_")))
            print(f"warning: {recipe_keys.path_to_file(ax)} is not a setting of the {r['format']} format, it will probably have no effect "
                  f"(mechanics of this format: {meca})", file=sys.stderr)


def _mode_for(fixed, sound, rng):
    """A melody (or a chord progression) asked for without a sound mode: switch to the mode that plays it, otherwise
    the drawn mode (harmony or combo, 2 times out of 5) would silently ignore it."""
    if "son.mode" in fixed:
        return
    if "son.melodie" in fixed or "son.teaser" in fixed:
        if sound.get("mode") != "melodie":
            sound["mode"] = "melodie"
            sound.setdefault("teaser", rng.choice(MAJOR_AXES["son.teaser"]))
    elif "son.progression" in fixed and sound.get("mode") != "harmonie":
        sound["mode"] = "harmonie"


def draw(fmt, seed_value, fixed=None, tested=None):
    """A complete recipe. fixe: {"path.axis": value} imposed by the user. tester: major axes changed on purpose."""
    rng = random.Random(seed_value)
    fixed = {recipe_keys.path_to_engine(k): v for k, v in (fixed or {}).items()} or None
    tested = [recipe_keys.path_to_engine(k) for k in tested or []]
    fmt = format_name(fmt)
    mod = module(fmt)
    r = {
        "format": fmt, "graine_recette": seed_value, "fps": 60,
        "duree": rng.choice(MAJOR_AXES["duree"]),
        "mecanique": mod.design_space(rng),
        "style": {"anneaux": "degrade", "balle": "#ffffff", "lueur": True},
        "son": {"declencheurs": ["rebond"], "mode": "melodie", "melodie": rng.choice(MAJOR_AXES["son.melodie"])},
        "texte": {"langue": "en"},
    }
    for ax, vals in COSMETICS.items():
        put_path(r, ax, rng.choice(vals))
    r["son"]["mode"] = rng.choice(MAJOR_AXES["son.mode"])
    r["son"]["acceleration"] = 0.6 if fmt in ESCALATING_FORMATS else 0.0
    _check_fixed(fixed, r)
    if fmt in MELODIC:
        _mode_for(fixed or {}, r["son"], rng)
    if r["son"]["mode"] == "melodie":
        r["son"].setdefault("teaser", rng.choice(MAJOR_AXES["son.teaser"]))
    if r["son"]["mode"] == "harmonie":
        r["son"]["progression"] = rng.choice(MAJOR_AXES["son.progression"])
    for ax, v in (fixed or {}).items():
        put_path(r, ax, _value_of(v))
    _finalise(r, rng, fixed or {})
    r["axes_testes"] = list(tested or [])
    r["axes_fixes"] = sorted((fixed or {}).keys())
    r["legende"], r["hashtags"] = caption(r)
    return r


def _finalise(r, rng, fixed, parent_hook=None):
    """What depends on the mechanics: format settings, duration, hook (refused if it copies a known hook)."""
    mod = module(r["format"])
    if hasattr(mod, "adjust"):
        mod.adjust(r, rng)
    for ax, v in fixed.items():                  # values fixed by the user win over the format's own settings
        put_path(r, ax, _value_of(v))
    if hasattr(mod, "normalise"):              # values that depend on a fixed value (geometry, rule)
        mod.normalise(r, fixed, rng)
    if hasattr(mod, "validate"):
        mod.validate(r)
    _without_samples(r, fixed)
    ch = read_path(r, "mecanique.chrono")
    if ch and "duree" not in fixed:
        r["duree"] = ch + 2.5          # the outcome lands 2 s before the timer ends: a 4 to 5 s ending, no more
    if "texte.accroche" in fixed:
        if not hook_is_free(r["texte"]["accroche"]):
            raise ValueError(f"hook refused, it copies a known hook from data/blocked-hooks.txt: {r['texte']['accroche']!r}")
        return
    acc = [a for a in mod.hooks(r["mecanique"], rng) if hook_is_free(a)]
    if not acc:
        raise ValueError(f"every hook of {r['format']} copies a blocked hook: write your own with --fix text.hook=...")
    # a variant keeps its parent's hook when it still describes the video, otherwise it takes a correct one
    r["texte"]["accroche"] = parent_hook if parent_hook in acc else rng.choice(acc)


SUBSTITUTES = {"vcsl_glock": "glass", "vcsl_marimba": "marimba", "vcsl_kalimba": "kalimba", "vcsl_xylo": "marimba"}


def _without_samples(r, fixed):
    """Recorded instruments that are not downloaded are replaced by their synthesized counterpart, everywhere in
    the recipe (a format may pick one for its own sounds); one the user fixed by hand is an error instead."""
    dispo = set(_vcsl())

    def walk(d, prefix_text):
        for k, v in list(d.items()):
            ch = f"{prefix_text}{k}"
            if isinstance(v, dict):
                walk(v, ch + ".")
            elif isinstance(v, str) and v.startswith("vcsl_") and v not in dispo:
                if ch in fixed:
                    raise ValueError(f"recorded instrument {v} is not downloaded: run ./sim samples download first")
                d[k] = SUBSTITUTES.get(v, "marimba")

    for key in ("mecanique", "son"):
        if isinstance(r.get(key), dict):
            walk(r[key], key + ".")


def _norm(t):
    import re
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def _blocked_texts():
    """Hooks the generator must never reuse: data/blocked-hooks.txt (overused hooks) plus
    blocked-hooks.txt in the work folder (add your own, one per line; lines starting with # are ignored)."""
    out = set()
    for f in (ROOT_DIR / "data" / "blocked-hooks.txt", config.home() / "blocked-hooks.txt"):
        if f.exists():
            out |= {_norm(l) for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")}
    return out


def hook_is_free(a):
    """True if the hook is neither identical to nor contained in (or containing) a blocked hook."""
    n = _norm(a)
    for c in _blocked_texts():
        if n == c or (len(c) > 12 and c in n) or (len(n) > 12 and n in c):
            return False
    return True


def caption(r):
    mod = module(r["format"])
    base = mod.caption(r) if hasattr(mod, "caption") else r["texte"]["accroche"]
    tags = ["#satisfying", "#physics", "#simulation"]
    if r["son"].get("mode") == "melodie":
        tags.append("#guessthesong")
    tags += getattr(mod, "HASHTAGS", ["#bouncingball"])
    seen_tags = []
    for t in tags:
        if t not in seen_tags:
            seen_tags.append(t)
    return base, seen_tags[:5]


def new_id():
    j = date.today().isoformat()
    RENDERS.mkdir(parents=True, exist_ok=True)
    # highest existing number + 1 (never a count: after a deletion a count would reuse a folder)
    nums = [int(p.name.rsplit("-", 1)[1]) for p in RENDERS.glob(f"{j}-*") if p.is_dir() and p.name.rsplit("-", 1)[1].isdigit()]
    n = max(nums, default=0) + 1
    d = RENDERS / f"{j}-{n:03d}"
    d.mkdir(parents=True, exist_ok=False)       # fail rather than overwrite
    return d.name


def save(r, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "recipe.json").write_text(json.dumps(recipe_keys.to_file(r), ensure_ascii=False, indent=1))
    return folder / "recipe.json"


def load_saved(folder):
    f = Path(folder) / "recipe.json"
    if not f.exists() and (Path(folder) / "recette.json").exists():
        f = Path(folder) / "recette.json"     # render folders made before version 1.0.0
    return recipe_keys.to_engine(json.loads(f.read_text()))      # English keys, or the French ones of 1.0


def variant(r, lead_changes):
    """Remake a winner with one or two axes changed. New seed (the same images would be repetitive content), hook,
    duration and format settings computed again; a change of format starts from a new recipe that keeps the
    parent's sound and style."""
    import random as _r
    lead_changes = {recipe_keys.path_to_engine(k): v for k, v in lead_changes.items()}
    seed_value = _r.SystemRandom().randrange(1, 10 ** 6)
    rng = _r.Random(seed_value)
    fmt = format_name(lead_changes.get("format", r["format"]))
    if fmt != format_name(r["format"]):
        keep_keys = ("son.mode", "son.melodie", "son.instrument", "son.teaser", "son.progression", "style.palette",
                  "texte.style")
        fixed = {k: read_path(r, k) for k in keep_keys if read_path(r, k) is not None}
        if fixed.get("son.mode") not in ("melodie", "harmonie", "combo", "montee"):
            fixed.pop("son.mode", None)          # sound mode of the old format (dominoes, metronome...): not copied
        fixed.update({k: v for k, v in lead_changes.items() if k != "format"})
        if "son.mode" not in lead_changes and ("son.melodie" in lead_changes or "son.teaser" in lead_changes):
            fixed["son.mode"] = "melodie"            # the parent's harmony mode must not swallow the asked melody
        elif "son.mode" not in lead_changes and "son.progression" in lead_changes:
            fixed["son.mode"] = "harmonie"
        v = draw(fmt, seed_value, fixed={k: json.dumps(x) if not isinstance(x, str) else x for k, x in fixed.items()},
                  tested=list(lead_changes))
    else:
        v = copy.deepcopy(r)
        for k in ("seed", "score", "id"):
            v.pop(k, None)
        v["graine_recette"] = seed_value
        fixed = dict(lead_changes)
        _check_fixed(fixed, v)
        if format_name(v["format"]) in MELODIC:
            _mode_for(fixed, v["son"], rng)
        for ax, val in fixed.items():
            put_path(v, ax, _value_of(val))
        _finalise(v, rng, fixed, parent_hook=r["texte"]["accroche"])
        v["axes_testes"] = list(lead_changes)
        v["legende"], v["hashtags"] = caption(v)
    v["parent"] = r.get("id")
    return v
