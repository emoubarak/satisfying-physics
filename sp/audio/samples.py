"""Recorded instruments: real notes from VCSL, the Versilian Community Sample Library (CC0 1.0, public domain
dedication, https://github.com/sgossner/VCSL). Optional: the synthesized instruments work without them.

Download (once, about 150 MB): `./sim samples download`. It makes a sparse git clone of the four instrument
folders below into <work folder>/samples/vcsl (git 2.25 or newer). The same thing by hand:
  git clone --depth 1 --filter=blob:none --sparse https://github.com/sgossner/VCSL <work folder>/samples/vcsl
  git -C <work folder>/samples/vcsl sparse-checkout set "Idiophones/Struck Idiophones/Marimba" \
      "Idiophones/Struck Idiophones/Glockenspiel" "Idiophones/Plucked Idiophones/Kalimba, Tanzania" \
      "Idiophones/Struck Idiophones/Xylophone"
Missing notes are made by transposing the nearest recorded note (a few semitones at most).
"""
from __future__ import annotations

import functools
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .. import config
from .synth import SR

BANQUE = config.samples()
DEPOT = "https://github.com/sgossner/VCSL"
DOSSIERS = {
    "vcsl_marimba": ("Idiophones/Struck Idiophones/Marimba", ["soft", "med", "loud"]),
    "vcsl_glock": ("Idiophones/Struck Idiophones/Glockenspiel", ["medium", "loud"]),
    "vcsl_kalimba": ("Idiophones/Plucked Idiophones/Kalimba, Tanzania", [""]),
    "vcsl_xylo": ("Idiophones/Struck Idiophones/Xylophone/Hard Mallets", ["pp", "ff"]),
}
NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def disponibles():
    return [k for k, (d, _) in DOSSIERS.items() if (BANQUE / d).is_dir() and any((BANQUE / d).glob("*.wav"))]


def licence_cc0():
    """True if the downloaded bank carries its CC0 licence file."""
    f = BANQUE / "LICENSE"
    return f.exists() and "CC0" in f.read_text(errors="ignore")[:20000].replace("Zero", "CC0")


def etat():
    ok = disponibles()
    lignes = [f"sample bank: {BANQUE}"]
    for k in DOSSIERS:
        lignes.append(f"  {k:13s} {'ready' if k in ok else 'missing'}")
    if ok:
        lignes.append(f"  licence: {'CC0 (LICENSE file found)' if licence_cc0() else 'LICENSE file not found'}")
    else:
        lignes.append("  run `./sim samples download` to add the recorded instruments (optional, about 150 MB)")
    return "\n".join(lignes)


def telecharger():
    """Sparse clone of the four instrument folders (about 150 MB). Safe to run again: it only fetches what is missing."""
    if not shutil.which("git"):
        raise RuntimeError("git is required to download the samples (install git, then run this again)")
    BANQUE.parent.mkdir(parents=True, exist_ok=True)
    dossiers = sorted({d.split("/Hard Mallets")[0] for d, _ in DOSSIERS.values()})
    if not (BANQUE / ".git").exists():
        if BANQUE.exists() and any(BANQUE.iterdir()):
            raise RuntimeError(f"{BANQUE} exists and is not a VCSL clone: move it away first")
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", DEPOT, str(BANQUE)], check=True)
    subprocess.run(["git", "-C", str(BANQUE), "sparse-checkout", "set", *dossiers], check=True)
    _index.cache_clear()
    return etat()


def _midi(nom):
    m = re.search(r"_([A-G])(#?)(-?\d)(?=[_.])", nom)
    if not m:
        return None
    # VCSL names octaves one octave lower than the MIDI 60 = C4 convention (measured: its "C4" sounds at 523 Hz)
    return 12 * (int(m.group(3)) + 2) + NOTES[m.group(1)] + (1 if m.group(2) else 0)


@functools.lru_cache(maxsize=8)
def _index(instr):
    d, couches = DOSSIERS[instr]
    out = []
    for f in sorted((BANQUE / d).glob("*.wav")):
        m = _midi(f.name)
        if m is None:
            continue
        nom = f.name.lower()
        c = 0
        for k, mot in enumerate(couches):
            if mot and f"_{mot}" in nom:
                c = k
        out.append((m, c, f))
    return out


@functools.lru_cache(maxsize=256)
def _charger(chemin):
    import soundfile as sf
    x, sr = sf.read(str(chemin), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        n = int(len(x) * SR / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    # start: first sample above -50 dB; end: cut below -60 dB, 2.5 s at most
    pic = np.abs(x).max() + 1e-9
    i0 = int(np.argmax(np.abs(x) > pic * 0.003))
    x = x[max(0, i0 - 24):]
    env = np.abs(x) > pic * 0.001
    fin = len(x) - int(np.argmax(env[::-1])) if env.any() else len(x)
    x = x[:min(fin, int(SR * 2.5))].astype(np.float64)
    f = min(len(x), int(SR * 0.008))
    x[-f:] *= np.linspace(1, 0, f)
    return x


@functools.lru_cache(maxsize=2048)
def note(instr, m, vq):
    """MIDI note m, quantized velocity vq (1..8). Normalized per instrument (velocity layers keep their spread)."""
    idx = _index(instr)
    if not idx:
        raise RuntimeError(f"recorded instrument {instr} is not downloaded: run ./sim samples download "
                           f"(or pick a synthesized instrument: marimba, glass, kalimba, cloche, pluck)")
    couches = len(DOSSIERS[instr][1])
    c = min(couches - 1, int((vq / 8) * couches))
    cand = [e for e in idx if e[1] == c] or idx
    m0, _, f = min(cand, key=lambda e: (abs(e[0] - m), e[0] < m))
    # never stretch by more than 6 semitones: beyond that, use another octave (same note name)
    while m - m0 > 6:
        m -= 12
    while m0 - m > 6:
        m += 12
    x = _charger(f)
    if m != m0:
        ratio = 2 ** ((m - m0) / 12)
        n = int(len(x) / ratio)
        x = np.interp(np.arange(n) * ratio, np.arange(len(x)), x)
    ref = max(np.abs(_charger(e[2])).max() for e in idx if e[1] == couches - 1) if couches > 1 else np.abs(x).max()
    return x / (ref + 1e-9) * (0.6 + 0.4 * vq / 8)
