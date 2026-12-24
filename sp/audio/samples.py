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

BANK = config.samples()
REPO = "https://github.com/sgossner/VCSL"
FOLDERS = {
    "vcsl_marimba": ("Idiophones/Struck Idiophones/Marimba", ["soft", "med", "loud"]),
    "vcsl_glock": ("Idiophones/Struck Idiophones/Glockenspiel", ["medium", "loud"]),
    "vcsl_kalimba": ("Idiophones/Plucked Idiophones/Kalimba, Tanzania", [""]),
    "vcsl_xylo": ("Idiophones/Struck Idiophones/Xylophone/Hard Mallets", ["pp", "ff"]),
}
NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def available():
    return [k for k, (d, _) in FOLDERS.items() if (BANK / d).is_dir() and any((BANK / d).glob("*.wav"))]


def licence_cc0():
    """True if the downloaded bank carries its CC0 licence file."""
    f = BANK / "LICENSE"
    return f.exists() and "CC0" in f.read_text(errors="ignore")[:20000].replace("Zero", "CC0")


def state():
    ok = available()
    rows_of = [f"sample bank: {BANK}"]
    for k in FOLDERS:
        rows_of.append(f"  {k:13s} {'ready' if k in ok else 'missing'}")
    if ok:
        rows_of.append(f"  licence: {'CC0 (LICENSE file found)' if licence_cc0() else 'LICENSE file not found'}")
    else:
        rows_of.append("  run `./sim samples download` to add the recorded instruments (optional, about 150 MB)")
    return "\n".join(rows_of)


def download():
    """Sparse clone of the four instrument folders (about 150 MB). Safe to run again: it only fetches what is missing."""
    if not shutil.which("git"):
        raise RuntimeError("git is required to download the samples (install git, then run this again)")
    BANK.parent.mkdir(parents=True, exist_ok=True)
    folders_list = sorted({d.split("/Hard Mallets")[0] for d, _ in FOLDERS.values()})
    if not (BANK / ".git").exists():
        if BANK.exists() and any(BANK.iterdir()):
            raise RuntimeError(f"{BANK} exists and is not a VCSL clone: move it away first")
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(BANK)], check=True)
    subprocess.run(["git", "-C", str(BANK), "sparse-checkout", "set", *folders_list], check=True)
    _index.cache_clear()
    return state()


def _midi(name_of):
    m = re.search(r"_([A-G])(#?)(-?\d)(?=[_.])", name_of)
    if not m:
        return None
    # VCSL names octaves one octave lower than the MIDI 60 = C4 convention (measured: its "C4" sounds at 523 Hz)
    return 12 * (int(m.group(3)) + 2) + NOTES[m.group(1)] + (1 if m.group(2) else 0)


@functools.lru_cache(maxsize=8)
def _index(instr):
    d, layers = FOLDERS[instr]
    out = []
    for f in sorted((BANK / d).glob("*.wav")):
        m = _midi(f.name)
        if m is None:
            continue
        name_of = f.name.lower()
        c = 0
        for k, mot in enumerate(layers):
            if mot and f"_{mot}" in name_of:
                c = k
        out.append((m, c, f))
    return out


@functools.lru_cache(maxsize=256)
def _load(path_to):
    import soundfile as sf
    x, sr = sf.read(str(path_to), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        n = int(len(x) * SR / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    # start: first sample above -50 dB; end: cut below -60 dB, 2.5 s at most
    pic = np.abs(x).max() + 1e-9
    i0 = int(np.argmax(np.abs(x) > pic * 0.003))
    x = x[max(0, i0 - 24):]
    env = np.abs(x) > pic * 0.001
    end = len(x) - int(np.argmax(env[::-1])) if env.any() else len(x)
    x = x[:min(end, int(SR * 2.5))].astype(np.float64)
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
    layers = len(FOLDERS[instr][1])
    c = min(layers - 1, int((vq / 8) * layers))
    cand = [e for e in idx if e[1] == c] or idx
    m0, _, f = min(cand, key=lambda e: (abs(e[0] - m), e[0] < m))
    # never stretch by more than 6 semitones: beyond that, use another octave (same note name)
    while m - m0 > 6:
        m -= 12
    while m0 - m > 6:
        m += 12
    x = _load(f)
    if m != m0:
        ratio = 2 ** ((m - m0) / 12)
        n = int(len(x) / ratio)
        x = np.interp(np.arange(n) * ratio, np.arange(len(x)), x)
    ref = max(np.abs(_load(e[2])).max() for e in idx if e[1] == layers - 1) if layers > 1 else np.abs(x).max()
    return x / (ref + 1e-9) * (0.6 + 0.4 * vq / 8)
