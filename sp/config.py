"""Where things live.

- The repository root holds the code, the fonts and data/blocked-hooks.txt.
- The work folder holds what the user makes and downloads: renders/<id>/ (one folder per video), samples/vcsl/
  (the optional recorded instruments) and blocked-hooks.txt (extra hooks the generator must never reuse).
  Default: ~/satisfying-physics. Change it with `./sim --workdir <folder> ...` or the SP_HOME environment variable;
  SP_RENDERS and SP_SAMPLES point renders/ and the instrument bank somewhere else.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRODUCT = "satisfying-physics"
VERSION = "1.0.4"


def home() -> Path:
    return Path(os.environ.get("SP_HOME") or (Path.home() / "satisfying-physics")).expanduser().resolve()


def renders() -> Path:
    """renders/ in the work folder, or SP_RENDERS (the videos live somewhere else, e.g. an existing archive)."""
    return Path(os.environ["SP_RENDERS"]).expanduser().resolve() if os.environ.get("SP_RENDERS") else home() / "renders"


def samples() -> Path:
    """samples/vcsl in the work folder, or SP_SAMPLES (an existing instrument bank)."""
    return Path(os.environ["SP_SAMPLES"]).expanduser().resolve() if os.environ.get("SP_SAMPLES") else home() / "samples" / "vcsl"
