"""Optional: build <work folder>/blocked-hooks.txt from your own sources.

SP_HOOK_SOURCES lists files or glob patterns, separated like PATH (":" on Linux), relative to the work folder unless
absolute. A .tsv source gives the text before the hashtags of its `caption` or `legende` column (captions of more than
12 characters); any other file gives one hook per line, lines starting with # ignored. When the variable is set, the
list is rebuilt before every command; when it is not, blocked-hooks.txt is yours and is never touched.
"""
from __future__ import annotations

import csv
import glob
import os
from pathlib import Path

from . import config

HEADER = "# generated from SP_HOOK_SOURCES (sp/hooks.py): do not edit\n"


def collect(patterns: list[str], base: Path) -> list[str]:
    hooks = []
    for pattern in patterns:
        for name in sorted(glob.glob(str(base / Path(pattern).expanduser()), recursive=True)):
            f = Path(name)
            if f.suffix == ".tsv":
                with open(f, newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh, delimiter="\t"):
                        caption = (row.get("caption") or row.get("legende") or "").split("#")[0].strip()
                        if len(caption) > 12:
                            hooks.append(caption)
            elif f.is_file():
                hooks += [l.strip() for l in f.read_text(encoding="utf-8").splitlines()
                          if l.strip() and not l.startswith("#")]
    return list(dict.fromkeys(hooks))


def refresh() -> Path | None:
    patterns = [p for p in os.environ.get("SP_HOOK_SOURCES", "").split(os.pathsep) if p.strip()]
    if not patterns:
        return None
    base = config.home()
    out = base / "blocked-hooks.txt"
    text = HEADER + "\n".join(collect(patterns, base)) + "\n"
    if not out.exists() or out.read_text(encoding="utf-8") != text:
        base.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".blocked-hooks.{os.getpid()}.tmp")   # atomic: a running batch reads it for every hook
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, out)
    return out
