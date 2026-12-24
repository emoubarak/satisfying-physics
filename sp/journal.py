"""Optional journal of the videos you posted, their public numbers, and which design choices did better.

`./sim publish <id> <url>`, `./sim stats`, `./sim analyze`. The journal is <work folder>/journal.tsv; every reading of
the numbers is also appended to journal-releves.tsv. A new journal has English columns (views, comments, saves, shares,
followers, hook...). A journal of version 1.0 (French columns) is read the same way and keeps its own columns.

This tool reads no platform by itself. `stats` runs the command in SP_STATS_COMMAND with the post URLs as arguments and
reads one JSON object per line on its standard output: {"url": ..., "views": ..., "likes": ..., ...} (the French names
vues, commentaires, favoris, partages and abonnes are accepted too). Nothing is posted anywhere.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import statistics
import subprocess
from datetime import date

from . import config, recipe_keys
from . import recipe as RC

COLS = ["id", "date_post", "url", "format", "axes_testes", "duree", "issue", "balles", "son_mode", "melodie",
        "instrument", "teaser", "regle", "texte_style", "palette", "accroche", "vues", "likes", "commentaires",
        "favoris", "partages", "abonnes", "date_releve", "retention_moy_s", "pct_fin", "notes"]
NUMBERS = ["vues", "likes", "commentaires", "favoris", "partages", "abonnes"]
ENGLISH = {"views": "vues", "comments": "commentaires", "saves": "favoris", "shares": "partages",
           "followers": "abonnes"}
ANALYSED = ["format", "regle", "duree", "issue", "balles", "son_mode", "melodie", "instrument", "teaser",
            "texte_style", "palette", "accroche"]
HISTORY_COLS = ["id", "date_releve", "jours_apres_post", *NUMBERS]


# engine column name -> column of a new journal. The engine keeps the 1.0 names in memory.
FILE_COLS = {"date_post": "post_date", "axes_testes": "tested_axes", "duree": "duration", "issue": "outcome",
             "balles": "balls", "son_mode": "sound_mode", "melodie": "melody", "regle": "rule",
             "texte_style": "text_style", "accroche": "hook", "vues": "views", "commentaires": "comments",
             "favoris": "saves", "partages": "shares", "abonnes": "followers", "date_releve": "read_date",
             "retention_moy_s": "avg_retention_s", "pct_fin": "completion_pct", "jours_apres_post": "days_after_post"}
ENGINE_COLS = {new: old for old, new in FILE_COLS.items()}


def _french(file):
    """True when `file` exists with the French columns of version 1.0: it is then written back that way."""
    if not file.exists():
        return False
    with open(file, encoding="utf-8") as f:
        header = f.readline().rstrip("\r\n").split("\t")
    return any(name in FILE_COLS for name in header)


def _append(file, columns, rows, header, french):
    """`rows` (engine names) under the columns of the file's language."""
    name = (lambda c: c) if french else (lambda c: FILE_COLS.get(c, c))
    w = csv.DictWriter(file, fieldnames=[name(c) for c in columns], delimiter="\t", extrasaction="ignore")
    if header:
        w.writeheader()
    for row in rows:
        out = dict(row)
        if not french and out.get("axes_testes"):
            out["axes_testes"] = ",".join(recipe_keys.path_to_file(a) for a in out["axes_testes"].split(","))
        w.writerow({name(k): v for k, v in out.items()})


def path():
    return config.home() / "journal.tsv"


def read():
    if not path().exists():
        return []
    with open(path(), newline="", encoding="utf-8") as f:
        rows = [{ENGINE_COLS.get(k, k): v for k, v in row.items()} for row in csv.DictReader(f, delimiter="\t")]
    for row in rows:   # French and English format names are the same format
        if row.get("format"):
            row["format"] = RC.format_name(row["format"])
    return rows


def write(rows):
    path().parent.mkdir(parents=True, exist_ok=True)
    french = _french(path())
    with open(path(), "w", newline="", encoding="utf-8") as f:
        _append(f, COLS, rows, True, french)


def publish(vid, url, posted=None):
    """Add (or update) a posted video. Publishing again to fix the URL keeps its numbers."""
    r = RC.load_saved(RC.RENDERS / vid)
    rows = read()
    old = next((x for x in rows if x["id"] == vid), {})
    rows = [x for x in rows if x["id"] != vid]
    mode = RC.read_path(r, "son.mode", "")
    rows.append({
        **{k: old.get(k, "") for k in (*NUMBERS, "date_releve", "retention_moy_s", "pct_fin", "notes")},
        "id": vid, "date_post": posted or date.today().isoformat(), "url": url, "format": RC.format_name(r["format"]),
        "axes_testes": ",".join(r.get("axes_testes", [])), "duree": r["duree"],
        "issue": RC.read_path(r, "mecanique.issue", ""), "balles": RC.read_path(r, "mecanique.balles", ""), "son_mode": mode,
        "melodie": RC.read_path(r, "son.melodie" if mode == "melodie" else "son.progression", ""),
        "instrument": RC.read_path(r, "son.instrument", ""), "teaser": RC.read_path(r, "son.teaser", 0) or 0,
        "regle": RC.read_path(r, "mecanique.regle", ""), "texte_style": RC.read_path(r, "texte.style", ""),
        "palette": RC.read_path(r, "style.palette", ""), "accroche": r["texte"]["accroche"],
    })
    write(rows)
    return rows[-1]


def stats():
    command = os.environ.get("SP_STATS_COMMAND", "").strip()
    if not command:
        return "no collector: set SP_STATS_COMMAND (see sp/journal.py), or type the numbers into journal.tsv"
    rows = read()
    urls = [x["url"] for x in rows if x.get("url", "").startswith("http")]
    if not urls:
        return "no URL in the journal"
    out = subprocess.run([*shlex.split(command), *urls], capture_output=True, text=True, cwd=config.home())
    found = {}
    for line in out.stdout.splitlines():
        try:
            v = json.loads(line)
            found[v["url"]] = {ENGLISH.get(k, k): x for k, x in v.items()}
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    history = config.home() / "journal-releves.tsv"
    n = 0
    for row in rows:
        v = found.get(row.get("url"))
        if not v:
            continue
        n += 1
        row.update({k: v[k] for k in NUMBERS if k in v}, date_releve=date.today().isoformat())
        try:
            days = (date.today() - date.fromisoformat(row["date_post"])).days
        except ValueError:
            days = ""
        new = not history.exists()
        french = _french(history) if not new else _french(path())
        with open(history, "a", newline="", encoding="utf-8") as f:
            _append(f, HISTORY_COLS, [{**row, "jours_apres_post": days}], new, french)
    write(rows)
    if out.returncode:
        print(out.stderr[-500:])
    return f"{n} of {len(urls)} videos read -> {path()}"


def _engagement(row):
    v = float(row.get("vues") or 0)
    if v <= 0:
        return None
    return (2 * float(row.get("favoris") or 0) + 3 * float(row.get("partages") or 0)
            + 2 * float(row.get("commentaires") or 0) + float(row.get("likes") or 0)) / v


def analyze(min_n=5):
    rows = [x for x in read() if x.get("vues") and float(x["vues"]) > 0]
    if not rows:
        return "nothing to analyse: publish videos, then `./sim stats`"
    out = [f"{len(rows)} videos with numbers.\n",
           "Score = (likes + 2 saves + 3 shares + 2 comments) / views; views as the median.\n"]
    score = lambda x: _engagement(x) or 0
    for axis in ANALYSED:
        groups = {}
        for row in rows:
            groups.setdefault(row.get(axis, ""), []).append(row)
        if len(groups) < 2:
            continue
        out.append(f"\n## {FILE_COLS.get(axis, axis)}")
        for value, members in sorted(groups.items(), key=lambda kv: -statistics.median([score(x) for x in kv[1]])):
            verdict = "" if len(members) >= min_n else f"  (only {len(members)} video(s): no verdict)"
            out.append(f"- {value or '(empty)'}: n={len(members)}, median engagement "
                       f"{statistics.median([score(x) for x in members]):.3f}, median views "
                       f"{int(statistics.median([float(x['vues']) for x in members]))}{verdict}")
    best = sorted(rows, key=lambda x: -score(x))[:3]
    out.append("\n## Worth a variant (change one axis): " + ", ".join(f"{x['id']} ({score(x):.3f})" for x in best))
    return "\n".join(out)


COMMANDS = {"publish": "publish", "publie": "publish", "stats": "stats", "analyze": "analyze", "analyse": "analyze"}


def main(argv):
    ap = argparse.ArgumentParser(prog="./sim", description="journal of posted videos")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("publish", aliases=["publie"])
    p.add_argument("id")
    p.add_argument("url")
    p.add_argument("--date")
    sub.add_parser("stats")
    sub.add_parser("analyze", aliases=["analyse"])
    a = ap.parse_args(argv)
    c = COMMANDS[a.cmd]
    if c == "publish":
        row = publish(a.id, a.url, a.date)
        print(f"{row['id']} -> {row['url']} ({path()})")
    else:
        print(stats() if c == "stats" else analyze())
