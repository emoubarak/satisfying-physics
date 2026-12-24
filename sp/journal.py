"""Optional journal of the videos you posted, their public numbers, and which design choices did better.

`./sim publish <id> <url>`, `./sim stats`, `./sim analyze`. The journal is <work folder>/journal.tsv; every reading of
the numbers is also appended to journal-releves.tsv. Column names follow the recipe keys (partly French): vues = views,
commentaires = comments, favoris = saves, partages = shares, abonnes = followers, accroche = hook.

This tool reads no platform by itself. `stats` runs the command in SP_STATS_COMMAND with the post URLs as arguments and
reads one JSON object per line on its standard output: {"url": ..., "vues": ..., "likes": ..., ...} (English names
views, comments, saves, shares and followers are accepted too). Nothing is posted anywhere.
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

from . import config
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


def path():
    return config.home() / "journal.tsv"


def read():
    if not path().exists():
        return []
    with open(path(), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for row in rows:   # French and English format names are the same format
        if row.get("format"):
            row["format"] = RC.nom_format(row["format"])
    return rows


def write(rows):
    path().parent.mkdir(parents=True, exist_ok=True)
    with open(path(), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def publish(vid, url, posted=None):
    """Add (or update) a posted video. Publishing again to fix the URL keeps its numbers."""
    r = RC.charger(RC.RENDUS / vid)
    rows = read()
    old = next((x for x in rows if x["id"] == vid), {})
    rows = [x for x in rows if x["id"] != vid]
    mode = RC.lire(r, "son.mode", "")
    rows.append({
        **{k: old.get(k, "") for k in (*NUMBERS, "date_releve", "retention_moy_s", "pct_fin", "notes")},
        "id": vid, "date_post": posted or date.today().isoformat(), "url": url, "format": RC.nom_format(r["format"]),
        "axes_testes": ",".join(r.get("axes_testes", [])), "duree": r["duree"],
        "issue": RC.lire(r, "mecanique.issue", ""), "balles": RC.lire(r, "mecanique.balles", ""), "son_mode": mode,
        "melodie": RC.lire(r, "son.melodie" if mode == "melodie" else "son.progression", ""),
        "instrument": RC.lire(r, "son.instrument", ""), "teaser": RC.lire(r, "son.teaser", 0) or 0,
        "regle": RC.lire(r, "mecanique.regle", ""), "texte_style": RC.lire(r, "texte.style", ""),
        "palette": RC.lire(r, "style.palette", ""), "accroche": r["texte"]["accroche"],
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
        with open(history, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=HISTORY_COLS, delimiter="\t", extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({**row, "jours_apres_post": days})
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


def analyse(min_n=5):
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
        out.append(f"\n## {axis}")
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
        print(stats() if c == "stats" else analyse())
