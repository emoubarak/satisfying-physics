#!/usr/bin/env python3
"""Journal of posted videos and hook sources. Run: .venv/bin/python tests/test_journal.py (no network)."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="sp-journal-"))
os.environ["SP_HOME"] = str(TMP)
os.environ.pop("SP_RENDERS", None)
os.environ.pop("SP_HOOK_SOURCES", None)
os.environ.pop("SP_STATS_COMMAND", None)
sys.path.insert(0, str(ROOT))
from sp import hooks, journal, recipe as RC  # noqa: E402

n_ok = n_ko = 0


def ok(cond, msg):
    global n_ok, n_ko
    print(("OK   " if cond else "FAIL ") + msg)
    n_ok += bool(cond)
    n_ko += not cond


old = TMP / "renders" / "v1"
old.mkdir(parents=True)
r = RC.tirer("arena", 7)
r["format"] = "arene"
(old / "recette.json").write_text(json.dumps(r))
new = TMP / "renders" / "v2"
new.mkdir()
RC.sauver(RC.tirer("pendulums", 3), new)

journal.publish("v1", "https://x/1")
journal.publish("v2", "https://x/2")
rows = journal.read()
rows[0].update(vues=1000, likes=50)
journal.write(rows)
journal.publish("v1", "https://x/3")
rows = {x["id"]: x for x in journal.read()}
ok(rows["v1"]["vues"] == "1000" and rows["v1"]["url"] == "https://x/3" and rows["v1"]["format"] == "arena",
   "publishing again keeps the numbers; a French format name is mapped")
ok("no collector" in journal.stats(), "stats without a collector reads nothing")

fake = TMP / "collector.py"
fake.write_text("import json, sys\nfor u in sys.argv[1:]:\n    print('noise')\n"
                "    print(json.dumps({'url': u, 'views': 2000, 'likes': 100, 'saves': 4}))\n")
os.environ["SP_STATS_COMMAND"] = f"{sys.executable} {fake}"
ok(journal.stats().startswith("2 of 2"), "stats reads one JSON line per URL")
rows = journal.read()
ok(all(x["vues"] == "2000" and x["favoris"] == "4" for x in rows), "English number names are accepted")
ok(len((TMP / "journal-releves.tsv").read_text().splitlines()) == 3, "each reading keeps its history line")
ok("2 videos with numbers" in journal.analyse() and "no verdict" in journal.analyse(), "analysis, no verdict under 5")

header = (TMP / "journal.tsv").read_text().splitlines()[0].split("\t")
ok("views" in header and "hook" in header and "vues" not in header, "a new journal has English columns")
french = TMP / "journal.tsv"
french.write_text("id\tdate_post\turl\taccroche\tvues\tlikes\taxes_testes\n"
                  "old\t2026-01-01\thttps://x/9\tKept hook\t10\t1\tmecanique.regle\n")
ok(journal.read()[0]["vues"] == "10", "a 1.0 journal is read")
journal.publish("v2", "https://x/4")
text = french.read_text()
ok("accroche" in text.splitlines()[0] and "views" not in text.splitlines()[0] and "Kept hook" in text
   and "mecanique.regle" in text, "a 1.0 journal keeps its columns and its rows")
french.unlink()
journal.publish("v1", "https://x/3")
journal.publish("v2", "https://x/2")
rows = journal.read()
rows[0].update(vues=2000, likes=100)
rows[1].update(vues=2000, likes=100)
journal.write(rows)

ok(hooks.refresh() is None and not (TMP / "blocked-hooks.txt").exists(), "without sources, nothing is written")
(TMP / "list.txt").write_text("# comment\nCan this marble survive the maze\n")
(TMP / "watch").mkdir()
(TMP / "watch" / "videos.tsv").write_text("caption\nOnly one colour will remain #fyp\nshort #x\n")
os.environ["SP_HOOK_SOURCES"] = f"list.txt{os.pathsep}watch/*.tsv"
hooks.refresh()
ok(not RC.accroche_libre("Can this marble survive the maze?"), "a hook from a text source is refused")
ok(not RC.accroche_libre("Only one colour will remain"), "a caption from a TSV source is refused")
ok("short" not in (TMP / "blocked-hooks.txt").read_text(), "short captions are not hooks")

out = subprocess.run([sys.executable, "-W", "ignore", "-m", "sp.cli", "analyse"], cwd=ROOT, capture_output=True, text=True)
ok(out.returncode == 0 and "2 videos" in out.stdout, "the journal commands go through ./sim")

print(f"\n{n_ok}/{n_ok + n_ko} OK")
sys.exit(1 if n_ko else 0)
