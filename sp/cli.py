"""Command line: ./sim <command>. Run `./sim --help` or see README.md.

Commands (the French names of the original engine still work as aliases: lot, nouveau, realiser, rendre,
controler, variante, compil; so do the French format names: sable, pendules, arene...):
  batch     draw N recipes, direct them, render, check (the whole chain)
  new       draw recipes only (renders/<id>/recipe.json)
  direct    play a recipe on N seeds and keep the best take (the director)
  render    render a directed recipe (video, sound, cover, caption, contact sheet, check)
  check     check a rendered video again
  variant   remake a video with one or two axes changed
  compile   join videos into a 16:9 YouTube compilation (blurred background or side by side, -14 LUFS, end card)
  formats   list the formats
  samples   status or download of the optional recorded instruments (VCSL, CC0)
"""
from __future__ import annotations

import os
import sys


def _workdir_before_import(argv):
    """--workdir must be known before the engine modules compute their paths."""
    for k, a in enumerate(argv):
        if a == "--workdir" and k + 1 < len(argv):
            os.environ["SP_HOME"] = argv[k + 1]
            del argv[k:k + 2]
            return
        if a.startswith("--workdir="):
            os.environ["SP_HOME"] = a.split("=", 1)[1]
            del argv[k]
            return


_workdir_before_import(sys.argv)

from . import settings  # noqa: E402

settings.apply()                      # config.toml, after --workdir and before the engine computes its paths

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from . import config, check as checker, director as director_mod, hooks, journal, recipe as RC, render as renderer  # noqa: E402
from .audio import samples as samples_mod, mix as mixdown  # noqa: E402
from .recording import Recording  # noqa: E402

DESCRIPTIONS = {
    "escape": "a ball escapes a stack of rotating rings, each exit breaks a ring (timer, solo or teams)",
    "arena": "one ring with a gap and a rule that escalates (4 s to escape, +N per escape, each hit spawns a ball)",
    "merge": "numbered balls fall and merge 2+2=4 up to 512, 1024 or 2048",
    "pendulums": "a pendulum wave: 12 to 24 pendulums drift apart and line up again exactly at the end",
    "metronomes": "16 to 49 metronomes on a moving board drift into one beat (Kuramoto sync)",
    "dominoes": "a chain of dominoes, each 1.15 to 1.5 times bigger than the last, ending with a giant",
    "galton": "a Galton board: 450 to 650 balls build the bell curve",
    "race": "a marble race on a tall track, the last marble is eliminated each round",
    "territory": "a colour war: bouncing balls paint cells of a map until one colour takes it",
    "duel": "two armed balls fight (sword, hammer, spear, axe, scythe, boomerang), health bars, KO at the end",
    "chaos": "150 to 1000 double pendulums from almost the same start fan out, then rewind exactly",
    "sand": "coloured sand poured into a jar, glass, bottle or flask, up to the fill line; sand colours are the format's own axis mecanique.teintes (arcenciel, pastel, coucher, ocean, bonbon), style.palette only colours the decor",
}


def _file_of(d, name_of):
    """A file of a render folder; folders made before version 1.0.0 used French names (enregistrement.pkl.gz)."""
    legacy_names = {"recording.pkl.gz": "enregistrement.pkl.gz", "recipe.json": "recette.json", "check.json": "controle.json"}
    f = Path(d) / name_of
    if not f.exists() and name_of in legacy_names and (Path(d) / legacy_names[name_of]).exists():
        return Path(d) / legacy_names[name_of]
    return f


def _kv(list_of):
    out = {}
    for x in list_of or []:
        k, sep, v = x.partition("=")
        if not k or not sep:
            raise SystemExit(f"error: expected axis=value, got {x!r} (example: --fix sound.melody=ode_joie)")
        out[k] = v
    return out


def cmd_new(a):
    ids = []
    for k in range(a.n):
        seed_value = a.seed_value + k if a.seed_value is not None else random.SystemRandom().randrange(1, 10 ** 6)
        fmt = a.format or random.Random(seed_value).choices(
            RC.ACTIVE_FORMATS, [RC.FORMAT_WEIGHTS.get(f, 1.0) for f in RC.ACTIVE_FORMATS])[0]
        r = RC.draw(fmt, seed_value, fixed=_kv(a.fixed), tested=a.tested)
        vid = RC.new_id()
        r["id"] = vid
        RC.save(r, RC.RENDERS / vid)
        ids.append(vid)
        sound = r["son"]
        air_t = sound.get("melodie") if sound.get("mode") == "melodie" else sound.get("progression") if sound.get("mode") == "harmonie" else None
        print(f"{vid}: {fmt}, {r['duree']} s, \"{r['texte']['accroche']}\", sound {sound.get('mode')}"
              f"{'/' + air_t if air_t else ''}/{sound['instrument']}, palette {r['style']['palette']}")
    return ids


def cmd_variant(a):
    r = RC.variant(RC.load_saved(RC.RENDERS / a.id), _kv(a.axis))
    vid = RC.new_id()
    r["id"] = vid
    RC.save(r, RC.RENDERS / vid)
    print(f"{vid}: variant of {a.id} ({', '.join(a.axis)}), \"{r['texte']['accroche']}\"")
    print(f"next: ./sim direct {vid} && ./sim render {vid}")
    return [vid]


def _leading_silence(enr, cfg):
    """Mix the soundtrack in a temporary file and measure the silence at the start, as the check does."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        mixdown.mix(enr, cfg, wav)
        return checker.leading_silence(wav)


def direct_one(vid, n=24, workers_count=None, attempts=3):
    """Director, then a gate before the (long) image render: the take must make a sound in its first half second.
    A take that fails the gate is replaced by a new set of seeds, up to `essais` times."""
    d = RC.RENDERS / vid
    r = RC.load_saved(d)
    threshold = getattr(RC.module(r["format"]), "THRESHOLD", 30.0)
    for attempt in range(1, attempts + 1):
        print(f"[{vid}] director: {r['format']}, {n} seeds per round" + (f" (attempt {attempt})" if attempt > 1 else ""))
        enr = director_mod.direct_take(r, n=n, folder=d, workers_count=workers_count)
        vt, g = enr.meta.get("victoire_t"), enr.meta.get("gagnant")
        print(f"[{vid}] best take: seed {r['seed']}, score {r['score']}"
              + (f", finale at {vt:.1f} s" if isinstance(vt, (int, float)) else "")
              + (f", winner {g}" if isinstance(g, str) else ""))
        if r["score"] < threshold:
            RC.save(r, d)
            print(f"[{vid}] FAILED: best score {r['score']} < {threshold} (the outcome misses its moment). No render. Run "
                  f"the same command again (new seeds), add --seeds 32, or change the mechanics with --fix.")
            return False
        sil = _leading_silence(enr, r["son"])
        if sil <= 0.45:
            enr.save(d / "recording.pkl.gz")
            RC.save(r, d)
            return True
        print(f"[{vid}] take rejected before rendering: {sil:.2f} s of silence at the start; trying new seeds")
        r["graine_recette"] = int(r.get("graine_recette", 0)) + 7919
    RC.save(r, d)
    print(f"[{vid}] FAILED: every take starts with silence. Draw another recipe (run ./sim batch again).")
    return False


def _aac_peak(wav):
    """True peak (dBFS) of the soundtrack once encoded in AAC 192k, like the final MP4."""
    with tempfile.TemporaryDirectory() as tmp:
        m4a = Path(tmp) / "essai.m4a"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "aac", "-b:a", "192k", str(m4a)],
                       check=True)
        return checker.loudness_of(m4a)[1]


def render_one(vid, preview=False):
    d = RC.RENDERS / vid
    r = RC.load_saved(d)
    if not _file_of(d, "recording.pkl.gz").exists():
        raise SystemExit(f"[{vid}] not directed yet: run ./sim direct {vid} first")
    enr = Recording.load_saved(_file_of(d, "recording.pkl.gz"))
    mod = RC.module(r["format"])
    t0 = time.time()
    sound = mixdown.mix(enr, r["son"], d / "audio.wav")
    # the AAC encoder and the WAV itself can overshoot by several dB on dense transients (true peak): test-encode,
    # lower the limiter until both the WAV true peak and the AAC peak are under -1 dBFS (mix() holds the loudness)
    for _ in range(3):
        peak_db = _aac_peak(d / "audio.wav")
        wav_peak = checker.loudness_of(d / "audio.wav")[1]
        worst = max([p for p in (peak_db, wav_peak) if p is not None], default=None)
        if worst is None or worst <= -1.0:
            break
        r["son"]["plafond_db"] = round(float(r["son"].get("plafond_db", -2.0)) - (worst + 1.3), 1)
        print(f"[{vid}] test encode peaks at AAC {peak_db} / WAV {wav_peak} dBFS: limiter ceiling lowered to {r['son']['plafond_db']} dBFS")
        sound = mixdown.mix(enr, r["son"], d / "audio.wav")
        RC.save(r, d)
    print(f"[{vid}] sound: {sound['sons']} sounds, {sound['lufs']} LUFS ({time.time() - t0:.0f} s)")
    if preview:
        n = enr.n_frames
        for i in (int(n * 0.02), int(n * 0.5), int(n * 0.93)):
            renderer.frame_png(enr, r, mod, i, d / f"preview-{i:05d}.png")
        print(f"[{vid}] preview frames: {', '.join(sorted(str(p) for p in d.glob('preview-*.png')))}")
        print(f"[{vid}] preview sound: {d / 'audio.wav'}")
        return
    t0 = time.time()
    renderer.render_video(enr, r, mod, d / "video.mp4", wav=d / "audio.wav")
    print(f"[{vid}] video: {d / 'video.mp4'} ({time.time() - t0:.0f} s)")
    # cover: the moment of tension 2 s before the finale (otherwise 60 % of the video); the apps let you pick another
    vt = enr.meta.get("victoire_t")
    iv = int(((vt - 2.0) if vt and vt > 3 else enr.duration * 0.6) * enr.fps)
    renderer.frame_png(enr, r, mod, min(iv, enr.n_frames - 1), d / "cover.png")
    (d / "caption.txt").write_text(r["legende"] + "\n\n" + " ".join(r["hashtags"]) + "\n")
    report_data = checker.check_video(d, d / "video.mp4", enr, sound=sound)
    print(f"[{vid}] check: {report_data['duration_s']} s, {report_data['resolution']}, {report_data['lufs']} LUFS, peak {report_data['true_peak_dbfs']} dBFS")
    print(f"[{vid}] issues: {'; '.join(report_data['issues']) if report_data['issues'] else 'none'}")
    if report_data.get("warnings"):
        print(f"[{vid}] warnings: {'; '.join(report_data['warnings'])}")
    print(f"[{vid}] files: {d / 'video.mp4'}, {d / 'cover.png'}, {d / 'caption.txt'}, {d / 'contact_sheet.jpg'}, "
          f"{d / 'check.json'}")


def cmd_batch(a):
    ids = cmd_new(a)
    facts = []
    for vid in ids:
        if direct_one(vid, a.seeds, a.workers):
            render_one(vid, preview=a.preview)
            facts.append(vid)
    print(f"\n{len(facts)} of {len(ids)} video(s) {'previewed' if a.preview else 'rendered'} in {RC.RENDERS}")
    for v in ids:
        print(f"  {RC.RENDERS / v}" + ("" if v in facts else "  (not rendered)"))
    if len(facts) < len(ids):
        sys.exit(2)


def cmd_compile(a, ap):
    from . import compilation
    if a.segment_seconds is not None and a.segment_seconds < 1:
        ap.error("compile: --seconds needs 1 second or more")
    if a.end_card_lines:                                  # nargs="+" takes every word after --end-card, ids included
        taken = [x for x in a.end_card_lines if (RC.RENDERS / x / "video.mp4").exists()]
        if taken:
            ap.error(f"compile: {', '.join(taken)} read as end card text: put --end-card after the video ids")
    if a.plan:
        if a.ids or a.last is not None or a.group != 1 or a.segment_seconds is not None or a.end_card_lines is not None:
            ap.error("compile: --plan describes every segment; do not add ids, --last, --group, --seconds or "
                     "--end-card (write them in the plan)")
        plan = Path(a.plan).expanduser().resolve()
        if not plan.is_file():
            ap.error(f"compile: plan file not found: {plan}")
        cfg = json.loads(plan.read_text())
        if not isinstance(cfg, dict):
            ap.error("compile: the plan must be a JSON object with \"segments\" (see README.md)")
        cfg["_base"] = str(plan.parent)                  # relative sources are read from the plan's folder
        if a.fps:
            cfg["fps"] = a.fps
        if a.series_title:
            cfg["title"] = a.series_title
        out = a.out_path or str(RC.RENDERS / "compilations" / f"{plan.stem}.mp4")
        info = compilation.build_from_plan(cfg, out)
    else:
        ids = list(a.ids) + (compilation.last_ids(a.last) if a.last is not None else [])
        if not ids:
            ap.error("compile: give video ids, --last N or --plan plan.json")
        end = None if a.end_card_lines is None else ([] if [x.lower() for x in a.end_card_lines] in (["none"], ["aucune"])
                                               else a.end_card_lines)
        out = a.out_path or str(RC.RENDERS / "compilations" / f"compilation-{ids[0]}-{len(ids)}.mp4")
        info = compilation.build_compilation(ids, a.series_title, out, group=a.group, seconds=a.segment_seconds, end_card=end, fps=a.fps)
    print(f"\ncompilation: {info['output']} ({info['duration_s']} s, {info['lufs']} LUFS, true peak "
          f"{info['true_peak_dbfs']} dBTP)")
    print(f"issues: {'; '.join(info['issues']) if info['issues'] else 'none'}")
    if info["warnings"]:
        print(f"warnings: {'; '.join(info['warnings'])}")
    print(f"chapters ({info['chapters_file']}):\n" + "\n".join(info["chapters"]))
    print(f"contact sheet (look at it): {info['contact_sheet']}")
    print(f"details: {Path(info['output']).with_suffix('.json')}")


def cmd_formats(_a):
    print(f"{len(RC.ACTIVE_FORMATS)} formats (./sim batch --format <name>):")
    for f in RC.ACTIVE_FORMATS:
        print(f"  {f:11s} {DESCRIPTIONS.get(f, '')}")
    print(f"\nwork folder: {config.home()}")
    inst = samples_mod.available()
    print("recorded instruments: " + (", ".join(inst) if inst else "none (optional: ./sim samples download)"))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    hooks.refresh()
    if argv and argv[0] in journal.COMMANDS:
        return journal.main(argv)
    ap = argparse.ArgumentParser(
        prog="./sim", description=f"{config.PRODUCT} {config.VERSION}: satisfying physics videos (1080x1920, 60 fps, "
        f"62 to 72 s), a sound on every hit, the best take picked by a director. Work folder: {config.home()} "
        f"(change it with --workdir <folder> or SP_HOME).",
        epilog="Journal of posted videos: ./sim publish <id> <url>, ./sim stats, ./sim analyze. "
        "Example: ./sim batch --format pendulums --n 1")
    ap.add_argument("--version", action="version", version=f"{config.PRODUCT} {config.VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def batch_options(p, batch_flag):
        p.add_argument("--format", type=RC.format_name, choices=RC.ACTIVE_FORMATS,
                       help="format (default: drawn at random, all equally likely)")
        p.add_argument("--n", type=int, default=1, help="number of videos (default 1)")
        p.add_argument("--seed", "--graine", dest="seed_value", type=int, help="recipe seed, for a reproducible draw")
        p.add_argument("--fix", "--fixe", dest="fixed", nargs="*", default=[], metavar="AXIS=VALUE",
                       help="impose values, e.g. sound.melody=ode_joie style.palette=ocean duration=65")
        p.add_argument("--test", "--tester", dest="tested", nargs="*", default=[], metavar="AXIS",
                       help="major axes you change on purpose (recorded in the recipe)")
        if batch_flag:
            p.add_argument("--seeds", type=int, default=24, help="seeds played by the director per round (default 24)")
            p.add_argument("--workers", type=int, default=None, help="parallel director processes (default: up to 8)")
            p.add_argument("--preview", "--apercu", dest="preview", action="store_true",
                           help="3 PNG frames and the sound instead of the full video (seconds instead of minutes)")

    p = sub.add_parser("batch", aliases=["lot"], help="draw, direct, render and check N videos")
    batch_options(p, True)
    p = sub.add_parser("new", aliases=["nouveau"], help="draw recipes only")
    batch_options(p, False)
    p = sub.add_parser("direct", aliases=["realiser"], help="play recipes on N seeds and keep the best take")
    p.add_argument("ids", nargs="+")
    p.add_argument("--seeds", type=int, default=24)
    p.add_argument("--workers", type=int, default=None)
    p = sub.add_parser("render", aliases=["rendre"], help="render directed recipes")
    p.add_argument("ids", nargs="+")
    p.add_argument("--preview", "--apercu", dest="preview", action="store_true")
    p = sub.add_parser("check", aliases=["controler"], help="check rendered videos again (no render)")
    p.add_argument("ids", nargs="+")
    p = sub.add_parser("variant", aliases=["variante"], help="new recipe from a video with one or two axes changed")
    p.add_argument("id")
    p.add_argument("--axis", "--axe", dest="axis", nargs="+", required=True, metavar="AXIS=VALUE")
    p = sub.add_parser("compile", aliases=["compil"], help="join videos into a 16:9 YouTube compilation",
                       description="Each video sharp in the centre on a blurred copy of itself (or 2 to 3 side by "
                       "side with --group), its format and hook as title, every segment ending on its finale, sound at "
                       "-14 LUFS, crossfades, an end card, chapters for the description. Writes <out>.mp4, "
                       "<out>.json, <out>.chapters.txt and <out>.contact_sheet.jpg.")
    p.add_argument("ids", nargs="*", help="video ids, in order (or --last N, or --plan)")
    p.add_argument("--last", type=int, default=None, metavar="N", help="the N most recent rendered videos")
    p.add_argument("--group", type=int, choices=[1, 2, 3], default=1,
                   help="videos side by side per segment (default 1: one video on its blurred background)")
    p.add_argument("--seconds", "--secondes", dest="segment_seconds", type=float, default=None, metavar="S",
                   help="length of each segment, ending on the finale (default: whole videos)")
    p.add_argument("--end-card", "--carte-fin", dest="end_card_lines", nargs="+", default=None, metavar="LINE",
                   help='end card text, one argument per line, after the video ids (default: "Thanks for '
                   'watching!" SUBSCRIBE "for more videos like these"); --end-card none for no end card')
    p.add_argument("--plan", default=None, metavar="JSON", help="a plan file (JSON) describing every segment, see README.md")
    p.add_argument("--fps", type=int, choices=[30, 60], default=None, help="frame rate of the compilation (default 30)")
    p.add_argument("--title", "--series", "--serie", "--titre", dest="series_title", default=None, metavar="TITLE",
                   help="compilation title, written in the JSON (not drawn on screen)")
    p.add_argument("--out", "--sortie", dest="out_path", default=None, metavar="MP4", help="output MP4 path")
    sub.add_parser("formats", help="list the formats")
    p = sub.add_parser("samples", help="recorded instruments (VCSL, CC0): status or download")
    p.add_argument("action", nargs="?", choices=["status", "download"], default="status")
    a = ap.parse_args(argv)
    c = {"lot": "batch", "nouveau": "new", "realiser": "direct", "rendre": "render", "controler": "check",
         "variante": "variant", "compil": "compile"}.get(a.cmd, a.cmd)
    try:
        if c == "new":
            cmd_new(a)
        elif c == "batch":
            cmd_batch(a)
        elif c == "variant":
            cmd_variant(a)
        elif c == "direct":
            for v in a.ids:
                direct_one(v, a.seeds, a.workers)
        elif c == "render":
            for v in a.ids:
                render_one(v, a.preview)
        elif c == "check":
            for v in a.ids:
                d = RC.RENDERS / v
                f = _file_of(d, "check.json")
                previous = json.loads(f.read_text()) if f.exists() else {}
                enr = Recording.load_saved(_file_of(d, "recording.pkl.gz"))
                report_data = checker.check_video(d, d / "video.mp4", enr, sound=previous.get("audio") or previous.get("son"))
                print(f"[{v}] issues: {report_data['issues'] or 'none'}; warnings: {report_data.get('warnings') or 'none'}")
        elif c == "compile":
            cmd_compile(a, ap)
        elif c == "formats":
            cmd_formats(a)
        elif c == "samples":
            print(samples_mod.download() if a.action == "download" else samples_mod.state())
    except ValueError as x:
        raise SystemExit(f"error: {x}")
    except FileNotFoundError as x:
        raise SystemExit(f"error: {x} (check the video id: ls {RC.RENDERS})")
    except subprocess.CalledProcessError as x:
        prog = next((c for c in x.cmd if c in ("ffmpeg", "ffprobe")), "a command") if isinstance(x.cmd, list) else "a command"
        raise SystemExit(f"error: {prog} failed (exit code {x.returncode}); the message above says why")


if __name__ == "__main__":
    main()
