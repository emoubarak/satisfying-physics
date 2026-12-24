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


def _workdir_avant_import(argv):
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


_workdir_avant_import(sys.argv)

from . import settings  # noqa: E402

settings.apply()                      # config.toml, after --workdir and before the engine computes its paths

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from . import config, check as controle, director as realisateur, hooks, journal, recipe as RC, render as rendu  # noqa: E402
from .audio import samples as echantillons, mix as mixage  # noqa: E402
from .recording import Enregistrement  # noqa: E402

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
    "sand": "coloured sand poured into a jar, glass, bottle or flask, up to the fill line",
}


def _fichier(d, nom):
    """A file of a render folder; folders made before version 1.0.0 used French names (enregistrement.pkl.gz)."""
    anciens = {"recording.pkl.gz": "enregistrement.pkl.gz", "recipe.json": "recette.json", "check.json": "controle.json"}
    f = Path(d) / nom
    if not f.exists() and nom in anciens and (Path(d) / anciens[nom]).exists():
        return Path(d) / anciens[nom]
    return f


def _kv(liste):
    out = {}
    for x in liste or []:
        k, sep, v = x.partition("=")
        if not k or not sep:
            raise SystemExit(f"error: expected axis=value, got {x!r} (example: --fix sound.melody=ode_joie)")
        out[k] = v
    return out


def cmd_nouveau(a):
    ids = []
    for k in range(a.n):
        graine = a.graine + k if a.graine is not None else random.SystemRandom().randrange(1, 10 ** 6)
        fmt = a.format or random.Random(graine).choices(
            RC.FORMATS_ACTIFS, [RC.POIDS_FORMATS.get(f, 1.0) for f in RC.FORMATS_ACTIFS])[0]
        r = RC.tirer(fmt, graine, fixe=_kv(a.fixe), tester=a.tester)
        vid = RC.nouvel_id()
        r["id"] = vid
        RC.sauver(r, RC.RENDUS / vid)
        ids.append(vid)
        son = r["son"]
        air = son.get("melodie") if son.get("mode") == "melodie" else son.get("progression") if son.get("mode") == "harmonie" else None
        print(f"{vid}: {fmt}, {r['duree']} s, \"{r['texte']['accroche']}\", sound {son.get('mode')}"
              f"{'/' + air if air else ''}/{son['instrument']}, palette {r['style']['palette']}")
    return ids


def cmd_variante(a):
    r = RC.variante(RC.charger(RC.RENDUS / a.id), _kv(a.axe))
    vid = RC.nouvel_id()
    r["id"] = vid
    RC.sauver(r, RC.RENDUS / vid)
    print(f"{vid}: variant of {a.id} ({', '.join(a.axe)}), \"{r['texte']['accroche']}\"")
    print(f"next: ./sim direct {vid} && ./sim render {vid}")
    return [vid]


def _silence_debut(enr, cfg):
    """Mix the soundtrack in a temporary file and measure the silence at the start, as the check does."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        mixage.mixer(enr, cfg, wav)
        return controle.debut_silencieux(wav)


def realiser_un(vid, n=24, travailleurs=None, essais=3):
    """Director, then a gate before the (long) image render: the take must make a sound in its first half second.
    A take that fails the gate is replaced by a new set of seeds, up to `essais` times."""
    d = RC.RENDUS / vid
    r = RC.charger(d)
    seuil = getattr(RC.module(r["format"]), "SEUIL", 30.0)
    for essai in range(1, essais + 1):
        print(f"[{vid}] director: {r['format']}, {n} seeds per round" + (f" (attempt {essai})" if essai > 1 else ""))
        enr = realisateur.realiser(r, n=n, dossier=d, travailleurs=travailleurs)
        vt, g = enr.meta.get("victoire_t"), enr.meta.get("gagnant")
        print(f"[{vid}] best take: seed {r['seed']}, score {r['score']}"
              + (f", finale at {vt:.1f} s" if isinstance(vt, (int, float)) else "")
              + (f", winner {g}" if isinstance(g, str) else ""))
        if r["score"] < seuil:
            RC.sauver(r, d)
            print(f"[{vid}] FAILED: best score {r['score']} < {seuil} (the outcome misses its moment). No render. Run "
                  f"the same command again (new seeds), add --seeds 32, or change the mechanics with --fix.")
            return False
        sil = _silence_debut(enr, r["son"])
        if sil <= 0.45:
            enr.sauver(d / "recording.pkl.gz")
            RC.sauver(r, d)
            return True
        print(f"[{vid}] take rejected before rendering: {sil:.2f} s of silence at the start; trying new seeds")
        r["graine_recette"] = int(r.get("graine_recette", 0)) + 7919
    RC.sauver(r, d)
    print(f"[{vid}] FAILED: every take starts with silence. Draw another recipe (run ./sim batch again).")
    return False


def _crete_aac(wav):
    """True peak (dBFS) of the soundtrack once encoded in AAC 192k, like the final MP4."""
    with tempfile.TemporaryDirectory() as tmp:
        m4a = Path(tmp) / "essai.m4a"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "aac", "-b:a", "192k", str(m4a)],
                       check=True)
        return controle.sonie(m4a)[1]


def rendre_un(vid, apercu=False):
    d = RC.RENDUS / vid
    r = RC.charger(d)
    if not _fichier(d, "recording.pkl.gz").exists():
        raise SystemExit(f"[{vid}] not directed yet: run ./sim direct {vid} first")
    enr = Enregistrement.charger(_fichier(d, "recording.pkl.gz"))
    mod = RC.module(r["format"])
    t0 = time.time()
    son = mixage.mixer(enr, r["son"], d / "audio.wav")
    # the AAC encoder can overshoot by 2 to 3 dB on dense transients: test-encode, lower the limiter if needed
    for _ in range(3):
        crete = _crete_aac(d / "audio.wav")
        if crete is None or crete <= -1.0:
            break
        r["son"]["plafond_db"] = round(float(r["son"].get("plafond_db", -2.0)) - (crete + 1.3), 1)
        print(f"[{vid}] AAC test encode peaks at {crete} dBFS: limiter ceiling lowered to {r['son']['plafond_db']} dBFS")
        son = mixage.mixer(enr, r["son"], d / "audio.wav")
        RC.sauver(r, d)
    print(f"[{vid}] sound: {son['sons']} sounds, {son['lufs']} LUFS ({time.time() - t0:.0f} s)")
    if apercu:
        n = enr.n_frames
        for i in (int(n * 0.02), int(n * 0.5), int(n * 0.93)):
            rendu.frame_png(enr, r, mod, i, d / f"preview-{i:05d}.png")
        print(f"[{vid}] preview frames: {', '.join(sorted(str(p) for p in d.glob('preview-*.png')))}")
        print(f"[{vid}] preview sound: {d / 'audio.wav'}")
        return
    t0 = time.time()
    rendu.rendre(enr, r, mod, d / "video.mp4", wav=d / "audio.wav")
    print(f"[{vid}] video: {d / 'video.mp4'} ({time.time() - t0:.0f} s)")
    # cover: the moment of tension 2 s before the finale (otherwise 60 % of the video); the apps let you pick another
    vt = enr.meta.get("victoire_t")
    iv = int(((vt - 2.0) if vt and vt > 3 else enr.duree * 0.6) * enr.fps)
    rendu.frame_png(enr, r, mod, min(iv, enr.n_frames - 1), d / "cover.png")
    (d / "caption.txt").write_text(r["legende"] + "\n\n" + " ".join(r["hashtags"]) + "\n")
    rap = controle.controler(d, d / "video.mp4", enr, son=son)
    print(f"[{vid}] check: {rap['duration_s']} s, {rap['resolution']}, {rap['lufs']} LUFS, peak {rap['true_peak_dbfs']} dBFS")
    print(f"[{vid}] issues: {'; '.join(rap['issues']) if rap['issues'] else 'none'}")
    if rap.get("warnings"):
        print(f"[{vid}] warnings: {'; '.join(rap['warnings'])}")
    print(f"[{vid}] files: {d / 'video.mp4'}, {d / 'cover.png'}, {d / 'caption.txt'}, {d / 'contact_sheet.jpg'}, "
          f"{d / 'check.json'}")


def cmd_lot(a):
    ids = cmd_nouveau(a)
    faits = []
    for vid in ids:
        if realiser_un(vid, a.seeds, a.workers):
            rendre_un(vid, apercu=a.apercu)
            faits.append(vid)
    print(f"\n{len(faits)} of {len(ids)} video(s) {'previewed' if a.apercu else 'rendered'} in {RC.RENDUS}")
    for v in ids:
        print(f"  {RC.RENDUS / v}" + ("" if v in faits else "  (not rendered)"))
    if len(faits) < len(ids):
        sys.exit(2)


def cmd_compile(a, ap):
    from . import compilation
    if a.secondes is not None and a.secondes < 1:
        ap.error("compile: --seconds needs 1 second or more")
    if a.carte_fin:                                  # nargs="+" takes every word after --end-card, ids included
        pris = [x for x in a.carte_fin if (RC.RENDUS / x / "video.mp4").exists()]
        if pris:
            ap.error(f"compile: {', '.join(pris)} read as end card text: put --end-card after the video ids")
    if a.plan:
        if a.ids or a.last is not None or a.group != 1 or a.secondes is not None or a.carte_fin is not None:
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
        if a.serie:
            cfg["title"] = a.serie
        out = a.sortie or str(RC.RENDUS / "compilations" / f"{plan.stem}.mp4")
        info = compilation.compiler_plan(cfg, out)
    else:
        ids = list(a.ids) + (compilation.last_ids(a.last) if a.last is not None else [])
        if not ids:
            ap.error("compile: give video ids, --last N or --plan plan.json")
        fin = None if a.carte_fin is None else ([] if [x.lower() for x in a.carte_fin] in (["none"], ["aucune"])
                                               else a.carte_fin)
        out = a.sortie or str(RC.RENDUS / "compilations" / f"compilation-{ids[0]}-{len(ids)}.mp4")
        info = compilation.compiler(ids, a.serie, out, group=a.group, seconds=a.secondes, end_card=fin, fps=a.fps)
    print(f"\ncompilation: {info['output']} ({info['duration_s']} s, {info['lufs']} LUFS, true peak "
          f"{info['true_peak_dbfs']} dBTP)")
    print(f"issues: {'; '.join(info['issues']) if info['issues'] else 'none'}")
    if info["warnings"]:
        print(f"warnings: {'; '.join(info['warnings'])}")
    print(f"chapters ({info['chapters_file']}):\n" + "\n".join(info["chapters"]))
    print(f"contact sheet (look at it): {info['contact_sheet']}")
    print(f"details: {Path(info['output']).with_suffix('.json')}")


def cmd_formats(_a):
    print(f"{len(RC.FORMATS_ACTIFS)} formats (./sim batch --format <name>):")
    for f in RC.FORMATS_ACTIFS:
        print(f"  {f:11s} {DESCRIPTIONS.get(f, '')}")
    print(f"\nwork folder: {config.home()}")
    inst = echantillons.disponibles()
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

    def lot_options(p, lot):
        p.add_argument("--format", type=RC.nom_format, choices=RC.FORMATS_ACTIFS,
                       help="format (default: drawn at random, all equally likely)")
        p.add_argument("--n", type=int, default=1, help="number of videos (default 1)")
        p.add_argument("--seed", "--graine", dest="graine", type=int, help="recipe seed, for a reproducible draw")
        p.add_argument("--fix", "--fixe", dest="fixe", nargs="*", default=[], metavar="AXIS=VALUE",
                       help="impose values, e.g. sound.melody=ode_joie style.palette=ocean duration=65")
        p.add_argument("--test", "--tester", dest="tester", nargs="*", default=[], metavar="AXIS",
                       help="major axes you change on purpose (recorded in the recipe)")
        if lot:
            p.add_argument("--seeds", type=int, default=24, help="seeds played by the director per round (default 24)")
            p.add_argument("--workers", type=int, default=None, help="parallel director processes (default: up to 8)")
            p.add_argument("--preview", "--apercu", dest="apercu", action="store_true",
                           help="3 PNG frames and the sound instead of the full video (seconds instead of minutes)")

    p = sub.add_parser("batch", aliases=["lot"], help="draw, direct, render and check N videos")
    lot_options(p, True)
    p = sub.add_parser("new", aliases=["nouveau"], help="draw recipes only")
    lot_options(p, False)
    p = sub.add_parser("direct", aliases=["realiser"], help="play recipes on N seeds and keep the best take")
    p.add_argument("ids", nargs="+")
    p.add_argument("--seeds", type=int, default=24)
    p.add_argument("--workers", type=int, default=None)
    p = sub.add_parser("render", aliases=["rendre"], help="render directed recipes")
    p.add_argument("ids", nargs="+")
    p.add_argument("--preview", "--apercu", dest="apercu", action="store_true")
    p = sub.add_parser("check", aliases=["controler"], help="check rendered videos again (no render)")
    p.add_argument("ids", nargs="+")
    p = sub.add_parser("variant", aliases=["variante"], help="new recipe from a video with one or two axes changed")
    p.add_argument("id")
    p.add_argument("--axis", "--axe", dest="axe", nargs="+", required=True, metavar="AXIS=VALUE")
    p = sub.add_parser("compile", aliases=["compil"], help="join videos into a 16:9 YouTube compilation",
                       description="Each video sharp in the centre on a blurred copy of itself (or 2 to 3 side by "
                       "side with --group), its format and hook as title, every segment ending on its finale, sound at "
                       "-14 LUFS, crossfades, an end card, chapters for the description. Writes <out>.mp4, "
                       "<out>.json, <out>.chapters.txt and <out>.contact_sheet.jpg.")
    p.add_argument("ids", nargs="*", help="video ids, in order (or --last N, or --plan)")
    p.add_argument("--last", type=int, default=None, metavar="N", help="the N most recent rendered videos")
    p.add_argument("--group", type=int, choices=[1, 2, 3], default=1,
                   help="videos side by side per segment (default 1: one video on its blurred background)")
    p.add_argument("--seconds", "--secondes", dest="secondes", type=float, default=None, metavar="S",
                   help="length of each segment, ending on the finale (default: whole videos)")
    p.add_argument("--end-card", "--carte-fin", dest="carte_fin", nargs="+", default=None, metavar="LINE",
                   help='end card text, one argument per line, after the video ids (default: "Thanks for '
                   'watching!" SUBSCRIBE "for more videos like these"); --end-card none for no end card')
    p.add_argument("--plan", default=None, metavar="JSON", help="a plan file (JSON) describing every segment, see README.md")
    p.add_argument("--fps", type=int, choices=[30, 60], default=None, help="frame rate of the compilation (default 30)")
    p.add_argument("--title", "--series", "--serie", "--titre", dest="serie", default=None, metavar="TITLE",
                   help="compilation title, written in the JSON (not drawn on screen)")
    p.add_argument("--out", "--sortie", dest="sortie", default=None, metavar="MP4", help="output MP4 path")
    sub.add_parser("formats", help="list the formats")
    p = sub.add_parser("samples", help="recorded instruments (VCSL, CC0): status or download")
    p.add_argument("action", nargs="?", choices=["status", "download"], default="status")
    a = ap.parse_args(argv)
    c = {"lot": "batch", "nouveau": "new", "realiser": "direct", "rendre": "render", "controler": "check",
         "variante": "variant", "compil": "compile"}.get(a.cmd, a.cmd)
    try:
        if c == "new":
            cmd_nouveau(a)
        elif c == "batch":
            cmd_lot(a)
        elif c == "variant":
            cmd_variante(a)
        elif c == "direct":
            for v in a.ids:
                realiser_un(v, a.seeds, a.workers)
        elif c == "render":
            for v in a.ids:
                rendre_un(v, a.apercu)
        elif c == "check":
            for v in a.ids:
                d = RC.RENDUS / v
                f = _fichier(d, "check.json")
                ancien = json.loads(f.read_text()) if f.exists() else {}
                enr = Enregistrement.charger(_fichier(d, "recording.pkl.gz"))
                rap = controle.controler(d, d / "video.mp4", enr, son=ancien.get("audio") or ancien.get("son"))
                print(f"[{v}] issues: {rap['issues'] or 'none'}; warnings: {rap.get('warnings') or 'none'}")
        elif c == "compile":
            cmd_compile(a, ap)
        elif c == "formats":
            cmd_formats(a)
        elif c == "samples":
            print(echantillons.telecharger() if a.action == "download" else echantillons.etat())
    except ValueError as x:
        raise SystemExit(f"error: {x}")
    except FileNotFoundError as x:
        raise SystemExit(f"error: {x} (check the video id: ls {RC.RENDUS})")
    except subprocess.CalledProcessError as x:
        prog = next((c for c in x.cmd if c in ("ffmpeg", "ffprobe")), "a command") if isinstance(x.cmd, list) else "a command"
        raise SystemExit(f"error: {prog} failed (exit code {x.returncode}); the message above says why")


if __name__ == "__main__":
    main()
