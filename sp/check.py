"""Check of a render before calling it good: look at it, measure it.

- contact sheet of frames taken from the final MP4 (0, 0.5, 1, 2, 3 s, then every 5 s, then the last 3 s), to be
  opened and looked at (contact_sheet.jpg), not only generated;
- measures: duration (over 61 s for TikTok Creator Rewards), resolution, fps, integrated loudness (LUFS) and true
  peak (ffmpeg ebur128), silence at the start (the sound must hook from the first second), sounds per second;
- deviations from the rules are listed in check.json under "issues" (reported, not blocked); nothing is fixed
  silently. Phone-viewing measures go under "warnings" (see sp/ergonomics.py).
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .render import POLICE


def sonde(mp4):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
                          "-of", "json", str(mp4)], capture_output=True, text=True).stdout
    return json.loads(out)


def sonie(mp4):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(mp4), "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    i = re.findall(r"I:\s+(-?[\d.]+) LUFS", r)
    tp = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r)
    return (float(i[-1]) if i else None), (float(tp[-1]) if tp else None)


def debut_silencieux(mp4, seuil_db=-40):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(mp4), "-af", f"silencedetect=n={seuil_db}dB:d=0.3",
                        "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.search(r"silence_start: (-?[\d.]+)", r)
    e = re.search(r"silence_end: ([\d.]+)", r)
    if m and float(m.group(1)) <= 0.05 and e:
        return float(e.group(1))
    return 0.0


def planche(mp4, sortie, duree):
    ts = [0, 0.5, 1, 2, 3] + list(range(5, int(duree) - 3, 5)) + [round(duree - 3, 1), round(duree - 1.5, 1), round(duree - 0.2, 1)]
    ims = []
    tmp = Path(sortie).with_suffix("")
    tmp.mkdir(exist_ok=True)
    for t in ts:
        f = tmp / f"t{t:06.1f}.jpg"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t), "-i", str(mp4), "-frames:v", "1",
                        "-vf", "scale=270:480", str(f)])
        if f.exists():
            with Image.open(f) as im0:
                ims.append((t, im0.convert("RGB")))
    n = 8
    lignes = (len(ims) + n - 1) // n
    pl = Image.new("RGB", (n * 280, lignes * 510), "white")
    d = ImageDraw.Draw(pl)
    fnt = ImageFont.truetype(POLICE, 20)
    for k, (t, im) in enumerate(ims):
        x, y = (k % n) * 280, (k // n) * 510
        pl.paste(im, (x + 5, y + 25))
        d.text((x + 8, y + 2), f"{t:.1f} s", fill="black", font=fnt)
    pl.save(sortie, quality=88)
    for f in tmp.glob("t*.jpg"):                # the extracted frames are only a step: never left in the render folder
        f.unlink()
    try:
        tmp.rmdir()
    except OSError:
        pass
    return sortie


def controler(dossier, mp4, enr=None, son=None):
    dossier = Path(dossier)
    info = sonde(mp4)
    duree = float(info["format"]["duration"])
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    lufs, crete = sonie(mp4)
    sil = debut_silencieux(mp4)
    pl = planche(mp4, dossier / "contact_sheet.jpg", duree)
    ecarts = []
    if duree < 61:
        ecarts.append(f"duration {duree:.1f} s < 61 s: not eligible for TikTok Creator Rewards")
    if (v["width"], v["height"]) != (1080, 1920):
        ecarts.append(f"resolution {v['width']}x{v['height']} (1080x1920 expected)")
    if lufs is not None and not (-16.5 <= lufs <= -12.5):
        ecarts.append(f"loudness {lufs} LUFS outside -14 +/- 2")
    if crete is not None and crete > -0.5:
        ecarts.append(f"true peak {crete} dBFS (risk of clipping)")
    if sil > 0.5:
        ecarts.append(f"{sil:.1f} s of silence at the start (the sound must hook from the first second)")
    rapport = {"duration_s": round(duree, 2), "resolution": f"{v['width']}x{v['height']}", "fps": v["r_frame_rate"],
               "lufs": lufs, "true_peak_dbfs": crete, "silence_start_s": sil, "contact_sheet": str(pl), "issues": ecarts}
    if son is not None:
        rapport["audio"] = son                    # notes played before and after the melody release, sounds per second
        if son.get("sons_par_s", 0) > 30:
            ecarts.append(f"{son['sons_par_s']} sounds per second (target about 25 at most)")
    # phone-viewing ergonomics measured frame by frame (build-up, dead time, TikTok interface zones, colour)
    try:
        from .ergonomics import analyser, juger
        from .recipe import FORMATS_ESCALADE, charger, module, nom_format
        erg = analyser(mp4)
        rec = charger(dossier)
        mod = module(rec["format"])
        famille = mod.famille(rec) if hasattr(mod, "famille") else ("escalade" if nom_format(rec["format"]) in FORMATS_ESCALADE else "ordre")
        e_erg = juger(erg, famille)
        rapport["family"] = famille
        rapport["phone_measures"] = {k: v for k, v in erg.items() if k not in ("activite_par_s", "video")}
        rapport["warnings"] = e_erg
    except Exception as x:                       # the analysis must never make a render fail
        rapport["warnings"] = [f"analysis failed: {x!r}"]
    if enr is not None:
        d = enr.densite()
        rapport["hits_per_second"] = {"debut_5s": round(sum(d[:5]) / 5, 1), "milieu": round(sum(d[len(d) // 2 - 2:len(d) // 2 + 3]) / 5, 1),
                                       "fin_5s": round(sum(d[-5:]) / 5, 1)}
        rapport["outcome"] = {k: enr.meta.get(k) for k in ("victoire_t", "gagnant", "score") if k in enr.meta}
    (dossier / "check.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=1))
    return rapport
