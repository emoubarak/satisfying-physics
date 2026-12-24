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

from .render import FONT_FILE


def probe_media(mp4):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
                          "-of", "json", str(mp4)], capture_output=True, text=True).stdout
    return json.loads(out)


def loudness_of(mp4):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(mp4), "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    i = re.findall(r"I:\s+(-?[\d.]+) LUFS", r)
    tp = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r)
    return (float(i[-1]) if i else None), (float(tp[-1]) if tp else None)


def leading_silence(mp4, threshold_db=-40):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(mp4), "-af", f"silencedetect=n={threshold_db}dB:d=0.3",
                        "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.search(r"silence_start: (-?[\d.]+)", r)
    e = re.search(r"silence_end: ([\d.]+)", r)
    if m and float(m.group(1)) <= 0.05 and e:
        return float(e.group(1))
    return 0.0


def contact_board(mp4, out_path, duration):
    ts = [0, 0.5, 1, 2, 3] + list(range(5, int(duration) - 3, 5)) + [round(duration - 3, 1), round(duration - 1.5, 1), round(duration - 0.2, 1)]
    ims = []
    tmp = Path(out_path).with_suffix("")
    tmp.mkdir(exist_ok=True)
    for t in ts:
        f = tmp / f"t{t:06.1f}.jpg"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t), "-i", str(mp4), "-frames:v", "1",
                        "-vf", "scale=270:480", str(f)])
        if f.exists():
            with Image.open(f) as im0:
                ims.append((t, im0.convert("RGB")))
    n = 8
    rows_of = (len(ims) + n - 1) // n
    pl = Image.new("RGB", (n * 280, rows_of * 510), "white")
    d = ImageDraw.Draw(pl)
    fnt = ImageFont.truetype(FONT_FILE, 20)
    for k, (t, im) in enumerate(ims):
        x, y = (k % n) * 280, (k // n) * 510
        pl.paste(im, (x + 5, y + 25))
        d.text((x + 8, y + 2), f"{t:.1f} s", fill="black", font=fnt)
    pl.save(out_path, quality=88)
    for f in tmp.glob("t*.jpg"):                # the extracted frames are only a step: never left in the render folder
        f.unlink()
    try:
        tmp.rmdir()
    except OSError:
        pass
    return out_path


def check_video(folder, mp4, enr=None, sound=None):
    folder = Path(folder)
    info = probe_media(mp4)
    duration = float(info["format"]["duration"])
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    lufs, peak_db = loudness_of(mp4)
    sil = leading_silence(mp4)
    pl = contact_board(mp4, folder / "contact_sheet.jpg", duration)
    gaps_list = []
    if duration < 61:
        gaps_list.append(f"duration {duration:.1f} s < 61 s: not eligible for TikTok Creator Rewards")
    if (v["width"], v["height"]) != (1080, 1920):
        gaps_list.append(f"resolution {v['width']}x{v['height']} (1080x1920 expected)")
    if lufs is not None and not (-16.5 <= lufs <= -12.5):
        gaps_list.append(f"loudness {lufs} LUFS outside -14 +/- 2")
    if peak_db is not None and peak_db > -0.5:
        gaps_list.append(f"true peak {peak_db} dBFS (risk of clipping)")
    if sil > 0.5:
        gaps_list.append(f"{sil:.1f} s of silence at the start (the sound must hook from the first second)")
    report = {"duration_s": round(duration, 2), "resolution": f"{v['width']}x{v['height']}", "fps": v["r_frame_rate"],
               "lufs": lufs, "true_peak_dbfs": peak_db, "silence_start_s": sil, "contact_sheet": str(pl), "issues": gaps_list}
    if sound is not None:
        report["audio"] = sound                    # notes played before and after the melody release, sounds per second
        if sound.get("sons_par_s", 0) > 30:
            gaps_list.append(f"{sound['sons_par_s']} sounds per second (target about 25 at most)")
    # phone-viewing ergonomics measured frame by frame (build-up, dead time, TikTok interface zones, colour)
    try:
        from .ergonomics import analyse_video, judge
        from .recipe import ESCALATING_FORMATS, load_saved, module, format_name
        erg = analyse_video(mp4)
        rec = load_saved(folder)
        mod = module(rec["format"])
        family = mod.family(rec) if hasattr(mod, "family") else ("escalade" if format_name(rec["format"]) in ESCALATING_FORMATS else "ordre")
        e_erg = judge(erg, family)
        report["family"] = family
        report["phone_measures"] = {k: v for k, v in erg.items() if k not in ("activite_par_s", "video")}
        report["warnings"] = e_erg
    except Exception as x:                       # the analysis must never make a render fail
        report["warnings"] = [f"analysis failed: {x!r}"]
    if enr is not None:
        d = enr.density()
        report["hits_per_second"] = {"debut_5s": round(sum(d[:5]) / 5, 1), "milieu": round(sum(d[len(d) // 2 - 2:len(d) // 2 + 3]) / 5, 1),
                                       "fin_5s": round(sum(d[-5:]) / 5, 1)}
        report["outcome"] = {k: enr.meta.get(k) for k in ("victoire_t", "gagnant", "score") if k in enr.meta}
    (folder / "check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return report
