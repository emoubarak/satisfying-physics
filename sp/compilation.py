"""Long compilation for YouTube (16:9, 1920x1080; 8 minutes or more allows mid-roll ads).

Layout:
- one video per segment: the vertical video sharp in the centre (608x1080) on a blurred, darkened copy of itself
  that fills the whole frame (never a black bar), the segment title (format) and the hook on the left;
- two or three videos per segment, side by side (540x960 each) under a title band, on the blurred background of
  one of them; the sound is the featured video's (the middle one by default: two or three melodies at once clash);
- every clip window ends 2 s after its video's finale (read from check.json), so a segment always ends on its
  finale and the finales of a side-by-side segment land together;
- each segment's sound brought to -14 LUFS (two-pass loudnorm), 0.5 s crossfades (picture and sound; a crossfade of 0
  is a straight cut that loses no overlap between segments), an end card (16 s, text on the left, the right side
  left free for YouTube's end screen elements), chapters computed from the real durations, and the whole file mastered to -14 LUFS integrated with the true peak under -1 dBTP.

Two ways in:
- `./sim compile <id1> <id2> ...` (or `--last 8`): one segment per video, or `--group 2|3` side by side, whole
  videos or `--seconds N` each (always ending on the finale);
- `./sim compile --plan plan.json`: every segment written by hand (keys in README.md, "Compilation plan"); the French
  keys of the original engine's plans (titre, accroche, duree, fond, vedette, lignes...) are accepted too.

A plain compilation of unrelated clips can be judged "reused content" by YouTube: give it a thread (one theme, the
chapters, a description that comments on the results).
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

from . import recipe as RC
from .check import loudness_of
from .render import FONT_FILE

W, H = 1920, 1080
FPS = 30
CROSSFADE = 0.5
LUFS = -14.0
END_SECONDS = 16.0
YELLOW, WHITE, GREY = (255, 230, 0, 255), (255, 255, 255, 255), (225, 228, 238, 255)
END_LINES = [{"text": "Thanks for watching!", "size": 64}, {"text": "SUBSCRIBE", "size": 120, "colour": list(YELLOW)},
             {"text": "for more videos like these", "size": 40, "weight": "SemiBold", "colour": list(GREY)}]
BT709 = ("scale=out_color_matrix=bt709:out_range=tv,"
         "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")
TAGS_709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
NICE = ["nice", "-n", "10"] if shutil.which("nice") else []    # keeps the computer responsive during the encode
TITLES = {"escape": "Ring escape", "arena": "Ball arena", "merge": "2048 merge", "pendulums": "Pendulum wave",
          "metronomes": "Metronome sync", "dominoes": "Giant dominoes", "galton": "Galton board",
          "race": "Marble race", "territory": "Color war", "duel": "Weapon duel", "chaos": "Double pendulums",
          "sand": "Sand fill"}
# plan keys: English, with the French keys of the original engine accepted
KEYS = {"titre": "title", "accroche": "hook", "chapitre": "chapter", "duree": "duration", "seconds": "duration",
        "fond": "background", "vedette": "featured", "lignes": "lines", "fondu": "crossfade", "debut": "start",
        "apres": "after", "texte": "text", "taille": "size", "couleur": "colour", "color": "colour", "style": "weight",
        "badge_debut": "badge_start", "badge_duree": "badge_duration"}


def _in_english(d):
    if isinstance(d, dict):
        return {KEYS.get(k, k): _in_english(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_in_english(x) for x in d]
    return d


def _probe(f):
    """(duration in s, has a sound track) of a video file."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json",
                        str(f)], capture_output=True, text=True)
    j = json.loads(r.stdout or "{}")
    return (float((j.get("format") or {}).get("duration") or 0),
            any(s.get("codec_type") == "audio" for s in j.get("streams", [])))


def _source(src, base=None):
    """A clip source -> (MP4, render folder or None). src: a video id of the work folder, a render folder holding
    video.mp4, or a video file."""
    s = str(src)
    p = Path(s).expanduser()
    cands = [p] + ([Path(base) / p] if base is not None and not p.is_absolute() else []) + [RC.RENDERS / s]
    for c in cands:
        if c.is_dir() and (c / "video.mp4").exists():
            return c / "video.mp4", c
        if c.is_file() and c.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
            return c, None
    raise FileNotFoundError(f"no rendered video for {s!r}: expected a video id of {RC.RENDERS} whose folder holds "
                            f"video.mp4, a render folder or a video file")


def _finale(folder):
    """Time of the finale (s) from the check: check.json -> outcome.victoire_t (render folders made before 1.0.0:
    controle.json -> issue.victoire_t). None when unknown (the clip window then ends with the video)."""
    if folder is None:
        return None
    for name, key in (("check.json", "outcome"), ("controle.json", "issue")):
        f = folder / name
        if f.exists():
            try:
                vt = (json.loads(f.read_text()).get(key) or {}).get("victoire_t")
            except (ValueError, OSError, AttributeError):
                vt = None
            if isinstance(vt, (int, float)) and vt > 0:
                return float(vt)
    return None


def _clip_plan(clips, lengths, finishes, asked=None):
    """Duration and start of every clip of a segment. Each window ends `after` s (default 2) after its video's finale
    (at the end of the video when the finale is unknown; from `start` when given), so a segment ends on its finale and
    the finales of side-by-side videos land together. The duration is what every clip has before that end, or the
    asked one when shorter. Returns (duration, [start], asked duration was too long)."""
    avail = []
    for c, length, vt in zip(clips, lengths, finishes):
        if c.get("start") is not None:
            avail.append(length - float(c["start"]))
        else:
            avail.append(min(length, vt + float(c.get("after", 2.0))) if vt is not None else length)
    cap = min(avail)
    duration = round(min(float(asked), cap) if asked else cap, 3)
    return (duration, [_window(c, duration, length, vt) for c, length, vt in zip(clips, lengths, finishes)],
            bool(asked) and float(asked) > cap + 0.01)


def _window(clip, duration, length, finish):
    """Start (s) of a clip window of `duration` s: ends `after` s (default 2) after the finale, or at the end of the
    video when the finale is unknown; an explicit `start` wins."""
    if clip.get("start") is not None:
        start = float(clip["start"])
    else:
        end = min(length, finish + float(clip.get("after", 2.0))) if finish is not None else length
        start = end - duration
    return round(max(0.0, min(start, length - duration)), 3)


def video_title(folder):
    """On-screen title of a rendered video: its format in plain English ("Pendulum wave", "Merge to 1024")."""
    try:
        r = RC.load_saved(folder)
    except (OSError, ValueError):
        return ""
    fmt = RC.format_name(r.get("format", ""))
    if fmt == "merge" and isinstance((r.get("mecanique") or {}).get("K"), int):
        return f"Merge to {2 ** r['mecanique']['K']}"
    return TITLES.get(fmt, fmt.replace("_", " ").capitalize())


def video_hook(folder):
    try:
        return (RC.load_saved(folder).get("texte") or {}).get("accroche", "")
    except (OSError, ValueError):
        return ""


# --------------------------------------------------------------------------------------------------------------------
# Text layers (PNG, drawn with Pillow in TikTok Sans)
# --------------------------------------------------------------------------------------------------------------------

def _font(size, weight="Black"):
    from PIL import ImageFont
    f = ImageFont.truetype(FONT_FILE, int(size))
    try:
        f.set_variation_by_name(weight)
    except (OSError, ValueError):
        pass
    return f


def _columns(n):
    """Rectangles (x, y, w, h) of the vertical videos. One: full height in the centre, text on the left. Two or
    three: 540x960 (exactly half of 1080x1920) under a 96 px title band."""
    if n == 1:
        return [(656, 0, 608, 1080)]
    if n == 2:
        return [(390, 96, 540, 960), (990, 96, 540, 960)]
    return [(105, 96, 540, 960), (690, 96, 540, 960), (1275, 96, 540, 960)]


def _balanced(t, width):
    """Line breaks of even length ("all the way / up" becomes two lines of the same length)."""
    def wrap(w):
        return textwrap.wrap(t, w, break_long_words=False, break_on_hyphens=False)
    n = len(wrap(width)) or 1
    for w in range(max(1, math.ceil(len(t) / n)), width + 1):
        if len(wrap(w)) <= n:
            return wrap(w)
    return wrap(width)


def _fit(text, size, weight, max_w, chars=None):
    """Lines of `text` no wider than max_w px: wrapped (balanced, `chars` per line at most, else by width), the font
    made smaller only when a single word is too wide. Returns [(line, font)]."""
    from PIL import ImageDraw, Image
    d = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    size = int(size)
    while True:
        f = _font(size, weight)
        if chars:
            lines = _balanced(text, chars)
        else:
            lines, cur = [], ""
            for w in text.split():
                if cur and d.textlength(cur + " " + w, font=f) > max_w:
                    lines.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            lines += [cur] if cur else []
        if all(d.textlength(l, font=f) <= max_w for l in lines) or size <= 20:
            return [(l, f) for l in lines]
        size = int(size * 0.92)


def _write(im, lines, cx, y0, gap=10):
    """Lines centred on cx from y0, with a soft shadow under them (readable on a light or dark blurred background).
    lines: [(text, font, colour)]. Returns the y of the end."""
    from PIL import Image, ImageDraw, ImageFilter
    shadow = Image.new("RGBA", im.size, (0, 0, 0, 0))
    text = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ds, dt = ImageDraw.Draw(shadow), ImageDraw.Draw(text)
    y = y0
    for t, f, col in lines:
        x0, top, x1, bottom = dt.textbbox((0, 0), t, font=f)
        x = cx - (x1 - x0) / 2 - x0
        ds.text((x + 3, y - top + 4), t, font=f, fill=(0, 0, 0, 200))
        dt.text((x, y - top), t, font=f, fill=tuple(col))
        y += (bottom - top) + gap
    shadow = shadow.filter(ImageFilter.GaussianBlur(7))
    im.alpha_composite(shadow)
    im.alpha_composite(shadow)
    im.alpha_composite(text)
    return y


def _solo_lines(seg):
    """Text of a one-video segment, in the left column: custom `lines`, or the title (big, white) and the hook
    (yellow)."""
    out = []
    if seg.get("lines"):
        for l in seg["lines"]:
            col = tuple(l.get("colour") or WHITE)
            out += [(t, f, col) for t, f in _fit(str(l.get("text", "")), l.get("size", 48), l.get("weight", "Black"), 600)]
        return out
    title, hook = str(seg.get("title") or "").upper(), str(seg.get("hook") or "")
    if title:
        out += [(t, f, WHITE) for t, f in _fit(title, 76, "Black", 600, chars=12)]
    if hook:
        hl = _fit(hook, 42, "SemiBold", 600, chars=22)
        if len(hl) > 4:
            hl = _fit(hook, 36, "SemiBold", 600, chars=27)
        out += [(t, f, YELLOW) for t, f in hl]
    return out


def _layer(seg, n, path):
    """Transparent 1920x1080 PNG with the segment's text."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if n == 1:
        lines = _solo_lines(seg)
        if lines:
            d = ImageDraw.Draw(im)
            h = sum(d.textbbox((0, 0), t, font=f)[3] - d.textbbox((0, 0), t, font=f)[1] + 14 for t, f, _ in lines)
            _write(im, lines, 328, (H - h) / 2 - 40, gap=14)
    else:
        title, hook = str(seg.get("title") or "").upper(), str(seg.get("hook") or "")
        d = ImageDraw.Draw(im)
        k = 1.0
        while True:                       # one line across the band: smaller, then a shorter hook, until it fits
            ft, fa = _font(50 * k, "Black"), _font(38 * k, "SemiBold")
            sep = d.textlength("   ", font=ft) if title and hook else 0
            lt = d.textlength(title, font=ft) + sep
            la = d.textlength(hook, font=fa) if hook else 0
            if lt + la <= W - 80:
                break
            if k > 0.72:
                k -= 0.04
            elif hook:
                words = hook.rstrip(".").split()
                hook = " ".join(words[:-1]) + "..." if len(words) > 1 else ""
            else:
                title = title[:-1]
        x = (W - lt - la) / 2
        if title:
            _write(im, [(title, ft, WHITE)], x + (lt - sep) / 2, 24)
        if hook:
            _write(im, [(hook, fa, YELLOW)], x + lt + la / 2, 24 + (50 - 38) * k * 0.66)
    im.save(path)


def _badge(text, n, path):
    """Optional small card ("Made with ..."): a dark pill at the bottom right (in the empty bottom of the last column
    side by side). Only when the plan asks for it."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    first, bold = ("Made with ", text[10:]) if text.lower().startswith("made with ") else ("", text)
    f1, f2 = _font(30, "Medium"), _font(30, "ExtraBold")
    l1, l2 = d.textlength(first, font=f1), d.textlength(bold, font=f2)
    w, h = int(l1 + l2 + 56), 58
    x, y, cw, ch = _columns(n)[-1]
    x1 = 1880 if n == 1 else x + cw - 24
    x0, y0 = x1 - w, (H - 40 - h if n == 1 else y + ch - 30 - h)
    d.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=h // 2, fill=(10, 10, 18, 190), outline=(255, 255, 255, 70),
                        width=2)
    d.ellipse((x0 + 18, y0 + h / 2 - 5, x0 + 28, y0 + h / 2 + 5), fill=YELLOW)
    d.text((x0 + 38, y0 + h / 2), first, font=f1, fill=GREY, anchor="lm")
    d.text((x0 + 38 + l1, y0 + h / 2), bold, font=f2, fill=WHITE, anchor="lm")
    im.save(path)


# --------------------------------------------------------------------------------------------------------------------
# Segments, assembly, master
# --------------------------------------------------------------------------------------------------------------------

def _audio_graph(seg, n, featured):
    """Sound of a segment: the featured video alone by default, or "audio": "mix" (the others at -12 dB). "af": an ffmpeg
    audio filter added before the loudness measurement (e.g. "dynaudnorm=f=300:g=15:m=5" to lift the end of a simulation
    whose sound fades out before its finale)."""
    base = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo" + (f",{seg['af']}" if seg.get("af") else "")
    if seg.get("audio") == "mix" and n > 1:
        g = [f"[{i}:a]{base},volume={1.0 if i == featured else 0.25}[m{i}]" for i in range(n)]
        g.append("".join(f"[m{i}]" for i in range(n)) + f"amix=inputs={n}[a0]")
        return ";".join(g)
    return f"[{featured}:a]{base}[a0]"


def _loudnorm_json(stderr):
    m = json.loads(stderr[stderr.rindex("{"):stderr.rindex("}") + 1])
    if not all(math.isfinite(float(m[k])) for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")):
        raise ValueError("silent sound: no loudness correction")   # the callers skip the correction
    return m


def _loudnorm_filter(m, target):
    return (f"loudnorm=I={target}:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
            f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")


def _segment(seg, k, cfg, folder):
    """One segment -> MKV (H.264 + PCM) of the exact duration, with the details of its clips."""
    clips = seg["clips"]
    n = len(clips)
    fps = int(cfg.get("fps") or FPS)
    featured = min(n - 1, max(0, int(seg.get("featured", n // 2))))
    background = min(n - 1, max(0, int(seg.get("background", featured))))
    srcs = []
    for c in clips:
        mp4, d = _source(c["src"], cfg.get("_base"))
        length, has_audio = _probe(mp4)
        srcs.append((mp4, d, length, has_audio))
    if not srcs[featured][3]:
        raise ValueError(f"{srcs[featured][0]} has no sound track")
    finishes = [_finale(d) for _, d, _, _ in srcs]
    asked = float(seg.get("duration") or 0) or None
    if asked is not None and asked < 1:
        raise ValueError(f"segment {k + 1}: duration {asked} s (1 s at least)")
    duration, starts, cut = _clip_plan(clips, [s[2] for s in srcs], finishes, asked)
    if duration < 1:
        raise ValueError(f"segment {k + 1}: less than 1 s of video before the finale (check the clip starts)")
    if cut:
        print(f"segment {k + 1}: {asked} s asked, {duration:.1f} s available up to the finale: {duration:.1f} s used")
    inputs, used = [], []
    for (mp4, d, _, _), start, vt in zip(srcs, starts, finishes):
        inputs += ["-ss", f"{start}", "-t", f"{duration}", "-i", str(mp4)]
        used.append({"src": str(d or mp4), "from_s": start, "finale_s": round(vt, 2) if vt is not None else None})
    layer = folder / f"layer{k:02d}.png"
    _layer(seg, n, layer)
    extra = ["-loop", "1", "-framerate", str(fps), "-t", f"{duration}", "-i", str(layer)]
    badge = bool(seg.get("badge")) and bool(cfg.get("badge"))
    if badge:
        bp = folder / f"badge{k:02d}.png"
        _badge(str(cfg["badge"]), n, bp)
        extra += ["-loop", "1", "-framerate", str(fps), "-t", f"{duration}", "-i", str(bp)]
    # background: the middle band of the video, blurred and darkened (a cream background becomes a mid grey)
    # every clip brought to 1080x1920 first (a plan may name any video file; a 9:16 render is left as it is)
    g = [f"[{i}:v]fps={fps},scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:1920,setsar=1"
         + (f",split=2[s{i}][bgsrc]" if i == background else f"[s{i}]") for i in range(n)]
    g.append(f"[bgsrc]crop=1080:608:0:656,scale=192:108,boxblur=3:2,scale={W}:{H}:flags=bicubic,"
             f"eq=saturation=1.3,lutyuv=y=val*0.6,setsar=1[bg]")
    cur = "bg"
    for i, (x, y, w, h) in enumerate(_columns(n)):
        g.append(f"[s{i}]scale={w}:{h}:flags=lanczos,setsar=1[c{i}]")
        g.append(f"[{cur}][c{i}]overlay={x}:{y}:shortest=1[o{i}]")
        cur = f"o{i}"
    g.append(f"[{n}:v]format=rgba[txt]")
    g.append(f"[{cur}][txt]overlay=0:0:shortest=1[t]")
    cur = "t"
    if badge:
        t0, td = float(seg.get("badge_start", 3.0)), float(seg.get("badge_duration", 6.0))
        g.append(f"[{n + 1}:v]format=rgba,fade=t=in:st={t0}:d=0.4:alpha=1,fade=t=out:st={t0 + td}:d=0.4:alpha=1[bd]")
        g.append(f"[{cur}][bd]overlay=0:0:shortest=1[b]")
        cur = "b"
    g.append(f"[{cur}]{BT709},format=yuv420p[v]")
    ga = _audio_graph(seg, n, featured)
    target = float(cfg.get("lufs") or LUFS)
    e = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *inputs, "-filter_complex",
                        f"{ga};[a0]loudnorm=I={target}:TP=-1.5:LRA=11:print_format=json[a]", "-map", "[a]",
                        "-f", "null", "-"], capture_output=True, text=True).stderr
    try:
        m = _loudnorm_json(e)
        before = float(m["input_i"])
        g.append(f"{ga};[a0]{_loudnorm_filter(m, target)},aresample=48000,apad[a]")
    except ValueError:
        before = None
        g.append(f"{ga};[a0]apad[a]")
    out = folder / f"seg{k:02d}.mkv"
    subprocess.run([*NICE, "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs, *extra,
                    "-filter_complex", ";".join(g), "-map", "[v]", "-map", "[a]", "-t", f"{duration}", "-r", str(fps),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "14", *TAGS_709, "-c:a", "pcm_s16le", "-ar", "48000",
                    str(out)], check=True)
    return out, before, used


def _master(src, out, target):
    """Final sound: -14 LUFS integrated, true peak under -1.5 dBTP (two-pass loudnorm; gain and limiter when the
    linear correction cannot reach the target), AAC 320k, picture copied, moov atom first for streaming."""
    encoder_proc = ["-map", "0:v", "-map", "0:a", "-shortest", "-c:v", "copy", "-ar", "48000", "-c:a", "aac", "-b:a", "320k",
           "-movflags", "+faststart"]
    e = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af",
                        f"loudnorm=I={target}:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    try:
        af = _loudnorm_filter(_loudnorm_json(e), target)
    except ValueError:
        af = "anull"
    subprocess.run([*NICE, "ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", af, *encoder_proc, str(out)], check=True)
    lufs, peak = loudness_of(out)
    if lufs is not None and (abs(lufs - target) > 0.5 or (peak is not None and peak > -1.0)):
        gain = target - (loudness_of(src)[0] or target)
        for _ in range(2):
            af = f"volume={gain:.2f}dB,alimiter=limit={10 ** (-2.0 / 20):.4f}:level=disabled:attack=5:release=50"
            subprocess.run([*NICE, "ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", af, *encoder_proc, str(out)], check=True)
            lufs, peak = loudness_of(out)
            if lufs is None or abs(lufs - target) <= 0.5:
                break
            gain += target - lufs                # the limiter ate some level: catch up once
    return lufs, peak


def _contact_sheet(mp4, starts, lengths, folder):
    """<out>.contact_sheet.jpg: two frames per segment (its middle, and 1.5 s before its end, where the finale is),
    two columns, to look at before delivering."""
    from PIL import Image
    ims = []
    for k, (s, d) in enumerate(zip(starts, lengths)):
        for j, t in enumerate((s + d / 2, s + max(0.5, d - 1.5))):
            f = folder / f"sheet{k:02d}{j}.png"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(mp4), "-frames:v", "1",
                            "-vf", "scale=640:360", str(f)], check=True)
            ims.append(Image.open(f).convert("RGB"))
    sheet = Image.new("RGB", (1280 + 8, (len(ims) + 1) // 2 * 368), (0, 0, 0))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % 2) * 648, (i // 2) * 368))
    out = mp4.with_suffix(".contact_sheet.jpg")
    sheet.save(out, quality=85)
    return out


def _hms(t):
    t = int(math.floor(t + 0.5))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def _chapter_names(segs):
    names, seen = [], {}
    for s in segs:
        c = str(s.get("chapter") or s.get("title") or (s.get("lines") or [{}])[0].get("text") or "Part").strip()
        c = c[:1].upper() + c[1:]
        seen[c] = seen.get(c, 0) + 1
        names.append(c if seen[c] == 1 else f"{c} {seen[c]}")
    return names


def build_from_plan(cfg, out, info_extra=None):
    """Build the compilation described by a plan (dict, keys in English or French) into `out` (MP4)."""
    cfg = _in_english(cfg)
    segs = cfg.get("segments") or []
    if not isinstance(segs, list) or not segs or any(not isinstance(s, dict) or not s.get("clips") for s in segs):
        raise ValueError("the plan needs \"segments\": a list of segments, each with \"clips\" (1 to 3)")
    for s in segs:
        if not isinstance(s["clips"], list):
            s["clips"] = [s["clips"]]
        s["clips"] = [c if isinstance(c, dict) else {"src": c} for c in s["clips"]]   # "clips": ["<video id>"]
        if len(s["clips"]) > 3 or any("src" not in c for c in s["clips"]):
            raise ValueError("each clip needs a \"src\", and a segment holds 3 videos side by side at most")
    for s in segs:                                # every source checked before the first (long) encode
        for c in s["clips"]:
            _source(c["src"], cfg.get("_base"))
    out = Path(out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=out.stem + "-segments-", dir=out.parent))
    try:
        return _build(cfg, segs, out, folder, info_extra)
    finally:
        shutil.rmtree(folder, ignore_errors=True)    # the segments are a step: only the compilation stays on disk


def _build(cfg, segs, out, folder, info_extra):
    fade = float(cfg.get("crossfade", CROSSFADE))
    fps = int(cfg.get("fps") or FPS)
    target = float(cfg.get("lufs") or LUFS)
    parts, lengths, sources = [], [], []
    for k, seg in enumerate(segs):
        f, before, used = _segment(seg, k, cfg, folder)
        n = len(seg["clips"])
        lengths.append(_probe(f)[0])
        label = "end card" if seg.get("lines") else (seg.get("title") or "segment")
        print(f"segment {k + 1}/{len(segs)}: {label} ({lengths[-1]:.1f} s, {n} video{'s' if n > 1 else ''}"
              + (f", {before:.1f} LUFS before" if before is not None else "") + ")", flush=True)
        parts.append(f)
        sources.append(used)
    if fade <= 0:
        fade = 0.0                                   # a crossfade of 0 is a straight cut, not a 0.1 s overlap to be paid for
    elif len(parts) > 1 and not 0.1 <= fade <= min(lengths) / 2:   # xfade and acrossfade need a real overlap
        fade = min(max(fade, 0.1), min(lengths) / 2)
        print(f"crossfade set to {fade:.2f} s (between 0.1 s and half the shortest segment)")
    inputs = sum((["-i", str(p)] for p in parts), [])
    if fade == 0 and len(parts) > 1:
        # no overlap: butt the segments together, the file is exactly the sum of their lengths
        g = ["".join(f"[{k}:v][{k}:a]" for k in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=1[v][a]"]
        v, a = "v", "a"
    else:
        # crossfades: picture (xfade) and sound (acrossfade, constant power)
        g, v, a, off = [], "0:v", "0:a", 0.0
        for k in range(1, len(parts)):
            off += lengths[k - 1] - fade
            g.append(f"[{v}][{k}:v]xfade=transition=fade:duration={fade}:offset={off:.3f}[v{k}]")
            g.append(f"[{a}][{k}:a]acrossfade=d={fade}:c1=qsin:c2=qsin[a{k}]")
            v, a = f"v{k}", f"a{k}"
    g.append(f"[{v}]format=yuv420p[vf]")
    raw = folder / "assembly.mkv"
    subprocess.run([*NICE, "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs,
                    "-filter_complex", ";".join(g), "-map", "[vf]", "-map", f"[{a}]" if len(parts) > 1 else "0:a",
                    "-r", str(fps), "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high",
                    "-level:v", "4.1" if fps <= 30 else "4.2", "-pix_fmt", "yuv420p", *TAGS_709,
                    "-c:a", "pcm_s16le", str(raw)], check=True)
    print("master: -14 LUFS, true peak under -1 dBTP", flush=True)
    lufs, peak = _master(raw, out, target)
    starts, t = [], 0.0
    for d in lengths:
        starts.append(t)
        t += d - fade
    names = _chapter_names(segs)
    # a chapter starts in the middle of its crossfade (the first one at 0:00, as YouTube requires)
    chapters = [f"{_hms(s + (fade / 2 if s else 0))} {c}" for s, c in zip(starts, names)]
    total = _probe(out)[0]
    issues, warnings = [], []
    if lufs is None or abs(lufs - target) > 1.0:
        issues.append(f"loudness {lufs} LUFS (target {target})")
    if peak is not None and peak > -1.0:
        issues.append(f"true peak {peak} dBTP (over -1)")
    if len(chapters) < 3 or any(d - fade < 10 for d in lengths):
        warnings.append("YouTube makes chapters only with at least 3 chapters of 10 s or more: these will not show")
    if total < 480:
        warnings.append(f"{_hms(total)} long: mid-roll ads need 8 minutes or more")
    info = {"output": str(out), **({"title": cfg["title"]} if cfg.get("title") else {}), **(info_extra or {}),
            "duration_s": round(total, 2), "mid_roll_possible": total >= 480, "lufs": lufs, "true_peak_dbfs": peak,
            "issues": issues, "warnings": warnings,
            "segments": [{"title": seg.get("title") or ("end card" if seg.get("lines") else ""), "start_s": round(s, 2),
                          "duration_s": round(d, 2), "videos": len(seg["clips"]), "clips": u,
                          "end_card": bool(seg.get("lines"))}
                         for s, d, seg, u in zip(starts, lengths, segs, sources)],
            "chapters": chapters, "chapters_file": str(out.with_suffix(".chapters.txt"))}
    info["contact_sheet"] = str(_contact_sheet(out, starts, lengths, folder))
    out.with_suffix(".json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    out.with_suffix(".chapters.txt").write_text("\n".join(chapters) + "\n")
    return info


def plan_from_ids(ids, group=1, seconds=None, end_card=None, title=None, fps=None):
    """The plan of `./sim compile <ids>`: one segment per video (or `group` 2 or 3 side by side, in order), each
    ending on its finale, then an end card on the first video (end_card: list of lines, [] for none)."""
    group = max(1, min(3, int(group or 1)))
    folders = []
    for v in ids:
        _, d = _source(v)
        if d is None:
            raise ValueError(f"{v}: compile takes video ids or render folders (use --plan for other video files)")
        folders.append(d)
    segs = []
    for k in range(0, len(folders), group):
        chunk = folders[k:k + group]
        titles = [video_title(d) for d in chunk]
        if len(chunk) == 1:
            seg = {"title": titles[0], "hook": video_hook(chunk[0])}
        elif len(set(titles)) == 1:
            seg = {"title": titles[0]}
        else:
            seg = {"title": " / ".join(dict.fromkeys(titles)), "chapter": ", ".join(dict.fromkeys(titles))}
        seg["clips"] = [{"src": str(d)} for d in chunk]
        if seconds:
            seg["duration"] = float(seconds)
        segs.append(seg)
    lines = END_LINES if end_card is None else [
        {"text": t, "size": 64 if i < len(end_card) - 1 or len(end_card) == 1 else 72,
         "colour": list(WHITE if i < len(end_card) - 1 or len(end_card) == 1 else YELLOW)}
        for i, t in enumerate(end_card)]
    if lines:
        segs.append({"lines": lines, "chapter": lines[0]["text"], "clips": [{"src": str(folders[0])}],
                     "duration": END_SECONDS})
    cfg = {"segments": segs, "fps": fps or FPS}
    if title:
        cfg["title"] = title
    return cfg


def build_compilation(ids, title, out, group=1, seconds=None, end_card=None, fps=None):
    """./sim compile <ids>: see plan_from_ids."""
    cfg = plan_from_ids(ids, group=group, seconds=seconds, end_card=end_card, title=title, fps=fps)
    return build_from_plan(cfg, out, info_extra={"episodes": list(ids)})


def last_ids(n):
    """The n most recent rendered videos of the work folder (oldest first)."""
    if int(n) < 1:
        raise ValueError("--last needs a number of videos (1 or more)")
    vids = sorted(p.name for p in RC.RENDERS.glob("*") if p.is_dir() and (p / "video.mp4").exists())
    return vids[-int(n):]
