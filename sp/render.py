"""Image rendering: skia (CPU, anti-aliased) on a numpy array, piped as is to ffmpeg (no PNG written).

TikTok safe zones (1080x1920): the top (tabs) down to ~y 150, the column of buttons on the right (x > 940,
y 700-1500), the caption at the bottom (y > 1560). The action lives in a centred square (x 60-1020, y 380-1460),
the hook text between y 170 and 360.
"""
from __future__ import annotations

import functools
import os
import subprocess
from pathlib import Path

import numpy as np
import skia

from .style import PALETTES, hex_rgb

W, H = 1080, 1920
ROOT_DIR = Path(__file__).resolve().parent.parent
FONT_FILE = str(ROOT_DIR / "assets" / "fonts" / "TikTokSans.ttf")


def colour(h, a=1.0):
    r, g, b = hex_rgb(h)
    return skia.Color4f(r, g, b, a)


def paint_of(h, a=1.0, stroke=None, aa=True, mode=None):
    p = skia.Paint(AntiAlias=aa, Color4f=colour(h, a))
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
    if mode is not None:
        p.setBlendMode(mode)
    return p


@functools.lru_cache(maxsize=16)
def backdrop(palette, pattern_name="degrade"):
    """Background computed once per video (vertical gradient + vignette, optional light grid)."""
    p = PALETTES[palette]
    s = skia.Surface(W, H)
    c = s.getCanvas()
    sh = skia.GradientShader.MakeLinear([(0, 0), (0, H)], [colour(p["fond"][0]).toColor(), colour(p["fond"][1]).toColor()])
    c.drawPaint(skia.Paint(Shader=sh))
    if pattern_name == "grille":
        g = paint_of(p["texte"], 0.04, stroke=1.5)
        for x in range(0, W + 1, 60):
            c.drawLine(x, 0, x, H, g)
        for y in range(0, H + 1, 60):
            c.drawLine(0, y, W, y, g)
    elif pattern_name == "points":
        g = paint_of(p["texte"], 0.06)
        for x in range(30, W, 60):
            for y in range(30, H, 60):
                c.drawCircle(x, y, 1.6, g)
    # vignette: darkened edges (or lightened on a light background)
    light = palette == "creme"
    v = skia.GradientShader.MakeRadial((W / 2, H * 0.47), H * 0.75,
                                       [skia.Color4f(0, 0, 0, 0).toColor(),
                                        skia.Color4f(1, 1, 1, 0.0).toColor() if light else skia.Color4f(0, 0, 0, 0.55).toColor()])
    c.drawPaint(skia.Paint(Shader=v))
    return s.makeImageSnapshot()


@functools.lru_cache(maxsize=512)
def sprite_halo(radius_of, hexa, force=1.0):
    """Blurred halo precomputed per (radius, colour): the glow costs only one drawImage per frame."""
    r = int(radius_of)
    m = int(r * 2.2 + 8)
    s = skia.Surface(2 * m, 2 * m)
    c = s.getCanvas()
    c.clear(skia.Color4f(0, 0, 0, 0))
    p = paint_of(hexa, 0.55 * force)
    p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.0, r * 0.7)))
    c.drawCircle(m, m, r * 1.25, p)
    return s.makeImageSnapshot(), m


def halo(c, x, y, radius_of, hexa, force=1.0):
    img, m = sprite_halo(int(max(2, radius_of)), hexa, round(force, 1))
    c.drawImage(img, x - m, y - m, paint=skia.Paint(BlendMode=skia.BlendMode.kPlus))


def ball(c, x, y, r, hexa, glow_fx=True, reflet=True, outline=None):
    if glow_fx:
        halo(c, x, y, r, hexa)
    c.drawCircle(x, y, r, paint_of(hexa))
    if outline:
        c.drawCircle(x, y, r, paint_of(outline, 0.9, stroke=max(1.5, r * 0.12)))
    if reflet and r > 6:
        c.drawCircle(x - r * 0.32, y - r * 0.35, r * 0.28, paint_of("#ffffff", 0.35))


def trail_len(c, pts, r, hexa, alpha=0.5, mode="cercles"):
    """pts: past positions, oldest first."""
    n = len(pts)
    if n < 2:
        return
    if mode == "ruban":
        for k in range(1, n):
            a = alpha * k / n
            c.drawLine(pts[k - 1][0], pts[k - 1][1], pts[k][0], pts[k][1],
                       paint_of(hexa, a, stroke=max(1.0, 2 * r * (0.3 + 0.7 * k / n))))
        return
    for k, (x, y) in enumerate(pts):
        a = alpha * ((k + 1) / n) ** 1.6
        c.drawCircle(x, y, r * (0.35 + 0.65 * (k + 1) / n), paint_of(hexa, a))


@functools.lru_cache(maxsize=8)
def _typeface(weight=800):
    """TikTok Sans is a variable font (axes opsz, wdth, wght 300-900, slnt): the weight is pinned."""
    tf = skia.Typeface.MakeFromFile(FONT_FILE)
    VP = skia.FontArguments.VariationPosition
    coords = VP.Coordinates([VP.Coordinate(0x77676874, float(weight)), VP.Coordinate(0x6f70737a, 36.0)])
    a = skia.FontArguments()
    a.setVariationDesignPosition(VP(coords))
    return tf.makeClone(a)


@functools.lru_cache(maxsize=32)
def _font_of(size_px, weight=800):
    f = skia.Font(_typeface(weight), size_px)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    return f


def draw_text(c, txt, x, y, size_px=64, hexa="#ffffff", outline="#000000", ep=None, align="centre", alpha=1.0, bold=True):
    """TikTok-style text: fill + thick outline (readable on any background)."""
    f = _font_of(int(size_px))
    width = f.measureText(txt)
    x0 = x - width / 2 if align == "centre" else x
    blob = skia.TextBlob.MakeFromString(txt, f)
    ep = ep if ep is not None else max(4, size_px * 0.14)
    if outline:
        pc = paint_of(outline, alpha, stroke=ep)
        pc.setStrokeJoin(skia.Paint.kRound_Join)
        c.drawTextBlob(blob, x0, y, pc)
    c.drawTextBlob(blob, x0, y, paint_of(hexa, alpha))
    return width


texte = draw_text                      # the 1.0 name, still imported by scripts written against it

def adjust(txt, max_width, max_size):
    t = max_size
    while t > 24 and _font_of(int(t)).measureText(txt) > max_width:
        t -= 2
    return t


def rows_of(txt, max_width, size_px):
    """Split a text into lines that fit in largeur_max (whole words)."""
    f = _font_of(int(size_px))
    words_of, out, cur = txt.split(), [], ""
    for m in words_of:
        attempt = (cur + " " + m).strip()
        if f.measureText(attempt) <= max_width or not cur:
            cur = attempt
        else:
            out.append(cur)
            cur = m
    if cur:
        out.append(cur)
    if len(out) != 2:
        return out
    # two lines: balanced split rather than a lone word below ("Pick your / color"), and preferably after
    # the end of a sentence ("12 colors of sand. / Will it fill to the line?") when both halves fit
    cuts = []
    for k in range(1, len(words_of)):
        a, b = " ".join(words_of[:k]), " ".join(words_of[k:])
        wa, wb = f.measureText(a), f.measureText(b)
        if wa <= max_width and wb <= max_width:
            cuts.append((not words_of[k - 1].endswith((".", "?", "!", ":")), max(wa, wb), a, b))
    if not cuts:
        return out
    phrase = [c for c in cuts if not c[0]]
    # a sentence end only wins if its longest line stays reasonable (at most 1.5 times the balanced split)
    best_take = min(cuts, key=lambda c: c[1])
    if phrase and min(phrase, key=lambda c: c[1])[1] <= 1.5 * best_take[1]:
        best_take = min(phrase, key=lambda c: c[1])
    return [best_take[2], best_take[3]]


class Encoder:
    """RGBA stream -> ffmpeg (x264, yuv420p, 60 fps). The sound track is added in the same pass."""

    def __init__(self, path_to, fps=60, wav=None, crf=17, preset="medium"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
               "-r", str(fps), "-i", "-"]
        if wav:
            cmd += ["-i", str(wav)]
        cmd += ["-map", "0:v"] + (["-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-shortest"] if wav else [])
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-profile:v", "high", "-movflags", "+faststart", str(path_to)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write_out(self, arr):
        self.p.stdin.write(arr.tobytes())

    def close_up(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed")


class Board:
    def __init__(self):
        self.arr = np.zeros((H, W, 4), dtype=np.uint8)
        self.surface = skia.Surface(self.arr)
        self.c = self.surface.getCanvas()


def render_video(enr, recipe, fmt, mp4_path, wav=None, start_t=0, end=None, step=1, preview_png=None):
    """Render the recording with the format module `fmt` (which provides dessiner(c, etat, ctx)).

    debut/fin/pas: render a part only (quick check). apercu_png: list of frames to save as PNG.
    """
    t = Board()
    st = recipe["style"]
    ctx = {"recette": recipe, "fond": backdrop(st["palette"], st.get("motif", "degrade")), "enr": enr, "memo": {}}
    end = enr.n_frames if end is None else min(end, enr.n_frames)
    encoder_proc = Encoder(mp4_path, fps=int(enr.fps / step), wav=wav) if mp4_path else None
    preview_png = set(preview_png or [])
    exits = []
    for i in range(start_t, end, step):
        ctx["i"] = i
        ctx["t"] = i / enr.fps
        t.c.drawImage(ctx["fond"], 0, 0)
        fmt.draw_frame(t.c, enr.frames[i], ctx)
        if encoder_proc:
            encoder_proc.write_out(t.arr)
        if i in preview_png:
            p = Path(mp4_path or ".").with_name(f"frame-{i:05d}.png") if mp4_path else Path(f"frame-{i:05d}.png")
            t.surface.makeImageSnapshot().save(str(p), skia.kPNG)
            exits.append(str(p))
    if encoder_proc:
        encoder_proc.close_up()
    return exits


def frame_png(enr, recipe, fmt, i, path_to):
    t = Board()
    st = recipe["style"]
    ctx = {"recette": recipe, "fond": backdrop(st["palette"], st.get("motif", "degrade")), "enr": enr, "memo": {}, "i": i, "t": i / enr.fps}
    t.c.drawImage(ctx["fond"], 0, 0)
    fmt.draw_frame(t.c, enr.frames[i], ctx)
    t.surface.makeImageSnapshot().save(str(path_to), skia.kPNG)
    return path_to


def hook(c, rec, y0=250, width=900):
    """Hook text at the top of the screen, in one of three styles seen on videos that work:
    - contour: thick white text with a black outline (readable anywhere);
    - etiquette: black text on a rounded white banner (TikTok's "native text" style);
    - simple: white without outline on a dark background.
    """
    from .style import PALETTES
    txt = rec["texte"]
    pal = PALETTES[rec["style"]["palette"]]
    style = txt.get("style", "contour")
    size_px = txt.get("taille", 64 if style != "etiquette" else 54)
    ls = rows_of(txt["accroche"], width, size_px)[:2]
    white = pal["texte"]
    black = "#000000" if white != "#1d1d1d" else "#ffffff"
    for k, l in enumerate(ls):
        y = y0 + k * size_px * 1.18
        if style == "etiquette":
            w = _font_of(int(size_px)).measureText(l)
            r = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(540 - w / 2 - 22, y - size_px * 0.92, w + 44, size_px * 1.22), 16, 16)
            c.drawRRect(r, paint_of("#ffffff"))
            draw_text(c, l, 540, y, size_px, "#000000", None)
        elif style == "simple":
            draw_text(c, l, 540, y, size_px, white, None)
        else:
            draw_text(c, l, 540, y, size_px, white, black)
