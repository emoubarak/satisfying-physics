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
RACINE = Path(__file__).resolve().parent.parent
POLICE = str(RACINE / "assets" / "fonts" / "TikTokSans.ttf")


def couleur(h, a=1.0):
    r, g, b = hex_rgb(h)
    return skia.Color4f(r, g, b, a)


def peinture(h, a=1.0, trait=None, aa=True, mode=None):
    p = skia.Paint(AntiAlias=aa, Color4f=couleur(h, a))
    if trait:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(trait)
    if mode is not None:
        p.setBlendMode(mode)
    return p


@functools.lru_cache(maxsize=16)
def fond(palette, motif="degrade"):
    """Background computed once per video (vertical gradient + vignette, optional light grid)."""
    p = PALETTES[palette]
    s = skia.Surface(W, H)
    c = s.getCanvas()
    sh = skia.GradientShader.MakeLinear([(0, 0), (0, H)], [couleur(p["fond"][0]).toColor(), couleur(p["fond"][1]).toColor()])
    c.drawPaint(skia.Paint(Shader=sh))
    if motif == "grille":
        g = peinture(p["texte"], 0.04, trait=1.5)
        for x in range(0, W + 1, 60):
            c.drawLine(x, 0, x, H, g)
        for y in range(0, H + 1, 60):
            c.drawLine(0, y, W, y, g)
    elif motif == "points":
        g = peinture(p["texte"], 0.06)
        for x in range(30, W, 60):
            for y in range(30, H, 60):
                c.drawCircle(x, y, 1.6, g)
    # vignette: darkened edges (or lightened on a light background)
    clair = palette == "creme"
    v = skia.GradientShader.MakeRadial((W / 2, H * 0.47), H * 0.75,
                                       [skia.Color4f(0, 0, 0, 0).toColor(),
                                        skia.Color4f(1, 1, 1, 0.0).toColor() if clair else skia.Color4f(0, 0, 0, 0.55).toColor()])
    c.drawPaint(skia.Paint(Shader=v))
    return s.makeImageSnapshot()


@functools.lru_cache(maxsize=512)
def sprite_halo(rayon, hexa, force=1.0):
    """Blurred halo precomputed per (radius, colour): the glow costs only one drawImage per frame."""
    r = int(rayon)
    m = int(r * 2.2 + 8)
    s = skia.Surface(2 * m, 2 * m)
    c = s.getCanvas()
    c.clear(skia.Color4f(0, 0, 0, 0))
    p = peinture(hexa, 0.55 * force)
    p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.0, r * 0.7)))
    c.drawCircle(m, m, r * 1.25, p)
    return s.makeImageSnapshot(), m


def halo(c, x, y, rayon, hexa, force=1.0):
    img, m = sprite_halo(int(max(2, rayon)), hexa, round(force, 1))
    c.drawImage(img, x - m, y - m, paint=skia.Paint(BlendMode=skia.BlendMode.kPlus))


def balle(c, x, y, r, hexa, lueur=True, reflet=True, contour=None):
    if lueur:
        halo(c, x, y, r, hexa)
    c.drawCircle(x, y, r, peinture(hexa))
    if contour:
        c.drawCircle(x, y, r, peinture(contour, 0.9, trait=max(1.5, r * 0.12)))
    if reflet and r > 6:
        c.drawCircle(x - r * 0.32, y - r * 0.35, r * 0.28, peinture("#ffffff", 0.35))


def trainee(c, pts, r, hexa, alpha=0.5, mode="cercles"):
    """pts: past positions, oldest first."""
    n = len(pts)
    if n < 2:
        return
    if mode == "ruban":
        for k in range(1, n):
            a = alpha * k / n
            c.drawLine(pts[k - 1][0], pts[k - 1][1], pts[k][0], pts[k][1],
                       peinture(hexa, a, trait=max(1.0, 2 * r * (0.3 + 0.7 * k / n))))
        return
    for k, (x, y) in enumerate(pts):
        a = alpha * ((k + 1) / n) ** 1.6
        c.drawCircle(x, y, r * (0.35 + 0.65 * (k + 1) / n), peinture(hexa, a))


@functools.lru_cache(maxsize=8)
def _typeface(poids=800):
    """TikTok Sans is a variable font (axes opsz, wdth, wght 300-900, slnt): the weight is pinned."""
    tf = skia.Typeface.MakeFromFile(POLICE)
    VP = skia.FontArguments.VariationPosition
    coords = VP.Coordinates([VP.Coordinate(0x77676874, float(poids)), VP.Coordinate(0x6f70737a, 36.0)])
    a = skia.FontArguments()
    a.setVariationDesignPosition(VP(coords))
    return tf.makeClone(a)


@functools.lru_cache(maxsize=32)
def _police(taille, poids=800):
    f = skia.Font(_typeface(poids), taille)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    return f


def texte(c, txt, x, y, taille=64, hexa="#ffffff", contour="#000000", ep=None, align="centre", alpha=1.0, gras=True):
    """TikTok-style text: fill + thick outline (readable on any background)."""
    f = _police(int(taille))
    largeur = f.measureText(txt)
    x0 = x - largeur / 2 if align == "centre" else x
    blob = skia.TextBlob.MakeFromString(txt, f)
    ep = ep if ep is not None else max(4, taille * 0.14)
    if contour:
        pc = peinture(contour, alpha, trait=ep)
        pc.setStrokeJoin(skia.Paint.kRound_Join)
        c.drawTextBlob(blob, x0, y, pc)
    c.drawTextBlob(blob, x0, y, peinture(hexa, alpha))
    return largeur


def ajuster(txt, largeur_max, taille_max):
    t = taille_max
    while t > 24 and _police(int(t)).measureText(txt) > largeur_max:
        t -= 2
    return t


def lignes(txt, largeur_max, taille):
    """Split a text into lines that fit in largeur_max (whole words)."""
    f = _police(int(taille))
    mots, out, cur = txt.split(), [], ""
    for m in mots:
        essai = (cur + " " + m).strip()
        if f.measureText(essai) <= largeur_max or not cur:
            cur = essai
        else:
            out.append(cur)
            cur = m
    if cur:
        out.append(cur)
    if len(out) != 2:
        return out
    # two lines: balanced split rather than a lone word below ("Pick your / color"), and preferably after
    # the end of a sentence ("12 colors of sand. / Will it fill to the line?") when both halves fit
    coupes = []
    for k in range(1, len(mots)):
        a, b = " ".join(mots[:k]), " ".join(mots[k:])
        wa, wb = f.measureText(a), f.measureText(b)
        if wa <= largeur_max and wb <= largeur_max:
            coupes.append((not mots[k - 1].endswith((".", "?", "!", ":")), max(wa, wb), a, b))
    if not coupes:
        return out
    phrase = [c for c in coupes if not c[0]]
    # a sentence end only wins if its longest line stays reasonable (at most 1.5 times the balanced split)
    meilleur = min(coupes, key=lambda c: c[1])
    if phrase and min(phrase, key=lambda c: c[1])[1] <= 1.5 * meilleur[1]:
        meilleur = min(phrase, key=lambda c: c[1])
    return [meilleur[2], meilleur[3]]


class Encodeur:
    """RGBA stream -> ffmpeg (x264, yuv420p, 60 fps). The sound track is added in the same pass."""

    def __init__(self, chemin, fps=60, wav=None, crf=17, preset="medium"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
               "-r", str(fps), "-i", "-"]
        if wav:
            cmd += ["-i", str(wav)]
        cmd += ["-map", "0:v"] + (["-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-shortest"] if wav else [])
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-profile:v", "high", "-movflags", "+faststart", str(chemin)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def ecrire(self, arr):
        self.p.stdin.write(arr.tobytes())

    def fermer(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed")


class Toile:
    def __init__(self):
        self.arr = np.zeros((H, W, 4), dtype=np.uint8)
        self.surface = skia.Surface(self.arr)
        self.c = self.surface.getCanvas()


def rendre(enr, recette, fmt, chemin_mp4, wav=None, debut=0, fin=None, pas=1, apercu_png=None):
    """Render the recording with the format module `fmt` (which provides dessiner(c, etat, ctx)).

    debut/fin/pas: render a part only (quick check). apercu_png: list of frames to save as PNG.
    """
    t = Toile()
    st = recette["style"]
    ctx = {"recette": recette, "fond": fond(st["palette"], st.get("motif", "degrade")), "enr": enr, "memo": {}}
    fin = enr.n_frames if fin is None else min(fin, enr.n_frames)
    enc = Encodeur(chemin_mp4, fps=int(enr.fps / pas), wav=wav) if chemin_mp4 else None
    apercu_png = set(apercu_png or [])
    sorties = []
    for i in range(debut, fin, pas):
        ctx["i"] = i
        ctx["t"] = i / enr.fps
        t.c.drawImage(ctx["fond"], 0, 0)
        fmt.dessiner(t.c, enr.frames[i], ctx)
        if enc:
            enc.ecrire(t.arr)
        if i in apercu_png:
            p = Path(chemin_mp4 or ".").with_name(f"frame-{i:05d}.png") if chemin_mp4 else Path(f"frame-{i:05d}.png")
            t.surface.makeImageSnapshot().save(str(p), skia.kPNG)
            sorties.append(str(p))
    if enc:
        enc.fermer()
    return sorties


def frame_png(enr, recette, fmt, i, chemin):
    t = Toile()
    st = recette["style"]
    ctx = {"recette": recette, "fond": fond(st["palette"], st.get("motif", "degrade")), "enr": enr, "memo": {}, "i": i, "t": i / enr.fps}
    t.c.drawImage(ctx["fond"], 0, 0)
    fmt.dessiner(t.c, enr.frames[i], ctx)
    t.surface.makeImageSnapshot().save(str(chemin), skia.kPNG)
    return chemin


def accroche(c, rec, y0=250, largeur=900):
    """Hook text at the top of the screen, in one of three styles seen on videos that work:
    - contour: thick white text with a black outline (readable anywhere);
    - etiquette: black text on a rounded white banner (TikTok's "native text" style);
    - simple: white without outline on a dark background.
    """
    from .style import PALETTES
    txt = rec["texte"]
    pal = PALETTES[rec["style"]["palette"]]
    style = txt.get("style", "contour")
    taille = txt.get("taille", 64 if style != "etiquette" else 54)
    ls = lignes(txt["accroche"], largeur, taille)[:2]
    blanc = pal["texte"]
    noir = "#000000" if blanc != "#1d1d1d" else "#ffffff"
    for k, l in enumerate(ls):
        y = y0 + k * taille * 1.18
        if style == "etiquette":
            w = _police(int(taille)).measureText(l)
            r = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(540 - w / 2 - 22, y - taille * 0.92, w + 44, taille * 1.22), 16, 16)
            c.drawRRect(r, peinture("#ffffff"))
            texte(c, l, 540, y, taille, "#000000", None)
        elif style == "simple":
            texte(c, l, 540, y, taille, blanc, None)
        else:
            texte(c, l, 540, y, taille, blanc, noir)
