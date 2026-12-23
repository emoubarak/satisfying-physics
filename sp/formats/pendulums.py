"""Format "pendules": the pendulum wave (the classic "Pendulum Waves" lecture demonstration).

N pendulums (12 to 24) released together from the same side. Pendulum k makes exactly K0 + k oscillations during
the cycle Γ: they drift out of alignment into a snake-like wave, pass through patterns (two rows at Γ/2, three at
Γ/3...) and realign EXACTLY at Γ (placed ~2 s before the end), where they lock on the start line (distinct ending,
no loop). Analytic motion, no integration: x_k(t) = A cos(2π f_k t), f_k = (K0 + k) / Γ.

Sound: each time a ball comes back to touch the start line (once per oscillation), it plays ITS note (pentatonic
scale, low for the long ones, high for the short ones). Chosen on purpose instead of the pass through the center:
with the "start line" rule, the full chord falls exactly at 0 and at Γ by the rule itself, Γ/2 gives only half a
chord (every other row), Γ/3 a third...; at the center, Γ/2 would give a false realignment (all the balls at the
center at the same instant) and a full chord in the middle of the video. Victory chord just after Γ.

Views: "dessus" (top: one row per pendulum, the ball swings horizontally around x = 500, pivot bar at the center);
"face" (front: seen along the bar axis: common pivot, concentric lengths, fan of strings).
The director picks the seed: realignment instant (~2 s before the end) and amplitude.
"""
from __future__ import annotations

import math
import random

from ..recording import Enregistrement, Evenement
from .. import render as R
from ..style import PALETTES, hue

NOM = "pendulums"
SEUIL = 30.0
HASHTAGS = ["#pendulumwave", "#polyrhythm"]

CX = 500.0                     # pivot axis (top view): left of center, away from the button column
Y_HAUT, Y_BAS = 450.0, 1420.0  # first and last row (top view)
PIVOT_Y = 420.0                # common pivot (front view)
FIN_IDEALE = 2.0               # seconds between the realignment and the end of the video
FRACTIONS = [(1, 4), (1, 3), (1, 2), (2, 3), (3, 4)]   # patterns marked on the progress bar

MAJ = [0, 2, 4, 7, 9]          # major pentatonic (= sp.audio.melodies.gamme_pentatonique)
MIN = [0, 3, 5, 7, 10]         # minor pentatonic (same notes as the relative major: no dissonance)

# usable range per instrument (MIDI): n distinct notes must fit without octave folding
# (VCSL: marimba samples 41-96, kalimba 43-97, glock 79-108, xylo 67-108, stretched by 6 semitones at most)
TESSITURES = {"vcsl_marimba": (35, 102), "marimba": (40, 92), "vcsl_kalimba": (37, 103), "kalimba": (48, 96),
              "vcsl_glock": (76, 110), "vcsl_xylo": (64, 108), "glass": (55, 96)}
PREFERES = ["vcsl_marimba", "vcsl_marimba", "marimba", "vcsl_kalimba", "kalimba", "vcsl_glock", "vcsl_xylo", "glass"]


def espace(rng):
    n = rng.choice([12, 15, 16, 18, 20, 24])
    lo, hi = bornes_K0(n)
    return {
        "n": n,
        "K0": rng.randint(lo, hi),
        "A": rng.choice([300, 330, 355]),            # amplitude (px); front view: displacement of the longest
        "gamme": rng.choice(["majeure", "majeure", "mineure"]),
        "tonique": rng.choice([0, 2, 3, 5, 7, 9]),   # C, D, E flat, F, G, A
        "vue": rng.choice(["dessus", "dessus", "face"]) if n <= 18 else "dessus",
        "cote": rng.choice([1, -1]),                 # side of the release (and of the realignment line)
        "lien": rng.choice([True, False]),           # line joining the balls: the wave reads better
        "fin": FIN_IDEALE,                           # target gap realignment -> end (tuned per seed by the director)
        "fin_jeu": 0.8,                              # spread of this gap from one seed to another
    }


def bornes_K0(n):
    """K0: oscillations of the longest pendulum during the cycle. Highest frequency <= ~1.3 Hz (readable at
    60 fps), lowest >= ~0.45 Hz (no dead time), at most ~18 notes/s on average (n K0 + n(n-1)/2 over Γ)."""
    hi = min(78 - (n - 1), int((18 * 60 - n * (n - 1) / 2) / n))
    return 30, max(30, hi)


# ------------------------------------------------------------------ notes

def _base(m, instrument):
    """Lowest note (tonic in the right octave) so that the n notes fit in the range, scale centered;
    None if no octave fits."""
    deg = _degres(m["n"], m.get("gamme", "majeure"))
    lo, hi = TESSITURES.get(instrument, (45, 90))
    ok = [m.get("tonique", 0) + 12 * o for o in range(1, 9)]
    ok = [b for b in ok if b >= lo and b + deg[-1] <= hi]
    if not ok:
        return None
    return min(ok, key=lambda b: abs(b + deg[-1] / 2 - (lo + hi) / 2))


def instruments_possibles(m):
    return [i for i in dict.fromkeys(PREFERES) if _base(m, i) is not None]


def _degres(n, gamme):
    d = MAJ if gamme == "majeure" else MIN
    return [12 * (i // 5) + d[i % 5] for i in range(n)]


def notes_pendules(m, instrument):
    """MIDI note of each pendulum (k = 0: the longest, the lowest). Octave chosen to center the scale in the
    instrument's range (any instrument: default 45-90)."""
    deg = _degres(m["n"], m["gamme"])
    base = _base(m, instrument)
    if base is None:                            # forced instrument too narrow: scale centered anyway
        lo, hi = TESSITURES.get(instrument, (45, 90))
        base = m["tonique"] + 12 * round(((lo + hi) / 2 - deg[-1] / 2 - m["tonique"]) / 12)
    return [base + d for d in deg]


def accord_victoire(m):
    r = 60 + m["tonique"]
    if r > 66:
        r -= 12
    tierce = 4 if m["gamme"] == "majeure" else 3
    return [r, r + 7, r + 12, r + 12 + tierce, r + 19, r + 24]


# ------------------------------------------------------------------ geometry

def geometrie(m, A=None):
    n = m["n"]
    A = A or m["A"]
    g = {"vue": m.get("vue", "dessus"), "cote": m.get("cote", 1), "n": n, "A": A}
    if g["vue"] == "face":
        r_max = Y_BAS + 20 - PIVOT_Y                 # lowest ball near y 1440
        r_min = r_max * 0.3
        pas = (r_max - r_min) / (n - 1)
        g.update(pivot=(CX, PIVOT_Y), rayons=[r_max - k * pas for k in range(n)],
                 theta=math.asin(min(0.95, A / r_max)), pas=pas, rb=min(22.0, 0.36 * pas))
    else:
        pas = (Y_BAS - Y_HAUT) / (n - 1)
        # the shortest (fastest, highest pitched) at the top
        g.update(ys=[Y_HAUT + (n - 1 - k) * pas for k in range(n)], pas=pas, rb=min(24.0, 0.34 * pas))
    return g


def position(g, k, s):
    """s: normalized displacement (1 = on the start line, -1 = on the other side)."""
    if g["vue"] == "face":
        th = g["cote"] * g["theta"] * s
        px, py = g["pivot"]
        r = g["rayons"][k]
        return px + r * math.sin(th), py + r * math.cos(th)
    return CX + g["cote"] * g["A"] * s, g["ys"][k]


# ------------------------------------------------------------------ simulation

def simuler(recette, seed, duree=None):
    m = recette["mecanique"]
    fps = recette.get("fps", 60)
    duree = duree or recette["duree"]
    rng = random.Random(seed)
    n, K0 = m["n"], m["K0"]
    fin = min(3.4, max(0.8, m.get("fin", FIN_IDEALE) + rng.uniform(-1, 1) * m.get("fin_jeu", 0.8)))
    gamma = duree - fin
    A = m["A"] * rng.uniform(0.93, 1.04)
    A = min(A, 360.0)                               # x 140-860 (+ radius, halo): away from the button column (x > 940)
    g = geometrie(m, A)
    instr = recette["son"].get("instrument", "marimba")
    notes = notes_pendules(m, instr)
    freqs = [(K0 + k) / gamma for k in range(n)]
    evts = []
    # alignment chords (0 and Γ) spread from low to high over 30 ms: 18 attacks on the same sample made the
    # limiter work (chord at +1 dB above the average, measured); spread out + softer running notes: the chord
    # comes out ~6 dB above the average
    egrene = 0.03 / max(1, n - 1)
    for k in range(n):
        N = K0 + k
        x_pan = 540 + (k / max(1, n - 1) - 0.5) * 640          # lows on the left, highs on the right (like a piano)
        _, y = position(g, k, 1.0)
        for j in range(N + 1):                                # j = N: t = Γ exactly (full chord)
            t = j * gamma / N
            aligne = j == 0 or j == N
            if aligne:
                force, gain, t = 0.95, 1.0, t + egrene * k
            else:                                             # the hits get stronger and brighter toward the end
                u = (t / gamma) ** 2
                force, gain = 0.5 + 0.35 * u, 0.45 + 0.2 * u
            evts.append(Evenement(t, "passage", force, k, x_pan, y,
                                  {"son": instr, "note": notes[k], "gain": round(gain, 3), "aligne": aligne}))
    evts.append(Evenement(gamma + 0.3, "victoire", 1.0, 0, 540, 960, {"notes": accord_victoire(m)}))
    evts.sort(key=lambda e: e.t)
    frames = []
    for i in range(int(round(duree * fps))):
        t = (i + 1) / fps                             # mix convention: frame i shows the state at (i+1)/fps
        if t < gamma:
            ph = [2 * math.pi * f * t for f in freqs]
            s = tuple(round(math.cos(p), 5) for p in ph)
            cs = sum(math.cos(p) for p in ph)
            sn = sum(math.sin(p) for p in ph)
            sync = math.hypot(cs, sn) / n
        else:
            s = (1.0,) * n                             # realigned: locked on the line (zero speed at Γ)
            sync = 1.0
        frames.append({"t": t, "s": s, "sync": round(sync, 4), "en_jeu": n})
    pas_notes = sum(1 for e in evts if e.type == "passage")
    meta = {"victoire_t": gamma, "seed": seed, "gamma": gamma, "fin": duree - gamma, "n": n, "K0": K0,
            "freqs": freqs, "notes": notes, "instrument": instr, "geo": g, "A": A,
            "notes_par_s": round(pas_notes / duree, 2),
            "accord_final": sum(1 for e in evts if e.type == "passage" and -1e-6 <= e.t - gamma < 0.035)}
    return Enregistrement(fps, duree, frames, evts, meta)


def score(enr, recette):
    meta = enr.meta
    vt = meta.get("victoire_t")
    if vt is None:
        return -100.0
    D = enr.duree
    fin = D - vt
    s = 50.0
    if vt < 0.9 * D:                                   # the realignment must fall in the last 10 %
        s -= 60 + 10 * (0.9 * D - vt)
    s -= 12 * abs(fin - FIN_IDEALE)                    # ~2 s of ending
    if fin > 2.6:
        s -= 15 * (fin - 2.6)
    if fin < 1.2:                                      # the victory chord needs time to ring
        s -= 20 * (1.2 - fin)
    if meta.get("accord_final", 0) != meta["n"]:
        s -= 50                                        # the realignment must be exact (all notes together)
    # readable patterns: wide displacement relative to the ball, separated rows
    g = meta["geo"]
    rb = g["rb"]
    # the smallest displacement: the displacement (top view) or the arc of the shortest pendulum (front view)
    ampl = g["A"] if g["vue"] == "dessus" else g["rayons"][-1] * g["theta"]
    s -= max(0.0, 6 - ampl / rb) * 3
    s -= max(0.0, 0.25 * g["pas"] - (g["pas"] - 2 * rb)) * 2
    s += min(6.0, (meta["A"] - 330) / 10)              # wider = more readable wave
    # neither too empty nor too dense: 7 to 18 notes per second
    r = meta["notes_par_s"]
    s -= max(0.0, 7 - r) * 4 + max(0.0, r - 18) * 4
    return round(s, 2)


def corriger(recette, enrs):
    """Never touches n nor K0 (they appear in the hook text): only the amplitude and the spread of the ending."""
    m = recette["mecanique"]
    fins = sorted(e.meta["fin"] for e in enrs)
    med = fins[len(fins) // 2]
    if abs(med - FIN_IDEALE) > 0.4:
        m["fin"] = round(m.get("fin", FIN_IDEALE) + (FIN_IDEALE - med), 2)
        m["fin_jeu"] = round(max(0.3, m.get("fin_jeu", 0.8) * 0.7), 2)
        return f"realignment badly placed ({med:.1f} s before the end): target gap {m['fin']} s"
    if m["A"] < 390:
        m["A"] = min(400, m["A"] + 30)
        return f"patterns hard to read: amplitude {m['A']} px"
    m["fin_jeu"] = round(max(0.3, m.get("fin_jeu", 0.8) * 0.6), 2)
    return f"ending spread reduced ({m['fin_jeu']} s)"


# ------------------------------------------------------------------ drawing

def couleur_rangee(rec, k, n):
    """Gradient from one row to the next, in the spirit of the palette (k = 0: the longest, the lowest)."""
    st = rec["style"]
    pal = st["palette"]
    u = k / max(1, n - 1)
    h0 = st.get("teinte0", 0.0)
    et = st.get("etendue", 0.6)
    if pal == "mono":
        return hue(0, s=0.0, v=0.55 + 0.45 * u)
    if pal == "creme":
        return hue(h0 + et * 0.9 * u, s=0.75, v=0.7)
    if pal == "pastel":
        return hue(h0 + et * 0.9 * u, s=0.42, v=1.0)
    if pal == "sunset":
        return hue(0.9 + 0.24 * u, s=0.75, v=1.0)
    if pal == "ocean":
        return hue(0.42 + 0.22 * u, s=0.75, v=1.0)
    if pal == "arcenciel":
        return hue(h0 + 0.85 * u, s=0.8, v=1.0)
    return hue(h0 + max(0.5, et) * 0.9 * u, s=0.85, v=1.0)


def _ligne_depart(c, g, alpha, hexa, largeur):
    """Start / realignment line (vertical line in top view, radius in front view)."""
    p = R.peinture(hexa, alpha, trait=largeur)
    p.setStrokeCap(R.skia.Paint.kRound_Cap)
    if g["vue"] == "face":
        px, py = g["pivot"]
        th = g["cote"] * g["theta"]
        r0, r1 = g["rayons"][-1] - g["pas"], g["rayons"][0] + g["pas"] * 0.7
        c.drawLine(px + r0 * math.sin(th), py + r0 * math.cos(th), px + r1 * math.sin(th), py + r1 * math.cos(th), p)
    else:
        x = CX + g["cote"] * g["A"]
        c.drawLine(x, g["ys"][-1] - g["pas"] * 0.6, x, g["ys"][0] + g["pas"] * 0.6, p)


def dessiner(c, etat, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    st, txt = rec["style"], rec["texte"]
    meta = enr.meta
    g = meta["geo"]
    n = meta["n"]
    i = ctx["i"]
    t = etat["t"]
    gamma = meta["gamma"]
    pal = PALETTES[st["palette"]]
    clair = st["palette"] == "creme"
    blanc = pal["texte"]
    noir = "#000000" if not clair else "#ffffff"
    rb = g["rb"]
    cols = [couleur_rangee(rec, k, n) for k in range(n)]
    s = etat["s"]
    pos = [position(g, k, s[k]) for k in range(n)]
    sync = etat.get("sync", 0.0)
    fini = t >= gamma

    # apparatus: pivot bar (top view) or common pivot (front view), discreet rails
    if g["vue"] == "face":
        px, py = g["pivot"]
        rect_th = math.degrees(g["theta"])
        for k in range(n):
            r = g["rayons"][k]
            rect = R.skia.Rect.MakeXYWH(px - r, py - r, 2 * r, 2 * r)
            c.drawArc(rect, 90 - rect_th, 2 * rect_th, False, R.peinture(cols[k], 0.13, trait=2))
    else:
        c.drawLine(CX, g["ys"][-1] - g["pas"] * 0.6, CX, g["ys"][0] + g["pas"] * 0.6, R.peinture(blanc, 0.22, trait=4))
        for k in range(n):
            y = g["ys"][k]
            c.drawLine(CX - g["A"], y, CX + g["A"], y, R.peinture(cols[k], 0.09, trait=2))
    # start line: lights up as the wave tightens (sync), bursts at the realignment
    lum = 0.22 + 0.5 * sync ** 3
    if fini:
        lum = 1.0
    _ligne_depart(c, g, 0.08 + 0.2 * sync ** 3 if not fini else 0.5, blanc, (10 + 22 * sync ** 3) if not fini else 34)
    _ligne_depart(c, g, lum, blanc, 3)
    # strings
    for k in range(n):
        x, y = pos[k]
        if g["vue"] == "face":
            c.drawLine(g["pivot"][0], g["pivot"][1], x, y, R.peinture(cols[k], 0.45, trait=1.6))
        else:
            c.drawLine(CX, y, x, y, R.peinture(cols[k], 0.55, trait=3))
            c.drawCircle(CX, y, 4.5, R.peinture(blanc, 0.5))
    if g["vue"] == "face":
        c.drawCircle(g["pivot"][0], g["pivot"][1], 7, R.peinture(blanc, 0.8))
    # the wave: line joining the balls in order of length
    if rec["mecanique"].get("lien"):
        path = R.skia.Path()
        path.moveTo(*pos[0])
        for k in range(1, n):
            path.lineTo(*pos[k])
        pl = R.peinture(blanc, 0.28, trait=3)
        pl.setStrokeJoin(R.skia.Paint.kRound_Join)
        c.drawPath(path, pl)
    # hits on the line: expanding ring (one sound = one flash)
    for k in range(n):
        f = meta["freqs"][k]
        tt = min(t, gamma)
        t_touche = math.floor(tt * f + 1e-9) / f
        dt = t - t_touche
        if 0 <= dt < 0.4:
            a = 1 - dt / 0.4
            xl, yl = position(g, k, 1.0)
            c.drawCircle(xl, yl, rb * (1.1 + 1.8 * dt / 0.4), R.peinture(cols[k], 0.75 * a, trait=3))
    # trails then balls
    k_tr = max(6, int(st.get("trainee", 10) or 0))
    for k in range(n):
        if not fini:
            pts = [position(g, k, enr.frames[f]["s"][k]) for f in range(max(0, i - k_tr), i)]
            R.trainee(c, pts, rb, cols[k], alpha=0.4)
    for k in range(n):
        x, y = pos[k]
        R.balle(c, x, y, rb, cols[k], lueur=True, reflet=True, contour="#ffffff" if clair else None)
    # finale: glow on all the balls
    if fini:
        dt = t - gamma
        a = max(0.0, 1 - dt / 1.2)
        for k in range(n):
            x, y = pos[k]
            R.halo(c, x, y, rb * (1.6 + 0.8 * a), cols[k], 0.5 + 0.5 * a)
    R.accroche(c, rec, y0=250)
    _barre(c, rec, meta, t, pal, blanc)
    if fini:
        dt = t - gamma
        a = min(1.0, dt / 0.25)
        ech = 1 + 0.08 * math.exp(-dt * 4) * math.cos(dt * 18)
        fin_txt = txt.get("final") or "IN SYNC!"
        taille = R.ajuster(fin_txt, 560, 140) * ech
        # on the side opposite the line (where there is no ball left)
        x_txt = 540 - g["cote"] * (60 if g["vue"] == "dessus" else 100)
        y_txt = 990 if g["vue"] == "dessus" else 1200
        R.texte(c, fin_txt, x_txt, y_txt, taille, pal["accent"], noir, alpha=a)


def _barre(c, rec, meta, t, pal, blanc):
    """Cycle bar under the pendulums: fills up to the realignment, markers at the patterns (1/2, 1/3...)."""
    gamma = meta["gamma"]
    x0, x1, y = 150.0, 850.0, 1500.0
    p = min(1.0, t / gamma)
    fond = R.peinture(blanc, 0.14, trait=10)
    fond.setStrokeCap(R.skia.Paint.kRound_Cap)
    c.drawLine(x0, y, x1, y, fond)
    plein = R.peinture(pal["accent"], 0.95, trait=10)
    plein.setStrokeCap(R.skia.Paint.kRound_Cap)
    if p > 0.003:
        c.drawLine(x0, y, x0 + (x1 - x0) * p, y, plein)
    for (a, b) in FRACTIONS:
        xf = x0 + (x1 - x0) * a / b
        passe = p >= a / b
        c.drawLine(xf, y - 16, xf, y + 16, R.peinture(blanc, 0.75 if passe else 0.35, trait=3))
    c.drawCircle(x1, y, 13 if p < 1 else 17, R.peinture(pal["accent"] if p >= 1 else blanc, 0.95 if p >= 1 else 0.5))


# ------------------------------------------------------------------ texts

def accroches(m, rng):
    n, K0 = m["n"], m["K0"]
    cands = [
        f"{n} pendulums, {n} lengths. Wait until they line up again",
        f"{n} pendulums, {n} lengths. Watch them line up again",
        f"The longest swings {K0} times, the shortest {K0 + n - 1}",
        f"{K0} swings vs {K0 + n - 1} swings. They still finish together",
        "Each pendulum swings once more than the one below it",
        f"{n} pendulums let go together. Will they ever sync again?",
        f"{n} pendulums let go at once. Watch the line come back",
    ]
    return [a for a in cands if len(R.lignes(a, 900, 64)) <= 2]


def legende(r):
    m = r["mecanique"]
    return f"At what second do all {m['n']} line up again? Guess before the end 👀"


def _regler_son(r, rng, fixe=()):
    s = r["son"]
    for cle, val in (("declencheurs", []), ("texture", False), ("revelation", False)):
        if f"son.{cle}" not in fixe:
            s[cle] = val                # own notes ("passage"), no ticks, no air revealed after Γ
    if "son.instrument" in fixe:
        return
    m = r["mecanique"]
    ok = instruments_possibles(m)
    try:
        from ..audio.samples import disponibles
        dispo = set(disponibles())
    except Exception:
        dispo = set()
    ok = [i for i in ok if not i.startswith("vcsl_") or i in dispo] or ["marimba"]
    if s.get("instrument") not in ok:
        poids = [2 if i == "vcsl_marimba" else 1 for i in ok]
        s["instrument"] = rng.choices(ok, poids)[0]
    s.setdefault("instrument_final", "glass")


def ajuster(r, rng):
    """Notes specific to the format: no recipe melody, no filler ticks."""
    s = r["son"]
    s["mode"] = "pentatonique"
    for k in ("teaser", "melodie", "progression"):
        s.pop(k, None)
    _regler_son(r, rng)


def normaliser(r, fixe, rng):
    """After the hand-fixed values (variant from another format that forces its instrument and mode): the format
    keeps its own notes and an instrument that holds the scale."""
    _regler_son(r, rng, fixe)
    m = r["mecanique"]
    if "son.instrument" in fixe and "mecanique.n" not in fixe:
        # forced instrument: keep as many pendulums as its range has distinct notes (the hook text,
        # computed right after, follows)
        tient = [n for n in (12, 15, 16, 18, 20, 24) if _base({**m, "n": n}, r["son"]["instrument"]) is not None]
        if tient and m["n"] not in tient:
            m["n"] = max(tient)
    if m["n"] > 18 and m.get("vue") == "face":   # in front view, beyond 18 balls they touch
        if "mecanique.vue" in fixe and "mecanique.n" not in fixe:
            m["n"] = 18
        elif "mecanique.vue" not in fixe:
            m["vue"] = "dessus"
    lo, hi = bornes_K0(m["n"])
    if not lo <= m["K0"] <= hi and "mecanique.K0" not in fixe:
        m["K0"] = rng.randint(lo, hi)            # n fixed by hand: K0 brought back within its bounds (the hook follows)
