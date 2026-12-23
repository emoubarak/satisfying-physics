"""Format "galton": the Galton board. Hundreds of balls fall one by one through a triangle of pins and pile up
in bins: no single ball is predictable, but together they draw the bell curve. "Science" angle (qualifies as
specialized content on TikTok); inspired by educational Galton board videos.

Sound: each pin hit plays a note of the scale that DESCENDS with the row (each ball runs down a small arpeggio,
hundreds of them make a sparkling rain, limited to ~20 per second); each ball that lands plays the low note of
its bin. At the end (last ball landed), the theoretical curve lights up over the bins + a chord.
Physics with pymunk (stacking in the bins). The director tunes the flow rate so that the last ball lands at
about 90 % of the video.
"""
from __future__ import annotations

import math
import random

import pymunk

from ..audio.melodies import gamme_pentatonique
from ..recording import Enregistrement, Evenement
from .. import render as R
from ..style import PALETTES, hue

NOM = "galton"
SEUIL = 30.0
HASHTAGS = ["#galtonboard", "#oddlysatisfying"]
CX = 500.0                     # centre shifted left: nothing under the TikTok button column (x > 940)
Y_TETE = 560.0                 # top of the triangle (hopper outlet)
Y_SOL = 1490.0


def espace(rng):
    rangees = rng.choice([11, 12, 13])
    return {
        "rangees": rangees,
        "pas": 40,                                 # 40 px bins: 3 to 4 balls side by side, the middle bin holds
        "r_bille": 4.5,
        "r_clou": 8.5,
        "billes": rng.choice([450, 550, 650]),
        "intervalle": 0.075,                       # seconds between two balls (tuned by the director)
        "rebond": rng.choice([0.3, 0.4]),
        "saut": rng.choice([0.11, 0.13]), "bond": rng.choice([6.0, 10.0]),
        "g": 1800,
        "instrument_clou": rng.choice(["vcsl_glock", "glass", "kalimba"]),
        "instrument_case": rng.choice(["vcsl_marimba", "marimba", "bois"]),
        "fin_apres": 2.5,
    }


def _geometrie(m):
    n, pas = m["rangees"], m["pas"]
    clous = []
    for r in range(n):
        y = Y_TETE + 60 + r * pas * 0.866
        for k in range(r + 1):
            clous.append((CX + (k - r / 2) * pas, y, r))
    n_cases = n + 1
    xs = [CX + (k - n / 2) * pas for k in range(n_cases)]          # bin centers (under the last row)
    bords = [x - pas / 2 for x in xs] + [xs[-1] + pas / 2]
    return clous, xs, bords


def y_cases(m):
    return Y_TETE + 60 + (m["rangees"] - 1) * m["pas"] * 0.866 + 55


def simuler(recette, seed, duree=None):
    """Above the bins, each ball hops from pin to pin in an arc (coin flip at each row: exact binomial law, clean
    and regular bounces); at the exit of the triangle it becomes a pymunk body that falls and piles up in its bin."""
    m = recette["mecanique"]
    fps = recette.get("fps", 60)
    duree = duree or recette["duree"]
    rng = random.Random(seed)
    sp = pymunk.Space()
    sp.gravity = (0, m["g"])
    sp.iterations = 15
    sp.sleep_time_threshold = 0.4
    clous, xs, bords = _geometrie(m)
    n_rang, pas, rc, rb = m["rangees"], m["pas"], m["r_clou"], m["r_bille"]
    Y_CASES = y_cases(m)
    statiques = []
    for x in bords:
        s = pymunk.Segment(sp.static_body, (x, Y_CASES), (x, Y_SOL), 2.5)
        s.elasticity, s.friction, s.collision_type = 0.2, 0.4, 3
        statiques.append(s)
    sol = pymunk.Segment(sp.static_body, (bords[0], Y_SOL), (bords[-1], Y_SOL), 3)
    sol.elasticity, sol.friction, sol.collision_type = 0.1, 0.6, 3
    statiques.append(sol)
    sp.add(*statiques)
    pent = gamme_pentatonique(60, 3)
    hop = m.get("saut", 0.12)                    # duration of one hop from pin to pin (s)
    hauteur = m.get("bond", 9.0)                 # height of the small bounce above the next pin (px)

    def pos_clou(r, k):
        return CX + (k - r / 2) * pas, Y_TETE + 60 + r * pas * 0.866

    # trajectories: start at the top, n hops, then exit toward the bin
    trajets = []
    t_dep = 0.0
    for i in range(m["billes"]):
        k = 0
        pts = [(t_dep, CX, Y_TETE + 60 - rc - rb - 40)]
        t = t_dep + 0.08
        for r in range(n_rang):
            x, y = pos_clou(r, k)
            pts.append((t, x, y - rc - rb))
            k += 1 if rng.random() < 0.5 else 0          # right: same index +1 in the next row
            t += hop
        x_case = xs[k]
        trajets.append({"pts": pts, "case": k, "t_sortie": t, "x_sortie": x_case, "y_sortie": pts[-1][2] + 40})
        # the flow accelerates: 2.5 times more balls per second at the end than at the start (escalation, as on
        # measured hits); the mean interval stays m["intervalle"] (set by the director); the first 6 balls go fast
        p_ = i / max(1, m["billes"] - 1)
        t_dep += m["intervalle"] * (1.6 - 1.0 * p_) if i >= 6 else 0.05
    evts = []
    for i, tr in enumerate(trajets):
        for r, (t, x, y) in enumerate(tr["pts"][1:]):
            note = pent[max(0, len(pent) - 1 - int(r * (len(pent) - 1) / max(1, n_rang - 1)))]
            evts.append(Evenement(t, "rebond", 0.6, i, x, y,
                                  {"son": m["instrument_clou"], "note": note + 12, "texture": True, "gain": 0.45,
                                   "clou": (r, round(x))}))
    billes = {}
    posees = set()
    t_ = [0.0]

    def pose(arb, space, data):
        if not arb.is_first_contact:
            return
        s1, s2 = arb.shapes
        b = s1 if s1.collision_type == 1 else s2
        if b in posees:
            return
        posees.add(b)
        k = billes[b][1]
        dv = arb.total_impulse.length / max(1e-6, b.body.mass)
        note = pent[min(len(pent) - 1, k % len(pent))] - 12
        evts.append(Evenement(t_[0], "pose", min(1.0, 0.3 + dv / 1500), billes[b][0], b.body.position.x,
                              b.body.position.y, {"son": m["instrument_case"], "note": note, "texture": True,
                                                  "gain": 0.7, "case": k}))

    sp.on_collision(1, 3, post_solve=pose)
    sp.on_collision(1, 1, post_solve=pose)
    frames = []
    sous = 4
    dt = 1.0 / (fps * sous)
    a_lacher = 0
    fin_t = None
    for f in range(int(round(duree * fps))):
        for _ in range(sous):
            sp.step(dt)
            t_[0] += dt
            while a_lacher < len(trajets) and trajets[a_lacher]["t_sortie"] <= t_[0]:
                tr = trajets[a_lacher]
                body = pymunk.Body(1.0, pymunk.moment_for_circle(1.0, 0, rb))
                # above its bin, slightly offset: balls fill the whole width (not a single column)
                jx = rng.uniform(-0.3, 0.3) * pas
                body.position = (tr["x_sortie"] + jx, tr["pts"][-1][2] + 18)
                body.velocity = (-jx * 1.5, 220)
                c = pymunk.Circle(body, rb)
                c.elasticity, c.friction, c.collision_type = m["rebond"], 0.3, 1
                sp.add(body, c)
                billes[c] = (a_lacher, tr["case"])
                a_lacher += 1
        t = t_[0]
        # balls in flight (kinematic): interpolation between two pins, small parabolic bounce
        vol = []
        for i in range(a_lacher, len(trajets)):
            pts = trajets[i]["pts"]
            if pts[0][0] > t:
                break
            for (ta, xa, ya), (tb, xb, yb) in zip(pts, pts[1:] + [(trajets[i]["t_sortie"], trajets[i]["x_sortie"],
                                                                    pts[-1][2] + 18)]):
                if ta <= t < tb:
                    u = (t - ta) / (tb - ta)
                    vol.append((xa + (xb - xa) * u, ya + (yb - ya) * u - 4 * hauteur * u * (1 - u), i))
                    break
        frames.append({"b": vol + [(s.body.position.x, s.body.position.y, billes[s][0]) for s in billes
                                   if s.body.position.y < Y_SOL + 20],
                       "posees": a_lacher})
        if fin_t is None and a_lacher >= len(trajets) and t >= trajets[-1]["t_sortie"] + 0.7:
            fin_t = t                                  # the last ball has just landed
            evts.append(Evenement(fin_t + 0.05, "victoire", 1.0, 0, CX, Y_CASES, {"notes": [48, 55, 60, 64, 67, 72]}))
    evts.sort(key=lambda e: e.t)
    evts = [e for e in evts if e.t < duree]
    comptes = [0] * len(xs)
    for tr in trajets:
        comptes[tr["case"]] += 1
    meta = {"victoire_t": fin_t, "seed": seed, "comptes": comptes, "clous": clous, "xs": xs, "bords": bords,
            "lancees": len(trajets), "y_cases": Y_CASES}
    return Enregistrement(fps, duree, frames, evts, meta)


def _binomiale(n):
    return [math.comb(n, k) / 2 ** n for k in range(n + 1)]


def score(enr, recette):
    m = recette["mecanique"]
    ft = enr.meta["victoire_t"]
    if ft is None:
        return -100 + 50 * enr.frames[-1]["posees"] / m["billes"]
    cible = enr.duree - m.get("fin_apres", 2.5)
    s = 50 - 10 * abs(ft - cible)
    # the bell must look good: small deviation from the binomial law (reduced chi-squared), middle bin highest
    tot = sum(enr.meta["comptes"]) or 1
    att = [p * tot for p in _binomiale(m["rangees"])]
    chi2 = sum((o - a) ** 2 / max(a, 1) for o, a in zip(enr.meta["comptes"], att)) / len(att)
    s -= 4 * max(0.0, chi2 - 1.5)
    return round(s, 2)


def corriger(recette, enrs):
    m = recette["mecanique"]
    cible = recette["duree"] - m.get("fin_apres", 2.5)
    fts = sorted((e.meta["victoire_t"] if e.meta["victoire_t"] is not None else 1e9) for e in enrs)
    med = fts[len(fts) // 2]
    if med > cible + 1:
        m["intervalle"] = round(m["intervalle"] * (0.85 if med > 1e8 else max(0.8, cible / med)), 4)
        return f"last ball too late: one ball every {m['intervalle']} s"
    if med < cible - 2:
        m["intervalle"] = round(m["intervalle"] * min(1.2, cible / med), 4)
        return f"last ball too early: one ball every {m['intervalle']} s"
    return "nothing"


def ajuster(r, rng):
    r["son"]["declencheurs"] = []          # the format plays its own notes (pins, bins)
    r["son"]["texture"] = False
    r["son"]["ecart_texture"] = 0.05


# ------------------------------------------------------------------ drawing

def couleur_bille(rec, i, n):
    st = rec["style"]
    return hue(st.get("teinte0", 0.0) + 0.85 * i / max(1, n), s=0.75, v=1.0)


def dessiner(c, etat, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st, txt = rec["mecanique"], rec["style"], rec["texte"]
    t = ctx["t"]
    pal = PALETTES[st["palette"]]
    blanc = pal["texte"]
    noir = "#000000" if blanc != "#1d1d1d" else "#ffffff"
    meta = enr.meta
    # funnel, pins, bins
    Y_CASES = meta["y_cases"]
    pe = R.peinture(blanc, 0.85, trait=5)
    pe.setStrokeCap(R.skia.Paint.kRound_Cap)
    # decorative hopper: empties as the balls leave
    c.drawLine(CX - 120, Y_TETE - 150, CX - 10, Y_TETE - 4, pe)
    c.drawLine(CX + 120, Y_TETE - 150, CX + 10, Y_TETE - 4, pe)
    reste = max(0, m["billes"] - len(etat["b"]) - etat["posees"] + sum(1 for b in etat["b"] if b[1] > Y_CASES))
    reste = max(0.0, 1 - (etat["posees"] + len([b for b in etat["b"] if b[1] <= Y_CASES])) / m["billes"])
    if reste > 0:
        h = 130 * reste ** 0.5
        y0 = Y_TETE - 14 - h
        larg = 10 + (Y_TETE - 4 - y0) * 110 / 146
        tri = R.skia.Path()
        tri.moveTo(CX - larg, y0)
        tri.lineTo(CX + larg, y0)
        tri.lineTo(CX + 10, Y_TETE - 8)
        tri.lineTo(CX - 10, Y_TETE - 8)
        tri.close()
        c.drawPath(tri, R.peinture(couleur_bille(rec, m["billes"] - 1, m["billes"]), 0.85))
    for (x, y, r) in meta["clous"]:
        R.halo(c, x, y, 5, pal["accent"], 0.4)
        c.drawCircle(x, y, m["r_clou"] * 0.8, R.peinture(blanc, 0.95))
    y_bas = meta["clous"][-1][1]
    for sgn, xb in ((-1, meta["bords"][0]), (1, meta["bords"][-1])):
        c.drawLine(CX + sgn * 55, Y_TETE + 10, xb, y_bas + 10, pe)
        c.drawLine(xb, y_bas + 10, xb, Y_SOL, pe)
    pc = R.peinture(blanc, 0.55, trait=4)
    for x in meta["bords"]:
        c.drawLine(x, Y_CASES, x, Y_SOL, pc)
    c.drawLine(meta["bords"][0], Y_SOL, meta["bords"][-1], Y_SOL, R.peinture(blanc, 0.8, trait=5))
    # balls
    n = m["billes"]
    for (x, y, i) in etat["b"]:
        c.drawCircle(x, y, m["r_bille"], R.peinture(couleur_bille(rec, i, n)))
    # theoretical curve: appears at the end and glows
    ft = meta["victoire_t"]
    if ft is not None and t >= ft:
        a = min(1.0, (t - ft) / 0.6)
        tot = sum(meta["comptes"]) or 1
        p = _binomiale(m["rangees"])
        diam = 2 * m["r_bille"]
        largeur = m["pas"] - 5
        par_rangee = max(1, int(largeur // diam))
        chemin = R.skia.Path()
        for k, x in enumerate(meta["xs"]):
            h = p[k] * tot / par_rangee * diam * 0.92        # theoretical height of the stack
            pt = (x, Y_SOL - h)
            chemin.moveTo(*pt) if k == 0 else chemin.lineTo(*pt)
        pg = R.peinture(pal["accent"], 0.35 * a, trait=14)
        pg.setStrokeJoin(R.skia.Paint.kRound_Join)
        c.drawPath(chemin, pg)
        pl = R.peinture(pal["accent"], a, trait=5)
        pl.setStrokeJoin(R.skia.Paint.kRound_Join)
        c.drawPath(chemin, pl)
        fin = txt.get("final") or "THE BELL CURVE"
        R.texte(c, fin, 520, 1050, R.ajuster(fin, 860, 90), pal["accent"], noir, alpha=a)
    R.accroche(c, rec, y0=250)
    R.texte(c, f"{etat['posees']} / {m['billes']}", 500, 1555, 54, blanc, noir)


def accroches(m, rng):
    n = m["billes"]
    return [f"{n} balls, {m['rangees']} rows of pins. Watch the shape appear",
            f"One ball is random. {n} balls are not", "Every ball is chaos. Wait for the last one",
            f"Guess where {n} balls will land"]


def legende(r):
    return "Which bin gets the most balls? Guess before it fills 👀"
