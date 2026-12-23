"""Merge format: numbered balls fall from a tube into a bowl; two equal balls that touch merge into a bigger one
(2 + 2 = 4, 4 + 4 = 8...). Hook: "will it reach 2048?". The pleasure of progression (2048 / Suika style) plus a
question that stays open until the end.

pymunk physics (stacking, friction: things have to settle). The director tunes the drop rate so that the final
form appears at about 88 % of the video.
"""
from __future__ import annotations

import math
import random

import pymunk

from ..recording import Enregistrement, Evenement
from .. import render as R
from ..style import PALETTES, hue

NOM = "merge"
CX, CY = 540.0, 1010.0
SEUIL = 30.0
HASHTAGS = ["#2048", "#oddlysatisfying"]


def espace(rng):
    K = rng.choice([9, 10, 11])
    return {
        "K": K,                                   # final level: 2^K (512, 1024, 2048)
        "RB": rng.choice([370, 390]),             # bowl radius (right edge < x 940: platform button column)
        "r1": rng.choice([15, 17]),               # level 1 radius
        "ratio": rng.choice([1.2, 1.22, 1.24]),   # growth per level
        "intervalle": 0.22,                       # seconds between two drops (tuned by the director)
        "niveaux_chute": None,                    # drop probability per level (None: depends on K, see _poids)
        "aimant": rng.choice([700, 900, 1200]),   # attraction between nearby equal balls (px/s2): cascades
        "g": 1600, "rebond": rng.choice([0.25, 0.4, 0.55]), "frottement": 0.4,
        "fin_apres": rng.choice([2.0, 4.5]),      # A/B: cut quickly or let the melody reveal itself
    }


def _poids(m):
    """The higher the goal, the further the drops go (2 to 32 for 2048): about 250 to 300 drops in total."""
    if m.get("niveaux_chute"):
        return m["niveaux_chute"]
    n = max(4, m["K"] - 6)
    w = [0.62 ** i for i in range(n)]
    return [x / sum(w) for x in w]


def rayon(m, k):
    r = m["r1"] * m["ratio"] ** (k - 1)
    # the boss makes a size jump (~1.8 times the second-to-last), 1 for classic merge
    return r * m.get("saut_boss", 1.0) if k >= m["K"] else r


def simuler(recette, seed, duree=None):
    m = recette["mecanique"]
    fps = recette.get("fps", 60)
    duree = duree or recette["duree"]
    rng = random.Random(seed)
    sp = pymunk.Space()
    sp.gravity = (0, m["g"])
    sp.iterations = 20
    RB = m["RB"]
    # bowl: circle of segments, open at the top, extended by a vertical tube
    ouv = math.radians(13)
    n = 96
    pts = []
    for i in range(n + 1):
        a = -math.pi / 2 + ouv + (math.tau - 2 * ouv) * i / n
        pts.append((CX + RB * math.cos(a), CY + RB * math.sin(a)))
    murs = []
    for p1, p2 in zip(pts, pts[1:]):
        murs.append(pymunk.Segment(sp.static_body, p1, p2, 6))
    xg, xd = pts[0][0], pts[-1][0]
    haut = CY - RB - 220
    murs.append(pymunk.Segment(sp.static_body, (xd, pts[-1][1]), (xd, haut), 6))
    murs.append(pymunk.Segment(sp.static_body, (xg, pts[0][1]), (xg, haut), 6))
    if m.get("couvercle"):                        # character merge: tube closed at the top (blast ejected characters)
        murs.append(pymunk.Segment(sp.static_body, (xg, haut - 6), (xd, haut - 6), 6))
    for s in murs:
        s.elasticity = m["rebond"]
        s.friction = m["frottement"]
        s.collision_type = 2
    sp.add(*murs)
    largeur_tube = abs(xg - xd)
    balles = {}           # shape -> (id, niveau)
    evts = []
    a_fusionner = []
    t = [0.0]
    nid = [0]

    def ajouter(x, y, k, vx=0.0, vy=0.0):
        r = rayon(m, k)
        b = pymunk.Body(mass=r * r, moment=pymunk.moment_for_circle(r * r, 0, r))
        b.position = (x, y)
        b.velocity = (vx, vy)
        s = pymunk.Circle(b, r)
        s.elasticity = m["rebond"]
        s.friction = m["frottement"]
        s.collision_type = 1
        sp.add(b, s)
        balles[s] = (nid[0], k)
        nid[0] += 1
        return s

    def contact(arb, space, data):
        if not arb.is_first_contact:
            return
        s1, s2 = arb.shapes
        imp = arb.total_impulse.length
        masse = min(s.body.mass for s in (s1, s2) if s.body.body_type == pymunk.Body.DYNAMIC)
        dv = imp / max(1.0, masse)
        if dv > 160:
            p = arb.contact_point_set.points[0].point_a if arb.contact_point_set.points else s1.body.position
            evts.append(Evenement(t[0], "rebond" if 2 in (s1.collision_type, s2.collision_type) else "contact",
                                  min(1.0, dv / 1400), balles.get(s1, (0, 0))[0], p.x, p.y))
        if s1 in balles and s2 in balles and balles[s1][1] == balles[s2][1] and balles[s1][1] < m["K"]:
            a_fusionner.append((s1, s2))

    def avant(arb, space, data):
        s1, s2 = arb.shapes
        if s1 in balles and s2 in balles and balles[s1][1] == balles[s2][1] and balles[s1][1] < m["K"]:
            a_fusionner.append((s1, s2))

    sp.on_collision(1, 1, post_solve=contact, pre_solve=avant)
    sp.on_collision(1, 2, post_solve=contact)
    frames = []
    sous = 4
    dt = 1.0 / (fps * sous)
    prochaine = 0.0
    # motion from the first frame: three balls already falling in the tube
    for k0, yy in ((1, haut + 260), (2, haut + 170), (1, haut + 80)):
        ajouter(CX + rng.uniform(-25, 25), yy, k0, 0, 500)
    # bowl already populated at frame 0 (character merge: `depart` characters falling in; 0 for classic merge)
    for _ in range(m.get("depart", 0)):
        k0 = 1                                     # level 1 only: no cascade up to level 5 within the 2nd second
        ajouter(CX + rng.uniform(-0.7, 0.7) * RB, CY + rng.uniform(-0.6, 0.1) * RB, k0,
                rng.uniform(-200, 200), rng.uniform(0, 300))
    final_t = None
    niv_max = 2                                   # the starting balls count (a "4" falls from frame 0)
    poids = _poids(m)
    import numpy as np
    for f in range(int(round(duree * fps))):
        # magnet: each ball is pulled towards the nearest one of the same value within 3 radii (cascades)
        if m.get("aimant") and len(balles) > 1:
            L = list(balles.items())
            P = np.array([[s.body.position.x, s.body.position.y] for s, _ in L])
            K_ = np.array([k for _, (i, k) in L])
            Rr = np.array([s.radius for s, _ in L])
            D = np.linalg.norm(P[:, None] - P[None], axis=2)
            meme = (K_[:, None] == K_[None]) & ~np.eye(len(L), dtype=bool) & (D < 3 * (Rr[:, None] + Rr[None]))
            for i in np.nonzero(meme.any(axis=1))[0]:
                j = np.argmin(np.where(meme[i], D[i], np.inf))
                d = (P[j] - P[i]) / max(1e-6, D[i, j])
                b = L[i][0].body
                b.velocity = (b.velocity.x + d[0] * m["aimant"] / fps, b.velocity.y + d[1] * m["aimant"] / fps)
        for _ in range(sous):
            sp.step(dt)
            t[0] += dt
            if a_fusionner:
                faits = set()
                for s1, s2 in a_fusionner:
                    if s1 in faits or s2 in faits or s1 not in balles or s2 not in balles:
                        continue
                    k = balles[s1][1] + 1
                    if k == m["K"] and final_t is not None and m.get("boss_unique"):
                        continue                          # character merge: a single boss, the two second-to-last stay
                    p = (s1.body.position + s2.body.position) / 2
                    v = (s1.body.velocity + s2.body.velocity) / 2
                    for s in (s1, s2):
                        faits.add(s)
                        sp.remove(s.body, s)
                        del balles[s]
                    ns = ajouter(p.x, p.y, k, v.x, v.y - 120)
                    niv_max = max(niv_max, k)
                    # blast (character merge): the merge pushes neighbors away, stronger at higher levels
                    if m.get("souffle"):
                        rk = rayon(m, k)
                        portee = rk * 3.2
                        force = m["souffle"] * (0.35 + 0.65 * (k - 1) / max(1, m["K"] - 1))
                        for s3 in balles:
                            if s3 is ns:
                                continue
                            d3 = s3.body.position - p
                            dist = d3.length
                            if 1e-6 < dist < portee:
                                f3 = force * (1 - dist / portee) * min(1.6, (rk / s3.radius) ** 0.5)
                                s3.body.velocity = s3.body.velocity + d3 / dist * f3
                    evts.append(Evenement(t[0], "fusion", min(1.0, 0.4 + k / m["K"] * 0.6), balles[ns][0], p.x, p.y, {"niveau": k}))
                    if k == m["K"] and final_t is None:
                        final_t = t[0]
                        evts.append(Evenement(t[0] + 0.02, "victoire", 1.0, balles[ns][0], p.x, p.y,
                                              {"notes": [60, 67, 72, 76, 79, 84]}))
                a_fusionner.clear()
        # drops from the tube (stop after the final form)
        # character merge: the tube waits while the bowl is full (balance between drops and merges)
        plein = m.get("max_balles") and len(balles) >= m["max_balles"]
        if final_t is None and t[0] >= prochaine and not plein:
            x = CX + rng.uniform(-1, 1) * (largeur_tube / 2 - 30)
            k = rng.choices(range(1, len(poids) + 1), weights=poids)[0]
            if m.get("marge_tube"):                    # character merge: big characters must not clip the wall
                lim = max(0.0, largeur_tube / 2 - rayon(m, k) - 8)
                x = min(CX + lim, max(CX - lim, x))
            ajouter(x, haut + 40, k, 0, 300)
            niv_max = max(niv_max, k)                  # BEST also tracks what falls (else "BEST: 2" with 32s on screen)
            evts.append(Evenement(t[0], "apparition", 0.3, nid[0] - 1, x, haut + 40, {"niveau": k}))
            # the rate speeds up with progress (escalation): average interval = m["intervalle"]
            acc = m.get("acceleration_chute", 0.8)       # 0.8: 1.4x the interval at the start, 0.6x at the end
            prochaine = max(prochaine, t[0] - m["intervalle"]) + m["intervalle"] * (1 + acc / 2 - acc * min(1.0, t[0] / max(1e-6, duree)))
        if m.get("ids"):                           # character merge: id of each ball (birth animation)
            frames.append({"b": [(s.body.position.x, s.body.position.y, s.radius, k, s.body.angle, i) for s, (i, k) in balles.items()],
                           "max": niv_max})
        else:
            frames.append({"b": [(s.body.position.x, s.body.position.y, s.radius, k, s.body.angle) for s, (i, k) in balles.items()],
                           "max": niv_max})
        if final_t is None and len(balles) > 400:
            break
    while len(frames) < int(round(duree * fps)):
        frames.append(frames[-1])
    evts.sort(key=lambda e: e.t)
    meta = {"victoire_t": final_t, "niv_max": niv_max, "seed": seed, "RB": RB, "haut": haut, "xg": xg, "xd": xd,
            "fusions": [(e.t, e.x, e.y, e.info["niveau"]) for e in evts if e.type == "fusion"],
            "fusions_id": [e.corps for e in evts if e.type == "fusion"]}
    return Enregistrement(fps, duree, frames, evts, meta)


def score(enr, recette):
    m = recette["mecanique"]
    ft = enr.meta["victoire_t"]
    if ft is None:
        return -100 + enr.meta["niv_max"] * 5
    cible = enr.duree - m.get("fin_apres", 4.5)
    s = 50 - 10 * abs(ft - cible)
    # steady progression: each step (from 4 on) reached later than the previous one, no jumps
    paliers = {}
    for (t, x, y, k) in enr.meta["fusions"]:
        paliers.setdefault(k, t)
    ks = sorted(paliers)
    trous = [paliers[b] - paliers[a] for a, b in zip(ks, ks[1:])]
    lim = 14 + m["K"]                      # the last step (1024 -> 2048) takes longer to build
    if trous and max(trous) > lim:
        s -= (max(trous) - lim) * 2
    return round(s, 2)


def corriger(recette, enrs):
    m = recette["mecanique"]
    cible = recette["duree"] - m.get("fin_apres", 4.5)
    fts = sorted((e.meta["victoire_t"] if e.meta["victoire_t"] is not None else 1e9) for e in enrs)
    med = fts[len(fts) // 2]
    if med > cible + 1.5:
        m["intervalle"] = round(m["intervalle"] * (0.7 if med > 1e8 else 0.88), 3)
        return f"final form too late ({'never' if med > 1e8 else f'{med:.0f} s'}): one drop every {m['intervalle']} s"
    if med < cible - 4:
        m["intervalle"] = round(m["intervalle"] * 1.12, 3)
        return f"final form too early ({med:.0f} s): one drop every {m['intervalle']} s"
    return "nothing to change"


# ------------------------------------------------------------------ drawing

OR = "#ffd23f"


def couleur_niveau(rec, k):
    """One hue per level over 85 % of the color wheel (no repeats); the final form is gold."""
    st = rec["style"]
    K = rec["mecanique"]["K"]
    if k >= K:
        return OR
    return hue(st.get("teinte0", 0.0) + (k - 1) / max(1, K - 1) * 0.85, s=0.78, v=1.0)


def _confettis(c, rec, ft, t, seed):
    """Celebration after the final form: falling confetti (computed from the victory instant)."""
    dt = t - ft
    if dt < 0 or dt > 6:
        return
    rng = random.Random(seed)
    for k in range(90):
        x0 = rng.uniform(40, 1040)
        v0 = rng.uniform(250, 520)
        retard = rng.uniform(0, 0.8)
        d = dt - retard
        if d < 0:
            continue
        x = x0 + 60 * math.sin(d * rng.uniform(2, 5) + k)
        y = 400 + v0 * d                       # start below the hook (y 170-330)
        if y > 1900:
            continue
        hexa = couleur_niveau(rec, 1 + k % rec["mecanique"]["K"])
        L = rng.uniform(8, 16)
        ang = d * rng.uniform(3, 9)
        p = R.peinture(hexa, 0.95, trait=6)
        p.setStrokeCap(R.skia.Paint.kRound_Cap)
        c.drawLine(x - L * math.cos(ang), y - L * math.sin(ang), x + L * math.cos(ang), y + L * math.sin(ang), p)


def dessiner(c, etat, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st, txt = rec["mecanique"], rec["style"], rec["texte"]
    t = ctx["t"]
    pal = PALETTES[st["palette"]]
    blanc = pal["texte"]
    noir = "#000000" if blanc != "#1d1d1d" else "#ffffff"
    meta = enr.meta
    RB = meta["RB"]
    # bowl + tube
    ouv = 13
    rect = R.skia.Rect.MakeXYWH(CX - RB, CY - RB, 2 * RB, 2 * RB)
    cols = [R.couleur(hue(st.get("teinte0", 0) + st.get("etendue", 0.6) * k / 6)).toColor() for k in range(7)]
    sh = R.skia.GradientShader.MakeSweep(CX, CY, cols, None, R.skia.TileMode.kClamp, 0.0, 360 - 2 * ouv)
    c.save()
    c.rotate(-90 + ouv, CX, CY)
    for w_, a_ in ((24, 0.18), (9, 1.0)):
        p = R.skia.Paint(AntiAlias=True, Shader=sh, Style=R.skia.Paint.kStroke_Style, StrokeWidth=w_, Alphaf=a_)
        p.setStrokeCap(R.skia.Paint.kRound_Cap)
        c.drawArc(rect, 0, 360 - 2 * ouv, False, p)
    c.restore()
    pt = R.peinture(blanc, 0.9, trait=9)
    pt.setStrokeCap(R.skia.Paint.kRound_Cap)
    yb = CY - RB * math.cos(math.radians(ouv))
    for x in (meta["xg"], meta["xd"]):
        c.drawLine(x, yb, x, meta["haut"], pt)
    # merge ripples (expanding circles)
    for (tf, x, y, k) in meta["fusions"]:
        dt = t - tf
        if 0 <= dt < 0.45:
            r = rayon(m, k) * (1 + dt * 4)
            c.drawCircle(x, y, r, R.peinture(couleur_niveau(rec, k), 0.55 * (1 - dt / 0.45), trait=4))
    # balls
    for (x, y, r, k, ang) in etat["b"]:
        hexa = couleur_niveau(rec, k)
        R.halo(c, x, y, r * 0.9, hexa, 0.7)
        c.drawCircle(x, y, r, R.peinture(hexa, 0.95))
        c.drawCircle(x, y, r * 0.84, R.peinture("#000000", 0.18))
        v = str(2 ** k)
        taille = r * (1.0 if len(v) <= 2 else (0.8 if len(v) == 3 else 0.62))
        R.texte(c, v, x, y + taille * 0.36, taille, "#ffffff", "#000000", ep=max(2, taille * 0.12))
    # hook + step reached
    R.accroche(c, rec, y0=200)
    yb2 = CY + RB + 110
    R.texte(c, f"BEST: {2 ** etat['max']}", 540, yb2, 70, couleur_niveau(rec, etat["max"]), noir)
    ft = meta["victoire_t"]
    if ft is not None and t >= ft:
        a = min(1.0, (t - ft) / 0.3)
        _confettis(c, rec, ft, t, meta["seed"])
        # above the pile (balls rest in the lower half of the bowl), with a pulse
        echelle = 1 + 0.06 * math.sin((t - ft) * 6)
        R.texte(c, txt.get("final") or f"{2 ** m['K']}!", 540, CY - RB * 0.42, 150 * echelle, OR, noir, alpha=a)


def accroches(m, rng):
    v = 2 ** m["K"]
    return [f"Will it reach {v}?", f"Equal balls merge. Can it make {v}?", f"Wait for the {v}",
            f"2 + 2 = 4... all the way to {v}?"]


def legende(r):
    return f"Will it make {2 ** r['mecanique']['K']} before the end? Guess first 👀"


def ajuster(r, rng):
    """The melody advances at each merge (1 to 4 per second); pile hits make a discreet texture."""
    r["son"]["declencheurs"] = ["fusion"]
    r["son"]["ecart_melodie"] = 0.18          # ~5 notes/s: the melody stays recognizable (10 merges/s in the middle)
    r["son"]["niveau_prioritaire"] = 7        # from 128 on, each merge plays its note
