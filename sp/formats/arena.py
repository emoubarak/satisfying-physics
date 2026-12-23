"""Arena format: one large rotating ring with a gap, and a rule that changes everything.

Rules (recette["mecanique"]["regle"]):
  chrono   each ball has T seconds to get out; otherwise it freezes and becomes an obstacle. The ring fills up,
           bounces get denser (escalation), and at the end the ring bursts and releases everything.
  double   each ball that gets out spawns two new ones at the center. Runaway growth; hook
           "guess how many balls at the end".
  fige     like chrono but without the final burst: the "escaped / trapped" counter is the stake.

The director picks the seed: chrono -> as many escapes as frozen balls, with last-second escapes;
double -> the curve reaches the cap at about 80 % of the video, not before.
"""
from __future__ import annotations

import math
import random

from ..recording import Enregistrement, Evenement
from ..physics import Anneau, Balle, Monde
from .. import render as R
from ..style import PALETTES, hue

NOM = "arena"
CX, CY = 540.0, 940.0
SEUIL = 30.0
HASHTAGS = ["#bouncingball", "#oddlysatisfying"]


def espace(rng):
    regle = rng.choice(["chrono", "chrono", "double", "double", "collision", "fige"])
    return {
        "regle": regle,
        "R": rng.choice([340, 360, 375]),          # right edge + stroke + halo < x 930 (platform buttons)
        "ep": rng.choice([10, 14, 18]),
        "trou_deg": rng.choice([34, 40, 46, 54]),
        "omega": rng.choice([0.9, 1.2, 1.6]) * rng.choice([1, -1]),
        "T": rng.choice([3, 4, 5]),
        "r_balle": rng.choice([16, 20, 24]) if regle in ("chrono", "fige") else (rng.choice([10, 12, 14]) if regle == "double" else rng.choice([6, 7, 8])),
        "naissances": rng.choice([2, 2, 3]),          # double: balls spawned per escape
        "recharge": rng.choice([0.6, 0.9, 1.2]),      # collision: delay before a ball can spawn another one
        "p_naissance": 0.5,                            # collision: spawn probability per hit (director-tuned)
        "g": rng.choice([1000, 1300, 1600]),
        "vmin": 650, "vmax": 2800, "bruit": 0.03,
        "plafond": rng.choice([90, 120, 160]) if regle != "collision" else rng.choice([260, 320, 380]),
        "fin_avant": 4.0,                          # final burst 4 s before the end
    }


def _nouvelle(w, k, rng, m, t):
    a = rng.uniform(0, math.tau)
    # escalation: each new ball starts faster than the previous one (up to x1.7 at the end of the video), and the
    # speed floor rises with it: more bounces, more sounds, up to the finale
    p = min(1.0, t / max(1e-6, m.get("_duree", 65.0)))
    v = rng.uniform(600, 900) * (1 + 0.7 * p)
    w.vmin = m["vmin"] * (1 + 0.7 * p)
    b = Balle(k, CX + rng.uniform(-8, 8), CY + rng.uniform(-8, 8), v * math.cos(a), v * math.sin(a), m["r_balle"], equipe=k)
    b.nait = t
    w.balles.append(b)
    w.fixer_energie(b)
    return b


def simuler(recette, seed, duree=None):
    m = recette["mecanique"]
    fps = recette.get("fps", 60)
    duree = duree or recette["duree"]
    rng = random.Random(seed)
    w = Monde(g=m["g"], vmin=m["vmin"], vmax=m["vmax"], bruit=m["bruit"], rng=rng, collisions_balles=True)
    m = dict(m, _duree=duree)
    regle = m["regle"]
    trou = 0.0 if regle == "collision" else math.radians(m["trou_deg"])
    w.anneaux.append(Anneau(0, CX, CY, m["R"], m["ep"], rng.uniform(0, math.tau), m["omega"], trou))
    if regle == "collision":
        _nouvelle(w, 1, rng, m, 0.0)
    t_fin = duree - m.get("fin_avant", 4.0)
    n_final = None
    actives = [_nouvelle(w, 0, rng, m, 0.0)]
    n_id = len(w.balles)
    recharge = {}
    sorties, figees = 0, 0
    frames = []
    eclate = False
    for f in range(int(round(duree * fps))):
        n_actives = sum(1 for b in w.balles if b.vivante and not b.figee and b.sortie_t < 0)
        w.sous_pas = 16 if n_actives <= 12 else (8 if n_actives <= 60 else 4)
        dt = 1.0 / (fps * w.sous_pas)
        for _ in range(w.sous_pas):
            n0 = len(w.evts)
            w.pas(dt)
            if regle == "collision" and not eclate:
                vivantes = sum(1 for x in w.balles if x.vivante)
                for e in w.evts[n0:]:
                    if e.type != "contact" or vivantes >= m["plafond"]:
                        continue
                    a1, a2 = e.corps, e.info.get("autre")
                    if w.t - recharge.get(a1, -9) < m["recharge"] or w.t - recharge.get(a2, -9) < m["recharge"]:
                        continue
                    if rng.random() > m.get("p_naissance", 1.0):
                        recharge[a1] = recharge[a2] = w.t
                        continue
                    recharge[a1] = recharge[a2] = w.t
                    nb = _nouvelle(w, n_id, rng, m, w.t)
                    nb.x, nb.y = e.x, e.y
                    recharge[n_id] = w.t
                    w.evts.append(Evenement(w.t, "apparition", 0.5, n_id, e.x, e.y))
                    n_id += 1
                    vivantes += 1
            for b in w.balles:
                if not b.vivante or b.figee:
                    continue
                d = math.hypot(b.x - CX, b.y - CY)
                if b.sortie_t < 0 and d > m["R"] + m["ep"] / 2 + 0.5 * b.r:
                    b.sortie_t = w.t
                    sorties += 1
                    w.evts.append(Evenement(w.t, "evasion", 0.9, b.id, b.x, b.y, {"n": sorties}))
                    if regle == "double" and not eclate:
                        vivantes = sum(1 for x in w.balles if x.vivante and x.sortie_t < 0)
                        for _k in range(m.get("naissances", 2)):
                            if vivantes < m["plafond"]:
                                _nouvelle(w, n_id, rng, m, w.t)
                                w.evts.append(Evenement(w.t, "apparition", 0.5, n_id, CX, CY))
                                n_id += 1
                                vivantes += 1
                if b.sortie_t >= 0 and b.y > 2150:
                    b.vivante = False
        t = w.t
        # chrono rule: the ball in play freezes after T seconds, the next one is born
        if regle in ("chrono", "fige") and not eclate:
            enjeu = [b for b in w.balles if b.vivante and not b.figee and b.sortie_t < 0]
            for b in enjeu:
                if t - b.nait >= m["T"]:
                    b.figee = True
                    b.vx = b.vy = 0.0
                    figees += 1
                    w.evts.append(Evenement(t, "fige", 0.6, b.id, b.x, b.y, {"n": figees}))
            enjeu = [b for b in w.balles if b.vivante and not b.figee and b.sortie_t < 0]
            if not enjeu and (t_fin is None or t < t_fin - 0.5):
                _nouvelle(w, n_id, rng, m, t)
                w.evts.append(Evenement(t, "apparition", 0.5, n_id, CX, CY))
                n_id += 1
        # final burst: the ring breaks, frozen balls take off again
        if not eclate and t >= t_fin:
            eclate = True
            n_final = sum(1 for b in w.balles if b.vivante and b.sortie_t < 0)
            a = w.anneaux[0]
            a.casse_t = t
            w.evts.append(Evenement(t + 0.05, "victoire", 1.0, 0, CX, CY, {"notes": [57, 64, 69, 72, 76, 81]}))
            if regle == "fige":             # no burst: the tally is shown, the last ball freezes
                for b in w.balles:
                    if b.vivante and not b.figee and b.sortie_t < 0:
                        b.figee = True
                        b.vx = b.vy = 0.0
            else:
                a.vivant = False
                w.evts.append(Evenement(t, "casse", 1.0, 0, CX, CY, {"final": True}))
            for b in (w.balles if regle != "fige" else []):
                if b.vivante and b.sortie_t < 0:
                    b.figee = False
                    dx, dy = b.x - CX, b.y - CY
                    d = math.hypot(dx, dy) or 1
                    v = rng.uniform(900, 1500)
                    b.vx, b.vy = dx / d * v, dy / d * v - 300
                    b.sortie_t = t
            w.energie = "libre"
        frames.append({
            "b": [(b.x, b.y, b.r, b.equipe, b.figee, round(max(0.0, m["T"] - (t - b.nait)), 2) if regle != "double" else 0.0,
                   b.sortie_t >= 0) for b in w.balles if b.vivante and -60 < b.y < 2000],
            "sorties": sorties, "figees": figees,
            "en_jeu": sum(1 for b in w.balles if b.vivante and b.sortie_t < 0),
            "final": n_final,
        })
    evts = sorted(w.evts, key=lambda e: e.t)
    a = w.anneaux[0]
    meta = {"anneau": (a.R, a.ep, a.a0, a.omega, a.trou), "casse_t": a.casse_t if a.casse_t >= 0 else None,
            "sorties": sorties, "figees": figees, "seed": seed, "t_fin": t_fin,
            "max_en_jeu": max(fr["en_jeu"] for fr in frames), "victoire_t": a.casse_t if a.casse_t >= 0 else None,
            "n_final": n_final, "eclate": regle != "fige"}
    return Enregistrement(fps, duree, frames, evts, meta)


def score(enr, recette):
    m = recette["mecanique"]
    regle = m["regle"]
    s = 0.0
    ev = [e for e in enr.evenements if e.type == "evasion" and e.t < enr.meta["t_fin"]]
    fg = [e for e in enr.evenements if e.type == "fige"]
    if regle in ("chrono", "fige"):
        tot = len(ev) + len(fg)
        if tot < 6:
            return -50
        ratio = len(ev) / tot
        s += 40 - 80 * abs(ratio - 0.45)
        # last-second escapes (less than 1 s before the freeze): the thrill
        nais = {e.corps: e.t for e in enr.evenements if e.type == "apparition"}
        nais[0] = 0.0
        juste = sum(1 for e in ev if e.t - nais.get(e.corps, e.t) > m["T"] - 1.0)
        s += min(20, juste * 5)
        # no more than 4 identical outcomes in a row
        seq = sorted([(e.t, "e") for e in ev] + [(e.t, "f") for e in fg])
        run, mx = 1, 1
        for a, b in zip(seq, seq[1:]):
            run = run + 1 if a[1] == b[1] else 1
            mx = max(mx, run)
        s -= max(0, mx - 4) * 6
    else:
        # double: the cap (or the peak) arrives at about 80 % of the video
        fr = enr.frames
        pic = max(range(len(fr)), key=lambda i: (fr[i]["en_jeu"], -i))
        p = pic / len(fr)
        s += 40 - 120 * abs(p - (0.88 if regle == "collision" else 0.8))
        # real multiplication required: a peak under half the cap (5 balls after 60 s) is rejected
        if fr[pic]["en_jeu"] < 0.5 * m.get("plafond", 100):
            s -= 60
        # visible growth within the first 5 seconds
        if fr[int(5 * enr.fps)]["en_jeu"] >= 2:
            s += 8
    return round(s, 2)


def corriger(recette, enrs):
    m = recette["mecanique"]
    if m["regle"] in ("chrono", "fige"):
        r = []
        for e in enrs:
            ev = sum(1 for x in e.evenements if x.type == "evasion")
            fg = sum(1 for x in e.evenements if x.type == "fige")
            r.append(ev / max(1, ev + fg))
        r.sort()
        med = r[len(r) // 2]
        if med < 0.35:
            m["trou_deg"] = min(80, m["trou_deg"] + 5)
            return f"too many trapped balls ({med:.0%} get out): opening {m['trou_deg']}°"
        if med > 0.6:
            m["trou_deg"] = max(20, m["trou_deg"] - 5)
            return f"too easy ({med:.0%} get out): opening {m['trou_deg']}°"
        return "nothing to change"
    pics = sorted(max(range(len(e.frames)), key=lambda i: e.frames[i]["en_jeu"]) / len(e.frames) for e in enrs)
    p = pics[len(pics) // 2]
    if m["regle"] == "collision":
        if p < 0.78:
            m["p_naissance"] = round(m.get("p_naissance", 1.0) * (0.35 if p < 0.5 else 0.6), 3)
            return f"the cap arrives too early ({p:.0%}): spawn probability {m['p_naissance']}"
        if p > 0.95:
            m["p_naissance"] = min(1.0, round(m.get("p_naissance", 1.0) * 1.6, 3))
            return f"growth too slow ({p:.0%}): spawn probability {m['p_naissance']}"
        return "nothing to change"
    if p < 0.65:
        m["trou_deg"] = max(18, m["trou_deg"] - 6)
        return f"the cap arrives too early ({p:.0%}): opening {m['trou_deg']}°"
    if p > 0.92:
        m["trou_deg"] = min(80, m["trou_deg"] + 6)
        return f"growth too slow ({p:.0%}): opening {m['trou_deg']}°"
    return "nothing to change"


# ------------------------------------------------------------------ drawing

def _couleur(rec, eq):
    st = rec["style"]
    pal = PALETTES[st["palette"]]
    if pal["objets"] == "hue" or st.get("balles_arcenciel", True):
        return hue(st.get("teinte0", 0) + eq * 0.137, s=0.8, v=1.0)
    return pal["objets"][eq % len(pal["objets"])]


def _anneau(c, rec, enr, t):
    Rr, ep, a0, om, trou = enr.meta["anneau"]
    st = rec["style"]
    tc = enr.meta["casse_t"] if enr.meta.get("eclate", True) else None
    if tc is not None and t >= tc:
        # shards
        dt = t - tc
        if dt > 2.0:
            return
        rng = random.Random(enr.meta["seed"])
        g = a0 + om * tc
        for k in range(70):
            ang = g + trou / 2 + (math.tau - trou) * (k + rng.random()) / 70
            v = rng.uniform(300, 900)
            x = CX + Rr * math.cos(ang) + math.cos(ang) * v * dt
            y = CY + Rr * math.sin(ang) + math.sin(ang) * v * dt + 0.5 * 1600 * dt * dt
            hexa = hue(st.get("teinte0", 0.7) + k / 70 * st.get("etendue", 0.4))
            p = R.peinture(hexa, max(0, 1 - dt / 2.0), trait=ep * 0.8)
            p.setStrokeCap(R.skia.Paint.kRound_Cap)
            L = ep * 1.4
            rot = ang + math.pi / 2 + dt * 6
            c.drawLine(x - L * math.cos(rot), y - L * math.sin(rot), x + L * math.cos(rot), y + L * math.sin(rot), p)
        return
    g = a0 + om * t
    debut = math.degrees(g + trou / 2)
    balay = 360 - math.degrees(trou)
    rect = R.skia.Rect.MakeXYWH(CX - Rr, CY - Rr, 2 * Rr, 2 * Rr)
    h0 = st.get("teinte0", 0.7)
    cols = [R.couleur(hue(h0 + st.get("etendue", 0.4) * k / 6)).toColor() for k in range(7)]
    # gradient along the arc: the canvas is rotated so the arc starts at 0° (the gradient follows the gap)
    sh = R.skia.GradientShader.MakeSweep(CX, CY, cols, None, R.skia.TileMode.kClamp, 0.0, max(1.0, balay))
    c.save()
    c.rotate(debut % 360, CX, CY)
    if st.get("lueur", True):
        pg = R.skia.Paint(AntiAlias=True, Shader=sh, Style=R.skia.Paint.kStroke_Style, StrokeWidth=ep * 3, Alphaf=0.22)
        pg.setStrokeCap(R.skia.Paint.kRound_Cap)
        c.drawArc(rect, 0, balay, False, pg)
    p = R.skia.Paint(AntiAlias=True, Shader=sh, Style=R.skia.Paint.kStroke_Style, StrokeWidth=ep)
    p.setStrokeCap(R.skia.Paint.kRound_Cap)
    c.drawArc(rect, 0, balay, False, p)
    c.restore()


def dessiner(c, etat, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st, txt = rec["mecanique"], rec["style"], rec["texte"]
    t = ctx["t"]
    pal = PALETTES[st["palette"]]
    blanc = pal["texte"]
    noir = "#000000" if blanc != "#1d1d1d" else "#ffffff"
    # giant timer digit at the center (behind the balls), like the original format
    if m["regle"] in ("chrono", "fige"):
        enjeu = [b for b in etat["b"] if not b[4] and not b[6]]
        if enjeu and (enr.meta["casse_t"] is None or t < enr.meta["casse_t"]):
            reste = enjeu[-1][5]
            R.texte(c, str(int(math.ceil(reste)) if reste > 0 else 0), CX, CY + 110, 300, blanc, None, alpha=0.22)
    else:
        n_aff = etat["final"] if etat.get("final") is not None else etat["en_jeu"]
        R.texte(c, str(n_aff), CX, CY + 110, 300, blanc, None, alpha=0.18)
    _anneau(c, rec, enr, t)
    for (x, y, r, eq, fig, reste, sortie) in etat["b"]:
        hexa = _couleur(rec, eq)
        R.balle(c, x, y, r, hexa, lueur=not fig, reflet=True, contour="#ffffff" if fig and st.get("contour_fige", True) else None)
    # hook
    R.accroche(c, rec, y0=250)
    # counters (below the ring, outside the platform caption area)
    y = CY + m["R"] + 120
    if m["regle"] in ("chrono", "fige"):
        R.texte(c, f"ESCAPED {etat['sorties']}", 330, y, 54, "#4dff88", noir)
        R.texte(c, f"TRAPPED {etat['figees']}", 750, y, 54, "#ff5c5c", noir)
    else:
        n_aff = etat["final"] if etat.get("final") is not None else etat["en_jeu"]
        R.texte(c, f"BALLS: {n_aff}", 540, y, 60, blanc, noir)
    tc = enr.meta["casse_t"]
    if tc is not None and t >= tc + 0.3:
        a = min(1.0, (t - tc - 0.3) / 0.3)
        if m["regle"] == "chrono":
            fin = "FREEDOM!"
        elif m["regle"] == "fige":
            fin = f"{etat['sorties']} OUT, {etat['figees']} STUCK"
        else:
            fin = f"{enr.meta['n_final']} BALLS!"
        fin = txt.get("final") or fin
        taille = R.ajuster(fin, 960, 120)
        R.texte(c, fin, 540, CY, taille, pal["accent"], noir, alpha=a)


def accroches(m, rng):
    """Our own wording: never the exact text of another video (checked by recipe.accroche_libre)."""
    if m["regle"] == "double":
        k = m.get("naissances", 2)
        return [f"One ball gets out, {k} new ones drop in", f"Every escape brings back {k} balls. Watch it explode",
                f"1 escape = {k} more balls. How many at the end?"]
    if m["regle"] == "collision":
        return ["Two balls touch, a third is born", "Every bump makes a new ball. Wait for it",
                "Each hit adds a ball. Count them at the end"]
    T = m["T"]
    return [f"{T} seconds to get out, or it freezes forever", f"Out in {T} seconds or stuck for good",
            f"The timer is {T} seconds. Frozen balls stay"]


def legende(r):
    m = r["mecanique"]
    if m["regle"] in ("double", "collision"):
        return "Guess the final number before it ends 👀"
    return "More escaped or more trapped? Guess before the end 👀"


def famille(r):
    """double and collision: density escalation; chrono and fige: tension by accumulation (frozen balls), one
    ball in play at a time, density does not rise by nature: judged like the "ordre" formats."""
    return "escalade" if r["mecanique"]["regle"] in ("double", "collision") else "ordre"


def normaliser(r, fixe, rng):
    """A rule fixed by hand takes the ball size, cap and sound of ITS rule (not those of the rule drawn at the
    start), unless those are fixed too."""
    m = r["mecanique"]
    regle = m["regle"]
    defauts = {
        "mecanique.r_balle": [16, 20, 24] if regle in ("chrono", "fige") else ([10, 12, 14] if regle == "double" else [6, 7, 8]),
        "mecanique.plafond": [90, 120, 160] if regle != "collision" else [260, 320, 380],
    }
    for ax, vals in defauts.items():
        if ax not in fixe and r["mecanique"][ax.split(".")[1]] not in vals:
            r["mecanique"][ax.split(".")[1]] = rng.choice(vals)
    if regle in ("double", "collision"):
        if "son.declencheurs" not in fixe:
            r["son"]["declencheurs"] = ["rebond", "contact"]
        if "son.ecart_melodie" not in fixe:
            r["son"]["ecart_melodie"] = 0.11
    else:
        if "son.declencheurs" not in fixe:
            r["son"]["declencheurs"] = ["rebond"]
        if "son.ecart_melodie" not in fixe:
            r["son"].pop("ecart_melodie", None)


def ajuster(r, rng):
    if r["mecanique"]["regle"] in ("double", "collision"):
        r["son"]["declencheurs"] = ["rebond", "contact"]
        r["son"]["ecart_melodie"] = 0.11
