"""Format "course": elimination marble race, "pick your color" (pymunk, front view, descending camera).

Elimination marble race: 6 to 10 marbles with bold colors and all-different names (RED, BLUE, GOLD...).

Rule (readable, constant): at the end of each round, the marbles drop one by one into a bin closed by a gate; the LAST
one to arrive falls into the trap (trapdoor, saw or hole), then the gate opens and the others set off again.
N - 2 traps, then a two-marble final up to the finish line: the loser is the last elimination, the winner is only
known at the line. The bin regroups the pack each round (the camera keeps all of it in frame, the elimination is
always on screen).

Course (built from the recipe, identical for all seeds): stacked rounds, each made of zigzag rows ("zigzag" layout
with bumps, "paliers" with steps, "spirale" with curved turns), a central funnel, a rotating wheel or platform
(kinematic body), a peg field (Galton board: this is where the order changes) and a collector row that pours into the
bin. Everything strictly descends: world y = progress, ranking = sort by y (with hysteresis so the badges do not
flicker).

Time: physics runs at a fixed step (1/240 s) until the finish; the video reads it at a rising speed (x1.5 or x1.7
between start and finish, from ~x0.9 to ~x1.5: escalation), timed so that the line is crossed `fin` s before the end
of the video (in the last 10 %), then slows down after the line (2.6 s of ending, chord, "BLUE WINS!", confetti). The
number of rows is calibrated by simulation (`calibrer`, called by `normaliser`). Rounds get shorter (the final has no
row), slopes get steeper, peg fields grow (3 rows at the start, 12 near the end, 16 in the final): the pack shrinks
but collisions per second go up; the camera zooms in gently (x0.86 -> x1), the track and flashes intensify. The
director picks the seed: lead changes (final included), close finish, winner comeback, close eliminations, sound
escalation.

Sound: each marble has ITS note (pentatonic, recipe instrument) played on every hit, as small "texture" sounds
filtered from the simulation with the mix formula (minimum gap that tightens with progress: ~2.7 sounds/s at the
start, 25 at the finish); every kept hit lights up (one sound = one flash); leading marble louder; click between
marbles; elimination = low bell + shatter; lead change = small glass note; finish = chord.
"""
from __future__ import annotations

import bisect
import math
import random

import numpy as np
import pymunk

from ..recording import Enregistrement, Evenement
from .. import render as R
from ..style import PALETTES, hue

NOM = "race"
SEUIL = 60.0
HASHTAGS = ["#marblerace", "#marblerun"]

X_G, X_D = 80.0, 900.0          # inner faces of the walls (world x = screen x; TikTok buttons at x > 930)
XC = (X_G + X_D) / 2
VP_HAUT, VP_BAS = 440.0, 1520.0  # track window on screen (fades at top and bottom; TikTok caption below y 1560)
Y_C = (VP_HAUT + VP_BAS) / 2     # screen y of the camera center
Y_RANG = 405.0                   # ranking badges
RS = 5.0                         # radius of track segments
G = 2400.0                       # gravity (px/s²)
DT = 1 / 240                     # fixed physics step
AMORTI = 0.8                     # speed loss per second (rolling + air): terminal speed per slope
VMAX = 1700.0
ZOOM0 = 0.86                     # camera zoom at the start (wide view of the pack); 1 at the finish
T_MAX = 170.0                    # maximum physics time (stuck race: score -100)
PENTE_BAC = math.tan(math.radians(4.0))
DEPART = 1.5                     # start gate opening (physics time): the marbles first drop
                                 # into the bin (motion from frame 0), line up, then the gate opens

# marble colors: bold, all names different (the first 4 always, the others drawn by the plan)
BILLES = [("RED", "#ff3b3b"), ("BLUE", "#2f7bff"), ("GREEN", "#22dd66"), ("GOLD", "#ffc61a"),
          ("PINK", "#ff4fc3"), ("PURPLE", "#a05cff"), ("ORANGE", "#ff8a1f"), ("CYAN", "#1fd8ff"),
          ("WHITE", "#f2f2f2"), ("LIME", "#b4ff2e")]
NOIRE = ("BLACK", "#2a2a2a")     # replaces WHITE on a light background

# usable ranges (MIDI) of the impact instruments; bell and glass (long tails) excluded: mush at 20 hits/s
TESS = {"marimba": (48, 84), "kalimba": (55, 91), "vcsl_marimba": (45, 84), "vcsl_xylo": (62, 96),
        "vcsl_kalimba": (48, 79), "vcsl_glock": (79, 103), "pluck": (45, 84)}
PENTA = [0, 2, 4, 7, 9]
# materials: (elasticity, friction)
MATIERE = {"piste": (0.25, 0.8), "bosse": (0.3, 0.8), "arc": (0.1, 0.3), "mur": (0.3, 0.4), "plateau": (0.15, 0.8),
           "trappe": (0.15, 0.8), "porte": (0.1, 0.3), "coupe": (0.2, 0.9)}


# ------------------------------------------------------------------ recipe

def espace(rng):
    N = rng.choice([6, 7, 8, 8, 9, 10])
    return {
        "N": N,
        "r": 18 if N >= 9 else rng.choice([19, 21]),
        "trace": rng.choice(["zigzag", "zigzag", "paliers", "spirale"]),
        "piege": rng.choice(["trappe", "scie", "trou"]),
        "obstacles": rng.choice(["clous", "moulins", "mixte", "mixte"]),   # wheel/platform in every round or not
        "pente0": rng.choice([9.0, 10.0, 11.0]),     # slope of the rows in the 1st round (degrees)
        "pente1": rng.choice([15.0, 17.0]),          # in the final
        "rangees": None,                             # total rows (calibrated by simulation: normaliser)
        "longueur": 1.0,                             # factor on the number of rows (corriger)
        "clous": 1.0,                                # factor on the number of peg rows (corriger)
        "plan": rng.randrange(1, 10 ** 6),           # plan seed (drawn colors, wheels, bumps)
        "acceleration": rng.choice([1.5, 1.7]),      # playback speed at the finish / at the start
        "fin": 2.6,                                  # seconds of video after the line
        "tonique": rng.choice([0, 2, 5, 7, 9]),
    }


def billes(m, clair=False):
    """[(name, color)] of the N marbles, fixed order (index = marble id)."""
    rng = random.Random(m["plan"] * 7 + 1)
    reste = BILLES[4:]
    rng.shuffle(reste)
    out = BILLES[:4] + reste[: m["N"] - 4]
    if clair:
        out = [NOIRE if nom == "WHITE" else (nom, h) for nom, h in out]
    return out


# ------------------------------------------------------------------ course layout

RAPPORT = 1.15                   # physics time of the race / video time up to the line (playback ~x0.9 -> x1.5)
T_RANGEE = 2.0                   # physics seconds gained or lost per row (measured)


def _rangees_par_manche(m):
    """Rows of each round: `rangees` (calibrated) x `longueur` (corriger), spread in decreasing order (0.78 per
    round: rounds get shorter); a round may have none (bin -> funnel directly)."""
    nh = m["N"] - 1
    tot = m.get("rangees")
    if tot is None:
        tot = nh
    tot = max(0, int(round(tot * m.get("longueur", 1.0))))
    w = [0.78 ** h for h in range(nh - 1)] + [0.0]     # final without a row: dense as soon as it is released
    cible = [tot * x / sum(w) for x in w]
    out = [0] * nh
    for _ in range(tot):                          # one row at a time to the round furthest behind
        k = max(range(nh), key=lambda j: (cible[j] - out[j], -j))
        out[k] += 1
    return out


def calibrer(m, duree):
    """Total number of rows so that the physics race lasts RAPPORT x (duration - fin) (2 seeds, 4 passes)."""
    cible = (duree - m.get("fin", 2.6)) * RAPPORT
    nh = m["N"] - 1
    tot = m.get("rangees") if m.get("rangees") is not None else nh
    vus = {}
    for _ in range(5):
        mm = dict(m, rangees=tot, longueur=1.0)
        co = construire(mm, duree)
        T = [(_jouer(co, mm, s)["t_fin"] or T_MAX) for s in (11, 12)]
        vus[tot] = sum(T) / len(T)
        nv = max(0, tot + int(round((cible - vus[tot]) / T_RANGEE)))
        if nv == tot or nv in vus:
            break
        tot = nv
    return min(vus, key=lambda k: abs(vus[k] - cible))


PENTE_PIEGE = math.tan(math.radians(14.0))


def _sol_bac(y_back, x_back, z, x):
    """Bin floor: trap zone at 14° against the back wall (marbles do not stay there), then the queue at 4°."""
    d = abs(x - x_back)
    if d <= z:
        return y_back + d * PENTE_PIEGE
    return y_back + z * PENTE_PIEGE + (d - z) * PENTE_BAC


def construire(m, duree):
    """Full course geometry (plain lists, picklable). y points down."""
    rng = random.Random(m["plan"])
    r = float(m["r"])
    N = m["N"]
    nh = N - 1
    gap = 2.9 * r
    rp = 6.0
    segs, clous, roues, bacs, bandes = [], [], [], [], []
    arcs = []                                     # polylines of the turns (smoothed neighbors)
    style = m.get("trace", "zigzag")

    def seg(x1, y1, x2, y2, kind, h, rad=RS):
        segs.append([float(x1), float(y1), float(x2), float(y2), float(rad), kind, int(h)])

    def pente(h):
        u = h / max(1, nh - 1)
        return math.radians(m["pente0"] + (m["pente1"] - m["pente0"]) * u)

    def rangee(y_h, d, th, h, fin_virage=False, x_debut=None, bosses=0, lisse=False):
        """Row that descends toward wall d (+1 right). Low end: drop hole against the wall, or curved turn
        (spiral). Returns (y of the low end, x of the low end)."""
        x_a = x_debut if x_debut is not None else (X_G if d > 0 else X_D)
        rho = 4.0 * r
        if fin_virage:
            x_b = (X_D - rho) if d > 0 else (X_G + rho)
        else:
            x_b = (X_D - gap) if d > 0 else (X_G + gap)
        t = math.tan(th)
        L = abs(x_b - x_a)
        y_b = y_h + L * t
        if style == "paliers" and not lisse:
            n_m = max(3, int(round(L / (125 - 40 * h / max(1, nh - 1)))))
            pas = L / n_m
            tt = math.tan(max(math.radians(5.0), 0.5 * th))   # sloped steps: never a flat
            for k in range(n_m):
                xa = x_a + d * k * pas
                ya = y_h + k * pas * t
                seg(xa, ya, xa + d * pas, ya + pas * tt, "bosse" if k else "piste", h)
        else:
            seg(x_a, y_h, x_b, y_b, "piste", h)
            if bosses:
                # ramps: the rising face still descends (never a dip where a slow marble stops), the crest
                # makes the launched marble jump, then it lands (one hit, one sound)
                pos = sorted(rng.sample([0.2, 0.34, 0.48, 0.62, 0.76], min(5, bosses)))
                w1, w2 = 3.0 * r, 0.8 * r
                hb = 0.75 * w1 * t
                for f in pos:
                    x0 = x_a + d * f * L
                    y0 = y_h + f * L * t
                    seg(x0, y0, x0 + d * w1, y0 + w1 * t - hb, "bosse", h, 4.0)
                    seg(x0 + d * w1, y0 + w1 * t - hb, x0 + d * (w1 + w2), y0 + (w1 + w2) * t, "bosse", h, 4.0)
        if x_debut is None and not lisse:
            # start against the wall: short steep ramp, so a marble that landed in the corner leaves at once (otherwise
            # the next one lands on it and they wedge under the end of the row above)
            seg(x_a, y_h - 1.0 * r, x_a + d * 2.4 * r, y_h + 2.4 * r * t, "bosse", h)
        return y_b, x_b

    def virage(d, x_b, y_b, h):
        """Curved arc at the end of a row (spiral): the marble flies into the arc, slides and sets off the other way
        on the next row, keeping its momentum. Returns (y_h, x_a) of the next row."""
        rho = 4.0 * r
        cx = x_b
        cy = y_b - 0.2 * r
        pts = []
        for k in range(15):
            ph = math.radians(-55 + 145 * k / 14)
            pts.append((cx + d * rho * math.cos(ph), cy + rho * math.sin(ph)))
        arcs.append([list(p) for p in pts])
        for (a, b) in zip(pts, pts[1:]):
            seg(a[0], a[1], b[0], b[1], "arc", h)
        return cy + rho, cx

    def suite_rangee(y_b, th2, paliers=False):
        """y of the top of the next row below a drop (clearance for a marble under the end of the previous one)."""
        return y_b + 2 * RS + 3.4 * r + (0.5 * r if paliers else 0.0)

    def bac(y_back, B, n, h, depart=False):
        """Bin closed by a gate. B: back side (-1 left), where the marbles fall (trap zone)."""
        dirx = -B
        x_back = X_G if B < 0 else X_D
        z = 0.0 if depart else 3.3 * r
        L = z + (n - (0 if depart else 1)) * 2.12 * r + (1.0 if depart else 0.6) * r
        x_gate = x_back + dirx * L
        x_end = x_gate + dirx * 1.7 * r
        fy = lambda x: _sol_bac(y_back, x_back, z, x)
        if z:
            seg(x_back, fy(x_back), x_back + dirx * z, fy(x_back + dirx * z), "trappe", h)
        seg(x_back + dirx * z, fy(x_back + dirx * z), x_end, fy(x_end), "plateau", h)
        b = {"h": h, "B": B, "x_back": x_back, "y_back": y_back, "z": z, "y_charn": fy(x_back + dirx * z), "L": L, "x_gate": x_gate,
             "y_gate": fy(x_gate), "x_end": x_end, "y_end": fy(x_end), "n": n, "depart": depart,
             "porte": [x_gate, fy(x_gate) - 2.7 * r, x_gate, fy(x_gate) - RS - 1],
             "capteur": y_back - RS - 2.8 * r, "prof": 4.4 * r}
        bacs.append(b)
        return b

    def entonnoir(y_top, h):
        ph = math.radians(24)
        g2 = 2.5 * r
        yv = y_top + (XC - g2 - X_G) * math.tan(ph)
        seg(X_G, y_top, XC - g2, yv, "piste", h)
        seg(X_D, y_top, XC + g2, yv, "piste", h)
        return yv

    def roue(yv, h, rapide):
        L = rng.choice([150.0, 170.0, 190.0])
        bras = rng.choice([3, 4]) if rapide else 2
        om = (rng.uniform(1.7, 2.4) if bras > 2 else rng.uniform(0.9, 1.3)) * rng.choice([1, -1])
        om *= 1 + 0.25 * h / max(1, nh - 1)       # the wheels spin faster toward the end
        cy = yv + 2.4 * r + L
        roues.append({"cx": XC, "cy": cy, "L": L, "bras": bras, "om": om, "a0": rng.uniform(0, math.tau), "h": h})
        return cy + L

    def champ(y_top, h, n_rangs):
        k = 1.4 - 0.5 * h / max(1, nh - 1)        # peg spacing that tightens toward the end
        sx = 2 * r + 2 * rp + k * r
        sy = 0.82 * sx
        marge = 2.4 * r + rp
        y0 = y_top + rp
        for j in range(n_rangs):
            y = y0 + j * sy
            dec = 0.5 * sx * (j % 2)
            kmax = int((XC - X_G) / sx) + 2
            for q in range(-kmax, kmax + 1):
                x = XC + q * sx + dec
                if X_G + marge <= x <= X_D - marge:
                    clous.append([x, y, rp, h])
        return y0 + (n_rangs - 1) * sy + rp

    rangs = _rangees_par_manche(m)
    obst = m.get("obstacles", "mixte")
    # --- start: bin on the left, gate on the right, the marbles are placed in it
    b0 = bac(0.0, -1, N, -1, depart=True)
    y = b0["y_end"]
    sortie_x = b0["x_end"]
    d = +1
    y_h = max(b0["y_back"] + 3.0 * r, y + 2 * RS + 1.5 * r - abs(sortie_x - X_G) * math.tan(pente(0)))
    y_v0 = y + 2 * RS + 1.5 * r                    # top of a funnel placed directly under the exit
    debut_manche = [b0["y_back"] - 3 * r]
    finale = None
    for h in range(nh):
        th = pente(h)
        dernier = h == nh - 1
        n_r = rangs[h]
        u = h / max(1, nh - 1)
        bos = (int(round(1 + 4 * u)) if h else 0) if style != "paliers" else 0
        x_debut = None
        for k in range(n_r):
            spir = style == "spirale" and k < n_r - 1
            y_b, x_b = rangee(y_h, d, th, h, fin_virage=spir, x_debut=x_debut, bosses=bos if k else max(0, bos - 1))
            if spir:
                y_h, x_debut = virage(d, x_b, y_b, h)
            else:
                y_h, x_debut = suite_rangee(y_b, th, style == "paliers"), None
            d = -d
        # the last row drops against a wall onto the top of the funnel; without a row, the bin pours into it
        yv = entonnoir(y_b + 2 * RS + 2.6 * r if n_r else y_v0, h)
        avec_roue = dernier or obst == "moulins" or (obst == "mixte" and h % 2 == 1)
        if avec_roue:
            bas = roue(yv, h, rapide=dernier or h % 2 == 1 or obst == "moulins")
            yv = entonnoir(bas + 2.6 * r, h)
        n_cl = int(round((3 + 9 * u ** 1.3) * m.get("clous", 1.0))) + (8 if dernier else 0)
        bas = champ(yv + 2.4 * r + 6, h, max(3, n_cl))
        if dernier:
            y_f = bas + 2.2 * r + 10
            # cup: closed V under the line
            yc = y_f + 3.0 * r
            ph = math.radians(16)
            yb_c = yc + (XC - X_G) * math.tan(ph)
            seg(X_G, yc, XC, yb_c, "coupe", h)
            seg(X_D, yc, XC, yb_c, "coupe", h)
            finale = {"y_f": y_f, "y_coupe": yb_c}
            bandes.append([debut_manche[-1], y_f + 2 * r, h])
            break
        # collector row toward the back of the bin (side B), then the bin
        B = rng.choice([-1, 1])
        y_c = bas + 2.6 * r + RS
        y_b, x_b = rangee(y_c, B, math.radians(max(16.0, math.degrees(th) + 3)), h, lisse=True)
        bk = bac(y_b + 5.4 * r, B, N - h, h)
        bandes.append([debut_manche[-1], bk["y_back"] + RS + 4.6 * r, h])
        d = -B                                     # continue in the direction the bin exits
        x_mur_b = X_G if B < 0 else X_D
        y_h = max(bk["y_back"] + 4.6 * r + 2 * RS + 6,
                  bk["y_end"] + 2 * RS + 1.5 * r - abs(bk["x_end"] - x_mur_b) * math.tan(pente(h + 1)))
        y_v0 = max(bk["y_back"] + 4.6 * r + 2 * RS + 6, bk["y_end"] + 2 * RS + 1.5 * r)
        debut_manche.append(bk["y_back"] - 3 * r)
    y_top = -900.0
    y_bas = finale["y_coupe"] + 2 * r
    seg(X_G - RS, y_top - 400, X_G - RS, y_bas + 200, "mur", -1)
    seg(X_D + RS, y_top - 400, X_D + RS, y_bas + 200, "mur", -1)
    return {"r": r, "rp": rp, "N": N, "nh": nh, "segs": segs, "clous": clous, "roues": roues, "bacs": bacs,
            "bandes": bandes, "arcs": arcs, "finale": finale, "y_top": y_top, "y_bas": y_bas, "rangs": rangs}


# ------------------------------------------------------------------ physics

def _vitesse_bornee(body, gravity, damping, dt):
    pymunk.Body.update_velocity(body, gravity, damping, dt)
    v = body.velocity
    l = math.hypot(v.x, v.y)
    if l > VMAX:
        body.velocity = (v.x * VMAX / l, v.y * VMAX / l)


def _jouer(course, m, seed):
    """Plays the race in physics time. Returns positions (fixed step), hits and the timeline of the rounds."""
    rng = random.Random(seed)
    r = course["r"]
    N, nh = course["N"], course["nh"]
    sp = pymunk.Space()
    sp.gravity = (0, G)
    sp.damping = AMORTI
    sp.iterations = 20
    genre = {}
    for (x1, y1, x2, y2, rad, kind, h) in course["segs"]:
        s = pymunk.Segment(sp.static_body, (x1, y1), (x2, y2), rad)
        s.elasticity, s.friction = MATIERE[kind]
        s.collision_type = 2
        sp.add(s)
        genre[s] = kind
    for (x, y, rp, h) in course["clous"]:
        s = pymunk.Circle(sp.static_body, rp, (x, y))
        s.elasticity, s.friction = 0.5, 0.3
        s.collision_type = 2
        sp.add(s)
        genre[s] = "clou"
    for ro in course["roues"]:
        b = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        b.position = (ro["cx"], ro["cy"])
        b.angle = ro["a0"]
        b.angular_velocity = ro["om"]
        sp.add(b)
        for k in range(ro["bras"]):
            a = math.tau * k / ro["bras"]
            s = pymunk.Segment(b, (0, 0), (ro["L"] * math.cos(a), ro["L"] * math.sin(a)), 6.0)
            s.elasticity, s.friction = 0.4, 0.6
            s.collision_type = 2
            sp.add(s)
            genre[s] = "roue"
        hub = pymunk.Circle(b, 11.0)
        hub.elasticity, hub.friction = 0.4, 0.6
        hub.collision_type = 2
        sp.add(hub)
        genre[hub] = "roue"
    portes = {}
    for bk in course["bacs"]:
        x1, y1, x2, y2 = bk["porte"]
        s = pymunk.Segment(sp.static_body, (x1, y1), (x2, y2), 4.0)
        s.elasticity, s.friction = MATIERE["porte"]
        s.collision_type = 2
        sp.add(s)
        genre[s] = "porte"
        portes[bk["h"]] = s
    # marbles, placed in the start bin in an order drawn by the seed (front = against the gate)
    b0 = course["bacs"][0]
    ordre = list(range(N))
    rng.shuffle(ordre)
    corps, formes, idb = [], [], {}
    mom = pymunk.moment_for_circle(1.0, 0, r)
    pos_init = {}
    for k, i in enumerate(ordre):
        x = b0["x_gate"] - (r + 1.5 + k * (2 * r + 2.5 + rng.uniform(0, 1.5)))
        y = _sol_bac(b0["y_back"], b0["x_back"], 0.0, x) - RS - r - 0.5 - 420 - 60 * k - rng.uniform(0, 40)
        pos_init[i] = (x, y)
    for i in range(N):
        b = pymunk.Body(1.0, mom)
        b.position = pos_init[i]
        b.velocity_func = _vitesse_bornee
        s = pymunk.Circle(b, r)
        s.elasticity, s.friction = 0.35, 0.3
        s.collision_type = 1
        sp.add(b, s)
        corps.append(b)
        formes.append(s)
        idb[s] = i
    etat = {"t": 0.0}
    chocs = []                                    # (tp, marble, x, vn, kind)
    dernier_choc = [-9.0] * N
    dernier_clac = [-9.0]

    def choc(arb, space, data):
        a, b = arb.shapes
        i = idb.get(a)
        if i is None:
            return
        t = etat["t"]
        if t - dernier_choc[i] < 0.06:
            return
        pts = arb.contact_point_set.points
        p = pts[0].point_a if pts else a.body.position
        vn = abs((a.body.velocity_at_world_point(p) - b.body.velocity_at_world_point(p)).dot(arb.normal))
        if vn < 70:
            return
        dernier_choc[i] = t
        chocs.append((t, i, float(p.x), float(vn), genre.get(b, "piste"), float(p.y)))

    def clac(arb, space, data):
        a, b = arb.shapes
        t = etat["t"]
        if t - dernier_clac[0] < 0.1:
            return
        pts = arb.contact_point_set.points
        p = pts[0].point_a if pts else a.body.position
        vn = abs((a.body.velocity_at_world_point(p) - b.body.velocity_at_world_point(p)).dot(arb.normal))
        if vn < 160:
            return
        dernier_clac[0] = t
        chocs.append((t, idb.get(a, 0), float(p.x), float(vn), "bille", float(p.y)))

    sp.on_collision(1, 2, begin=choc)
    sp.on_collision(1, 1, begin=clac)

    n_max = int(T_MAX / DT) + 2
    pos = np.full((n_max, N, 2), np.nan, dtype=np.float32)
    for i in range(N):
        pos[0, i] = pos_init[i]
    etats = ["depart"] * N
    manche = [0] * N
    arrivees = [[] for _ in range(nh)]           # (marble, tp) per round (bin h; the last one: the line)
    liberation = [None] * nh
    elim = []
    attente_elim = None
    porte_t = None
    porte_h = None
    portes_ev = [(DEPART, b0["x_gate"])]
    capteur = {bk["h"]: bk["capteur"] for bk in course["bacs"] if not bk["depart"]}
    bac_de = {bk["h"]: bk for bk in course["bacs"] if not bk["depart"]}
    y_f = course["finale"]["y_f"]
    coups = 0
    coups_pos = []
    t_roule = [DEPART] * N                       # since when the marble has been rolling (start, bin exit)
    t_fin = None
    depart_fait = False
    step = 0
    while step < n_max - 1:
        t = etat["t"]
        if not depart_fait and t >= DEPART:
            sp.remove(portes[-1])
            depart_fait = True
            for i in range(N):
                etats[i] = "course"
        sp.step(DT)
        step += 1
        etat["t"] = t = step * DT
        for i in range(N):
            if etats[i] != "out":
                p = corps[i].position
                pos[step, i, 0] = p.x
                pos[step, i, 1] = p.y
        for i in range(N):
            if etats[i] != "course":
                continue
            yi = pos[step, i, 1]
            h = manche[i]
            if h < nh - 1:
                if yi > capteur[h]:
                    etats[i] = "attente"
                    arrivees[h].append((i, t))
                    if len(arrivees[h]) == N - h:
                        attente_elim = (h, i, t)
            elif yi > y_f:
                etats[i] = "fini"
                arrivees[h].append((i, t))
        if attente_elim is not None:
            h, i, t0 = attente_elim
            bk = bac_de[h]
            x, yb = float(pos[step, i, 0]), float(pos[step, i, 1])
            fy = _sol_bac(bk["y_back"], bk["x_back"], bk["z"], x)
            if yb >= fy - RS - r - 3 or t - t0 > 0.6:
                sp.remove(corps[i], formes[i])
                etats[i] = "out"
                elim.append({"id": i, "tp": t, "x": x, "y": yb, "h": h})
                attente_elim = None
                porte_t, porte_h = t + 0.3, h
        if porte_t is not None and t >= porte_t:
            sp.remove(portes[porte_h])
            liberation[porte_h] = t
            portes_ev.append((t, bac_de[porte_h]["x_gate"]))
            for (j, _) in arrivees[porte_h]:
                if etats[j] == "attente":
                    etats[j] = "course"
                    manche[j] = porte_h + 1
                    t_roule[j] = t
            porte_t = None
        # stuck marble (wedged on a peg, against a wheel): small push, counted (penalized in the score)
        if step % 60 == 0 and step >= 480:
            for i in range(N):
                if etats[i] == "course" and t - t_roule[i] > 2.3:
                    dx = pos[step, i, 0] - pos[step - 480, i, 0]
                    dy = pos[step, i, 1] - pos[step - 480, i, 1]
                    v = corps[i].velocity
                    if dx * dx + dy * dy < 64 and v.x * v.x + v.y * v.y < 900:
                        corps[i].velocity = (rng.uniform(-220, 220), -260)
                        coups += 1
                        coups_pos.append((round(t, 1), i, int(pos[step, i, 0]), int(pos[step, i, 1])))
        fin_l = arrivees[nh - 1]
        if fin_l and t_fin is None:
            t_fin = fin_l[0][1]
        if t_fin is not None and len(fin_l) >= 2 and t >= t_fin + 3.6:
            break
        if t_fin is not None and t >= t_fin + 6.0:
            break
    return {"pos": pos[: step + 1], "n_pas": step, "chocs": chocs, "arrivees": arrivees, "liberation": liberation,
            "elim": elim, "coups": coups, "coups_pos": coups_pos, "t_fin": t_fin, "ordre_depart": ordre, "portes": portes_ev,
            "t_dernier": step * DT}


# ------------------------------------------------------------------ video time

def _horloge(T_f, D, fin, A):
    """Physics time as a function of video time: speed a·A^(tv/Tv) up to the line (crossed at Tv = D - fin),
    then a gentle slowdown (0.45 of the finish speed). Returns (a, tv grid, tp grid)."""
    Tv = D - fin
    a = T_f * math.log(A) / (Tv * (A - 1))
    tv = np.arange(0.0, D + 0.8, 1 / 1200)
    rEnd = a * A
    r = np.where(tv <= Tv, a * A ** (np.minimum(tv, Tv) / Tv), rEnd * (0.6 + 0.4 * np.exp(-(tv - Tv) / 0.3)))
    tp = np.concatenate([[0.0], np.cumsum((r[1:] + r[:-1]) / 2 * np.diff(tv))])
    tp *= T_f / float(np.interp(Tv, tv, tp))      # exact at the line
    return a, tv, tp


def _gauss(x, sig):
    if sig <= 0:
        return x
    n = int(3 * sig) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sig) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.full(n, x[0]), x, np.full(n, x[-1])])
    return np.convolve(pad, k, mode="valid")


# ------------------------------------------------------------------ full simulation

def notes_billes(m, instr):
    lo, hi = TESS.get(instr, (48, 84))
    N = m["N"]
    ton = m.get("tonique", 0)
    g = [ton + 12 * o + d for o in range(11) for d in PENTA]
    g = [x for x in g if lo + 2 <= x <= hi - 2]
    # N consecutive notes centered in the range
    i0 = max(0, (len(g) - N) // 2)
    sel = g[i0:i0 + N]
    while len(sel) < N:
        sel.append(sel[-1] + 12 if sel[-1] + 12 <= hi else sel[len(sel) % max(1, len(sel))])
    return sel


def simuler(recette, seed, duree=None):
    m = recette["mecanique"]
    fps = recette.get("fps", 60)
    D = float(duree or recette["duree"])
    clair = recette.get("style", {}).get("palette") == "creme"
    co = construire(m, D)
    res = _jouer(co, m, seed)
    N, nh, r = co["N"], co["nh"], co["r"]
    pos = res["pos"]
    T_end = res["t_dernier"]
    fin_v = float(m.get("fin", 2.6))
    A = float(m.get("acceleration", 1.8))
    T_f = res["t_fin"]
    gagne = T_f is not None
    a, tvg, tpg = _horloge(T_f if gagne else max(10.0, T_end - 4.0), D, fin_v, A)
    v_de = lambda tp: float(np.interp(tp, tpg, tvg))
    n = int(round(D * fps))
    tvs = (np.arange(n) + 1) / fps
    tps = np.minimum(np.interp(tvs, tvg, tpg), T_end - 1e-6)
    s_ = tps / DT
    k_ = np.minimum(np.floor(s_).astype(int), len(pos) - 2)
    f_ = (s_ - k_)[:, None, None]
    P = pos[k_] * (1 - f_) + pos[k_ + 1] * f_     # (n, N, 2), NaN = absent
    # timeline per marble
    inf = float("inf")
    t_elim = [inf] * N
    for e in res["elim"]:
        t_elim[e["id"]] = e["tp"]
    arr_t = [[inf] * N for _ in range(nh)]
    arr_k = [[0] * N for _ in range(nh)]
    for h in range(nh):
        for k, (i, t) in enumerate(res["arrivees"][h]):
            arr_t[h][i] = t
            arr_k[h][i] = k
    lib = [x if x is not None else inf for x in res["liberation"]]
    capteur = {bk["h"]: bk["capteur"] for bk in co["bacs"] if not bk["depart"]}
    t_fini = arr_t[nh - 1]
    noms = billes(m, clair)
    # ranking per frame (hysteresis between rolling marbles), camera, badges
    ordre = list(res["ordre_depart"])
    hyst = 0.9 * r
    cam_brute = np.zeros(n)
    prio = np.zeros(n, dtype=int)
    frames = []
    tetes = []
    x_pas = {}
    hors = []                                     # eliminated, most recent first
    for fi in range(n):
        tp = float(tps[fi])
        cle, roule, vivantes, attente = {}, {}, [], False
        for i in range(N):
            if tp >= t_elim[i]:
                continue
            if tp >= t_fini[i]:
                cle[i] = 1e9 - arr_k[nh - 1][i]
                roule[i] = False
                vivantes.append(i)
                continue
            hw = None
            for h in range(nh - 2, -1, -1):
                if arr_t[h][i] <= tp:
                    hw = h
                    break
            y = P[fi, i, 1]
            if np.isnan(y):
                continue
            vivantes.append(i)
            if hw is not None and tp < lib[hw]:
                cle[i] = capteur[hw] + 1.0 - 0.01 * arr_k[hw][i]
                roule[i] = False
                attente = True
            elif tp < DEPART:
                cle[i] = -1e6 + P[fi, i, 0]
                roule[i] = False
            else:
                cle[i] = float(y)
                roule[i] = True
        ordre = [i for i in ordre if i in cle] + [i for i in cle if i not in ordre]
        for _ in range(len(ordre)):
            bouge = False
            for k in range(len(ordre) - 1):
                p_, q_ = ordre[k], ordre[k + 1]
                hy = hyst if (roule[p_] and roule[q_]) else 0.0
                if cle[q_] > cle[p_] + hy:
                    ordre[k], ordre[k + 1] = q_, p_
                    bouge = True
            if not bouge:
                break
        for e in res["elim"]:
            if e["tp"] <= tp and e["id"] not in hors:
                hors.insert(0, e["id"])
        tete = ordre[0] if ordre else None
        tetes.append(tete)
        # camera
        ys = [float(P[fi, i, 1]) for i in vivantes if not np.isnan(P[fi, i, 1])]
        if gagne and tp >= T_f:
            g_ = arr_t[nh - 1].index(T_f) if T_f in arr_t[nh - 1] else ordre[0]
            yg = P[fi, g_, 1]
            ys = [float(yg)] if not np.isnan(yg) else ys
        if ys:
            y_lead, y_last = max(ys), min(ys)
        else:
            y_lead = y_last = cam_brute[fi - 1] if fi else 0.0
        lo, hi = y_lead - 270, y_last + 380
        finale = tp >= lib[nh - 2] if nh >= 2 else True
        if lo <= hi:
            c = lo + 0.68 * (hi - lo)                # pack in the upper part of the window: the track ahead is visible
            pr = 0
        elif finale or not attente:
            c, pr = lo, 1
        else:
            c, pr = hi, 2
        cam_brute[fi] = c
        prio[fi] = pr
        # badges: places in order (alive, then eliminated)
        rang = ordre + hors
        frames.append({"tp": round(tp, 4), "b": [(i, round(float(P[fi, i, 0]), 1), round(float(P[fi, i, 1]), 1))
                                                 for i in range(N) if not np.isnan(P[fi, i, 0]) and tp < t_elim[i]],
                       "rang_ids": rang, "n_viv": len(ordre), "tete": tete, "en_jeu": len(ordre)})
    cam = _gauss(cam_brute, 0.42 * fps)
    cam = np.clip(cam, co["y_top"] + (Y_C - VP_HAUT) - 30, co["y_bas"] - (VP_BAS - Y_C) + 40)
    cam = _gauss(cam, 0.12 * fps)
    # badges: x smoothed toward the place
    esp = min(64.0, 600.0 / max(1, N - 1))
    x0 = XC - esp * (N - 1) / 2
    xd = {}
    lisse = 1 - math.exp(-1 / (fps * 0.12))
    for fi, fr in enumerate(frames):
        rang = []
        nv = fr.pop("n_viv")
        for k, i in enumerate(fr.pop("rang_ids")):
            cible = x0 + k * esp
            xd[i] = cible if i not in xd else xd[i] + (cible - xd[i]) * lisse
            rang.append((i, round(xd[i], 1), 0 if k < nv else 1))
        fr["rang"] = rang
        fr["cam"] = round(float(cam[fi]), 2)
    # ------------------------------------------------------------ events (video time)
    instr = recette.get("son", {}).get("instrument", "marimba")
    notes = notes_billes(m, instr)
    lo_i, hi_i = TESS.get(instr, (48, 84))
    evts = []
    tv_tete = np.array(tetes, dtype=object)
    eclairs = []                                  # (tv, x, world y, marble): one played hit = one flash
    t_fin_v = v_de(T_f) if gagne else None
    vt_g = t_fin_v or D
    der_g = {}
    for (tp, i, x, vn, g_, y_) in res["chocs"]:
        tv = v_de(tp)
        if tv >= D - 0.05:
            continue
        # same filter as the mix (texture: minimum gap that tightens with progress) applied here:
        # every kept hit sounds and lights up, the others make no sound and no flash (escalation of sound AND image)
        inst = "clic" if g_ == "bille" else instr
        pr = min(1.0, tv / vt_g)
        if tv - der_g.get(inst, -9.0) < ECART * (1 + 2 * ACC / 0.6 * (1 - pr)):
            continue
        der_g[inst] = tv
        if g_ != "bille":
            eclairs.append((round(tv, 3), round(x, 1), round(y_, 1), i))
        fi = min(n - 1, max(0, int(tv * fps) - 1))
        f = round(min(1.0, vn / 650.0), 3)
        if g_ == "bille":
            evts.append(Evenement(tv, "clac", f, i, x, 960, {"son": "clic", "note": 86, "gain": 0.4, "texture": True}))
            continue
        note = notes[i]
        if g_ == "clou" and note + 12 <= hi_i:
            note += 12
        elif g_ == "roue" and note - 12 >= lo_i:
            note -= 12
        gain = 1.0 if tv_tete[fi] == i else 0.62
        evts.append(Evenement(tv, "choc", f, i, x, 960, {"son": instr, "note": int(note), "gain": gain, "texture": True}))
    ton = m.get("tonique", 0)
    evts.append(Evenement(0.09, "depart", 0.8, 0, 300, 960, {"son": "glass", "note": 79 + ton if 79 + ton <= 86 else 67 + ton, "gain": 0.7}))
    for (tp, x) in res["portes"]:
        evts.append(Evenement(max(0.0, v_de(tp)), "porte", 0.7, 0, x, 960, {"son": "bois", "note": 72 + ton, "gain": 0.7}))
    cloche = 48 + ton if 48 + ton <= 55 else 36 + ton + 12
    elims = []
    for e in res["elim"]:
        tv = v_de(e["tp"])
        bk = next(b for b in co["bacs"] if b["h"] == e["h"] and not b["depart"])
        evts.append(Evenement(tv, "elimine", 1.0, e["id"], e["x"], 960, {"son": "cloche", "note": cloche, "gain": 1.0}))
        evts.append(Evenement(tv + 0.3, "casse", 0.9, e["id"], e["x"], 960))
        elims.append({**e, "tv": tv, "nom": noms[e["id"]][0], "hex": noms[e["id"]][1], "bac": bk["h"]})
    # lead changes (during the race, not before the start)
    lc, lc_fin, lc_tard, der = 0, 0, 0, -9.0
    t_finale_v = v_de(lib[nh - 2]) if nh >= 2 and lib[nh - 2] < inf else None
    for fi in range(1, n):
        tv = (fi + 1) / fps
        if tetes[fi] != tetes[fi - 1] and tetes[fi] is not None and tetes[fi - 1] is not None and tv > 1.2:
            if t_fin_v is not None and tv > t_fin_v:
                continue
            lc += 1
            if t_finale_v is not None and tv >= t_finale_v:
                lc_fin += 1
            if tv >= 0.7 * D:
                lc_tard += 1
            if tv - der >= 0.5:
                der = tv
                i = tetes[fi]
                nt = notes[i] + 12 if notes[i] + 12 <= 96 else notes[i]
                evts.append(Evenement(tv, "tete", 0.6, i, 540, 960, {"son": "glass", "note": int(nt), "gain": 0.45}))
    gagnant = second = None
    if gagne:
        fl = res["arrivees"][nh - 1]
        gagnant = fl[0][0]
        b_ = 60 + ton if 60 + ton <= 66 else 48 + ton
        evts.append(Evenement(t_fin_v, "arrivee", 1.0, gagnant, 540, 960, {"son": "cloche", "note": b_ + 12, "gain": 0.8}))
        evts.append(Evenement(t_fin_v + 0.03, "victoire", 1.0, gagnant, 540, 960, {"notes": [b_ - 12, b_ - 5, b_, b_ + 4, b_ + 7, b_ + 12]}))
        if len(fl) > 1:
            second = fl[1][0]
            evts.append(Evenement(v_de(fl[1][1]), "arrivee2", 0.7, second, 540, 960, {"son": "bois", "note": 67 + ton, "gain": 0.6}))
    evts = [e for e in evts if e.t < D - 0.02]
    evts.sort(key=lambda e: e.t)
    # ------------------------------------------------------------ measurements for the score
    meta = stats(res, co, frames, tetes, elims, evts, m, D, fps, a, A, gagnant, second, t_fin_v, v_de, lc, lc_fin, lc_tard)
    meta.update({"victoire_t": t_fin_v, "seed": seed, "course": co, "billes": noms, "notes": notes,
                 "elims": elims, "eclairs": sorted(eclairs), "gagnant": None if gagnant is None else noms[gagnant][0], "gagnant_id": gagnant,
                 "second_id": second, "a": round(a, 3), "rate_fin": round(a * A, 3),
                 "liberations_v": [v_de(x) if x < inf else None for x in lib[:-1]]})
    return Enregistrement(fps, D, frames, evts, meta)


def stats(res, co, frames, tetes, elims, evts, m, D, fps, a, A, gagnant, second, t_fin_v, v_de, lc, lc_fin, lc_tard):
    nh = co["nh"]
    N = co["N"]
    out = {"changements_tete": lc, "changements_finale": lc_fin, "changements_tard": lc_tard,
           "coups": res["coups"], "fin_ok": t_fin_v is not None}
    # gap at the finish (video)
    fl = res["arrivees"][nh - 1]
    out["ecart_arrivee"] = round(v_de(fl[1][1]) - v_de(fl[0][1]), 3) if len(fl) >= 2 else None
    # close eliminations: gap between the second-to-last and the last arrival of each bin (video)
    serre = []
    rang_g = []
    for h in range(nh - 1):
        ar = res["arrivees"][h]
        if len(ar) >= 2:
            serre.append(round(v_de(ar[-1][1]) - v_de(ar[-2][1]), 3))
        if gagnant is not None:
            ids = [i for (i, _) in ar]
            if gagnant in ids:
                rang_g.append((ids.index(gagnant), len(ids)))
    out["ecarts_elim"] = serre
    # comeback: the winner finished second-to-last in a bin (saved by a hair) or in the lower half
    out["sauve_justesse"] = any(k == n_ - 2 for (k, n_) in rang_g)
    out["moitie_basse"] = sum(1 for (k, n_) in rang_g if k >= n_ / 2)
    # share of the time the winner leads (up to the finish)
    if gagnant is not None and t_fin_v:
        kf = int(t_fin_v * fps)
        lead = sum(1 for x in tetes[int(1.2 * fps):kf] if x == gagnant)
        out["part_tete_gagnant"] = round(lead / max(1, kf - int(1.2 * fps)), 3)
    else:
        out["part_tete_gagnant"] = 1.0
    out["elims_v"] = [round(e["tv"], 2) for e in elims]
    # sound escalation: texture sounds played (same filter as the mix) at the start and just before the peak
    vt = t_fin_v or D
    der = {}
    joues = []
    for e in evts:
        if e.info.get("texture"):
            p = min(1.0, e.t / max(1e-6, vt))
            if e.t - der.get(e.info["son"], -9) < ECART * (1 + 2 * ACC / 0.6 * (1 - p)):
                continue
            der[e.info["son"]] = e.t
        if e.info.get("son") or e.type in ("casse", "victoire"):
            joues.append(e.t)
    joues = np.array(joues)
    debut = float(np.sum(joues < 5.0)) / 5.0
    fin_ = float(np.sum((joues >= 0.8 * D) & (joues < 0.92 * D))) / (0.12 * D)
    out["sons_debut"] = round(debut, 2)
    out["sons_fin"] = round(fin_, 2)
    out["ratio_sons"] = round(fin_ / max(0.2, debut), 2)
    # longest gap without sound (up to the finish)
    tt = np.sort(joues[joues < vt])
    out["trou_son"] = round(float(np.max(np.diff(np.concatenate([[0.0], tt])))) if len(tt) else D, 2)
    return out


# ------------------------------------------------------------------ director

def score(enr, recette):
    meta = enr.meta
    D = enr.duree
    vt = meta.get("victoire_t")
    if vt is None:
        return -100.0
    s = 20.0
    if not 0.9 * D <= vt <= D - 1.5:
        s -= 50
    # natural playback speed: start 0.6 to 1.0, finish at most 1.7
    a, rf = meta["a"], meta["rate_fin"]
    s -= 40 * max(0.0, 0.55 - a) + 40 * max(0.0, rf - 1.75) + 25 * max(0.0, a - 1.05)
    s -= 6 * meta["coups"]
    # lead changes: whole race, and the final (the winner is not decided in advance)
    s += min(14.0, 1.4 * meta["changements_tete"])
    s += min(12.0, 4.0 * meta["changements_finale"]) + min(6.0, 2.0 * meta["changements_tard"])
    if meta["changements_finale"] == 0:
        s -= 8
    # close finish (photo finish)
    e = meta.get("ecart_arrivee")
    if e is None:
        s -= 10
    else:
        s += 12 if e < 0.25 else (8 if e < 0.5 else (3 if e < 0.9 else -4 * min(3.0, e - 0.9)))
    # winner's comeback
    if meta["sauve_justesse"]:
        s += 8
    s += min(6.0, 3.0 * meta["moitie_basse"])
    s -= 30 * max(0.0, meta["part_tete_gagnant"] - 0.45)
    # close eliminations (last place is decided by a few tenths)
    ec = meta["ecarts_elim"]
    if ec:
        s += 10 * float(np.mean([max(0.0, 1 - x / 1.2) for x in ec]))
        s -= 4 * sum(1 for x in ec if x > 3.0)
    # pacing: 1st elimination before 30% of the video, the next ones closer and closer together
    ev = meta["elims_v"]
    if ev:
        if ev[0] > 0.3 * D:
            s -= 10 * (ev[0] / D - 0.3) * 10
        ints = np.diff([0.0] + ev + [vt])
        if len(ints) >= 4:
            pente = np.polyfit(np.arange(len(ints)), ints, 1)[0]
            s += 4 if pente < 0 else -6
        s -= 3 * sum(1 for x in ints if x > 15)
    # sound escalation
    s -= 12 * max(0.0, 2.2 - meta["ratio_sons"])
    s -= 10 * max(0.0, meta["trou_son"] - 1.2)
    return round(s, 2)


def corriger(recette, enrs):
    """Never touches N (it is in the hook): course length, peg density, slopes."""
    m = recette["mecanique"]
    ok = [e for e in enrs if e.meta.get("victoire_t") is not None]
    if len(ok) < len(enrs) / 2:
        m["pente0"] = min(10.0, m["pente0"] + 1.0)
        m["longueur"] = round(m.get("longueur", 1.0) * 0.85, 3)
        return f"race unfinished ({len(enrs) - len(ok)} of {len(enrs)} seeds): slopes {m['pente0']}°, length {m['longueur']}"
    # a = playback speed at the start; large a = physics race long for the video (accelerated playback)
    a = sorted(e.meta["a"] for e in ok)[len(ok) // 2]
    if a > 0.95:
        m["longueur"] = round(m.get("longueur", 1.0) * 0.75 / a, 3)
        return f"race too long (playback x{a:.2f} at the start): length {m['longueur']}"
    if a < 0.6:
        m["longueur"] = round(m.get("longueur", 1.0) * 0.75 / a, 3)
        return f"race too short (playback x{a:.2f} at the start): length {m['longueur']}"
    lc = sorted(e.meta["changements_finale"] for e in ok)[len(ok) // 2]
    if lc < 1:
        m["clous"] = round(min(1.8, m.get("clous", 1.0) * 1.25), 3)
        return f"final decided in advance (median {lc} lead changes): pegs x{m['clous']}"
    m["clous"] = round(min(1.8, m.get("clous", 1.0) * 1.1), 3)
    return f"weak drama: pegs x{m['clous']}"


# ------------------------------------------------------------------ drawing

def _teinte(rec, h, nh, s=None, v=None):
    st = rec["style"]
    pal = st["palette"]
    u = max(0, h) / max(1, nh - 1)
    h0 = st.get("teinte0", 0.0)
    et = max(0.45, st.get("etendue", 0.6))
    if pal == "creme":
        return hue(h0 + et * u, s=s or 0.7, v=v or 0.72)
    if pal == "pastel":
        return hue(h0 + et * u, s=s or 0.42, v=v or 1.0)
    if pal == "sunset":
        return hue(0.88 + 0.22 * u, s=s or 0.72, v=v or 1.0)
    if pal == "ocean":
        return hue(0.45 + 0.2 * u, s=s or 0.72, v=v or 1.0)
    return hue(h0 + et * u, s=s or 0.7, v=v or 1.0)


def _ligne(c, x1, y1, x2, y2, hexa, larg, alpha=1.0):
    p = R.peinture(hexa, alpha, trait=larg)
    p.setStrokeCap(R.skia.Paint.kRound_Cap)
    c.drawLine(x1, y1, x2, y2, p)


def _rayures(c, x0, y0, w, hgt, a=1.0):
    """Yellow and black hazard stripe (trapdoor)."""
    c.save()
    c.clipRect(R.skia.Rect.MakeXYWH(x0, y0, w, hgt))
    c.drawRect(R.skia.Rect.MakeXYWH(x0, y0, w, hgt), R.peinture("#ffd400", a))
    p = R.peinture("#111111", a, trait=5)
    for k in range(-3, int(w / 9) + 4):
        xx = x0 + k * 11
        c.drawLine(xx, y0 + hgt + 2, xx + hgt + 4, y0 - 2, p)
    c.restore()


def _scie(c, x, y, rad, ang, a=1.0):
    path = R.skia.Path()
    n = 14
    for k in range(2 * n):
        rr = rad if k % 2 == 0 else rad * 0.78
        th = ang + math.pi * k / n
        px, py = x + rr * math.cos(th), y + rr * math.sin(th)
        if k == 0:
            path.moveTo(px, py)
        else:
            path.lineTo(px, py)
    path.close()
    c.drawPath(path, R.peinture("#cfd6de", a))
    c.drawCircle(x, y, rad * 0.55, R.peinture("#8a96a3", a))
    c.drawCircle(x, y, rad * 0.18, R.peinture("#ff3355", a))


def dessiner(c, etat, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    meta = enr.meta
    st = rec["style"]
    pal = PALETTES[st["palette"]]
    clair = st["palette"] == "creme"
    blanc = pal["texte"]
    noir = "#000000" if not clair else "#ffffff"
    t = ctx["t"]
    i_f = ctx["i"]
    tp = etat["tp"]
    cam = etat["cam"]
    co = meta["course"]
    r = co["r"]
    nh = co["nh"]
    noms = meta["billes"]
    dy = Y_C - cam
    vt_ = meta.get("victoire_t") or enr.duree
    u = min(1.0, t / vt_)                         # progress: zoom, glows, trails, flashes rise (escalation)
    zoom = ZOOM0 + (1 - ZOOM0) * u ** 1.3
    y_lo, y_hi = cam - (Y_C - VP_HAUT) / zoom - 80, cam + (VP_BAS - Y_C) / zoom + 80
    vis = lambda a_, b_: b_ >= y_lo and a_ <= y_hi
    piege = rec["mecanique"].get("piege", "trappe")
    c.saveLayer()
    c.save()
    c.translate(XC * (1 - zoom), Y_C * (1 - zoom))
    c.scale(zoom, zoom)
    # round bands (color: a 90% black fill would look dull)
    for (y0, y1, h) in co["bandes"]:
        if vis(y0, y1):
            col = _teinte(rec, h, nh)
            c.drawRect(R.skia.Rect.MakeLTRB(X_G, y0 + dy, X_D, y1 + dy), R.peinture(col, (0.08 if not clair else 0.11) + 0.1 * u))
    # walls
    for xw in (X_G - RS, X_D + RS):
        _ligne(c, xw, Y_C - 700, xw, Y_C + 700, blanc, 6, 0.30)
    # track
    for (x1, y1, x2, y2, rad, kind, h) in co["segs"]:
        if kind == "mur" or kind == "trappe" or not vis(min(y1, y2) - 20, max(y1, y2) + 20):
            continue
        col = _teinte(rec, h, nh) if kind != "coupe" else pal["accent"]
        _ligne(c, x1, y1 + dy, x2, y2 + dy, col, 2 * rad + 6 + 22 * u, 0.1 + 0.16 * u)
        _ligne(c, x1, y1 + dy, x2, y2 + dy, col, 2 * rad, 0.55 + 0.45 * u)
    for (x, y, rp, h) in co["clous"]:
        if vis(y - 10, y + 10):
            col = _teinte(rec, h, nh, s=0.45)
            c.drawCircle(x, y + dy, rp + 3 + 4 * u, R.peinture(col, 0.16 + 0.1 * u))
            c.drawCircle(x, y + dy, rp, R.peinture(col, 0.55 + 0.45 * u))
    for ro in co["roues"]:
        if not vis(ro["cy"] - ro["L"], ro["cy"] + ro["L"]):
            continue
        col = _teinte(rec, ro["h"], nh, s=0.55)
        ang = ro["a0"] + ro["om"] * tp
        cx, cy = ro["cx"], ro["cy"] + dy
        c.drawCircle(cx, cy, ro["L"], R.peinture(col, 0.08, trait=2))
        for k in range(ro["bras"]):
            a_ = ang + math.tau * k / ro["bras"]
            _ligne(c, cx, cy, cx + ro["L"] * math.cos(a_), cy + ro["L"] * math.sin(a_), col, 24, 0.15)
            _ligne(c, cx, cy, cx + ro["L"] * math.cos(a_), cy + ro["L"] * math.sin(a_), col, 12, 1.0)
        c.drawCircle(cx, cy, 14, R.peinture(blanc, 0.9))
        c.drawCircle(cx, cy, 6, R.peinture(col, 1.0))
    # bins: trapdoor, pit, gate
    elims = meta["elims"]
    for bk in co["bacs"]:
        if not vis(bk["y_back"] - 4 * r, bk["y_back"] + 5 * r):
            continue
        dirx = -bk["B"]
        if not bk["depart"]:
            x0 = bk["x_back"]
            x1 = x0 + dirx * bk["z"]
            xa, xb = min(x0, x1), max(x0, x1)
            yb = bk["y_back"] + dy
            prof = bk.get("prof", 4.4 * r)
            # pit under the trapdoor, red glow (the danger reads even when small)
            xm, ym = (xa + xb) / 2, yb + RS + prof * 0.55
            R.halo(c, xm, ym, (xb - xa) * 0.55, "#ff2244", 0.9)
            rr = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(xa + 1, yb + RS, xb - 1, yb + RS + prof), 12, 12)
            c.drawRRect(rr, R.peinture("#07070b" if not clair else "#2a2430", 0.95))
            c.drawRRect(rr, R.peinture("#ff3355", 0.8, trait=4))
            if piege == "scie":
                _scie(c, xm, ym, 1.45 * r, tp * 9.0)
            elif piege == "trou":
                c.drawCircle(xm, ym, 1.5 * r, R.peinture("#000000", 1.0))
                for k in range(3):
                    a_ = tp * 5 + k * math.tau / 3
                    for (rr_, al) in ((1.5, 0.9), (1.05, 0.6)):
                        rect = R.skia.Rect.MakeXYWH(xm - rr_ * r, ym - rr_ * r, 2 * rr_ * r, 2 * rr_ * r)
                        c.drawArc(rect, math.degrees(a_ * (1.6 if rr_ < 1.2 else 1)), 75, False, R.peinture("#b04cff", al, trait=4))
            else:
                for k in range(4):
                    xs = xa + 6 + (k + 0.5) * (xb - xa - 12) / 4
                    path = R.skia.Path()
                    path.moveTo(xs - 8, yb + RS + prof - 3)
                    path.lineTo(xs, yb + RS + prof - 30)
                    path.lineTo(xs + 8, yb + RS + prof - 3)
                    path.close()
                    c.drawPath(path, R.peinture("#e8edf2", 0.95))
            # trapdoor: striped flap that opens under the last arrival
            ouv = 0.0
            for e in elims:
                if e["bac"] == bk["h"]:
                    dtp = tp - e["tp"]
                    if 0 <= dtp < 1.2:
                        ouv = min(1.0, dtp / 0.1) if dtp < 0.9 else max(0.0, 1 - (dtp - 0.9) / 0.3)
            charn = x0 + dirx * bk["z"]
            c.save()
            c.translate(charn, yb - RS)
            c.rotate(-dirx * 80 * ouv)
            w = bk["z"]
            _rayures(c, -w if dirx > 0 else 0, 0, w, 2 * RS + 2)
            c.restore()
        # gate (lifts on opening)
        x1, y1, x2, y2 = bk["porte"]
        t_ouv = DEPART if bk["depart"] else next((e["tp"] + 0.3 for e in elims if e["bac"] == bk["h"]), None)
        lev = 0.0 if t_ouv is None or tp < t_ouv else min(1.0, (tp - t_ouv) / 0.15)
        if lev < 1:
            _ligne(c, x1, y1 + dy - lev * 3 * r, x2, y2 + dy - lev * 3 * r, pal["accent"], 8, 1 - lev)
    # finish line (checkerboard)
    fi_ = co["finale"]
    if vis(fi_["y_f"] - 30, fi_["y_f"] + 30):
        q = 20.5
        yq = fi_["y_f"] + dy
        nq = int((X_D - X_G) / q)
        for k in range(nq):
            for j in range(2):
                col = "#ffffff" if (k + j) % 2 == 0 else "#151515"
                c.drawRect(R.skia.Rect.MakeXYWH(X_G + k * q, yq - q + j * q, q, q), R.peinture(col, 0.92))
    # marbles: trails, then marbles
    trn = int(4 + 8 * u)
    frs = enr.frames
    pos_prec = [{b[0]: (b[1], b[2]) for b in frs[k]["b"]} for k in range(max(0, i_f - trn), i_f)]
    tete = etat.get("tete")
    ecl = meta.get("eclairs", [])
    t_img = t + 1.0 / enr.fps
    k0 = bisect.bisect_left(ecl, (t_img - 0.28,))
    for (te, xe, ye, ie) in ecl[k0:]:
        if te > t_img:
            break
        a_ = (t_img - te) / 0.28
        c.drawCircle(xe, ye + dy, r * (0.5 + (0.8 + 1.4 * u) * a_), R.peinture(noms[ie][1], (0.45 + 0.4 * u) * (1 - a_), trait=3 + 3 * (1 - a_)))
    for (i, x, y) in etat["b"]:
        col = noms[i][1]
        pts = [(p[i][0], p[i][1] + dy) for p in pos_prec if i in p]
        R.trainee(c, pts, r, col, alpha=0.32)
    for (i, x, y) in etat["b"]:
        col = noms[i][1]
        R.balle(c, x, y + dy, r, col, lueur=True, reflet=True, contour="#000000" if clair else None)
    vt = meta.get("victoire_t")
    gid = meta.get("gagnant_id")
    if tete is not None and tp >= DEPART:
        for (i, x, y) in etat["b"]:
            if i == tete:
                c.drawCircle(x, y + dy, r + 6, R.peinture(blanc, 0.85, trait=3))
                tx = min(860.0, max(120.0, x))
                R.texte(c, noms[i][0], tx, y + dy - r - 16, 30, noms[i][1], "#000000")
    # eliminations: fall into the pit, sparks, "RED OUT"
    for e in elims:
        tau = t - e["tv"]
        if tau < 0 or tau > 2.2:
            continue
        bk = next(b for b in co["bacs"] if b["h"] == e["bac"] and not b["depart"])
        dirx = -bk["B"]
        xm = bk["x_back"] + dirx * bk["z"] / 2
        ym = bk["y_back"] + RS + bk.get("prof", 4.4 * r) * 0.55
        col = e["hex"]
        if tau < 0.3:
            w_ = tau / 0.3
            x = e["x"] + (xm - e["x"]) * w_
            y = e["y"] + (ym - e["y"]) * w_ * w_
            sc = 1 - (0.85 if piege == "trou" else 0.3) * w_
            R.balle(c, x, y + dy, r * sc, col, lueur=True, reflet=True)
        elif tau < 1.2:
            uu = tau - 0.3
            rng = random.Random(e["id"] * 101 + 7)
            for k in range(22):
                th = rng.uniform(math.pi, 2 * math.pi) if piege != "trou" else rng.uniform(0, math.tau)
                v = rng.uniform(150, 420)
                px = xm + math.cos(th) * v * uu
                py = ym + math.sin(th) * v * uu + 600 * uu * uu
                c.drawCircle(px, py + dy, max(2.0, r * 0.42 * (1 - uu / 0.9)), R.peinture(col, max(0.0, 1 - uu / 0.9)))
            c.drawCircle(xm, ym + dy, r * (1 + 4 * uu), R.peinture(col, max(0.0, 0.8 - uu), trait=6))
        if 0.05 <= tau <= 2.0:
            al = min(1.0, (tau - 0.05) / 0.15) * min(1.0, (2.0 - tau) / 0.3)
            lab = f"{e['nom']} OUT"
            xl = min(800.0, max(250.0, xm + dirx * 150))
            R.texte(c, lab, xl, bk["y_back"] - 3.6 * r + dy, 52, col, "#000000", alpha=al)
    c.restore()
    # mask: fades at the top and bottom of the track window
    cols = [R.skia.Color4f(0, 0, 0, 0).toColor(), R.skia.Color4f(0, 0, 0, 1).toColor(),
            R.skia.Color4f(0, 0, 0, 1).toColor(), R.skia.Color4f(0, 0, 0, 0).toColor()]
    posg = [(VP_HAUT - 30) / 1920, (VP_HAUT + 30) / 1920, (VP_BAS - 40) / 1920, (VP_BAS + 4) / 1920]
    masque = R.skia.GradientShader.MakeLinear([(0, 0), (0, 1920)], cols, posg)
    c.drawRect(R.skia.Rect.MakeLTRB(0, 0, 1080, 1920), R.skia.Paint(Shader=masque, BlendMode=R.skia.BlendMode.kDstIn))
    c.restore()
    # hook, ranking
    R.accroche(c, rec, y0=250)
    vivants = [x for x in etat["rang"] if x[2] == 0]
    for k, (i, xd, code) in enumerate(etat["rang"]):
        col = noms[i][1]
        if code:
            c.drawCircle(xd, Y_RANG, 12, R.peinture(col, 0.28))
            _ligne(c, xd - 10, Y_RANG + 10, xd + 10, Y_RANG - 10, blanc, 3, 0.55)
        else:
            rad = 17 if k == 0 else 14
            c.drawCircle(xd, Y_RANG, rad, R.peinture(col, 1.0))
            if clair:
                c.drawCircle(xd, Y_RANG, rad, R.peinture("#000000", 0.6, trait=2))
            if k == 0:
                c.drawCircle(xd, Y_RANG, rad + 5, R.peinture(blanc, 0.85, trait=3))
    # ending
    if vt is not None and t >= vt and gid is not None:
        dt_ = t - vt
        nom, col = noms[gid]
        a = min(1.0, dt_ / 0.2)
        txt = rec["texte"].get("final") or f"{nom} WINS!"
        taille = R.ajuster(txt, 800, 130) * (1 + 0.1 * math.exp(-dt_ * 4) * math.cos(dt_ * 16))
        # confetti (screen space, inside the track window)
        rng = random.Random(meta["seed"] * 3 + 1)
        c.save()
        c.clipRect(R.skia.Rect.MakeLTRB(70, VP_HAUT - 20, 925, VP_BAS))
        y0c = 1150.0
        for k in range(300):                      # two volleys (at the line, then 1 s later): the ending stays lively
            t0c = 0.0 if k < 170 else 1.0
            x0c = rng.uniform(130, 850)
            vx = rng.uniform(-220, 220)
            vy = rng.uniform(-1300, -450)
            cc = noms[rng.randrange(len(noms))][1] if k % 3 else col
            ph = rng.uniform(0, math.tau)
            d_ = dt_ - t0c
            if d_ < 0:
                continue
            px = x0c + vx * d_
            py = y0c + vy * d_ + 0.5 * 1100 * d_ * d_
            c.save()
            c.translate(px, py)
            c.rotate(math.degrees(ph + d_ * rng.uniform(4, 10)))
            c.drawRect(R.skia.Rect.MakeXYWH(-11, -6, 22, 12), R.peinture(cc, 0.95))
            c.restore()
        c.restore()
        R.texte(c, txt, 490, 760, taille, col, "#000000", alpha=a)


# ------------------------------------------------------------------ texts and sound

def accroches(m, rng):
    """Hooks written for this generator."""
    N = m["N"]
    p = m.get("piege", "trappe")
    piege = {"trappe": "The last one in drops through the trapdoor. Pick yours",
             "scie": "Last marble in each round hits the saw. Pick a color",
             "trou": "Last marble in each round falls in the hole. Pick a color"}[p]
    cands = [
        f"{N} marbles, 1 winner. Which color is yours?",
        f"{N} marbles enter, 1 wins. Pick your color now",
        "Every round, the last marble is out. Pick yours",
        piege,
        f"Pick a color. Only 1 of these {N} marbles makes it",
        f"{N} colors race down. The slowest falls each round",
    ]
    from ..recipe import accroche_libre
    def equilibree(a):
        ls = R.lignes(a, 900, 64)
        if len(ls) == 1:
            return True
        w = [R._police(64).measureText(x) for x in ls]
        return len(ls) == 2 and min(w) >= 0.4 * max(w)
    return [a for a in cands if equilibree(a) and accroche_libre(a)]


def legende(r):
    m = r["mecanique"]
    if r.get("graine_recette", 0) % 2:
        return f"Pick one of the {m['N']} before the gate opens. Did yours make the final? 👀"
    return "Your color, right now. Does it survive every round? 👀"


def famille(r):
    return "escalade"


ACC, ECART = 2.5, 0.04                 # texture gap x (1 + 8.3 (1 - p)): ~2.7 sounds/s per instrument at start, 25 at finish
INSTR_OK = ["vcsl_marimba", "vcsl_marimba", "marimba", "kalimba", "vcsl_kalimba", "vcsl_xylo", "pluck"]


def _regler_son(r, rng, fixe=()):
    s = r["son"]
    for cle, val in (("declencheurs", []), ("texture", False), ("revelation", False), ("mode", "course"),
                     ("acceleration", ACC), ("ecart_texture", ECART)):
        if f"son.{cle}" not in fixe:
            s[cle] = val
    for k in ("melodie", "teaser", "progression"):
        if f"son.{k}" not in fixe:
            s.pop(k, None)
    if "son.instrument" not in fixe:
        try:
            from ..audio.samples import disponibles
            dispo = set(disponibles())
        except Exception:
            dispo = set()
        ok = [i for i in INSTR_OK if not i.startswith("vcsl_") or i in dispo]
        if s.get("instrument") not in ok:
            s["instrument"] = rng.choice(ok)
    s.setdefault("instrument_final", "glass")
    s["gains"] = {"depart": 0.8, "choc": 0.75, "clac": 0.5, "casse": 1.0, "elimine": 1.0, "tete": 0.8, "porte": 0.7,
                  "arrivee": 1.0, "arrivee2": 0.7, "victoire": 0.8}
    s["casse_gain"] = 0.6
    s["reverb"] = max(0.2, s.get("reverb", 0.2))


def ajuster(r, rng):
    """The format plays its own notes (one per marble): no melody, no tics, no reveal;
    texture that tightens with progress (son.acceleration, like the escalation formats)."""
    _regler_son(r, rng)
    if r["style"].get("palette") == "mono":       # marbles and track in color: "mono" would look dull
        r["style"]["palette"] = rng.choice(["neon", "sunset", "ocean", "arcenciel", "creme"])


def normaliser(r, fixe, rng):
    _regler_son(r, rng, fixe)
    if "mecanique.rangees" not in fixe:
        r["mecanique"]["rangees"] = calibrer(r["mecanique"], r["duree"])
    if r["style"].get("palette") == "mono" and "style.palette" not in fixe:
        r["style"]["palette"] = rng.choice(["neon", "sunset", "ocean", "arcenciel", "creme"])
