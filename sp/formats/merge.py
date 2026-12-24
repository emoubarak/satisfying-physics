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

from ..recording import Recording, Event
from .. import render as R
from ..style import PALETTES, hue

NAME_LABEL = "merge"
CX, CY = 540.0, 1010.0
THRESHOLD = 30.0
HASHTAGS = ["#2048", "#oddlysatisfying"]


def design_space(rng):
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


def _weights(m):
    """The higher the goal, the further the drops go (2 to 32 for 2048): about 250 to 300 drops in total."""
    if m.get("niveaux_chute"):
        return m["niveaux_chute"]
    n = max(4, m["K"] - 6)
    w = [0.62 ** i for i in range(n)]
    return [x / sum(w) for x in w]


def radius_of(m, k):
    r = m["r1"] * m["ratio"] ** (k - 1)
    # the boss makes a size jump (~1.8 times the second-to-last), 1 for classic merge
    return r * m.get("saut_boss", 1.0) if k >= m["K"] else r


def simulate(recipe, seed, duration=None):
    m = recipe["mecanique"]
    fps = recipe.get("fps", 60)
    duration = duration or recipe["duree"]
    rng = random.Random(seed)
    sp = pymunk.Space()
    sp.gravity = (0, m["g"])
    sp.iterations = 20
    RB = m["RB"]
    # bowl: circle of segments, open at the top, extended by a vertical tube
    opening = math.radians(13)
    n = 96
    pts = []
    for i in range(n + 1):
        a = -math.pi / 2 + opening + (math.tau - 2 * opening) * i / n
        pts.append((CX + RB * math.cos(a), CY + RB * math.sin(a)))
    walls = []
    for p1, p2 in zip(pts, pts[1:]):
        walls.append(pymunk.Segment(sp.static_body, p1, p2, 6))
    xg, xd = pts[0][0], pts[-1][0]
    high = CY - RB - 220
    walls.append(pymunk.Segment(sp.static_body, (xd, pts[-1][1]), (xd, high), 6))
    walls.append(pymunk.Segment(sp.static_body, (xg, pts[0][1]), (xg, high), 6))
    if m.get("couvercle"):                        # character merge: tube closed at the top (blast ejected characters)
        walls.append(pymunk.Segment(sp.static_body, (xg, high - 6), (xd, high - 6), 6))
    for s in walls:
        s.elasticity = m["rebond"]
        s.friction = m["frottement"]
        s.collision_type = 2
    sp.add(*walls)
    tube_width = abs(xg - xd)
    balls = {}           # shape -> (id, niveau)
    evts = []
    a_to_merge = []
    t = [0.0]
    nid = [0]

    def add_item(x, y, k, vx=0.0, vy=0.0):
        r = radius_of(m, k)
        b = pymunk.Body(mass=r * r, moment=pymunk.moment_for_circle(r * r, 0, r))
        b.position = (x, y)
        b.velocity = (vx, vy)
        s = pymunk.Circle(b, r)
        s.elasticity = m["rebond"]
        s.friction = m["frottement"]
        s.collision_type = 1
        sp.add(b, s)
        balls[s] = (nid[0], k)
        nid[0] += 1
        return s

    def contact(arb, space, data):
        if not arb.is_first_contact:
            return
        s1, s2 = arb.shapes
        imp = arb.total_impulse.length
        mass_of = min(s.body.mass for s in (s1, s2) if s.body.body_type == pymunk.Body.DYNAMIC)
        dv = imp / max(1.0, mass_of)
        if dv > 160:
            p = arb.contact_point_set.points[0].point_a if arb.contact_point_set.points else s1.body.position
            evts.append(Event(t[0], "rebond" if 2 in (s1.collision_type, s2.collision_type) else "contact",
                                  min(1.0, dv / 1400), balls.get(s1, (0, 0))[0], p.x, p.y))
        if s1 in balls and s2 in balls and balls[s1][1] == balls[s2][1] and balls[s1][1] < m["K"]:
            a_to_merge.append((s1, s2))

    def before_it(arb, space, data):
        s1, s2 = arb.shapes
        if s1 in balls and s2 in balls and balls[s1][1] == balls[s2][1] and balls[s1][1] < m["K"]:
            a_to_merge.append((s1, s2))

    sp.on_collision(1, 1, post_solve=contact, pre_solve=before_it)
    sp.on_collision(1, 2, post_solve=contact)
    frames = []
    under = 4
    dt = 1.0 / (fps * under)
    next_one = 0.0
    # motion from the first frame: three balls already falling in the tube
    for k0, yy in ((1, high + 260), (2, high + 170), (1, high + 80)):
        add_item(CX + rng.uniform(-25, 25), yy, k0, 0, 500)
    # bowl already populated at frame 0 (character merge: `depart` characters falling in; 0 for classic merge)
    for _ in range(m.get("depart", 0)):
        k0 = 1                                     # level 1 only: no cascade up to level 5 within the 2nd second
        add_item(CX + rng.uniform(-0.7, 0.7) * RB, CY + rng.uniform(-0.6, 0.1) * RB, k0,
                rng.uniform(-200, 200), rng.uniform(0, 300))
    final_t = None
    max_level = 2                                   # the starting balls count (a "4" falls from frame 0)
    weight = _weights(m)
    import numpy as np
    for f in range(int(round(duration * fps))):
        # magnet: each ball is pulled towards the nearest one of the same value within 3 radii (cascades)
        if m.get("aimant") and len(balls) > 1:
            L = list(balls.items())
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
        for _ in range(under):
            sp.step(dt)
            t[0] += dt
            if a_to_merge:
                facts = set()
                for s1, s2 in a_to_merge:
                    if s1 in facts or s2 in facts or s1 not in balls or s2 not in balls:
                        continue
                    k = balls[s1][1] + 1
                    if k == m["K"] and final_t is not None and m.get("boss_unique"):
                        continue                          # character merge: a single boss, the two second-to-last stay
                    p = (s1.body.position + s2.body.position) / 2
                    v = (s1.body.velocity + s2.body.velocity) / 2
                    for s in (s1, s2):
                        facts.add(s)
                        sp.remove(s.body, s)
                        del balls[s]
                    ns = add_item(p.x, p.y, k, v.x, v.y - 120)
                    max_level = max(max_level, k)
                    # blast (character merge): the merge pushes neighbors away, stronger at higher levels
                    if m.get("souffle"):
                        rk = radius_of(m, k)
                        reach = rk * 3.2
                        force = m["souffle"] * (0.35 + 0.65 * (k - 1) / max(1, m["K"] - 1))
                        for s3 in balls:
                            if s3 is ns:
                                continue
                            d3 = s3.body.position - p
                            dist = d3.length
                            if 1e-6 < dist < reach:
                                f3 = force * (1 - dist / reach) * min(1.6, (rk / s3.radius) ** 0.5)
                                s3.body.velocity = s3.body.velocity + d3 / dist * f3
                    evts.append(Event(t[0], "fusion", min(1.0, 0.4 + k / m["K"] * 0.6), balls[ns][0], p.x, p.y, {"niveau": k}))
                    if k == m["K"] and final_t is None:
                        final_t = t[0]
                        evts.append(Event(t[0] + 0.02, "victoire", 1.0, balls[ns][0], p.x, p.y,
                                              {"notes": [60, 67, 72, 76, 79, 84]}))
                a_to_merge.clear()
        # drops from the tube (stop after the final form)
        # character merge: the tube waits while the bowl is full (balance between drops and merges)
        full = m.get("max_balles") and len(balls) >= m["max_balles"]
        if final_t is None and t[0] >= next_one and not full:
            x = CX + rng.uniform(-1, 1) * (tube_width / 2 - 30)
            k = rng.choices(range(1, len(weight) + 1), weights=weight)[0]
            if m.get("marge_tube"):                    # character merge: big characters must not clip the wall
                lim = max(0.0, tube_width / 2 - radius_of(m, k) - 8)
                x = min(CX + lim, max(CX - lim, x))
            add_item(x, high + 40, k, 0, 300)
            max_level = max(max_level, k)                  # BEST also tracks what falls (else "BEST: 2" with 32s on screen)
            evts.append(Event(t[0], "apparition", 0.3, nid[0] - 1, x, high + 40, {"niveau": k}))
            # the rate speeds up with progress (escalation): average interval = m["intervalle"]
            acc = m.get("acceleration_chute", 0.8)       # 0.8: 1.4x the interval at the start, 0.6x at the end
            next_one = max(next_one, t[0] - m["intervalle"]) + m["intervalle"] * (1 + acc / 2 - acc * min(1.0, t[0] / max(1e-6, duration)))
        if m.get("ids"):                           # character merge: id of each ball (birth animation)
            frames.append({"b": [(s.body.position.x, s.body.position.y, s.radius, k, s.body.angle, i) for s, (i, k) in balls.items()],
                           "max": max_level})
        else:
            frames.append({"b": [(s.body.position.x, s.body.position.y, s.radius, k, s.body.angle) for s, (i, k) in balls.items()],
                           "max": max_level})
        if final_t is None and len(balls) > 400:
            break
    while len(frames) < int(round(duration * fps)):
        frames.append(frames[-1])
    evts.sort(key=lambda e: e.t)
    meta = {"victoire_t": final_t, "niv_max": max_level, "seed": seed, "RB": RB, "haut": high, "xg": xg, "xd": xd,
            "fusions": [(e.t, e.x, e.y, e.info["niveau"]) for e in evts if e.type == "fusion"],
            "fusions_id": [e.body for e in evts if e.type == "fusion"]}
    return Recording(fps, duration, frames, evts, meta)


def score(enr, recipe):
    m = recipe["mecanique"]
    ft = enr.meta["victoire_t"]
    if ft is None:
        return -100 + enr.meta["niv_max"] * 5
    target = enr.duration - m.get("fin_apres", 4.5)
    s = 50 - 10 * abs(ft - target)
    # steady progression: each step (from 4 on) reached later than the previous one, no jumps
    steps_list = {}
    for (t, x, y, k) in enr.meta["fusions"]:
        steps_list.setdefault(k, t)
    ks = sorted(steps_list)
    holes = [steps_list[b] - steps_list[a] for a, b in zip(ks, ks[1:])]
    lim = 14 + m["K"]                      # the last step (1024 -> 2048) takes longer to build
    if holes and max(holes) > lim:
        s -= (max(holes) - lim) * 2
    return round(s, 2)


def correct(recipe, enrs):
    m = recipe["mecanique"]
    target = recipe["duree"] - m.get("fin_apres", 4.5)
    fts = sorted((e.meta["victoire_t"] if e.meta["victoire_t"] is not None else 1e9) for e in enrs)
    med = fts[len(fts) // 2]
    if med > target + 1.5:
        m["intervalle"] = round(m["intervalle"] * (0.7 if med > 1e8 else 0.88), 3)
        return f"final form too late ({'never' if med > 1e8 else f'{med:.0f} s'}): one drop every {m['intervalle']} s"
    if med < target - 4:
        m["intervalle"] = round(m["intervalle"] * 1.12, 3)
        return f"final form too early ({med:.0f} s): one drop every {m['intervalle']} s"
    return "nothing to change"


# ------------------------------------------------------------------ drawing

OR = "#ffd23f"


def level_colour(rec, k):
    """One hue per level over 85 % of the color wheel (no repeats); the final form is gold."""
    st = rec["style"]
    K = rec["mecanique"]["K"]
    if k >= K:
        return OR
    return hue(st.get("teinte0", 0.0) + (k - 1) / max(1, K - 1) * 0.85, s=0.78, v=1.0)


def _confetti(c, rec, ft, t, seed):
    """Celebration after the final form: falling confetti (computed from the victory instant)."""
    dt = t - ft
    if dt < 0 or dt > 6:
        return
    rng = random.Random(seed)
    for k in range(90):
        x0 = rng.uniform(40, 1040)
        v0 = rng.uniform(250, 520)
        delay = rng.uniform(0, 0.8)
        d = dt - delay
        if d < 0:
            continue
        x = x0 + 60 * math.sin(d * rng.uniform(2, 5) + k)
        y = 400 + v0 * d                       # start below the hook (y 170-330)
        if y > 1900:
            continue
        hexa = level_colour(rec, 1 + k % rec["mecanique"]["K"])
        L = rng.uniform(8, 16)
        ang = d * rng.uniform(3, 9)
        p = R.paint_of(hexa, 0.95, stroke=6)
        p.setStrokeCap(R.skia.Paint.kRound_Cap)
        c.drawLine(x - L * math.cos(ang), y - L * math.sin(ang), x + L * math.cos(ang), y + L * math.sin(ang), p)


def draw_frame(c, state, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st, txt = rec["mecanique"], rec["style"], rec["texte"]
    t = ctx["t"]
    pal = PALETTES[st["palette"]]
    white = pal["texte"]
    black = "#000000" if white != "#1d1d1d" else "#ffffff"
    meta = enr.meta
    RB = meta["RB"]
    # bowl + tube
    opening = 13
    rect = R.skia.Rect.MakeXYWH(CX - RB, CY - RB, 2 * RB, 2 * RB)
    cols = [R.colour(hue(st.get("teinte0", 0) + st.get("etendue", 0.6) * k / 6)).toColor() for k in range(7)]
    sh = R.skia.GradientShader.MakeSweep(CX, CY, cols, None, R.skia.TileMode.kClamp, 0.0, 360 - 2 * opening)
    c.save()
    c.rotate(-90 + opening, CX, CY)
    for w_, a_ in ((24, 0.18), (9, 1.0)):
        p = R.skia.Paint(AntiAlias=True, Shader=sh, Style=R.skia.Paint.kStroke_Style, StrokeWidth=w_, Alphaf=a_)
        p.setStrokeCap(R.skia.Paint.kRound_Cap)
        c.drawArc(rect, 0, 360 - 2 * opening, False, p)
    c.restore()
    pt = R.paint_of(white, 0.9, stroke=9)
    pt.setStrokeCap(R.skia.Paint.kRound_Cap)
    yb = CY - RB * math.cos(math.radians(opening))
    for x in (meta["xg"], meta["xd"]):
        c.drawLine(x, yb, x, meta["haut"], pt)
    # merge ripples (expanding circles)
    for (tf, x, y, k) in meta["fusions"]:
        dt = t - tf
        if 0 <= dt < 0.45:
            r = radius_of(m, k) * (1 + dt * 4)
            c.drawCircle(x, y, r, R.paint_of(level_colour(rec, k), 0.55 * (1 - dt / 0.45), stroke=4))
    # balls
    for (x, y, r, k, ang) in state["b"]:
        hexa = level_colour(rec, k)
        R.halo(c, x, y, r * 0.9, hexa, 0.7)
        c.drawCircle(x, y, r, R.paint_of(hexa, 0.95))
        c.drawCircle(x, y, r * 0.84, R.paint_of("#000000", 0.18))
        v = str(2 ** k)
        size_px = r * (1.0 if len(v) <= 2 else (0.8 if len(v) == 3 else 0.62))
        R.draw_text(c, v, x, y + size_px * 0.36, size_px, "#ffffff", "#000000", ep=max(2, size_px * 0.12))
    # hook + step reached
    R.hook(c, rec, y0=200)
    yb2 = CY + RB + 110
    R.draw_text(c, f"BEST: {2 ** state['max']}", 540, yb2, 70, level_colour(rec, state["max"]), black)
    ft = meta["victoire_t"]
    if ft is not None and t >= ft:
        a = min(1.0, (t - ft) / 0.3)
        _confetti(c, rec, ft, t, meta["seed"])
        # above the pile (balls rest in the lower half of the bowl), with a pulse
        zoom_scale = 1 + 0.06 * math.sin((t - ft) * 6)
        R.draw_text(c, txt.get("final") or f"{2 ** m['K']}!", 540, CY - RB * 0.42, 150 * zoom_scale, OR, black, alpha=a)


def hooks(m, rng):
    v = 2 ** m["K"]
    return [f"Will it reach {v}?", f"Equal balls merge. Can it make {v}?", f"Wait for the {v}",
            f"2 + 2 = 4... all the way to {v}?"]


def caption(r):
    return f"Will it make {2 ** r['mecanique']['K']} before the end? Guess first 👀"


def adjust(r, rng):
    """The melody advances at each merge (1 to 4 per second); pile hits make a discreet texture."""
    r["son"]["declencheurs"] = ["fusion"]
    r["son"]["ecart_melodie"] = 0.18          # ~5 notes/s: the melody stays recognizable (10 merges/s in the middle)
    r["son"]["niveau_prioritaire"] = 7        # from 128 on, each merge plays its note
