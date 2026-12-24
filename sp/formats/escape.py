"""Escape format: one or several balls locked in rotating concentric rings, each with a gap. Getting out of a ring
makes it burst. Hook: "can the ball escape in 65 seconds?" with a visible countdown. The director picks the seed
whose last escape lands just before the end (or, for the "failure" variant, the ball that fails by one ring).

Mechanics (recette["mecanique"]):
  anneaux       number of rings (8-60)
  r_min, r_max  radii of the smallest and the largest (px)
  ep            stroke thickness (px)
  trou_deg      gap width (degrees); trou_var: variation from one ring to the next
  omega         base rotation speed (rad/s); sens: "alterne" | "meme"; omega_pente: + towards the outside
  spirale_deg   angular offset of the gap from one ring to the next (spiral)
  balles        number of balls (1 = solo; 2-4 = teams, "which color gets out first")
  r_balle       ball radius (px); grossit: px added at each bounce (0 = off)
  g             gravity; vmin/vmax; bruit (rad)
  chrono        duration announced in the hook (s); target: "juste" (succeeds at the end) | "echec" (just misses)
"""
from __future__ import annotations

import math
import random

from ..recording import Recording, Event
from ..physics import Ring, Ball, World, wrap
from .. import render as R
from ..style import object_colour, hue, colour_name, PALETTES

NAME_LABEL = "escape"
CX, CY = 540.0, 930.0


def design_space(rng: random.Random) -> dict:
    """Draw a random mechanic from the format's design space."""
    n = rng.choice([12, 16, 20, 24, 30, 36, 44])
    return {
        "anneaux": n,
        "r_min": rng.choice([70, 85, 100]),
        "r_max": rng.choice([430, 450, 470]),
        "ep": rng.choice([5, 7, 9]) if n > 24 else rng.choice([8, 10, 12]),
        "trou_deg": rng.choice([28, 34, 40, 48]),
        "trou_var": rng.choice([0, 0, 6]),
        "omega": rng.choice([0.6, 0.8, 1.0, 1.3]),
        "sens": rng.choice(["alterne", "meme"]),
        "omega_pente": rng.choice([0.0, 0.4, -0.3]),
        "spirale_deg": rng.choice([0, 7, 12, 18]),
        "balles": rng.choice([1, 1, 1, 2, 3]),
        "r_balle": rng.choice([14, 18, 22]),
        "grossit": rng.choice([0, 0, 0.08]),
        "g": rng.choice([1100, 1400, 1700]),
        "vmin": 700, "vmax": 3000, "bruit": 0.02,
        "trou_pente": rng.choice([0.3, 0.6, 0.9]), "boost": rng.choice([1.0, 1.02, 1.04]),
        "chrono": rng.choice([60, 65, 70]),
        "issue": rng.choice(["juste", "juste", "juste", "echec"]),
    }


def geometry(m):
    """Passable geometry: between two rings there must be room for the stroke + 2.3 ball radii (at least 6 px),
    otherwise the ball can never get out (thinner stroke first, then fewer rings if that is not enough)."""
    n = int(m["anneaux"])
    ep = float(m["ep"])
    gap = (m["r_max"] - m["r_min"]) / max(1, n - 1)
    if gap - ep < 2.3 * 6:
        ep = max(3.0, gap - 2.3 * 6)
    if gap - ep < 2.3 * 6:
        n = max(2, int((m["r_max"] - m["r_min"]) / (ep + 2.3 * 6)) + 1)
        gap = (m["r_max"] - m["r_min"]) / max(1, n - 1)
    return n, ep, gap


def adjust(r, rng):
    """Called by recette.tirer before the hooks: the recipe carries the real number of rings (the one drawn and
    announced); no teams with the "echec" outcome ("which color gets out?" would have no answer)."""
    m = r["mecanique"]
    m["anneaux"], m["ep"], _ = geometry(m)
    if m["balles"] > 1:
        m["issue"] = "juste"


def normalise(r, fixed, rng):
    """A ring count or thickness fixed by hand is brought back to something passable."""
    m = r["mecanique"]
    m["anneaux"], m["ep"], _ = geometry(m)


TEAMS = ["#ff2e88", "#00e5ff", "#ffe600", "#7cff4f", "#b14cff", "#ff8a00"]


def team_colour(rec, eq, n):
    """Team color: the palette's own if the n teams get all-different names there, otherwise a palette of
    distinct team colors (in "mono" every ball was called WHITE)."""
    pal = rec["style"]["palette"]
    cols = [object_colour(pal, k, n) for k in range(n)]
    if len({colour_name(c) for c in cols}) == n:
        return cols[eq]
    return TEAMS[eq % len(TEAMS)]


def validate(r):
    """Combinations rejected even when fixed by hand."""
    m = r["mecanique"]
    if m["balles"] > 1 and m.get("issue") == "echec":
        raise ValueError("evasion: teams + outcome 'echec' would leave 'which color gets out?' without an answer")


def build(m, seed):
    rng = random.Random(seed)
    w = World(g=m["g"], vmin=m["vmin"], vmax=m["vmax"], noise_amp=m.get("bruit", 0.02), rng=rng,
              ball_collisions=m["balles"] > 1)
    n, ep, gap = geometry(m)
    phase0 = rng.uniform(0, math.tau)
    for i in range(n):
        f = i / max(1, n - 1)
        Rr = m["r_min"] + (m["r_max"] - m["r_min"]) * f
        # all speeds differ: the gaps almost never realign (no burst of crossings)
        om = m["omega"] * (1 + m.get("omega_pente", 0) * f) * (1 + 0.11 * ((i * 7) % 5) / 4)
        if m["sens"] == "alterne" and i % 2:
            om = -om
        # escalation: outer rings (larger, slower to reach) get a wider gap
        hole = math.radians(m["trou_deg"] * (1 + m.get("trou_pente", 0.5) * f) + rng.uniform(-1, 1) * m.get("trou_var", 0))
        # the gap must let the ball through (chord > diameter + margin)
        hole = max(hole, 2 * math.asin(min(0.99, (min(m["r_balle"], 14) * 1.6 + ep) / Rr)))
        # gaps spread at the golden angle (never aligned at the start), plus an optional spiral offset
        a0 = phase0 + 2.399963 * i + math.radians(m.get("spirale_deg", 0)) * i + rng.uniform(-0.15, 0.15)
        w.rings.append(Ring(i, CX, CY, Rr, ep, a0, om, hole, hue_value=i))
    # the ball must fit between two rings: radius bounded by the spacing (otherwise it never really gets out)
    m["r_balle_eff"] = rb = max(5.0, min(m["r_balle"], (gap - ep) / 2.3))
    m["r_balle_max"] = (gap - ep) / 2.2          # a growing ball must always fit between two rings
    for k in range(m["balles"]):
        ang = rng.uniform(0, math.tau)
        rr = rng.uniform(0, max(1.0, m["r_min"] - 3 * m["r_balle"]) * 0.6)
        v = rng.uniform(500, 800)
        va = rng.uniform(0, math.tau)
        b = Ball(k, CX + rr * math.cos(ang), CY + rr * math.sin(ang), v * math.cos(va), v * math.sin(va), rb, team=k)
        w.balls.append(b)
        w.pin_energy(b)
    return w


def simulate(recipe, seed, duration=None):
    m = recipe["mecanique"]
    fps = recipe.get("fps", 60)
    duration = duration or recipe["duree"]
    w = build(m, seed)
    under = w.substep
    dt = 1.0 / (fps * under)
    frames, exits = [], {}
    victory_t = None
    winner = None
    timer = m.get("chrono", duration)
    n_frames = int(round(duration * fps))
    for f in range(n_frames):
        if victory_t is None and w.t >= timer:      # timer elapsed: the ball freezes, nothing breaks anymore
            frames.append(dict(frames[-1]))
            continue
        for _ in range(under):
            n0 = len(w.evts)
            w.step(dt)
            # growth at each bounce
            if m.get("grossit"):
                for e in w.evts[n0:]:
                    if e.type == "rebond":
                        b = w.balls[e.body]
                        b.r = min(b.r + m["grossit"], m["r_balle_max"])
            # escapes: a ball fully crosses the outer edge of a living ring
            for b in w.balls:
                if not b.alive_one or b.free:
                    continue
                d = math.hypot(b.x - CX, b.y - CY)
                for a in w.rings:
                    # exit: the ball center has crossed the ring band (by at least half a radius)
                    if a.alive and d > a.R + a.ep / 2 + 0.5 * b.r:
                        a.alive = False
                        a.break_times = w.t
                        leftover = sum(1 for x in w.rings if x.alive)
                        if leftover == 0 and winner is None:
                            winner = b.team
                        w.evts.append(Event(w.t, "casse", 0.9, b.id, b.x, b.y,
                                                {"anneau": a.id, "restant": leftover, "equipe": b.team}))
                        exits.setdefault(b.team, 0)
                        exits[b.team] += 1
                        # escalation: the ball speeds up a little at each ring crossed (rising rhythm)
                        if m.get("boost", 1.0) != 1.0:
                            b.vx *= m["boost"]
                            b.vy *= m["boost"]
                            w.vmin *= m["boost"] ** 0.5
                            w.pin_energy(b)
                if all(not a.alive or d - b.r > a.R for a in w.rings) and not any(a.alive for a in w.rings):
                    b.free = True
            if victory_t is None and w.rings and not any(a.alive for a in w.rings):
                victory_t = w.t
                winner = winner if winner is not None else 0
                w.evts.append(Event(w.t, "victoire", 1.0, winner, CX, CY, {"notes": [60, 64, 67, 72, 76, 79]}))
                # after the victory the balls fall freely and bounce on the screen edges
                w.screen_walls = True
        frames.append({
            "b": [(b.x, b.y, b.r, b.team, b.alive_one) for b in w.balls],
            "vivants": sum(1 for a in w.rings if a.alive),
        })
    evts = sorted(w.evts, key=lambda e: e.t)
    breaks = {e.info["anneau"]: e.t for e in evts if e.type == "casse"}
    meta = {
        "anneaux": [(a.R, a.ep, a.a0, a.omega, a.hole) for a in w.rings],
        "casses": breaks, "victoire_t": victory_t, "sorties": exits, "gagnant": winner,
        "rebonds": sum(1 for e in evts if e.type == "rebond"), "seed": seed,
    }
    return Recording(fps, duration, frames, evts, meta)


def score(enr, recipe):
    """Drama: the last escape lands in the target window, rings fall at an accelerating pace (escalation),
    no long stretch without a break (boredom), some near-escapes (ball grazing an edge)."""
    m = recipe["mecanique"]
    timer = m.get("chrono", enr.duration)
    vt = enr.meta["victoire_t"]
    breaks = sorted(enr.meta["casses"].values())
    n = len(enr.meta["anneaux"])
    s = 0.0
    if m.get("issue") == "echec":
        leftover = n - len(breaks)
        s += 50 if leftover == 1 else (30 if leftover == 2 else -30)
        if vt is not None:
            s -= 60
    else:
        if vt is None:
            return -100 + len(breaks)
        target = timer - 2.0                  # succeeds 0.5 to 3.5 s before the timer ends
        s += 50 - 12 * abs(vt - target)
        if vt > timer:
            s -= 50
    # no gap longer than 9 s without a break (retention)
    pts = [0.0] + breaks + [min(enr.duration, timer)]
    longest = max(b - a for a, b in zip(pts, pts[1:]))
    s -= max(0.0, longest - 9.0) * 3
    # escalation: second half denser in breaks than the first
    if breaks:
        mi = timer / 2
        a = sum(1 for c in breaks if c < mi)
        b = sum(1 for c in breaks if c >= mi)
        s += 4 * (b - a) / max(1, len(breaks)) * 5
    # first ring broken early (hook): before 3 s
    if breaks and breaks[0] < 3.0:
        s += 8
    # near-escapes: hits on the edges of the gap
    edges = sum(1 for e in enr.events if e.type == "rebond" and e.info.get("bord"))
    s += min(10, edges * 0.5)
    return round(s, 2)


# ------------------------------------------------------------------ drawing

def _particles(c, a_R, a_ep, a0, omega, hole, tc, t, hexa, seed):
    """Shards of a broken ring, computed analytically from the break instant (renderable at any frame)."""
    dt = t - tc
    if dt < 0 or dt > 1.6:
        return
    rng = random.Random(seed)
    g = a0 + omega * tc
    n = 26
    for k in range(n):
        ang = g + hole / 2 + (math.tau - hole) * (k + rng.random()) / n
        v = rng.uniform(250, 650)
        x0 = CX + a_R * math.cos(ang)
        y0 = CY + a_R * math.sin(ang)
        vx = math.cos(ang) * v + rng.uniform(-80, 80)
        vy = math.sin(ang) * v + rng.uniform(-80, 80) - 150
        x = x0 + vx * dt
        y = y0 + vy * dt + 0.5 * 1800 * dt * dt
        al = max(0.0, 1 - dt / 1.6)
        L = a_ep * 1.6
        rot = ang + math.pi / 2 + dt * rng.uniform(-8, 8)
        p = R.paint_of(hexa, al, stroke=a_ep * 0.8)
        p.setStrokeCap(R.skia.Paint.kRound_Cap)
        c.drawLine(x - L * math.cos(rot), y - L * math.sin(rot), x + L * math.cos(rot), y + L * math.sin(rot), p)


def ring_colour(recipe, i, n):
    st = recipe["style"]
    mode = st.get("anneaux", "degrade")
    if mode == "degrade" or PALETTES[st["palette"]]["objets"] == "hue":
        return hue(st.get("teinte0", 0.0) + i / max(1, n) * st.get("etendue", 0.85), s=0.75, v=1.0)
    return object_colour(st["palette"], i)


def draw_frame(c, state, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    st, m = rec["style"], rec["mecanique"]
    t = ctx["t"]
    pal = PALETTES[st["palette"]]
    rings = enr.meta["anneaux"]
    breaks = enr.meta["casses"]
    n = len(rings)
    # living rings
    for i, (Rr, ep, a0, om, hole) in enumerate(rings):
        tc = breaks.get(i)
        hexa = ring_colour(rec, i, n)
        if tc is not None and tc <= t:
            _particles(c, Rr, ep, a0, om, hole, tc, t, hexa, seed=i * 7919 + enr.meta["seed"])
            continue
        g = a0 + om * t
        start_t = math.degrees(g + hole / 2)
        sweep = 360 - math.degrees(hole)
        rect = R.skia.Rect.MakeXYWH(CX - Rr, CY - Rr, 2 * Rr, 2 * Rr)
        if st.get("lueur", True):
            pg = R.paint_of(hexa, 0.18, stroke=ep * 3.2)
            pg.setStrokeCap(R.skia.Paint.kRound_Cap)
            c.drawArc(rect, start_t, sweep, False, pg)
        p = R.paint_of(hexa, 1.0, stroke=ep)
        p.setStrokeCap(R.skia.Paint.kRound_Cap)
        c.drawArc(rect, start_t, sweep, False, p)
    # balls + trails (past positions read from the recording)
    i = ctx["i"]
    k_tr = st.get("trainee", 10)
    for j, (x, y, r, eq, alive_i) in enumerate(state["b"]):
        if not alive_i:
            continue
        hexa = team_colour(rec, eq, m["balles"]) if m["balles"] > 1 else st.get("balle", "#ffffff")
        r = max(r, st.get("r_affiche_min", 9.0))   # many rings = tiny physical ball: it is drawn at a readable size
        if k_tr:
            pts = [(enr.frames[f]["b"][j][0], enr.frames[f]["b"][j][1]) for f in range(max(0, i - k_tr), i)]
            R.trail_len(c, pts, r, hexa, alpha=0.45)
        R.ball(c, x, y, r, hexa, glow_fx=True)
    _hud(c, state, ctx)


def _hud(c, state, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    st, m, txt = rec["style"], rec["mecanique"], rec["texte"]
    t = ctx["t"]
    pal = PALETTES[st["palette"]]
    white, black = pal["texte"], ("#000000" if pal["texte"] != "#1d1d1d" else "#ffffff")
    # hook: always visible (2 lines max), centered at the top of the safe area
    R.hook(c, rec, y0=250)
    vt = enr.meta["victoire_t"]
    timer = m.get("chrono", enr.duration)
    y_info = 1560
    if txt.get("compteur", "chrono") == "chrono":
        remaining = max(0.0, timer - t) if (vt is None or t < vt) else max(0.0, timer - vt)
        s = f"{int(remaining) // 60:01d}:{int(remaining) % 60:02d}.{int((remaining % 1) * 10)}"
        col = pal["accent"] if remaining > 10 else "#ff3b3b"
        R.draw_text(c, s, 540, y_info, 92, col if (vt is None or t < vt) else "#4dff88", black)
    else:
        R.draw_text(c, f"{state['vivants']} rings left", 540, y_info, 70, white, black)
    # victory / failure
    if vt is not None and t >= vt:
        a = min(1.0, (t - vt) / 0.25)
        end = txt.get("victoire", "ESCAPED!")
        colours_of = "#4dff88"
        if m["balles"] > 1 and enr.meta.get("gagnant") is not None:
            colours_of = team_colour(rec, enr.meta["gagnant"], m["balles"])
            end = f"{colour_name(colours_of)} WINS!"
        R.draw_text(c, end, 540, 1420, R.adjust(end, 960, 110) * (0.85 + 0.15 * a), colours_of, black, alpha=a)
    elif t >= timer and vt is None:
        a = min(1.0, (t - timer) / 0.25)
        R.draw_text(c, txt.get("echec", "SO CLOSE..."), 540, 1420, 104, "#ff3b3b", black, alpha=a)


def hooks(m, rng):
    ch = m.get("chrono", 65)
    if m["balles"] > 1:
        return [f"Which color escapes first?", f"Pick a color before it's too late", f"Which ball breaks out first?"]
    return [f"Can the ball escape in {ch} seconds?", f"{m['anneaux']} rings. {ch} seconds. Can it escape?",
            f"Will it escape before the timer ends?", f"Can it break all {m['anneaux']} rings in {ch}s?"]


THRESHOLD = 35.0
HASHTAGS = ["#bouncingball", "#oddlysatisfying"]


def correct(recipe, enrs):
    """No seed finished at the right time: make the escape easier or harder (gap width)."""
    m = recipe["mecanique"]
    target = m.get("chrono", recipe["duree"]) - 2.0
    tps = sorted((e.meta["victoire_t"] if e.meta["victoire_t"] is not None else 1e9) for e in enrs)
    med = tps[len(tps) // 2]
    share = sorted(len(e.meta["casses"]) / max(1, len(e.meta["anneaux"])) for e in enrs)[len(enrs) // 2]
    if m.get("issue") == "echec":
        # target is "missed by one ring": the median must approach 90 % of the rings without many succeeding
        success = sum(1 for t in tps if t < 1e9) / len(tps)
        if success > 0.3:
            m["trou_deg"] = max(14, m["trou_deg"] - 2)
            return f"{success:.0%} of seeds succeed while a failure is targeted: opening {m['trou_deg']}°"
        if share < 0.8:
            m["trou_deg"] += 3 if share < 0.65 else 1.5
            return f"too hard (median {share:.0%} of rings): opening {m['trou_deg']}°"
        return "nothing to change (relying on the seeds)"
    if med > target + 2:
        m["trou_deg"] = min(90, m["trou_deg"] + (8 if share < 0.6 else 3))
        return f"too slow (median {share:.0%} of rings, median victory {med if med < 1e9 else 'never'}): opening {m['trou_deg']}°"
    if med < target - 8:
        m["trou_deg"] = max(14, m["trou_deg"] - 3)
        return f"too fast (median victory {med:.0f} s): opening {m['trou_deg']}°"
    return "nothing to change"


def caption(r):
    m = r["mecanique"]
    if m["balles"] > 1:
        return "Which color makes it out first? Pick one before you watch 👀"
    return f"{m['anneaux']} rings, {m.get('chrono', 65)} seconds. Did it make it? 👀"
