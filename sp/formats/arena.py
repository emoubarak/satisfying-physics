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

from ..recording import Recording, Event
from ..physics import Ring, Ball, World
from .. import render as R
from ..style import PALETTES, hue

NAME_LABEL = "arena"
CX, CY = 540.0, 940.0
THRESHOLD = 30.0
HASHTAGS = ["#bouncingball", "#oddlysatisfying"]


def design_space(rng):
    rule = rng.choice(["chrono", "chrono", "double", "double", "collision", "fige"])
    return {
        "regle": rule,
        "R": rng.choice([340, 360, 375]),          # right edge + stroke + halo < x 930 (platform buttons)
        "ep": rng.choice([10, 14, 18]),
        "trou_deg": rng.choice([34, 40, 46, 54]),
        "omega": rng.choice([0.9, 1.2, 1.6]) * rng.choice([1, -1]),
        "T": rng.choice([3, 4, 5]),
        "r_balle": rng.choice([16, 20, 24]) if rule in ("chrono", "fige") else (rng.choice([10, 12, 14]) if rule == "double" else rng.choice([6, 7, 8])),
        "naissances": rng.choice([2, 2, 3]),          # double: balls spawned per escape
        "recharge": rng.choice([0.6, 0.9, 1.2]),      # collision: delay before a ball can spawn another one
        "p_naissance": 0.5,                            # collision: spawn probability per hit (director-tuned)
        "g": rng.choice([1000, 1300, 1600]),
        "vmin": 650, "vmax": 2800, "bruit": 0.03,
        "plafond": rng.choice([90, 120, 160]) if rule != "collision" else rng.choice([260, 320, 380]),
        "fin_avant": 4.0,                          # final burst 4 s before the end
    }


def _new_take(w, k, rng, m, t):
    a = rng.uniform(0, math.tau)
    # escalation: each new ball starts faster than the previous one (up to x1.7 at the end of the video), and the
    # speed floor rises with it: more bounces, more sounds, up to the finale
    p = min(1.0, t / max(1e-6, m.get("_duree", 65.0)))
    v = rng.uniform(600, 900) * (1 + 0.7 * p)
    w.vmin = m["vmin"] * (1 + 0.7 * p)
    b = Ball(k, CX + rng.uniform(-8, 8), CY + rng.uniform(-8, 8), v * math.cos(a), v * math.sin(a), m["r_balle"], team=k)
    b.born_flag = t
    w.balls.append(b)
    w.pin_energy(b)
    return b


def simulate(recipe, seed, duration=None):
    m = recipe["mecanique"]
    fps = recipe.get("fps", 60)
    duration = duration or recipe["duree"]
    rng = random.Random(seed)
    w = World(g=m["g"], vmin=m["vmin"], vmax=m["vmax"], noise_amp=m["bruit"], rng=rng, ball_collisions=True)
    m = dict(m, _duree=duration)
    rule = m["regle"]
    hole = 0.0 if rule == "collision" else math.radians(m["trou_deg"])
    w.rings.append(Ring(0, CX, CY, m["R"], m["ep"], rng.uniform(0, math.tau), m["omega"], hole))
    if rule == "collision":
        b = _new_take(w, 1, rng, m, 0.0)
        w.evts.append(Event(0.0, "apparition", 0.5, b.id, b.x, b.y))  # launch pop: the sound hooks from t=0, never a silent start
    t_end = duration - m.get("fin_avant", 4.0)
    n_final = None
    active_list = [_new_take(w, 0, rng, m, 0.0)]
    b = active_list[0]
    w.evts.append(Event(0.0, "apparition", 0.5, b.id, b.x, b.y))
    n_id = len(w.balls)
    reload = {}
    exits, frozen_balls = 0, 0
    frames = []
    bursts = False
    for f in range(int(round(duration * fps))):
        n_active = sum(1 for b in w.balls if b.alive_one and not b.frozen and b.exit_t < 0)
        w.substep = 16 if n_active <= 12 else (8 if n_active <= 60 else 4)
        dt = 1.0 / (fps * w.substep)
        for _ in range(w.substep):
            n0 = len(w.evts)
            w.step(dt)
            if rule == "collision" and not bursts:
                alive_list = sum(1 for x in w.balls if x.alive_one)
                for e in w.evts[n0:]:
                    if e.type != "contact" or alive_list >= m["plafond"]:
                        continue
                    a1, a2 = e.body, e.info.get("autre")
                    if w.t - reload.get(a1, -9) < m["recharge"] or w.t - reload.get(a2, -9) < m["recharge"]:
                        continue
                    if rng.random() > m.get("p_naissance", 1.0):
                        reload[a1] = reload[a2] = w.t
                        continue
                    reload[a1] = reload[a2] = w.t
                    nb = _new_take(w, n_id, rng, m, w.t)
                    nb.x, nb.y = e.x, e.y
                    reload[n_id] = w.t
                    w.evts.append(Event(w.t, "apparition", 0.5, n_id, e.x, e.y))
                    n_id += 1
                    alive_list += 1
            for b in w.balls:
                if not b.alive_one or b.frozen:
                    continue
                d = math.hypot(b.x - CX, b.y - CY)
                if b.exit_t < 0 and d > m["R"] + m["ep"] / 2 + 0.5 * b.r:
                    b.exit_t = w.t
                    exits += 1
                    w.evts.append(Event(w.t, "evasion", 0.9, b.id, b.x, b.y, {"n": exits}))
                    if rule == "double" and not bursts:
                        alive_list = sum(1 for x in w.balls if x.alive_one and x.exit_t < 0)
                        for _k in range(m.get("naissances", 2)):
                            if alive_list < m["plafond"]:
                                _new_take(w, n_id, rng, m, w.t)
                                w.evts.append(Event(w.t, "apparition", 0.5, n_id, CX, CY))
                                n_id += 1
                                alive_list += 1
                if b.exit_t >= 0 and b.y > 2150:
                    b.alive_one = False
        t = w.t
        # chrono rule: the ball in play freezes after T seconds, the next one is born
        if rule in ("chrono", "fige") and not bursts:
            stakes = [b for b in w.balls if b.alive_one and not b.frozen and b.exit_t < 0]
            for b in stakes:
                if t - b.born_flag >= m["T"]:
                    b.frozen = True
                    b.vx = b.vy = 0.0
                    frozen_balls += 1
                    w.evts.append(Event(t, "fige", 0.6, b.id, b.x, b.y, {"n": frozen_balls}))
            stakes = [b for b in w.balls if b.alive_one and not b.frozen and b.exit_t < 0]
            if not stakes and (t_end is None or t < t_end - 0.5):
                _new_take(w, n_id, rng, m, t)
                w.evts.append(Event(t, "apparition", 0.5, n_id, CX, CY))
                n_id += 1
        # final burst: the ring breaks, frozen balls take off again
        if not bursts and t >= t_end:
            bursts = True
            n_final = sum(1 for b in w.balls if b.alive_one and b.exit_t < 0)
            a = w.rings[0]
            a.break_times = t
            w.evts.append(Event(t + 0.05, "victoire", 1.0, 0, CX, CY, {"notes": [57, 64, 69, 72, 76, 81]}))
            if rule == "fige":             # no burst: the tally is shown, the last ball freezes
                for b in w.balls:
                    if b.alive_one and not b.frozen and b.exit_t < 0:
                        b.frozen = True
                        b.vx = b.vy = 0.0
            else:
                a.alive = False
                w.evts.append(Event(t, "casse", 1.0, 0, CX, CY, {"final": True}))
            for b in (w.balls if rule != "fige" else []):
                if b.alive_one and b.exit_t < 0:
                    b.frozen = False
                    dx, dy = b.x - CX, b.y - CY
                    d = math.hypot(dx, dy) or 1
                    v = rng.uniform(900, 1500)
                    b.vx, b.vy = dx / d * v, dy / d * v - 300
                    b.exit_t = t
            w.energy = "libre"
        frames.append({
            "b": [(b.x, b.y, b.r, b.team, b.frozen, round(max(0.0, m["T"] - (t - b.born_flag)), 2) if rule != "double" else 0.0,
                   b.exit_t >= 0) for b in w.balls if b.alive_one and -60 < b.y < 2000],
            "sorties": exits, "figees": frozen_balls,
            "en_jeu": sum(1 for b in w.balls if b.alive_one and b.exit_t < 0),
            "final": n_final,
        })
    evts = sorted(w.evts, key=lambda e: e.t)
    a = w.rings[0]
    meta = {"anneau": (a.R, a.ep, a.a0, a.omega, a.hole), "casse_t": a.break_times if a.break_times >= 0 else None,
            "sorties": exits, "figees": frozen_balls, "seed": seed, "t_fin": t_end,
            "max_en_jeu": max(fr["en_jeu"] for fr in frames), "victoire_t": a.break_times if a.break_times >= 0 else None,
            "n_final": n_final, "eclate": rule != "fige"}
    return Recording(fps, duration, frames, evts, meta)


def score(enr, recipe):
    m = recipe["mecanique"]
    rule = m["regle"]
    s = 0.0
    ev = [e for e in enr.events if e.type == "evasion" and e.t < enr.meta["t_fin"]]
    fg = [e for e in enr.events if e.type == "fige"]
    if rule in ("chrono", "fige"):
        tot = len(ev) + len(fg)
        if tot < 6:
            return -50
        ratio = len(ev) / tot
        s += 40 - 80 * abs(ratio - 0.45)
        # last-second escapes (less than 1 s before the freeze): the thrill
        born = {e.body: e.t for e in enr.events if e.type == "apparition"}
        born[0] = 0.0
        exact = sum(1 for e in ev if e.t - born.get(e.body, e.t) > m["T"] - 1.0)
        s += min(20, exact * 5)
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
        s += 40 - 120 * abs(p - (0.88 if rule == "collision" else 0.8))
        # real multiplication required: a peak under half the cap (5 balls after 60 s) is rejected
        if fr[pic]["en_jeu"] < 0.5 * m.get("plafond", 100):
            s -= 60
        # visible growth within the first 5 seconds
        if fr[int(5 * enr.fps)]["en_jeu"] >= 2:
            s += 8
    return round(s, 2)


def correct(recipe, enrs):
    m = recipe["mecanique"]
    if m["regle"] in ("chrono", "fige"):
        r = []
        for e in enrs:
            ev = sum(1 for x in e.events if x.type == "evasion")
            fg = sum(1 for x in e.events if x.type == "fige")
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

def _colour(rec, eq):
    st = rec["style"]
    pal = PALETTES[st["palette"]]
    if pal["objets"] == "hue" or st.get("balles_arcenciel", True):
        return hue(st.get("teinte0", 0) + eq * 0.137, s=0.8, v=1.0)
    return pal["objets"][eq % len(pal["objets"])]


def _ring(c, rec, enr, t):
    Rr, ep, a0, om, hole = enr.meta["anneau"]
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
            ang = g + hole / 2 + (math.tau - hole) * (k + rng.random()) / 70
            v = rng.uniform(300, 900)
            x = CX + Rr * math.cos(ang) + math.cos(ang) * v * dt
            y = CY + Rr * math.sin(ang) + math.sin(ang) * v * dt + 0.5 * 1600 * dt * dt
            hexa = hue(st.get("teinte0", 0.7) + k / 70 * st.get("etendue", 0.4))
            p = R.paint_of(hexa, max(0, 1 - dt / 2.0), stroke=ep * 0.8)
            p.setStrokeCap(R.skia.Paint.kRound_Cap)
            L = ep * 1.4
            rot = ang + math.pi / 2 + dt * 6
            c.drawLine(x - L * math.cos(rot), y - L * math.sin(rot), x + L * math.cos(rot), y + L * math.sin(rot), p)
        return
    g = a0 + om * t
    start_t = math.degrees(g + hole / 2)
    sweep = 360 - math.degrees(hole)
    rect = R.skia.Rect.MakeXYWH(CX - Rr, CY - Rr, 2 * Rr, 2 * Rr)
    h0 = st.get("teinte0", 0.7)
    cols = [R.colour(hue(h0 + st.get("etendue", 0.4) * k / 6)).toColor() for k in range(7)]
    # gradient along the arc: the canvas is rotated so the arc starts at 0° (the gradient follows the gap)
    sh = R.skia.GradientShader.MakeSweep(CX, CY, cols, None, R.skia.TileMode.kClamp, 0.0, max(1.0, sweep))
    c.save()
    c.rotate(start_t % 360, CX, CY)
    if st.get("lueur", True):
        pg = R.skia.Paint(AntiAlias=True, Shader=sh, Style=R.skia.Paint.kStroke_Style, StrokeWidth=ep * 3, Alphaf=0.22)
        pg.setStrokeCap(R.skia.Paint.kRound_Cap)
        c.drawArc(rect, 0, sweep, False, pg)
    p = R.skia.Paint(AntiAlias=True, Shader=sh, Style=R.skia.Paint.kStroke_Style, StrokeWidth=ep)
    p.setStrokeCap(R.skia.Paint.kRound_Cap)
    c.drawArc(rect, 0, sweep, False, p)
    c.restore()


def draw_frame(c, state, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st, txt = rec["mecanique"], rec["style"], rec["texte"]
    t = ctx["t"]
    pal = PALETTES[st["palette"]]
    white = pal["texte"]
    black = "#000000" if white != "#1d1d1d" else "#ffffff"
    # giant timer digit at the center (behind the balls), like the original format
    if m["regle"] in ("chrono", "fige"):
        stakes = [b for b in state["b"] if not b[4] and not b[6]]
        if stakes and (enr.meta["casse_t"] is None or t < enr.meta["casse_t"]):
            remaining = stakes[-1][5]
            R.draw_text(c, str(int(math.ceil(remaining)) if remaining > 0 else 0), CX, CY + 110, 300, white, None, alpha=0.22)
    else:
        n_aff = state["final"] if state.get("final") is not None else state["en_jeu"]
        R.draw_text(c, str(n_aff), CX, CY + 110, 300, white, None, alpha=0.18)
    _ring(c, rec, enr, t)
    for (x, y, r, eq, fig, remaining, out_path) in state["b"]:
        hexa = _colour(rec, eq)
        R.ball(c, x, y, r, hexa, glow_fx=not fig, shine=True, outline="#ffffff" if fig and st.get("contour_fige", True) else None)
    # hook
    R.hook(c, rec, y0=250)
    # counters (below the ring, outside the platform caption area)
    y = CY + m["R"] + 120
    if m["regle"] in ("chrono", "fige"):
        R.draw_text(c, f"ESCAPED {state['sorties']}", 330, y, 54, "#4dff88", black)
        R.draw_text(c, f"TRAPPED {state['figees']}", 750, y, 54, "#ff5c5c", black)
    else:
        n_aff = state["final"] if state.get("final") is not None else state["en_jeu"]
        R.draw_text(c, f"BALLS: {n_aff}", 540, y, 60, white, black)
    tc = enr.meta["casse_t"]
    if tc is not None and t >= tc + 0.3:
        a = min(1.0, (t - tc - 0.3) / 0.3)
        if m["regle"] == "chrono":
            end = "FREEDOM!"
        elif m["regle"] == "fige":
            end = f"{state['sorties']} OUT, {state['figees']} STUCK"
        else:
            end = f"{enr.meta['n_final']} BALLS!"
        end = txt.get("final") or end
        size_px = R.adjust(end, 960, 120)
        R.draw_text(c, end, 540, CY, size_px, pal["accent"], black, alpha=a)


def hooks(m, rng):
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


def caption(r):
    m = r["mecanique"]
    if m["regle"] in ("double", "collision"):
        return "Guess the final number before it ends 👀"
    return "More escaped or more trapped? Guess before the end 👀"


def family(r):
    """double and collision: density escalation; chrono and fige: tension by accumulation (frozen balls), one
    ball in play at a time, density does not rise by nature: judged like the "ordre" formats."""
    return "escalade" if r["mecanique"]["regle"] in ("double", "collision") else "ordre"


def normalise(r, fixed, rng):
    """A rule fixed by hand takes the ball size, cap and sound of ITS rule (not those of the rule drawn at the
    start), unless those are fixed too."""
    m = r["mecanique"]
    rule = m["regle"]
    flaws = {
        "mecanique.r_balle": [16, 20, 24] if rule in ("chrono", "fige") else ([10, 12, 14] if rule == "double" else [6, 7, 8]),
        "mecanique.plafond": [90, 120, 160] if rule != "collision" else [260, 320, 380],
    }
    for ax, vals in flaws.items():
        if ax not in fixed and r["mecanique"][ax.split(".")[1]] not in vals:
            r["mecanique"][ax.split(".")[1]] = rng.choice(vals)
    if rule in ("double", "collision"):
        if "son.declencheurs" not in fixed:
            r["son"]["declencheurs"] = ["rebond", "contact"]
        if "son.ecart_melodie" not in fixed:
            r["son"]["ecart_melodie"] = 0.11
    else:
        if "son.declencheurs" not in fixed:
            r["son"]["declencheurs"] = ["rebond"]
        if "son.ecart_melodie" not in fixed:
            r["son"].pop("ecart_melodie", None)


def adjust(r, rng):
    if r["mecanique"]["regle"] in ("double", "collision"):
        r["son"]["declencheurs"] = ["rebond", "contact"]
        r["son"]["ecart_melodie"] = 0.11
