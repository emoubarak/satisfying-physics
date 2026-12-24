"""Format "metronomes": 16 to 49 metronomes on a board that rolls on two cans. They start at random (a chaos of
ticks), the board passes each one's motion to the others, and they end up beating together: one huge beat.
The "SYNC" gauge climbs until "IN SYNC".
Kuramoto model (mean field): dθi/dt = ωi + K(t) r sin(ψ − θi), where r e^{iψ} = mean of e^{iθj}.
Natural frequencies ωi = ω0 (1 + δi), δi Gaussian (drawn relative spread), zero-mean: the final beat keeps exactly
the chosen tempo. K(t) = mult · K98 · (t / tb)^p, where K98 is the coupling that gives r = 0.98 in the locked state
for THESE frequencies (solved by bisection, seed by seed), tb ~ 87 % of the video and p the ramp-up speed: a partial
sync that keeps growing (mult ~ 0.6: r stays below ~0.95). At tb (or as soon as the gauge passes 90 % shortly
before), the coupling is multiplied by 5 over 3 s: r passes 0.98 ("IN SYNC") ~2 s later, the board moves clearly,
the rods overlap, the beat becomes sharp. The final instant does not depend on the slow emergence of the sync
(critical slowing down, very variable from one seed to another) but on the fast runaway.
RK4 integration, 10 substeps per frame.

Rod: angle A sin θi; a tick when it reaches an end (θ = π/2 + kπ), instant interpolated within the substep.
Board: displacement −D · mean(sin θi) (it moves back when the rods lean together: the cause is visible).
Sound: ticks grouped within 15 ms (strength = share of the grouped metronomes), then at most one event every 45 ms
(small neighboring groups are absorbed by the biggest one): crackle at the start, a single beat at the end,
doubled by a held low note (marimba, tonic) as soon as half of the metronomes beat together.
"""
from __future__ import annotations

import bisect
import math

import numpy as np

from ..recording import Recording, Event
from .. import render as R
from ..style import PALETTES, hue

NAME_LABEL = "metronomes"
THRESHOLD = 30.0
HASHTAGS = ["#metronome", "#synchronization"]

GRIDS = [(4, 4), (4, 5), (5, 5), (5, 6), (6, 6), (6, 7), (7, 7)]   # (columns, rows)
SUB_STEP = 10
WINDOW_V = (0.945, 0.965)        # r passes 0.98 in this part of the video: full score (short ending)
GROUP = 0.015                    # ticks within 15 ms: a single event
SOUND_GAP = 0.045                 # at most one sound event every 45 ms (~22 per second)


def design_space(rng):
    cols, ranks = rng.choice(GRIDS)
    tick = rng.choice(["clic", "clic", "bois"])
    return {
        "colonnes": cols, "rangees": ranks,
        "dispersion": rng.choice([0.018, 0.025, 0.032, 0.04]),   # relative std dev of the natural frequencies
        "bpm": rng.choice([100, 108, 120, 132, 144, 160]),         # ticks per minute (one tick at each end)
        "montee": rng.choice([1.2, 1.6, 2.0]),                     # exponent p of the coupling ramp-up
        "mult": 0.6,                                               # K / K98 just before the runaway
        "cible": 0.955,                                            # r passes 0.98 at this video fraction (~3 s left)
        "verrou": 5.0,                                             # coupling multiplied over 3 s at the runaway
        "amplitude": rng.choice([26, 29, 32]),                     # degrees
        "deplacement": rng.choice([12, 16, 20]),                   # board displacement in px at r = 1
        "corps": rng.choice(["bois", "couleurs", "uni"]),
        "tic": tick,
        "note_base": rng.choice([76, 79]) if tick == "clic" else rng.choice([67, 72]),
    }


def _k98(dw, target=0.98):
    """Coupling for which the locked state has r = cible (target): r = mean sqrt(1 − (Δωi / (K r))²)."""
    a = float(np.max(np.abs(dw))) / target * 1.0001
    if a <= 0:
        return 1e-3

    def r_de(K):
        x = dw / (K * target)
        return float(np.mean(np.sqrt(np.clip(1 - x * x, 0, 1))))

    lo, hi = a, a * 60
    for _ in range(60):
        mid = (lo + hi) / 2
        if r_de(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def geometry(m):
    """Position (x, y of the foot), scale and note of each metronome; outline of the board. Row 0 = at the back
    (at the top, smaller: perspective), last row = in front."""
    cols, ranks = m["colonnes"], m["rangees"]
    Y_TOP_EDGE, Y_BOTTOM = 440.0, 1325.0
    larg = 680.0                                         # front row: board x 160-920 (platform buttons > 940)
    cell = larg / cols
    s = [0.8 + 0.2 * k / max(1, ranks - 1) for k in range(ranks)]
    h = min(0.78 * cell, (Y_BOTTOM - Y_TOP_EDGE) / (1.32 * s[0] + 1.38 * sum(s[1:])))
    step = min(1.9, (Y_BOTTOM - Y_TOP_EDGE - 1.32 * s[0] * h) / (h * sum(s[1:]))) if ranks > 1 else 1.38   # deep board
    ys = []
    y = Y_BOTTOM
    for k in range(ranks - 1, -1, -1):
        ys.append(y)
        if k > 0:
            y -= step * h * s[k]
    ys = ys[::-1]
    high = ys[0] - 1.32 * h * s[0]
    shift_by = (Y_TOP_EDGE - high) / 2                          # centers the block in the area
    ys = [y + shift_by for y in ys]
    from ..audio.melodies import pentatonic_scale
    g = pentatonic_scale(m["note_base"], 1)            # 6 notes over one octave: small range, no dissonance
    pos = []
    for k in range(ranks):
        for j in range(cols):
            x = 540 + (j - (cols - 1) / 2) * cell * s[k]
            pos.append((x, ys[k], h * s[k], g[(j + 2 * k) % len(g)], j, k))
    margin = min(0.35 * cell, 40.0)
    contact_board = {"y_fond": ys[0] - 0.55 * h * s[0], "y_devant": ys[-1] + 0.25 * h,
               "l_fond": (larg / 2 + margin) * (s[0] - 0.04), "l_devant": larg / 2 + margin, "ep": 26.0}
    return {"pos": pos, "h": h, "cell": cell, "planche": contact_board}


def simulate(recipe, seed, duration=None):
    m = recipe["mecanique"]
    fps = recipe.get("fps", 60)
    duration = duration or recipe["duree"]
    rng = np.random.default_rng(seed)
    geo = geometry(m)
    N = len(geo["pos"])
    w0 = math.pi * m["bpm"] / 60.0
    d = np.clip(rng.normal(0, m["dispersion"], N), -2.5 * m["dispersion"], 2.5 * m["dispersion"])
    d -= d.mean()
    w = w0 * (1 + d)
    th = rng.uniform(0, math.tau, N)
    K98 = _k98(w - w.mean())
    # K grows as a power of t up to mult · K98 at t_b (partial sync, never 0.98: r ~ 0.93 at most in the locked
    # state), then runs away (x verrou over 3 s): r passes 0.98 about 2 s later. The runaway starts at t_b, or a
    # bit earlier if the gauge already reaches 90 % (no "almost synced" plateau).
    t_b = (m["cible"] - 0.04) * duration
    t_b0 = t_b - 0.03 * duration
    p, mult, lock = m["montee"], m["mult"], m.get("verrou", 5.0)
    dt = 1.0 / (fps * SUB_STEP)

    def f(x, k):
        S, C = np.sin(x).mean(), np.cos(x).mean()
        return w + k * (S * np.cos(x) - C * np.sin(x))

    n_fr = int(round(duration * fps))
    TH = np.empty((n_fr, N), dtype=np.float32)
    rs = np.empty(n_fr)
    dxs = np.empty(n_fr)
    Ks = np.empty(n_fr)
    Z = np.empty((n_fr, N), dtype=np.float32)
    z = np.zeros(N)
    r_aff = np.empty(n_fr)
    ra = abs(np.exp(1j * th).mean())
    a_r = 1.0 / (fps * 0.5)
    a_z = 1.0 / (fps * 1.0)
    ticks = []                                             # (t, i, side)
    t = 0.0
    far_ts = None
    tv = ts = None                                        # r > 0.98; start of the runaway
    k_ts = 0.0

    def k_de(tt):
        if ts is None:
            return mult * K98 * (max(0.0, tt) / t_b) ** p
        u = min(1.0, max(0.0, (tt - ts) / 3.0))
        return k_ts * (1 + (lock - 1) * u * u * (3 - 2 * u))

    for fr in range(n_fr):
        for _ in range(SUB_STEP):
            ka, kb, kd = k_de(t), k_de(t + dt / 2), k_de(t + dt)
            k1 = f(th, ka)
            k2 = f(th + dt / 2 * k1, kb)
            k3 = f(th + dt / 2 * k2, kb)
            k4 = f(th + dt * k3, kd)
            fresh = th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            u0 = (th - math.pi / 2) / math.pi
            u1 = (fresh - math.pi / 2) / math.pi
            f0, f1 = np.floor(u0), np.floor(u1)
            for i in np.nonzero(f1 > f0)[0]:
                fr_ = (f1[i] - u0[i]) / max(1e-12, u1[i] - u0[i])
                ticks.append((t + fr_ * dt, int(i), 1 if int(f1[i]) % 2 == 0 else -1))
            th = fresh
            t += dt
            if tv is None and abs(np.exp(1j * th).mean()) >= 0.98:
                tv = t
        # frame fr shows the state at (fr + 1) / fps (the mix advances the sound by one frame)
        zc = np.exp(1j * th).mean()
        r = abs(zc)
        psi = math.atan2(zc.imag, zc.real)
        z += (np.cos(th - psi) - z) * a_z
        ra += (r - ra) * a_r
        r_aff[fr] = ra
        if ts is None and ((ra >= 0.9 and t >= t_b0) or t >= t_b):
            ts, k_ts = t, k_de(t)
            dev = np.angle(np.exp(1j * (th - psi)))
            far_ts = int(np.sum(np.abs(dev) > 0.6))     # stragglers at the moment of the runaway
        TH[fr] = np.mod(th, math.tau)
        Z[fr] = z
        rs[fr] = r
        Ks[fr] = k_de(t) / K98
        dxs[fr] = -m["deplacement"] * float(np.sin(th).mean())
    frames = [{"th": TH[i], "z": Z[i], "dx": float(dxs[i]), "r": float(r_aff[i]), "en_jeu": 0} for i in range(n_fr)]
    evts, beats = _events_of(ticks, geo, m, N)
    vt = tv
    if vt is not None:
        g = [m["note_base"] - 12, m["note_base"] - 5, m["note_base"], m["note_base"] + 4, m["note_base"] + 7]
        evts.append(Event(vt + 0.02, "victoire", 1.0, 0, 540, 900, {"notes": g}))
    evts.sort(key=lambda e: e.t)
    # measurements for score() and corriger() (which only receives a light recording: everything goes in meta)
    q = lambda fr_: float(r_aff[min(n_fr - 1, int(fr_ * n_fr))])
    i90 = int(np.argmax(r_aff >= 0.9)) if np.any(r_aff >= 0.9) else None
    iv = int(vt * fps) if vt is not None else None
    meta = {"victoire_t": vt, "seed": seed, "N": N, "K98": K98, "w0": w0,
            "frac_v": (vt / duration) if vt is not None else None,
            "r_debut": float(rs[: int(5 * fps)].mean()), "r25": q(0.25), "r50": q(0.5), "r75": q(0.75),
            "r_max": float(rs.max()),
            "t90": (i90 + 1) / fps if i90 is not None else None, "t_emballe": ts, "k_max": float(Ks.max()),
            "r_min_apres": float(rs[min(n_fr - 1, iv + fps):].min()) if iv is not None and iv + fps < n_fr else None,
            "battements": beats, "tics": len(ticks), "r85": q(0.85), "loin_emballe": far_ts,
            "chute": _fall(r_aff)}
    return Recording(fps, duration, frames, evts, meta)


def _fall(r_aff):
    """Largest drop of the gauge after it first reaches 60 % (a sync that comes undone is incoherent)."""
    i = int(np.argmax(r_aff >= 0.6)) if np.any(r_aff >= 0.6) else None
    if i is None:
        return 0.0
    high = np.maximum.accumulate(r_aff[i:])
    return float((high - r_aff[i:]).max())


def _events_of(ticks, geo, m, N):
    """Ticks -> sound events: groups of 15 ms, then a single event per 45 ms window (the biggest group absorbs
    its neighbors). Also returns the strong beats (t, share) for the drawing."""
    ticks.sort()
    groups = []                                          # [t, [indexes]]
    for (t, i, side) in ticks:
        if groups and t - groups[-1][0] < GROUP:
            groups[-1][1].append(i)
        else:
            groups.append([t, [i], side])
    order_of = sorted(range(len(groups)), key=lambda k: (-len(groups[k][1]), groups[k][0]))
    kept_times, kept = [], {}                             # sorted t, t -> [t, members, side]
    for k in order_of:
        t, mem, side = groups[k]
        j = bisect.bisect_left(kept_times, t)
        neighbours = [kept_times[x] for x in (j - 1, j) if 0 <= x < len(kept_times) and abs(kept_times[x] - t) < SOUND_GAP]
        if neighbours:
            close_to = min(neighbours, key=lambda v: abs(v - t))
            kept[close_to][1].extend(mem)
        else:
            bisect.insort(kept_times, t)
            kept[t] = [t, list(mem), side]
    pos = geo["pos"]
    base = m["note_base"]
    evts, beats = [], []
    for t in kept_times:
        _, mem, side = kept[t]
        share = min(1.0, len(mem) / N)
        x = float(np.mean([pos[i][0] for i in mem]))
        y = float(np.mean([pos[i][1] for i in mem]))
        note = base if share >= 0.4 else pos[mem[0]][3]
        force = min(1.0, 0.1 + 0.9 * math.sqrt(share))
        # floor of 0.4: the crackle stays audible without dominating the loudness (normalized over the whole video);
        # otherwise the limiter crushes the big beats of the ending (measured: ending 5 LU below the start with a
        # floor of 0.5 and a dry hit, 4 to 5 LU above with the held low note below)
        gain = 0.4 + 0.6 * share
        evts.append(Event(t, "battement", force, mem[0], x, y,
                              {"son": m["tic"], "note": int(note), "gain": round(gain, 3), "n": len(mem)}))
        if share >= 0.5:                                  # held low note under the big beats: the body of the sound
            evts.append(Event(t, "battement", min(1.0, share), mem[0], x, y,
                                  {"son": "marimba", "note": int(base - (24 if base >= 76 else 12)),
                                   "gain": round(0.5 * share, 3), "n": 0}))
        if share >= 0.35:
            beats.append((round(t, 4), round(share, 3)))
    return evts, beats


def score(enr, recipe):
    """50 at best: "IN SYNC" between 90 and 92 % of the video, chaos at the start, visible ramp-up (low r at
    mid-video, on its way at three quarters, 65 to 92 % just before the runaway), a sync that never comes undone, no
    "almost synced" plateau, and one or two stragglers when everything runs away ("the last one to sync")."""
    me = enr.meta
    if me["victoire_t"] is None:
        return round(-100 + 50 * me["r_max"], 2)
    f = me["frac_v"]
    s = 50.0
    a, b = WINDOW_V
    if f < a:
        s -= 400 * (a - f)                                # 0.85 -> -20
    elif f > b:
        s -= 600 * (f - b)                                # 0.95 -> -18 (too little final beat)
    if me["r_debut"] > 0.25:                              # chaos at the start: the gauge starts low
        s -= 80 * (me["r_debut"] - 0.25)
    if me["r50"] > 0.5:
        s -= 60 * (me["r50"] - 0.5)
    if me["r75"] < 0.4:
        s -= 50 * (0.4 - me["r75"])
    r85 = me.get("r85", 0.8)
    if r85 < 0.65:                                        # everything happens in the runaway: too abrupt
        s -= 60 * (0.65 - r85)
    if r85 > 0.94:
        s -= 100 * (r85 - 0.94)
    if me.get("chute", 0) > 0.12:                         # the sync comes undone: incoherent
        s -= 60 * (me["chute"] - 0.12)
    if me["t90"] is not None and me["victoire_t"] - me["t90"] > 7:
        s -= 2.5 * (me["victoire_t"] - me["t90"] - 7)
    if me["r_min_apres"] is not None and me["r_min_apres"] < 0.95:
        s -= 30
    if me.get("loin_emballe") in (1, 2, 3):              # one to three visible stragglers just before the sync
        s += 4
    # fine tie-break: at the center of the window, r ~ 0.8 just before the runaway (readable ramp-up to the end)
    s -= 100 * abs(f - sum(WINDOW_V) / 2) + 8 * abs(r85 - 0.8)
    return round(s, 2)


def correct(recipe, enrs):
    """Only receives light recordings: everything comes from meta."""
    m = recipe["mecanique"]
    med = lambda xs: sorted(xs)[len(xs) // 2]
    r85 = med([e.meta.get("r85", 0.0) for e in enrs])
    r50 = med([e.meta.get("r50", 0.0) for e in enrs])
    fv = med([e.meta["frac_v"] if e.meta.get("frac_v") is not None else 9.0 for e in enrs])
    notes = []
    if r85 < 0.65 or fv > 2:
        m["mult"] = round(min(0.85, m["mult"] * (1.12 if r85 > 0.45 else 1.25)), 3)
        notes.append(f"sync too late (r at 85 %: {r85:.2f}): coupling x{m['mult']}")
    elif r85 > 0.94 or fv < WINDOW_V[0] - 0.02:
        m["mult"] = round(m["mult"] * 0.88, 3)
        notes.append(f"sync too early (r at 85 %: {r85:.2f}): coupling x{m['mult']}")
    if r50 > 0.5:
        m["montee"] = round(min(3.2, m["montee"] + 0.4), 2)
        notes.append(f"already too synced at mid-video ({r50:.2f}): exponent {m['montee']}")
    return " ; ".join(notes) or "nothing"


# ------------------------------------------------------------------ drawing

WOOD = ["#4a2010", "#5c2a15", "#3b1a0d", "#542612"]      # dark mahogany: stands out from the board (light wood)


def _colours(rec):
    m, st = rec["mecanique"], rec["style"]
    pal = PALETTES[st["palette"]]
    obj = pal["objets"]
    N = m["colonnes"] * m["rangees"]
    if m["corps"] == "bois":
        body = [WOOD[(i * 7) % len(WOOD)] for i in range(N)]
        face = "#ecd7a8"
    elif m["corps"] == "uni":
        c0 = hue(st.get("teinte0", 0.0), s=0.75, v=0.95) if obj == "hue" else obj[0]
        body = [c0] * N
        face = "#1b1b22"
    else:
        cols = m["colonnes"]
        if obj == "hue":
            body = [hue(st.get("teinte0", 0.0) + st.get("etendue", 0.6) * (i % cols) / max(1, cols), s=0.75, v=0.95)
                     for i in range(N)]
        else:
            body = [obj[(i % cols + i // cols) % len(obj)] for i in range(N)]
        face = "#1b1b22"
    accent = pal["accent"] if pal["accent"] not in ("#ffffff",) else "#ffd23f"
    return {"corps": body, "face": face, "accent": accent}


def _mix_of(h1, h2, a):
    from ..style import hex_rgb
    r1, g1, b1 = hex_rgb(h1)
    r2, g2, b2 = hex_rgb(h2)
    return "#%02x%02x%02x" % tuple(int(255 * (u + (v - u) * a)) for u, v in ((r1, r2), (g1, g2), (b1, b2)))


def _sheet(c, geo, dx, flash):
    P = geo["planche"]
    yf, yd, lf, ld, ep = P["y_fond"], P["y_devant"], P["l_fond"], P["l_devant"], P["ep"]
    cx = 540 + dx
    # cans (seen end-on, lying under the board): they roll by dx/2 and rotate
    rc = 27
    for sx in (-0.62, 0.62):
        x = 540 + dx / 2 + sx * ld
        y = yd + ep + rc
        c.drawCircle(x, y + 6, rc * 1.05, R.paint_of("#000000", 0.25))
        c.drawCircle(x, y, rc, R.paint_of("#c9ccd3"))
        c.drawCircle(x, y, rc * 0.78, R.paint_of("#8d929c"))
        ang = (dx / 2) / rc
        p = R.paint_of("#e63946", 1.0, stroke=5)
        c.drawLine(x, y, x + rc * 0.78 * math.sin(ang), y - rc * 0.78 * math.cos(ang), p)
    # top (trapezoid in perspective) then front edge
    path = R.skia.Path()
    path.moveTo(cx - lf, yf)
    path.lineTo(cx + lf, yf)
    path.lineTo(cx + ld, yd)
    path.lineTo(cx - ld, yd)
    path.close()
    sh = R.skia.GradientShader.MakeLinear([(0, yf), (0, yd)], [R.colour("#6b4022").toColor(), R.colour("#9a6435").toColor()])
    c.drawPath(path, R.skia.Paint(AntiAlias=True, Shader=sh))
    c.drawRect(R.skia.Rect.MakeLTRB(cx - ld, yd, cx + ld, yd + ep), R.paint_of("#4e2d15"))
    c.drawLine(cx - ld, yd, cx + ld, yd, R.paint_of("#c58a52", 0.9, stroke=3))
    if flash > 0.02:
        c.drawPath(path, R.paint_of("#ffffff", 0.10 * flash))
        c.drawLine(cx - ld, yd, cx + ld, yd, R.paint_of("#ffffff", 0.6 * flash, stroke=4))


def _metronome_sim(c, x, yb, h, phi, body, face, rod, weight, burst, glow_fx, accent):
    wb, wt = 0.62 * h, 0.24 * h
    c.drawRect(R.skia.Rect.MakeLTRB(x - wb * 0.56, yb - 0.07 * h, x + wb * 0.56, yb), R.paint_of(_mix_of(body, "#000000", 0.35)))
    p = R.skia.Path()
    p.moveTo(x - wb / 2, yb - 0.07 * h)
    p.lineTo(x + wb / 2, yb - 0.07 * h)
    p.lineTo(x + wt / 2, yb - h)
    p.lineTo(x - wt / 2, yb - h)
    p.close()
    c.drawPath(p, R.paint_of(body))
    f = R.skia.Path()
    f.moveTo(x - 0.17 * h, yb - 0.14 * h)
    f.lineTo(x + 0.17 * h, yb - 0.14 * h)
    f.lineTo(x + 0.06 * h, yb - 0.9 * h)
    f.lineTo(x - 0.06 * h, yb - 0.9 * h)
    f.close()
    c.drawPath(f, R.paint_of(face, 0.9))
    px, py = x, yb - 0.2 * h
    L = 1.12 * h
    sx, sy = math.sin(phi), -math.cos(phi)
    tx, ty = px + L * sx, py + L * sy
    pt = R.paint_of(rod, 1.0, stroke=max(2.0, 0.04 * h))
    pt.setStrokeCap(R.skia.Paint.kRound_Cap)
    c.drawLine(px, py, tx, ty, pt)
    # sliding weight (small rectangle rotated with the rod): changes color when the metronome has joined the beat
    wx, wy = px + 0.66 * L * sx, py + 0.66 * L * sy
    if glow_fx > 0.05:
        R.halo(c, wx, wy, 0.12 * h, accent, round(min(1.0, glow_fx), 1))
    c.save()
    c.translate(wx, wy)
    c.rotate(math.degrees(phi))
    c.drawRRect(R.skia.RRect.MakeRectXY(R.skia.Rect.MakeXYWH(-0.1 * h, -0.065 * h, 0.2 * h, 0.13 * h), 0.03 * h, 0.03 * h),
                R.paint_of(weight))
    c.restore()
    c.drawCircle(px, py, max(2.0, 0.045 * h), R.paint_of(rod))
    if burst > 0.02:                                  # flash at the tip of the rod at each tick
        R.halo(c, tx, ty, 0.07 * h, "#ffffff", round(burst, 1))
        c.drawCircle(tx, ty, 0.05 * h * (1 + burst), R.paint_of("#ffffff", burst))


def draw_frame(c, state, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st = rec["mecanique"], rec["style"]
    t = ctx["t"]
    pal = PALETTES[st["palette"]]
    white = pal["texte"]
    black = "#000000" if white != "#1d1d1d" else "#ffffff"
    memo = ctx["memo"]
    if "geo" not in memo:
        memo["geo"] = geometry(m)
        memo["coul"] = _colours(rec)
        memo["bt"] = [b[0] for b in enr.meta["battements"]]
    geo, colours_of = memo["geo"], memo["coul"]
    dx = state["dx"]
    vt = enr.meta["victoire_t"]
    # board flash on the big beats (mostly after the sync)
    flash = 0.0
    bt = memo["bt"]
    j = bisect.bisect_right(bt, t) - 1
    if j >= 0:
        tb, share = enr.meta["battements"][j]
        flash = max(0.0, 1 - (t - tb) / 0.16) * max(0.0, (share - 0.5) * 2)
    _sheet(c, geo, dx, flash)
    A = math.radians(m["amplitude"])
    w0 = enr.meta["w0"]
    th, z = state["th"], state["z"]
    gate = min(1.0, max(0.0, (state["r"] - 0.3) / 0.3))     # before r ~ 0.3, nobody is "in the beat"
    acc = colours_of["accent"]
    rod = "#e9e9ee"
    for i, (x, yb, h, note, col, rank_i) in enumerate(geo["pos"]):
        a = float(th[i])
        phi = A * math.sin(a)
        since = (((a - math.pi / 2) % math.pi) / w0)         # seconds since the last end
        burst = max(0.0, 1 - since / 0.12)
        lock = min(1.0, max(0.0, (float(z[i]) - 0.86) / 0.11)) * gate
        lock = round(lock * 4) / 4                            # 5 levels: colors and halos are cached
        weight = _mix_of("#d9d9df", acc, lock)
        _metronome_sim(c, x + dx, yb, h, phi, colours_of["corps"][i], colours_of["face"], rod, weight, burst * 0.9, lock * 0.8, acc)
    R.hook(c, rec, y0=250)
    # sync gauge (below the board, above the caption area)
    y = 1462
    x0, x1 = 250, 830
    c.drawRRect(R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(x0, y - 9, x1, y + 9), 9, 9), R.paint_of(white, 0.14))
    end = vt is not None and t >= vt
    r = 1.0 if end else state["r"]
    hue_value = hue(0.0 + 0.33 * max(0.0, min(1.0, (r - 0.2) / 0.78)), s=0.8, v=1.0)
    if end:
        hue_value = acc
    c.drawRRect(R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(x0, y - 9, x0 + max(18, (x1 - x0) * r), y + 9), 9, 9),
                R.paint_of(hue_value))
    if end:
        a = min(1.0, (t - vt) / 0.25)
        e = 1 + 0.25 * max(0.0, 1 - (t - vt) / 0.35) + 0.04 * flash
        R.draw_text(c, "IN SYNC", 540, 1546, 74 * e, acc, black, alpha=a)
    else:
        R.draw_text(c, f"SYNC {int(round(100 * min(0.979, r)))}%", 540, 1536, 50, white, black)


def hooks(m, rng):
    """Written in-house (checked by recipe.accroche_libre)."""
    n = m["colonnes"] * m["rangees"]
    return [f"{n} metronomes start at random. Give them a minute",
            f"{n} metronomes, {n} different tempos. Not for long",
            f"Nobody touches them. {n} metronomes, one beat",
            f"{n} metronomes on a board that can roll. Watch the beat",
            f"They all start out of step. The board does the rest"]


def caption(r):
    if r.get("graine_recette", 0) % 2:
        return "Which one will be the last to join the beat? Guess before the end 👀"
    return "At what % do you think they lock in? Guess before the end 👀"


def normalise(r, fixed, rng):
    """No melody here: the sound comes from the ticks. A variant from another format keeps its mode and its
    melody through --fixe: remove them (otherwise #guessthesong and a missing melody)."""
    s = r["son"]
    if s.get("mode") != "metronome":
        s["mode"] = "metronome"
    for k in ("melodie", "teaser", "progression"):
        s.pop(k, None)


def adjust(r, rng):
    """The metronomes play their own ticks (instrument and notes in the event): no melody, no texture, no
    reveal; a discreet chord when they lock in."""
    s = r["son"]
    s["declencheurs"] = []
    s["texture"] = False
    s["revelation"] = False
    s["mode"] = "metronome"
    for k in ("melodie", "teaser", "progression"):
        s.pop(k, None)
    s["instrument"] = r["mecanique"]["tic"]
    s["instrument_final"] = rng.choice(["glass", "cloche", "marimba"])
    s["gains"] = {"battement": 1.0, "victoire": 0.45}
    # very short ticks: without enough reverb tail, AAC encoding exceeds -0.5 dBFS true peak
    # (measured on 10 recipes: one at -0.1 with 0.2); +0.15 keeps the drawn cosmetic variation
    s["reverb"] = round(min(0.45, s.get("reverb", 0.2) + 0.15), 2)
