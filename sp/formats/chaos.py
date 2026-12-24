"""Format "chaos": N double pendulums (150 to 1000) released from the same point, a billionth of a degree apart.

Physics: exact double pendulum equations (two point masses, rigid massless rods), integrated with numpy,
vectorized over all pendulums, Runge-Kutta 4 at 360 steps per physical second (energy conserved to better than
1e-4, measured and stored in `meta["derive_energie"]`). Pendulum k starts at (theta1 + dk, theta2 + dk).

The offsets dk go down to 1e-30 degree: far below what a 64-bit float can represent (an angle of 2 rad + 1e-16 rad
= 2 rad). Hence the tangent method (Benettin): a base pendulum and a companion offset by 1e-8, renormalized at
every step, give the exact (first order) growth of an infinitesimal offset. While its offset is below 1e-6, a
pendulum follows the base (linear offset, invisible: under a thousandth of a pixel); as soon as dk x growth reaches
1e-6, it is released at base + dk x tangent and integrated on its own, exactly. Trajectories are bit-for-bit
identical whatever the array size (checked): a pass with two pendulums (base + companion) measures the growth, then
the dk are chosen so that the pendulums break away one after the other, from the first (d0 = the offset announced by
the hook) to the last, over the whole video: first a single thick pendulum (rainbow cable), then the colors break
away one by one in a fan (around 27%), then the full firework ("ALL 500 BROKE AWAY", around 86%).

Finale: rewind. The recorded states are replayed backwards (never re-integrated backwards: chaos would amplify the
1e-16 rounding error to a visible size within 25 s), fast in the chaos, slower when the colors rejoin the cable,
then the pendulum climbs back to its starting point and stops: "BACK TO THE START" + chord (victoire_t at D - 2 s),
burst of particles until the end.

Playback speed: physical time per second of video, set per seed so that the first break-away happens at 27%
(v1 = s_casse / t_casse), slightly faster afterwards (acceleration 1 to 1.2); the director keeps the seeds with the
most natural speed (0.8 to 1.05 times the real time of a 2 m pendulum).

Sound: the cable (all pendulums still together) plays a single sustained note (bell or glass) each time the upper
arm passes the lower vertical; each detached pendulum plays the note of its color (pentatonic, 10 notes, from low
for the first one detached to high for the last) at the same passage: a few notes at the break, a rain of notes in
the chaos (at most ~18 per second, "texture"), the same rain one octave higher during the rewind, final chord.
Each note lights up the "gate" (bottom of the upper arm's circle) in its color.

Visuals: thick rainbow cable (one layer per color still attached, the next one to leave on the outside), detached
pendulums in thin strokes, additive masses and trails (the firework lights up where they cross), glow in the color
that is breaking away right now (without it: color index 13, target 20), "BROKE AWAY n/N" counter and a bar that
lights up color by color, "REWIND" with arrows, "BACK TO THE START" and a burst of particles. Dark, saturated
palettes only (pastel, mono and cream are replaced: dull image or invisible trails).
"""
from __future__ import annotations

import bisect
import math
import random

import numpy as np

from ..recording import Recording, Event
from .. import render as R
from ..style import PALETTES, hue

NAME_LABEL = "chaos"
THRESHOLD = 30.0
HASHTAGS = ["#doublependulum", "#chaostheory"]

G = 9.81
L_TOT = 2.0                    # total length of both arms (m): real time of a 2 m pendulum at speed 1
PIVOT = (495.0, 905.0)         # pivot on screen (x 95-895 for the reach: away from the button column at x > 930)
R_PX = 400.0                   # reach (L1 + L2) on screen
SEP_PX = 10.0                  # a pendulum is "detached" when its tip is 10 px away from the cable tip
EPS0 = 1e-8                    # companion offset (tangent method)
EPS_SW = 1e-6                  # offset (state norm) above which a pendulum is integrated on its own
DT = 1.0 / 360                 # RK4 step (physical s)
GRID_STEP = 3                 # one state stored every 3 steps (1/120 physical s)
END = 2.0                      # seconds between the return to the start (victory) and the end of the video
REWIND = 4.4                # duration of the rewind (video s)
CHAOS_TOTAL = 2.4              # seconds of full chaos ("ALL N BROKE AWAY") before the rewind
T_BREAK = 0.27                 # first break-away at 27% of the video
BIN_COUNT = 36                   # color bins (gradient; one stroke per bin)
NOTE_COUNT = 10                   # notes of the scale (color bands)
IDEAL_V = 0.92                 # target playback speed (physical time / video time)

# starts (angles in degrees, masses, relative lengths) and possible announced offset (degrees), calibrated so that the
# first break-away happens around 16 physical s (speed ~0.9 for a break-away at 27% of the video)
PRESETS = {
    # name: start angles (degrees), masses, relative lengths, announced offset (degrees); v1 = playback speed
    # (median measured over 10 seeds for a first break-away at 27% of a 66 s video)
    "haut":     {"th": (120.0, 120.0), "m": (1.0, 1.0), "L": (1.0, 1.0), "delta": 1e-9},    # v1 0,98
    "eleve":    {"th": (150.0, 150.0), "m": (1.0, 1.0), "L": (1.0, 1.0), "delta": 1e-9},    # v1 0,96
    "equerre":  {"th": (90.0, 90.0), "m": (1.0, 1.0), "L": (1.0, 1.0), "delta": 1e-3},      # v1 0,93
    "lourd":    {"th": (120.0, 120.0), "m": (2.0, 1.0), "L": (1.0, 1.0), "delta": 1e-6},    # v1 0,81
    "fouet":    {"th": (110.0, 60.0), "m": (1.0, 1.0), "L": (1.0, 1.0), "delta": 1e-6},     # v1 1,02
    "cent":     {"th": (100.0, 100.0), "m": (1.0, 1.0), "L": (1.0, 1.0), "delta": 1e-6},    # v1 0,88
    "court":    {"th": (120.0, 120.0), "m": (1.0, 1.0), "L": (0.7, 1.3), "delta": 1e-9},    # v1 0,80
    "leger":    {"th": (120.0, 120.0), "m": (1.0, 2.0), "L": (1.0, 1.0), "delta": 1e-12},   # v1 0,95
    "biais":    {"th": (135.0, 90.0), "m": (1.0, 1.0), "L": (1.0, 1.0), "delta": 1e-9},     # v1 1,02
    "renverse": {"th": (90.0, 180.0), "m": (1.0, 1.0), "L": (1.0, 1.0), "delta": 1e-9},     # v1 1,01
}
NS = [150, 250, 400, 500, 700, 1000]
WORDS = {3: "a thousandth", 6: "a millionth", 9: "a billionth", 12: "a trillionth"}


# ------------------------------------------------------------------ physics

def _params(m):
    """(m1, m2, L1, L2) in SI units, L1 + L2 = 2 m."""
    m1, m2 = m["m"]
    l1, l2 = m["L"]
    k = L_TOT / (l1 + l2)
    return float(m1), float(m2), l1 * k, l2 * k


def _deriv(S, P):
    """S: (4, n) = theta1, theta2, omega1, omega2 (angles from the lower vertical). Double pendulum (Lagrange)."""
    m1, m2, L1, L2 = P
    t1, t2, w1, w2 = S
    d = t1 - t2
    sd = np.sin(d)
    cd = np.cos(d)
    den = 2 * m1 + m2 - m2 * np.cos(2 * d)
    a1 = (-G * (2 * m1 + m2) * np.sin(t1) - m2 * G * np.sin(t1 - 2 * t2)
          - 2 * sd * m2 * (w2 * w2 * L2 + w1 * w1 * L1 * cd)) / (L1 * den)
    a2 = (2 * sd * (w1 * w1 * L1 * (m1 + m2) + G * (m1 + m2) * np.cos(t1) + w2 * w2 * L2 * m2 * cd)) / (L2 * den)
    return np.stack((w1, w2, a1, a2))


def _rk4(S, P, dt=DT):
    k1 = _deriv(S, P)
    k2 = _deriv(S + (dt / 2) * k1, P)
    k3 = _deriv(S + (dt / 2) * k2, P)
    k4 = _deriv(S + dt * k3, P)
    return S + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def energy(S, P):
    m1, m2, L1, L2 = P
    t1, t2, w1, w2 = S
    V = -(m1 + m2) * G * L1 * np.cos(t1) - m2 * G * L2 * np.cos(t2)
    T = 0.5 * m1 * L1 ** 2 * w1 ** 2 + 0.5 * m2 * (L1 ** 2 * w1 ** 2 + L2 ** 2 * w2 ** 2 + 2 * L1 * L2 * w1 * w2 * np.cos(t1 - t2))
    return T + V


def _scale(P):
    """Weights of the state norm: angular velocities divided by the natural frequency (added to the angles)."""
    return np.array([1.0, 1.0, 1.0 / math.sqrt(G / (P[2] + P[3]) * 2), 1.0 / math.sqrt(G / (P[2] + P[3]) * 2)])[:, None]


def _tip_px(P, t1, t2, dt1, dt2):
    """Tip offset (px) for a small angle offset (dtheta1, dtheta2)."""
    m1, m2, L1, L2 = P
    k = R_PX / (L1 + L2)
    dx = L1 * np.cos(t1) * dt1 + L2 * np.cos(t2) * dt2
    dy = -L1 * np.sin(t1) * dt1 - L2 * np.sin(t2) * dt2
    return k * np.hypot(dx, dy)


def _start(m, rng):
    """Start angles (rad) of the base: angles of the chosen start, ±3° drawn by the seed, side (mirror)."""
    th1, th2 = m["th"]
    j = m.get("jitter", 3.0)
    c = m.get("cote", 1)
    return c * math.radians(th1 + rng.uniform(-j, j)), c * math.radians(th2 + rng.uniform(-j, j))


def tangent(P, th1, th2, ln_threshold=None, end_of=None, s_max=40.0):
    """Base + companion (Benettin method), on the grid (1/120 physical s):
    - ls: ln of the offset (state norm) of a pendulum started at delta = 1 rad, first order;
    - lt: ln of the offset of its tip on screen (px), instantaneous.
    ln_seuil: the first break-away (tip at SEP_PX for d0) happens when max(lt) reaches ln_seuil: s_casse;
    integration then continues until fin_de(s_casse). No break-away before s_max: s_casse = None."""
    S = np.zeros((4, 2))
    S[0, :] = th1
    S[1, :] = th2
    e = np.array([1.0, 1.0, 0.0, 0.0])
    W = _scale(P)[:, 0]
    S[:, 1] += EPS0 * e / np.linalg.norm(e * W)
    # initial offset delta(1,1,0,0): norm delta*sqrt(2); ls tracks the growth per unit of delta
    logscale = math.log(math.sqrt(2.0))
    ls, lt = [], []
    n = 0
    s_break, s_fin, lmax = None, s_max, -1e300
    while n * DT < s_fin + 1e-9:
        if n % GRID_STEP == 0:
            d = S[:, 1] - S[:, 0]
            tip = _tip_px(P, S[0, 0], S[1, 0], d[0], d[1]) / EPS0
            ls.append(logscale)
            lt.append(logscale + math.log(max(tip, 1e-300)))
            lmax = max(lmax, lt[-1])
            if s_break is None and ln_threshold is not None and lmax >= ln_threshold:
                s_break = n * DT
                if end_of is not None:
                    s_fin = max(s_break, end_of(s_break))
        S = _rk4(S, P)
        d = S[:, 1] - S[:, 0]
        nd = float(np.linalg.norm(d * W))
        logscale += math.log(nd / EPS0)
        S[:, 1] = S[:, 0] + d * (EPS0 / nd)
        n += 1
    return np.array(ls), np.array(lt), s_break


def _full_pass(P, th1, th2, deltas, s_fin):
    """The N pendulums + the base + the companion, vectorized RK4. A pendulum follows the base while its linear
    offset (dk x growth) is below EPS_SW, then it is released at base + dk x tangent. Returns the (unwrapped) angles
    of the N pendulums and of the base on the grid (1/120 s), and the largest relative energy drift."""
    N = len(deltas)
    S = np.zeros((4, N + 2))
    S[0, :] = th1
    S[1, :] = th2
    e = np.array([1.0, 1.0, 0.0, 0.0])
    W = _scale(P)[:, 0]
    S[:, N + 1] += EPS0 * e / np.linalg.norm(e * W)
    logscale = math.log(math.sqrt(2.0))
    ln_d = np.log(deltas)
    ln_act = math.log(EPS_SW) - ln_d                 # increasing (delta decreasing)
    ptr = 0

    def activate(ptr):
        while ptr < N and logscale >= ln_act[ptr]:
            S[:, ptr] = S[:, N] + math.exp(ln_d[ptr] + logscale) * (S[:, N + 1] - S[:, N]) / EPS0
            ptr += 1
        return ptr

    E0 = float(energy(S[:, N:N + 1], P)[0])
    ptr = activate(ptr)
    n_pas = int(math.ceil(s_fin / DT)) + GRID_STEP
    n_g = n_pas // GRID_STEP + 1
    A1 = np.empty((n_g, N + 1), dtype=np.float32)
    A2 = np.empty((n_g, N + 1), dtype=np.float32)
    for n in range(n_g * GRID_STEP):
        if n % GRID_STEP == 0:
            g = n // GRID_STEP
            A1[g] = S[0, :N + 1]
            A2[g] = S[1, :N + 1]
            if g == n_g - 1:
                break
        S = _rk4(S, P)
        d = S[:, N + 1] - S[:, N]
        nd = float(np.linalg.norm(d * W))
        logscale += math.log(nd / EPS0)
        S[:, N + 1] = S[:, N] + d * (EPS0 / nd)
        if ptr < N:
            S[:, ptr:N] = S[:, N:N + 1]
            ptr = activate(ptr)
    m1, m2, L1, L2 = P
    E_scale = (m1 + m2) * G * L1 + m2 * G * L2
    derive = float(np.max(np.abs(energy(S[:, :N + 1], P) - E0)) / E_scale)
    return A1, A2, derive, ptr


def _timeline(D):
    t_c = T_BREAK * D
    t_v = D - END
    t_r = t_v - REWIND
    t_f = t_r - CHAOS_TOTAL
    return t_c, t_f, t_r, t_v


def _cards(t_c, t_f, t_r, t_v, s_c, s_f, s_r):
    """Video time -> physical time: forward (increasing, speed v1 then v2) and rewind (decreasing: fast in the
    chaos, slower when the colors rejoin the cable, slowed down on arrival at the starting point)."""
    from scipy.interpolate import PchipInterpolator
    aller = PchipInterpolator([0.0, t_c, t_f, t_r], [0.0, s_c, s_f, s_r])
    s_placed = min(1.0, 0.08 * s_c)
    go_back = PchipInterpolator([t_r, t_r + 0.7, t_r + 2.9, t_v - 0.5, t_v], [s_r, s_f, s_c, s_placed, 0.0])
    return aller, go_back


def _inverted(f, t0, t1, increasing=True):
    tg = np.linspace(t0, t1, max(200, int((t1 - t0) * 1000)))
    sg = f(tg)
    if increasing:
        return lambda s: np.interp(s, sg, tg)
    return lambda s: np.interp(s, sg[::-1], tg[::-1])


def _crossings(A1, cols=None):
    """Passages of the upper arm through the lower vertical (theta1 = 0 mod 2pi) on the grid: (time, column)."""
    w = np.mod(A1 + np.pi, 2 * np.pi) - np.pi
    a, b = w[:-1], w[1:]
    ok = (np.sign(a) != np.sign(b)) & (np.abs(a) < np.pi / 2) & (np.abs(b) < np.pi / 2)
    g, k = np.nonzero(ok)
    fr = a[g, k] / (a[g, k] - b[g, k])
    return (g + fr) / 120.0, k


def _bands(N):
    return (np.arange(N) * NOTE_COUNT) // N


def _bins(N):
    return (np.arange(N) * BIN_COUNT) // N


TESS = {"vcsl_marimba": (45, 84), "marimba": (45, 84), "vcsl_kalimba": (48, 79), "kalimba": (55, 91),
        "glass": (60, 96), "vcsl_glock": (79, 103), "vcsl_xylo": (60, 96), "pluck": (45, 84), "cloche": (55, 88)}
DEGREES = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21]          # major pentatonic over two octaves (N_NOTES = 10)


def band_notes(m, instr):
    """Note of each color band: the first to detach is the lowest (the rain rises with the video).
    Octave chosen to leave room for the octave above (rewind) within the range."""
    lo, hi = TESS.get(instr, (48, 90))
    tone_of = m.get("tonique", 0)
    cands = [tone_of + 12 * o for o in range(2, 9)]
    ok = ([b for b in cands if b >= lo and b + DEGREES[-1] + 12 <= hi]
          or [b for b in cands if b >= lo and b + DEGREES[-1] <= hi]
          or [min(cands, key=lambda b: abs(b + 10 - (lo + hi) / 2))])
    base = min(ok, key=lambda b: abs(b + DEGREES[-1] / 2 - (lo + hi) / 2))
    return [base + d for d in DEGREES]


def cable_note(m, instr_cable, notes):
    lo, hi = TESS.get(instr_cable, (55, 88))
    n = notes[0]
    while n - 12 >= lo and n > 62:
        n -= 12
    while n < lo:
        n += 12
    return n


def victory_chord(m):
    r = 60 + m.get("tonique", 0)
    if r > 66:
        r -= 12
    return [r, r + 7, r + 12, r + 16, r + 19, r + 24]


def _failure(D, fps, seed, reason):
    return Recording(fps, D, [], [], {"victoire_t": None, "seed": seed, "echec": reason})


def simulate(recipe, seed, duration=None):
    m = recipe["mecanique"]
    fps = recipe.get("fps", 60)
    D = float(duration or recipe["duree"])
    rng = random.Random(seed)
    P = _params(m)
    m1, m2, L1, L2 = P
    th1, th2 = _start(m, rng)
    N = int(m["n"])
    d0 = math.radians(m["delta"])
    t_c, t_f, t_r, t_v = _timeline(D)
    acc = m.get("accel", 1.1)
    ln_sep = math.log(SEP_PX)

    def end_of(s_c):
        v1 = s_c / t_c
        v2 = v1 * acc
        return s_c + v2 * (t_r - t_c) + 0.1

    ls, lt, s_c = tangent(P, th1, th2, ln_sep - math.log(d0), end_of, s_max=40.0)
    if s_c is None:
        return _failure(D, fps, seed, "no break-away before 40 physical s")
    v1 = s_c / t_c
    v2 = v1 * acc
    s_f = s_c + v2 * (t_f - t_c)
    s_r = s_f + v2 * (t_r - t_f)
    # offsets: pendulum k must break away at s_k (first at s_c, last 0.6 video s before t_f); the number of
    # detached ones rises like u^montee (slow, then faster and faster)
    lm = np.maximum.accumulate(lt)
    p = m.get("montee", 1.3)
    s_der = s_c + v2 * (t_f - 0.6 - t_c)
    u = np.arange(N) / max(1, N - 1)
    s_k = s_c + (s_der - s_c) * u ** (1 / p)
    gk = np.clip(np.round(s_k * 120).astype(int), 0, len(lm) - 1)
    ln_dk = ln_sep - lm[gk]
    ln_dk[0] = math.log(d0)
    ln_dk = np.minimum.accumulate(ln_dk)
    deltas = np.exp(ln_dk)
    A1, A2, derive, active_list = _full_pass(P, th1, th2, deltas, s_r)
    ng = len(A1)
    # observed break-away: tip more than SEP_PX away from the base tip (first time)
    k_px = R_PX / L_TOT
    xt = L1 * np.sin(A1) + L2 * np.sin(A2)
    yt = L1 * np.cos(A1) + L2 * np.cos(A2)
    dist = k_px * np.hypot(xt[:, :N] - xt[:, N:N + 1], yt[:, :N] - yt[:, N:N + 1])
    far_off = dist > SEP_PX
    s_sep = np.where(far_off.any(axis=0), np.argmax(far_off, axis=0) / 120.0, np.inf).astype(np.float64)
    del xt, yt, dist, far_off
    aller, go_back = _cards(t_c, t_f, t_r, t_v, s_c, s_f, s_r)
    inv_forward = _inverted(aller, 0.0, t_r, True)
    inv_back = _inverted(go_back, t_r, t_v, False)
    # frames: frame i shows the state at (i + 1) / fps (mixing convention)
    n_img = int(round(D * fps))
    frames = []

    def state_a(s):
        g = min(max(s, 0.0), (ng - 1) / 120.0) * 120.0
        g0 = min(int(g), ng - 2)
        fr = g - g0
        a = np.empty((2, N + 1), dtype=np.float32)
        a[0] = A1[g0] * (1 - fr) + A1[g0 + 1] * fr
        a[1] = A2[g0] * (1 - fr) + A2[g0 + 1] * fr
        return a

    s_prev = 0.0
    for i in range(n_img):
        t = (i + 1) / fps
        if t <= t_r:
            s, ph = float(aller(t)), 0
        elif t <= t_v:
            s, ph = float(go_back(t)), 1
        else:
            s, ph = 0.0, 2
        s = min(max(s, 0.0), (ng - 1) / 120.0)
        fr_ = {"t": t, "s": s, "ph": ph, "a": state_a(s)}
        if ph == 1:
            # rewind (up to 16 times real time): 6 intermediate states since the previous frame,
            # so the trails follow the real arcs instead of broken lines
            fr_["sub"] = np.stack([state_a(x) for x in np.linspace(s_prev, s, 7)[:-1]])
        frames.append(fr_)
        s_prev = s
    # ---- sound
    instr = recipe["son"].get("instrument", "vcsl_marimba")
    instr_c = recipe["son"].get("instrument_cable", "cloche")
    notes = band_notes(m, instr)
    n_cable = cable_note(m, instr_c, notes)
    lo, hi = TESS.get(instr, (48, 90))
    bands = _bands(N)
    buckets = _bins(N)
    s_sep_tri = np.sort(s_sep)

    def leftovers(s):
        return N - int(np.searchsorted(s_sep_tri, s, side="right"))

    L1px = R_PX * L1 / L_TOT
    gx, gy = PIVOT[0], PIVOT[1] + L1px
    pan = lambda b: 540 + (b / (NOTE_COUNT - 1) - 0.5) * 560
    sp_, kp = _crossings(A1)
    evts = [Event(0.03, "depart", 0.8, N, gx, gy, {"son": instr_c, "note": n_cable, "gain": 1.0})]
    gates = [(0.03, -1)]
    cable_times = []
    rain = []
    for s, k in zip(sp_.tolist(), kp.tolist()):
        if s > s_r:
            continue
        if k == N:
            if leftovers(s) > 0:
                cable_times.append(s)
        elif s >= s_sep[k]:
            rain.append((s, k))
    # forward: the cable plays its note at each passage while pendulums remain together
    cable_gaps = []
    t_prev = 0.03
    for s in cable_times:
        t = float(inv_forward(s))
        if t < 0.25:
            continue
        frac = leftovers(s) / N
        evts.append(Event(t, "passage", 0.55 + 0.4 * frac, N, gx, gy,
                              {"son": instr_c, "note": n_cable, "gain": round(0.55 + 0.45 * frac, 3)}))
        gates.append((t, -1))
        if t <= t_c:
            cable_gaps.append(t - t_prev)
            t_prev = t
    if t_prev < t_c:
        cable_gaps.append(t_c - t_prev)
    # rain: each detached pendulum plays the note of its color; minimum gap shrinking from 0.26 s to 0.055 s
    cand = sorted((float(inv_forward(s)), k) for s, k in rain)
    last = -9.0
    for t, k in cand:
        pr = min(1.0, max(0.0, (t - t_c) / max(1e-6, t_f - t_c)))
        gap = 0.055 + 0.2 * (1 - pr) ** 1.6
        if t - last < gap:
            continue
        last = t
        b = int(bands[k])
        evts.append(Event(t, "note", 0.45 + 0.4 * pr, k, pan(b), gy,
                              {"son": instr, "note": notes[b], "gain": round(0.5 + 0.25 * pr, 3), "texture": True}))
        gates.append((t, int(buckets[k])))
    # rewind: the same passages replayed backwards, one octave higher (sped-up band)
    cand = []
    for s in cable_times:
        cand.append((float(inv_back(s)), N))
    for s, k in rain:
        cand.append((float(inv_back(s)), k))
    cand.sort()
    last = -9.0
    for t, k in cand:
        if not (t_r + 0.02 <= t <= t_v - 0.05) or t - last < 0.06:
            continue
        last = t
        if k == N:
            nt, b, g_ = n_cable, -1, 0.5
            sound_ = instr_c
        else:
            b = int(bands[k])
            nt = notes[b] + 12 if notes[b] + 12 <= hi else notes[b]
            sound_, g_ = instr, 0.5
        evts.append(Event(t, "note", 0.6, k, pan(max(0, b)), gy,
                              {"son": sound_, "note": int(nt), "gain": g_, "texture": True}))
        gates.append((t, int(buckets[k]) if k < N else -1))
    # accents: first break-away, start of the rewind, return to the start
    end_s = s_sep[np.isfinite(s_sep)]
    t_break = float(inv_forward(s_sep[0])) if np.isfinite(s_sep[0]) else None
    t_first = float(inv_forward(end_s.min())) if len(end_s) else None
    t_all = float(inv_forward(s_sep.max())) if np.all(np.isfinite(s_sep)) and s_sep.max() <= s_r else None
    if t_first is not None:
        evts.append(Event(t_first, "rupture", 0.9, 0, gx, gy, {"son": "glass", "note": notes[0] + 24 if notes[0] + 24 <= 96 else notes[0] + 12, "gain": 0.8}))
    for j in range(8):
        nt = notes[min(len(notes) - 1, 2 + j)]
        evts.append(Event(t_r + 0.03 * j, "rembobine", 0.7, 0, 300 + 60 * j, 600,
                              {"son": "glass", "note": nt + 12 if nt + 12 <= 96 else nt, "gain": 0.55}))
    evts.append(Event(t_v + 0.02, "victoire", 1.0, N, gx, gy, {"notes": victory_chord(m)}))
    evts = [e for e in evts if 0 <= e.t < D]
    evts.sort(key=lambda e: e.t)
    gates.sort()
    # measurements for the director
    t_sep = np.array([float(inv_forward(x)) if np.isfinite(x) and x <= s_r else np.inf for x in s_sep])
    ts = np.sort(t_sep[np.isfinite(t_sep)])
    hole = float(np.max(np.diff(ts))) if len(ts) > 1 else 99.0
    # passes of the upper arm over the pivot before the break (spectacle)
    gc = min(ng - 1, int(s_c * 120))
    round_count = int(np.sum(np.abs(np.diff(np.floor((A1[:gc + 1, N] + np.pi) / (2 * np.pi)))) > 0))
    placed = (float(A1[0, N]), float(A2[0, N]))
    rngb = random.Random(seed * 7 + 3)
    nb_p = min(N, 260)
    spray = [(rngb.randrange(BIN_COUNT), rngb.uniform(0, 2 * math.pi), rngb.uniform(250, 1050), rngb.uniform(1.2, 2.0))
             for _ in range(nb_p)]
    meta = {"victoire_t": t_v, "seed": seed, "n": N, "P": P, "pose": placed, "cote": m.get("cote", 1),
            "t_casse": t_first, "t_casse_k0": t_break, "t_tous": t_all, "t_r": t_r, "t_f": t_f, "t_c": t_c,
            "s_c": s_c, "s_f": s_f, "s_r": s_r, "v1": v1, "v2": v2, "s_sep": s_sep.astype(np.float32),
            "s_sep_tri": s_sep_tri.astype(np.float32),
            "deltas_deg": np.degrees(deltas), "derive_energie": derive, "actives": int(active_list),
            "trou_max": hole, "silence_cable": max(cable_gaps) if cable_gaps else 99.0,
            "passages_cable_par_s": round(sum(1 for s in cable_times if s <= s_c) / max(1e-6, t_c), 2),
            "tours": round_count, "notes": notes, "note_cable": n_cable, "instrument": instr,
            "portes_t": np.array([p_[0] for p_ in gates]), "portes_b": np.array([p_[1] for p_ in gates], dtype=np.int16),
            "detaches_a_tc": int(np.sum(t_sep <= t_c)), "gerbe": spray}
    return Recording(fps, D, frames, evts, meta)


# ------------------------------------------------------------------ director

def design_space(rng):
    name_of = rng.choice(list(PRESETS))
    pr = PRESETS[name_of]
    return {
        "depart": name_of,                               # angles, masses and lengths (variety of dynamics)
        "th": list(pr["th"]), "m": list(pr["m"]), "L": list(pr["L"]),
        "delta": pr["delta"],                        # offset of the first pendulum (degrees), announced by the hook
        "n": rng.choice(NS),
        "cote": rng.choice([1, -1]),                 # released to the right or to the left
        "jitter": 3.0,                               # angles drawn within ±3° per seed (the director chooses)
        "accel": rng.choice([1.0, 1.1, 1.2]),        # playback speed after the break / before
        "montee": rng.choice([1.15, 1.3, 1.5]),      # detached ~ u^montee: slow, then faster and faster
        "trainee": rng.choice([12, 18, 26]),         # tip trail (frames)
        "tiges": rng.choice([True, True, False]),    # rods of the detached pendulums drawn, or only masses and trails
        "tonique": rng.choice([0, 2, 3, 5, 7, 9]),
        "fin_texte": rng.choice(["BACK TO THE START", "BACK TO THE START", "ALL BACK TOGETHER"]),
    }


def family(r):
    """Escalation: the number of detached pendulums, the on-screen motion and the note density rise until the
    rewind (activity peak around 90-95%); the return to order is only the finale (last 4%)."""
    return "escalade"


def score(enr, recipe):
    meta = enr.meta
    vt = meta.get("victoire_t")
    if vt is None:
        return -100.0
    D = enr.duration
    s = 50.0
    v1 = meta["v1"]
    # natural playback speed (real time of a 2 m pendulum: 1); outside 0.72-1.2: visibly slowed or sped up
    s -= 60 * max(0.0, 0.72 - v1) + 60 * max(0.0, v1 - 1.2)
    s -= 15 * abs(v1 - IDEAL_V)
    tc = meta.get("t_casse")
    if tc is None or not (0.2 * D <= tc <= 0.35 * D):
        s -= 40
    else:
        s -= 4 * max(0.0, abs(tc - T_BREAK * D) - 1.0)
    # all detached before the rewind ("ALL N BROKE AWAY" on screen for at least 1 s)
    tt = meta.get("t_tous")
    if tt is None:
        s -= 25
    else:
        s -= 10 * max(0.0, tt - (meta["t_r"] - 1.0))
    # no plateau in the break-aways (gap over 2.5 s = the fan stops)
    s -= 4 * max(0.0, meta["trou_max"] - 2.5)
    # cable: at least one note every 2.2 s before the break
    s -= 5 * max(0.0, meta["silence_cable"] - 2.2)
    s -= 8 * max(0.0, 0.55 - meta["passages_cable_par_s"])
    s += min(4, meta.get("tours", 0)) * 1.0           # the upper arm passes over the pivot: spectacular
    if meta["derive_energie"] > 0.01:
        s -= 30
    return round(s, 2)


def correct(recipe, enrs):
    """Never touches n or delta (in the hook): only the start energy (angles) and the spread."""
    m = recipe["mecanique"]
    v = sorted(e.meta["v1"] for e in enrs if e.meta.get("v1"))
    if not v:
        m["th"] = [min(170.0, a * 1.08) for a in m["th"]]
        return f"no break-away: higher start {m['th']}"
    med = v[len(v) // 2]
    if med < 0.8:
        m["th"] = [round(a * 0.94, 1) for a in m["th"]]
        return f"break too early (speed {med:.2f}): lower start {m['th']}"
    if med > 1.1:
        m["th"] = [round(min(170.0, a * 1.05), 1) for a in m["th"]]
        return f"break too late (speed {med:.2f}): higher start {m['th']}"
    m["jitter"] = min(8.0, m.get("jitter", 3.0) * 1.6)
    return f"start spread widened (±{m['jitter']:.1f}°)"


# ------------------------------------------------------------------ drawing

def _colour(rec, u):
    """Gradient along the offsets (u = 0: first to detach), in the spirit of the palette."""
    st = rec["style"]
    pal = st["palette"]
    h0 = st.get("teinte0", 0.0)
    et = max(0.6, st.get("etendue", 0.6))
    if pal == "mono":
        return hue(0, s=0.0, v=0.5 + 0.5 * u)
    if pal == "creme":
        return hue(h0 + 0.85 * u, s=0.8, v=0.72)
    if pal == "pastel":
        return hue(h0 + 0.85 * u, s=0.55, v=1.0)
    if pal == "sunset":
        return hue(0.88 + 0.28 * u, s=0.78, v=1.0)
    if pal == "ocean":
        return hue(0.40 + 0.30 * u, s=0.78, v=1.0)
    if pal == "arcenciel":
        return hue(h0 + 0.85 * u, s=0.8, v=1.0)
    return hue(h0 + max(0.75, et) * 0.92 * u, s=0.88, v=1.0)


def _pos(a, L1px, L2px):
    t1, t2 = a[0], a[1]
    x1 = PIVOT[0] + L1px * np.sin(t1)
    y1 = PIVOT[1] + L1px * np.cos(t1)
    return x1, y1, x1 + L2px * np.sin(t2), y1 + L2px * np.cos(t2)


def _sequence_of(enr, i, ph, K):
    """States to connect for the trails, from newest to oldest: the K previous frames going forward, the
    intermediate states of the last two frames during the rewind, nothing in the finale."""
    if ph == 2:
        return []
    f = enr.frames[i]
    if ph == 0:
        return [enr.frames[max(0, i - j)]["a"] for j in range(K + 1)]
    seq = [f["a"]] + [x for x in f["sub"][::-1]]
    p = enr.frames[i - 1] if i > 0 else None
    if p is not None and p["ph"] == 1:
        seq += [x for x in p["sub"][::-1]]
    return seq


def _pts(x0, y0, x1=None, y1=None):
    P_ = R.skia.Point
    if x1 is None:
        return [P_(a, b) for a, b in zip(x0.tolist(), y0.tolist())]
    out = []
    for a, b, c_, d in zip(x0.tolist(), y0.tolist(), x1.tolist(), y1.tolist()):
        out.append(P_(a, b))
        out.append(P_(c_, d))
    return out


def _painted(hexa, a, w, more=False, rond=True):
    p = R.paint_of(hexa, a, stroke=w)
    if rond:
        p.setStrokeCap(R.skia.Paint.kRound_Cap)
    if more:
        p.setBlendMode(R.skia.BlendMode.kPlus)
    return p


def _split(bin_idx):
    """Pendulums are sorted by offset: the bins are contiguous. Bounds of each bin in a sorted array."""
    return np.searchsorted(bin_idx, np.arange(BIN_COUNT + 1))


def draw_frame(c, state, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st, txt = rec["mecanique"], rec["style"], rec["texte"]
    meta = enr.meta
    memo = ctx.setdefault("memo", {})
    N = meta["n"]
    i, t, s, ph = ctx["i"], state["t"], state["s"], state["ph"]
    pal = PALETTES[st["palette"]]
    light = st["palette"] == "creme"
    white = pal["texte"]
    black = "#000000" if not light else "#ffffff"
    if "cols" not in memo:
        memo["cols"] = [_colour(rec, b / (BIN_COUNT - 1)) for b in range(BIN_COUNT)]
        memo["bacs"] = _bins(N)
        memo["taille_bac"] = np.bincount(memo["bacs"], minlength=BIN_COUNT)
    cols, buckets = memo["cols"], memo["bacs"]
    P = meta["P"]
    L1px, L2px = R_PX * P[2] / L_TOT, R_PX * P[3] / L_TOT
    x1, y1, x2, y2 = _pos(state["a"], L1px, L2px)
    bx1, by1, bx2, by2 = float(x1[N]), float(y1[N]), float(x2[N]), float(y2[N])
    dev = np.hypot(x2[:N] - bx2, y2[:N] - by2) + np.hypot(x1[:N] - bx1, y1[:N] - by1)
    s_sep = meta["s_sep"]
    cable = s_sep > s + 1e-9                         # still in the cable
    n_sep = int(N - np.count_nonzero(cable))
    ind = np.nonzero(dev > 1.2)[0]                   # drawn one by one (the others are in the cable)
    sc = (150.0 / N) ** 0.35                         # fewer pendulums: thicker, more opaque strokes
    more = not light
    gx, gy = PIVOT[0], PIVOT[1] + L1px
    # glow: nebula in the color that is breaking away right now (it runs through the gradient during the video)
    b_front = int(buckets[np.argmax(cable)]) if cable.any() else BIN_COUNT - 1
    if not light:
        col_a = R.colour(cols[b_front], 0.42).toColor()
        sh = R.skia.GradientShader.MakeRadial((PIVOT[0], PIVOT[1] + 40), R_PX + 120,
                                              [col_a, R.colour(cols[b_front], 0.0).toColor()])
        c.drawCircle(PIVOT[0], PIVOT[1] + 40, R_PX + 120, R.skia.Paint(Shader=sh))
    # gate: bottom of the upper arm's circle; each note lights it up in its color
    if ph < 2:
        c.drawCircle(gx, gy, 7, R.paint_of(white, 0.28, stroke=2))
    pt, pb = meta["portes_t"], meta["portes_b"]
    j1 = bisect.bisect_right(pt, t)
    j0 = max(bisect.bisect_left(pt, t - 0.32), j1 - 16)
    for j in range(j0, j1):
        age = t - pt[j]
        col = cols[pb[j]] if pb[j] >= 0 else white
        c.drawCircle(gx, gy, 8 + 34 * age / 0.32, _painted(col, 0.85 * (1 - age / 0.32), 3, more))
    # trails of the detached tips (additive: the firework lights up where they cross)
    seq = _sequence_of(enr, i, ph, int(m.get("trainee", 12)))       # past states, newest first
    K = len(seq) - 1
    if K > 0 and len(ind):
        bounds = _split(buckets[ind])
        tips = []
        for a_ in seq:
            _, _, tx, ty = _pos(a_[:, ind], L1px, L2px)
            tips.append((tx, ty))
        levels = min(K, 6)
        w_tr = max(1.6, 3.4 * sc)
        for q in range(levels):
            ja, jb = q * K // levels, (q + 1) * K // levels
            alpha = 0.8 * sc ** 0.6 * (1 - q / levels) ** 1.4
            for b in range(BIN_COUNT):
                lo_, hi_ = bounds[b], bounds[b + 1]
                if hi_ <= lo_:
                    continue
                seg = []
                for j in range(ja, jb):
                    seg += _pts(tips[j + 1][0][lo_:hi_], tips[j + 1][1][lo_:hi_], tips[j][0][lo_:hi_], tips[j][1][lo_:hi_])
                c.drawPoints(R.skia.Canvas.kLines_PointMode, seg, _painted(cols[b], alpha, w_tr, more))
    # cable: the trace of its tip
    if cable.any() and ph < 2:
        Kc = len(seq) - 1
        tr = []
        for a_ in seq:
            _, _, tx, ty = _pos(a_[:, N:N + 1], L1px, L2px)
            tr.append((float(tx[0]), float(ty[0])))
        b_ext = int(buckets[np.argmax(cable)])
        for j in range(Kc):
            a_ = 0.55 * (1 - j / max(1, Kc)) ** 1.3
            c.drawLine(tr[j + 1][0], tr[j + 1][1], tr[j][0], tr[j][1], _painted(cols[b_ext], a_, 7, more))
    # rods and masses of the detached pendulums
    if len(ind):
        bounds = _split(buckets[ind])
        w_t = max(1.1, 2.4 * sc)
        r_m = max(2.6, 5.5 * sc)
        for b in range(BIN_COUNT):
            lo_, hi_ = bounds[b], bounds[b + 1]
            if hi_ <= lo_:
                continue
            k_ = ind[lo_:hi_]
            if m.get("tiges", True):
                px = np.full(len(k_), PIVOT[0])
                py = np.full(len(k_), PIVOT[1])
                seg = _pts(px, py, x1[k_], y1[k_]) + _pts(x1[k_], y1[k_], x2[k_], y2[k_])
                c.drawPoints(R.skia.Canvas.kLines_PointMode, seg, _painted(cols[b], 0.38 * sc ** 0.3, w_t))
                c.drawPoints(R.skia.Canvas.kPoints_PointMode, _pts(x1[k_], y1[k_]), _painted(cols[b], 0.85, r_m * 1.2))
            c.drawPoints(R.skia.Canvas.kPoints_PointMode, _pts(x2[k_], y2[k_]), _painted(cols[b], 1.0, r_m * 2))
    # the rainbow cable: one layer per color still attached, the next one to leave on the outside
    layers = sorted(set(buckets[cable].tolist())) if cable.any() else []
    if layers:
        R.halo(c, bx2, by2, 16, cols[layers[0]], 0.8)
        R.halo(c, bx1, by1, 12, cols[layers[0]], 0.6)
        path = R.skia.Path()
        path.moveTo(*PIVOT)
        path.lineTo(bx1, by1)
        path.lineTo(bx2, by2)
        nb = len(layers)
        for j, b in enumerate(layers):
            w = 4.0 + 18.0 * (nb - j) / BIN_COUNT
            p_ = R.paint_of(cols[b], 1.0, stroke=w)
            p_.setStrokeCap(R.skia.Paint.kRound_Cap)
            p_.setStrokeJoin(R.skia.Paint.kRound_Join)
            c.drawPath(path, p_)
            c.drawCircle(bx2, by2, w / 2 + 4, R.paint_of(cols[b]))
            c.drawCircle(bx1, by1, w / 2 + 2.5, R.paint_of(cols[b]))
    c.drawCircle(PIVOT[0], PIVOT[1], 6, R.paint_of(white, 0.9))
    # finale: burst of particles from the tip back at the start
    vt = meta["victoire_t"]
    if ph == 2:
        tau = t - vt
        R.halo(c, bx2, by2, 30 + 60 * min(1.0, tau / 0.4), white, max(0.0, 1 - tau / 1.2))
        c.save()
        c.clipRect(R.skia.Rect.MakeLTRB(60, 380, 925, 1500))
        kd = 2.4
        for (b, ang, v0, life) in meta["gerbe"]:
            if tau > life:
                continue
            def p_at(tt):
                dsp = v0 * (1 - math.exp(-kd * tt)) / kd
                return bx2 + math.cos(ang) * dsp, by2 + math.sin(ang) * dsp + 240 * tt * tt
            xa, ya = p_at(max(0.0, tau - 0.05))
            xb, yb = p_at(tau)
            c.drawLine(xa, ya, xb, yb, _painted(cols[b], (1 - tau / life) ** 1.2, 4, more))
        c.restore()
    # texts
    R.hook(c, rec, y0=250)
    _counter(c, rec, meta, t, s, ph, n_sep, N, cols, pal, white, black)
    if ph == 1:
        a_ = 0.65 + 0.35 * (1 if int(t * 4) % 2 == 0 else 0)
        _rewind(c, 495, 452, white, black, a_)
    if ph == 2:
        tau = t - vt
        end = txt.get("final") or m.get("fin_texte", "BACK TO THE START")
        y_placed = max(by1, by2, PIVOT[1])
        yf = min(1335.0, max(1190.0, y_placed + 175))
        size_px = R.adjust(end, 820, 104) * (1 + 0.1 * math.exp(-tau / 0.18) * math.cos(tau * 20))
        R.draw_text(c, end, 495, yf, size_px, pal["accent"], black, alpha=min(1.0, tau / 0.15))


def _rewind(c, x, y, white, black, a):
    """VCR-style display: two left-pointing triangles + REWIND."""
    lab = "REWIND"
    size_px = 54
    w = R._font_of(size_px).measureText(lab)
    x0 = x - (w + 78) / 2
    for dx in (0, 34):
        path = R.skia.Path()
        path.moveTo(x0 + dx, y - 19)
        path.lineTo(x0 + dx + 34, y - 38)
        path.lineTo(x0 + dx + 34, y)
        path.close()
        c.drawPath(path, R.paint_of(black, 0.6 * a, stroke=6))
        c.drawPath(path, R.paint_of(white, a))
    R.draw_text(c, lab, x0 + 78, y, size_px, white, black, align="gauche", alpha=a)


def _counter(c, rec, meta, t, s, ph, n_sep, N, cols, pal, white, black):
    """Counter of detached pendulums + rainbow bar that lights up color by color."""
    if ph < 2:
        tt = meta.get("t_tous")
        if ph == 0 and n_sep == N and tt is not None:
            d = t - tt
            lab = f"ALL {N} BROKE AWAY"
            size_px = R.adjust(lab, 760, 62) * (1 + 0.12 * math.exp(-d / 0.2))
            R.draw_text(c, lab, 495, 1420, size_px, pal["accent"], black)
        else:
            lab = f"BROKE AWAY  {n_sep}/{N}"
            R.draw_text(c, lab, 495, 1420, R.adjust(lab, 760, 54), white, black, alpha=0.95)
    if ph == 2:
        return
    x0, x1, y = 135.0, 855.0, 1474.0
    memo_t = np.bincount((np.arange(N) * BIN_COUNT) // N, minlength=BIN_COUNT)
    sep = meta["s_sep"] <= s
    nb = np.bincount(((np.arange(N) * BIN_COUNT) // N)[sep], minlength=BIN_COUNT) if sep.any() else np.zeros(BIN_COUNT)
    w = (x1 - x0) / BIN_COUNT
    for b in range(BIN_COUNT):
        xa = x0 + b * w
        c.drawRect(R.skia.Rect.MakeXYWH(xa + 1, y - 7, w - 2, 14), R.paint_of(cols[b], 0.2))
        f = nb[b] / max(1, memo_t[b])
        if f > 0:
            c.drawRect(R.skia.Rect.MakeXYWH(xa + 1, y - 7, (w - 2) * f, 14), R.paint_of(cols[b], 1.0))


# ------------------------------------------------------------------ texts

def _delta_txt(d):
    e = round(-math.log10(d))
    return "0." + "0" * (e - 1) + "1°"


def hooks(m, rng):
    n = m["n"]
    e = round(-math.log10(m["delta"]))
    d = _delta_txt(m["delta"])
    mot = WORDS.get(e)
    cands = [
        f"{n} pendulums, {d} apart. Watch",
        f"{n} double pendulums, all within {d}",
        f"{n} pendulums start {d} apart. Then this",
        f"{n} pendulums, same start. Can they stay together?",
        f"{n} pendulums, released {d} apart",
    ]
    if mot:
        cands += [f"{n} pendulums, {mot} of a degree apart", f"Only {mot} of a degree between {n} pendulums"]
    return [a for a in cands if _clean_cut(a)]


def _clean_cut(a):
    """At most 2 lines at both hook sizes (64 and 54 px), with no article or preposition at the end of a line
    ("a billionth of a / degree apart" reads badly)."""
    for size_px in (64, 54):
        ls = R.rows_of(a, 900, size_px)
        if len(ls) > 2:
            return False
        if len(ls) == 2 and ls[0].split()[-1].lower() in ("a", "an", "of", "the", "to", "all", "within", "between"):
            return False
    return True


def caption(r):
    m = r["mecanique"]
    # not "which color leaves last": the counter bar shows the order of the colors from the start
    if r.get("graine_recette", 0) % 2:
        return f"At what second do all {m['n']} break away? Guess before the end 👀"
    return "At what second does the first one break away? Guess before it happens 👀"


# ------------------------------------------------------------------ sound

def _instruments():
    out = ["marimba", "marimba", "kalimba", "glass"]
    try:
        from ..audio.samples import available
        d = set(available())
        out += [i for i in ("vcsl_marimba", "vcsl_marimba", "vcsl_marimba", "vcsl_kalimba") if i in d]
    except Exception:
        pass
    return out


def _set_sound(r, rng, fixed=()):
    s = r["son"]
    for key, val in (("declencheurs", []), ("texture", False), ("revelation", False), ("acceleration", 0.0),
                     ("mode", "chaos")):
        if f"son.{key}" not in fixed:
            s[key] = val                 # notes specific to the format, no filler ticks, no revealed air
    for k in ("melodie", "teaser", "progression"):
        if f"son.{k}" not in fixed:
            s.pop(k, None)
    if "son.instrument" not in fixed and s.get("instrument") not in TESS:
        s["instrument"] = rng.choice(_instruments())
    if "son.instrument_cable" not in fixed:
        s.setdefault("instrument_cable", rng.choice(["cloche", "glass"]))
    s.setdefault("instrument_final", "glass")
    s["gains"] = {"depart": 1.0, "passage": 1.0, "note": 0.55, "rupture": 0.85, "rembobine": 0.6, "victoire": 0.9}
    s["reverb"] = max(0.22, s.get("reverb", 0.2))
    s["reverb_duree"] = 2.0


def adjust(r, rng):
    """The format plays its own notes (cable, pentatonic rain, octave above during the rewind, chord);
    dark background required (additive trails) and a colored palette (gradient of the offsets)."""
    _set_sound(r, rng)
    r["son"]["instrument"] = rng.choice(_instruments())
    # pastel, mono and cream: dull image (measured color index 13 to 19.6, target 20) or additive trails
    # invisible on a light background
    if r["style"].get("palette") in ("creme", "mono", "pastel"):
        r["style"]["palette"] = rng.choice(["neon", "arcenciel", "sunset", "ocean"])
    r["style"]["etendue"] = max(0.6, r["style"].get("etendue", 0.6))


def normalise(r, fixed, rng):
    _set_sound(r, rng, fixed)
