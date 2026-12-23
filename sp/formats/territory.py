"""Format "territoire": a war of colored territories, based on the "Pong Wars" mechanic (2024).

A square map of N x N cells (48 to 80) split into 2 to 4 zones. Each ball moves in ITS color; when it hits a cell of
another color, it repaints it (a blob of a few cells) and bounces: the borders never stop moving. The geometry
rebalances itself (a small zone makes its ball bounce more often), hence three rules for the drama:
  catch-up    (rule drawn 2 times out of 3) every 5 or 6 s, the color in last place gets one more ball: it moves
              back ahead (lead changes) and the ball count rises (the sound and the picture escalate);
  speed       (1 time out of 3) the balls of the last place go 1.4 times faster, those of the first 0.8 times;
              each color gets one ball every 10 or 12 s;
  escalation  speed and blob size rise throughout;
  line        during the final sprint (12 to 18 s), an elimination line rises from 0 to 50% of the map: a color
              that falls below it is eliminated and its cells go to its neighbors in a wave. At 50%, only one
              color is left: the outcome always lands in the last seconds, as tight as possible.
The last elimination triggers "PINK TAKES THE MAP!": the whole map goes to the winner, final chord.

Measured in early tests (10 recipes x 24 seeds, 2 to 4 teams): victory between 90 and 96% of the video (best seed of
each recipe: 95.6 to 96.3%, 2.6 to 2.8 s of ending), 2 to 15 lead changes, ~1 s of computation per seed.
The director keeps the seed with the latest lead changes and the biggest final wave.
Sound: each conquered cell = one note (texture) of its team's pentatonic scale (one register per team, higher at the
top of the map), at most 6 per second at the start and 22 at the end; bell on every lead change, rising "bloop" on
every reinforcement, break sound and low bell on every elimination, cascade during the wave, final chord.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from ..recording import Enregistrement, Evenement
from .. import render as R
from ..style import PALETTES

NOM = "territory"
SEUIL = 60.0                       # most seeds score 70 to 105: below 60 the ending failed or no lead change
HASHTAGS = ["#pongwars", "#territorywar"]

# team colors with distinct names (the order sets the pairs with two teams: opposite colors)
EQUIPES = {
    "neon":   [("PINK", "#ff2e88"), ("CYAN", "#00d9ff"), ("YELLOW", "#ffe100"), ("GREEN", "#4cff5a")],
    "vif":    [("RED", "#ff3b3b"), ("BLUE", "#2f7bff"), ("YELLOW", "#ffcf1a"), ("GREEN", "#1fd65f")],
    "bonbon": [("PINK", "#ff5fae"), ("MINT", "#2ff5c0"), ("PURPLE", "#9d5cff"), ("ORANGE", "#ff9a2e")],
    "soleil": [("ORANGE", "#ff7a1a"), ("PURPLE", "#8b4dff"), ("YELLOW", "#ffd23f"), ("TEAL", "#16d1c1")],
}
ROUGE = "#ff2d3d"                 # elimination line
SOMBRE = "#121212"                # outline of team-colored texts (readable on light and dark backgrounds)
PENTA = [0, 2, 4, 7, 9]
# usable ranges (MIDI) of the texture instruments (generated sounds: the mix applies no octave folding)
TESSITURES = {"marimba": (45, 84), "kalimba": (55, 91), "glass": (60, 96), "pluck": (45, 84),
              "vcsl_marimba": (45, 88), "vcsl_xylo": (62, 98), "vcsl_kalimba": (48, 81)}
INSTRUMENTS = ["marimba", "kalimba", "glass", "pluck", "vcsl_marimba", "vcsl_marimba", "vcsl_xylo"]

GX0, GY0, GCOTE = 110, 410, 800    # map: x 110-910, y 410-1210 (platform buttons: x > 930 between y 700 and 1500)
Y_BARRES = 1250                    # share bars: y 1250-1495 (platform caption below y 1560)


def espace(rng):
    K = rng.choice([2, 2, 3, 4])
    return {
        "K": K,
        "N": rng.choice([48, 56, 64, 64, 72, 80]),
        "disposition": rng.choice(["bandes", "diagonale"] if K == 2 else (["secteurs", "bandes"] if K == 3 else ["quadrants", "secteurs"])),
        "couleurs": rng.choice(list(EQUIPES)),
        "balles0": 2 if K == 2 else 1,               # balls per color at the start
        "v0": rng.choice([0.8, 0.9, 1.0]),           # starting speed (map widths per second)
        "acc": rng.choice([0.5, 0.7]),               # speed is multiplied by 1 + acc at the end
        # catch-up (remontee): every pas_renfort s the last place gets a ball; speed (vitesse): the last place goes
        # 1.4 times faster, the first 0.8 times, and each color gets a ball every 2 x pas_renfort s
        "regle": rng.choice(["remontee", "remontee", "vitesse"]),
        "pas_renfort": rng.choice([5.0, 6.0]),
        "bonus": 0.4, "frein": 0.8,
        "max_balles": 9,
        "tache0": rng.choice([2.5, 3.0]), "tache1": rng.choice([4.0, 4.5]),   # blob radius (cells, at N = 64)
        "sprint": {2: 12.0, 3: 15.0, 4: 18.0}[K],     # duration of the elimination line's rise (s)
        "forme": 1.6,                                # line rise: 0.5 x^forme (slow at first, fast at the end)
        "seuil_elim": 0.015,                         # below 1.5% of the map, a color is eliminated at any time
        "vague": 0.7,                                # duration of the wave that hands over an eliminated color's cells
        "fin": 2.6,                                  # target seconds between the last elimination and the end
        "r_px": rng.choice([13, 15]),
        "tonique": rng.choice([0, 2, 3, 5, 7, 9]),
    }


# ------------------------------------------------------------------ screen geometry

def _cell(N):
    return GCOTE // N


def _origine(N):
    cote = _cell(N) * N
    return GX0 + (GCOTE - cote) // 2, GY0 + (GCOTE - cote) // 2


def _px(m, cx, cy):
    """Screen position (px) of a map point (in cells)."""
    N = m["N"]
    x0, y0 = _origine(N)
    return float(x0 + cx * _cell(N)), float(y0 + cy * _cell(N))


def equipes(m):
    """[(name, color)] of the K teams."""
    return EQUIPES[m.get("couleurs", "neon")][: m["K"]]


# ------------------------------------------------------------------ notes

def _plier(n, lo, hi):
    while n < lo:
        n += 12
    while n > hi:
        n -= 12
    return n


def gammes(m, instrument):
    """Note window of each team (6 pentatonic degrees): staggered registers, team 0 the lowest."""
    lo, hi = TESSITURES.get(instrument, (48, 84))
    base = lo + (m.get("tonique", 0) - lo) % 12
    gamme = [base + 12 * o + d for o in range(6) for d in PENTA if base + 12 * o + d <= hi]
    W = min(6, len(gamme))
    K = m["K"]
    debuts = [round(k * (len(gamme) - W) / max(1, K - 1)) for k in range(K)]
    return [gamme[d:d + W] for d in debuts]


def accord_victoire(m):
    t = m.get("tonique", 0)
    return [48 + t, 55 + t, 60 + t, 64 + t, 67 + t, 72 + t]


# ------------------------------------------------------------------ simulation

def _depart(m, rng):
    K, N = m["K"], m["N"]
    yy, xx = np.mgrid[0:N, 0:N]
    c = (N - 1) / 2
    disp = m["disposition"]
    if disp == "bandes":
        g = np.minimum(K - 1, (xx * K) // N)
    elif disp == "diagonale":
        g = (xx > yy).astype(int) if rng.random() < 0.5 else (xx + yy >= N).astype(int)
    elif disp == "quadrants":
        g = np.array([0, 1, 3, 2])[(xx >= N // 2).astype(int) + 2 * (yy >= N // 2).astype(int)]
    else:                                           # equal sectors around the center
        a0 = rng.uniform(0, math.tau)
        ang = (np.arctan2(yy - c, xx - c) - a0) % math.tau
        g = np.minimum(K - 1, (ang / math.tau * K).astype(int))
    return g.astype(np.uint8)


def _tache(rayon):
    """Offsets (dy, dx) of a disc of the given radius (in cells)."""
    r = int(math.ceil(rayon))
    off = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= rayon * rayon + 1e-9]
    return np.array(off or [(0, 0)], dtype=np.int64)


def _place(g, k, rng):
    """A cell of team k in the heart of its zone (a 5 x 5 block of its own cells), else any cell of its own."""
    a = g == k
    ok = a.copy()
    for d in (1, 2):
        ok[d:, :] &= a[:-d, :]
        ok[:-d, :] &= a[d:, :]
        ok[:, d:] &= a[:, :-d]
        ok[:, :-d] &= a[:, d:]
    ys, xs = np.nonzero(ok)
    if len(ys) == 0:
        ys, xs = np.nonzero(a)
    if len(ys) == 0:
        return None
    i = int(rng.integers(len(ys)))
    return xs[i] + 0.5, ys[i] + 0.5


def _direction(rng):
    a = rng.uniform(math.radians(24), math.radians(66)) + int(rng.integers(4)) * math.pi / 2
    return math.cos(a), math.sin(a)


def ligne(m, t, t_sprint, t_cible):
    """Elimination line (share of the map): 0 before the sprint, 50% at t_cible, slightly more afterwards (two colors
    exactly tied cannot hold)."""
    if t <= t_sprint:
        return 0.0
    x = (t - t_sprint) / max(1e-6, t_cible - t_sprint)
    return 0.5 * min(1.0, x) ** m.get("forme", 1.6) + 0.02 * max(0.0, x - 1.0)


def _vitesse_max(N):
    """Speed cap (cells/s): at most 26 px per frame, so the ball stays readable."""
    return 26.0 * 60 / _cell(N)


def simuler(recette, seed, duree=None):
    m = recette["mecanique"]
    fps = recette.get("fps", 60)
    duree = duree or recette["duree"]
    rng = np.random.default_rng(seed)
    K, N = m["K"], m["N"]
    regle = m.get("regle", "remontee")
    ech = N / 64.0
    t_cible = duree - m.get("fin", 2.6)
    t_sprint = t_cible - m["sprint"]
    g = _depart(m, rng)
    r_c = m["r_px"] / _cell(N)                     # ball radius in cells
    rp2 = (r_c + 0.75) ** 2                        # a ball protects the cells under it
    vmax = _vitesse_max(N)
    instr = recette.get("son", {}).get("instrument", "marimba")
    if instr not in TESSITURES:
        instr = "marimba"
    notes = gammes(m, instr)
    X = np.zeros(0); Y = np.zeros(0); UX = np.zeros(0); UY = np.zeros(0)
    KB = np.zeros(0, int); RE = np.zeros(0); ID = np.zeros(0, int)
    n_id = 0

    def ajouter(k):
        nonlocal X, Y, UX, UY, KB, RE, ID, n_id
        p = _place(g, k, rng)
        if p is None:
            return None
        ux, uy = _direction(rng)
        X = np.append(X, p[0]); Y = np.append(Y, p[1]); UX = np.append(UX, ux); UY = np.append(UY, uy)
        KB = np.append(KB, k); RE = np.append(RE, -1.0); ID = np.append(ID, n_id)
        n_id += 1
        return p

    for _ in range(m.get("balles0", 1)):
        for k in range(K):
            ajouter(k)
    evts, frames = [], []
    for b in range(len(KB)):                       # sound from 0.1 s (check: no silence at the start)
        evts.append(Evenement(0.08 + 0.06 * b, "apparition", 0.5, int(KB[b]), *_px(m, X[b], Y[b])))
    renforts = [m["pas_renfort"] * (j + 1) for j in range(int((t_cible - 3.0) // m["pas_renfort"]))]
    j_r = 0
    vivantes = np.ones(K, bool)
    elim_t, elim_par = {}, {}
    n_frames = int(round(duree * fps))
    victoire_t = gagnant = carte_t = None
    point_final = (N / 2, N / 2)
    part_finale = 0.0
    lead, cand, cand_t, tetes = None, None, 0.0, []
    dernier_son, dernier_tete = -9.0, -9.0
    vague = []                                     # (time, y, x, team): cells of an eliminated color being taken over
    morte_k = -1
    conq_s = np.zeros(int(duree) + 2, int)
    for i in range(n_frames):
        t0, t1 = i / fps, (i + 1) / fps
        part = np.bincount(g.ravel(), minlength=K)[:K] / (N * N)
        # reinforcements: with catch-up, the color in last place gets a ball every pas_renfort s;
        # with speed, every color still in play gets one every 2 x pas_renfort s
        while j_r < len(renforts) and t0 >= renforts[j_r]:
            j_r += 1
            if victoire_t is not None:
                continue
            if regle == "remontee":
                qui = [int(np.argmin(np.where(vivantes, part, 9.0)))]
            else:
                qui = [k for k in range(K) if vivantes[k]] if j_r % 2 == 0 else []
            for dern in qui:
                if (KB == dern).sum() >= m.get("max_balles", 9):
                    continue
                p = ajouter(dern)
                if p is not None:
                    sx_, sy_ = _px(m, *p)
                    haut = notes[dern][-1]
                    evts.append(Evenement(t1, "renfort", 0.7, dern, sx_, sy_, {"son": "glass", "note": _plier(haut, 69, 81), "gain": 0.5, "id": int(ID[-1])}))
                    evts.append(Evenement(t1 + 0.08, "renfort", 0.7, dern, sx_, sy_, {"son": "glass", "note": _plier(haut + 7, 74, 86), "gain": 0.5}))
        # escalation: speed and blob size rise throughout
        p = min(1.0, t0 / t_cible)
        v_glob = m["v0"] * N * (1 + m["acc"] * p ** 1.3)
        off = _tache((m["tache0"] + (m["tache1"] - m["tache0"]) * p ** 2.5) * ech)
        ecart = m.get("son_ecart0", 0.17) + (m.get("son_ecart1", 0.045) - m.get("son_ecart0", 0.17)) * p ** 1.2
        V = np.full(len(KB), v_glob)
        if regle == "vitesse" and vivantes.sum() > 1:   # last place speeds up, first place slows down
            pv = np.where(vivantes, part, np.nan)
            V[KB == int(np.nanargmin(pv))] *= 1 + m.get("bonus", 0.4)
            V[KB == int(np.nanargmax(pv))] *= m.get("frein", 0.8)
        V = np.minimum(V, vmax)
        n_sub = max(1, int(math.ceil((V.max() if len(V) else 1.0) / fps / 0.4)))
        dt = 1.0 / fps / n_sub
        for s_ in range(n_sub):
            if not len(KB):
                break
            ts = t0 + (s_ + 1) * dt
            nx = X + UX * V * dt
            ny = Y + UY * V * dt
            sx, sy = np.sign(UX), np.sign(UY)
            # three probes at the ball's edge: horizontal, vertical, diagonal
            px = nx + sx * r_c
            mur_x = (px < 0) | (px >= N)
            ix = np.clip(px.astype(int), 0, N - 1); iy = np.clip(ny.astype(int), 0, N - 1)
            hx = ~mur_x & (g[iy, ix] != KB)
            qy = ny + sy * r_c
            mur_y = (qy < 0) | (qy >= N)
            jx = np.clip(nx.astype(int), 0, N - 1); jy = np.clip(qy.astype(int), 0, N - 1)
            hy = ~mur_y & (g[jy, jx] != KB)
            dxp = nx + sx * r_c * 0.7071
            dyp = ny + sy * r_c * 0.7071
            dans = (dxp >= 0) & (dxp < N) & (dyp >= 0) & (dyp < N)
            kx = np.clip(dxp.astype(int), 0, N - 1); ky = np.clip(dyp.astype(int), 0, N - 1)
            hd = dans & ~(hx | hy | mur_x | mur_y) & (g[ky, kx] != KB)
            for (h, cy_, cx_) in ((hx, iy, ix), (hy, jy, jx), (hd, ky, kx)):
                for b in np.nonzero(h)[0]:
                    if ts - RE[b] < 1 / 30:
                        continue                        # at most one blob every 1/30 s per ball (no flicker)
                    k = int(KB[b])
                    yy = cy_[b] + off[:, 0]
                    xx = cx_[b] + off[:, 1]
                    ok = (yy >= 0) & (yy < N) & (xx >= 0) & (xx < N)
                    yy, xx = yy[ok], xx[ok]
                    pris = g[yy, xx] != k
                    adv = KB != k
                    if adv.any():                       # never paint under an enemy ball
                        d2 = (xx[:, None] + 0.5 - X[adv][None, :]) ** 2 + (yy[:, None] + 0.5 - Y[adv][None, :]) ** 2
                        pris &= ~(d2 < rp2).any(axis=1)
                    if not pris.any():
                        continue
                    RE[b] = ts
                    g[yy[pris], xx[pris]] = k
                    n_pris = int(pris.sum())
                    conq_s[int(ts)] += n_pris
                    if ts - dernier_son >= ecart:
                        dernier_son = ts
                        cxp, cyp = float(cx_[b]) + 0.5, float(cy_[b]) + 0.5
                        w = notes[k]
                        note = w[min(len(w) - 1, max(0, int((1 - cyp / N) * len(w))))]
                        evts.append(Evenement(ts, "conquete", round(min(1.0, 0.45 + 0.03 * n_pris), 3), k, *_px(m, cxp, cyp),
                                              {"son": instr, "note": note, "texture": True, "gain": 0.75}))
            rx = hx | mur_x | hd
            ry = hy | mur_y | hd
            X = np.where(rx, X, nx)
            Y = np.where(ry, Y, ny)
            UX = np.where(rx, -UX, UX)
            UY = np.where(ry, -UY, UY)
            # angle noise on every bounce (trajectories never periodic), never too close to the axes
            rb = np.nonzero(rx | ry)[0]
            if len(rb):
                ang = np.arctan2(UY[rb], UX[rb]) + rng.uniform(-0.06, 0.06, len(rb))
                ux_, uy_ = np.cos(ang), np.sin(ang)
                ux_ = np.where(ux_ >= 0, 1, -1) * np.maximum(np.abs(ux_), 0.3)
                uy_ = np.where(uy_ >= 0, 1, -1) * np.maximum(np.abs(uy_), 0.3)
                nrm = np.hypot(ux_, uy_)
                UX[rb], UY[rb] = ux_ / nrm, uy_ / nrm
        # wave: the eliminated color's cells go to its neighbors, from the edge inward
        if vague:
            fait = [v for v in vague if v[0] <= t1]
            if fait:
                a_ = np.array([(v[1], v[2], v[3]) for v in fait], dtype=np.int64)
                encore = g[a_[:, 0], a_[:, 1]] == morte_k          # a ball may have repainted it meanwhile
                g[a_[encore, 0], a_[encore, 1]] = a_[encore, 2]
                vague = [v for v in vague if v[0] > t1]
        part = np.bincount(g.ravel(), minlength=K)[:K] / (N * N)
        # elimination line (one elimination at a time: the next waits for the wave to end)
        L = ligne(m, t1, t_sprint, t_cible)
        if not vague and vivantes.sum() > 1:
            sous = [k for k in range(K) if vivantes[k] and part[k] < max(L, m["seuil_elim"])]
            if sous:
                k = min(sous, key=lambda q: part[q])
                vivantes[k] = False
                elim_t[k] = round(t1, 4)
                for b in np.nonzero(KB == k)[0]:
                    evts.append(Evenement(t1, "eclat", 0.8, k, *_px(m, X[b], Y[b]), {"son": "pop", "note": 74 + 2 * (b % 4), "gain": 0.7}))
                garde = KB != k
                X, Y, UX, UY, KB, RE, ID = X[garde], Y[garde], UX[garde], UY[garde], KB[garde], RE[garde], ID[garde]
                morte = g == k
                d, (iy_, ix_) = ndimage.distance_transform_edt(morte, return_indices=True)
                ys, xs = np.nonzero(morte)
                dd = d[ys, xs]
                cible = g[iy_[ys, xs], ix_[ys, xs]].astype(int)
                dl = t1 + m.get("vague", 0.7) * dd / max(1.0, float(dd.max()) if len(dd) else 1.0)
                vague = list(zip(dl.tolist(), ys.tolist(), xs.tolist(), cible.tolist()))
                morte_k = k
                heritier = int(np.argmax(np.bincount(cible, minlength=K))) if len(cible) else int(np.argmax(np.where(vivantes, part, -1)))
                elim_par[k] = heritier
                cx0, cy0 = (float(xs.mean()) + 0.5, float(ys.mean()) + 0.5) if len(ys) else (N / 2, N / 2)
                sx_, sy_ = _px(m, cx0, cy0)
                evts.append(Evenement(t1, "elimination", 1.0, k, sx_, sy_, {"son": "cloche", "note": _plier(notes[k][0], 55, 66), "gain": 1.0, "par": heritier, "cases": int(len(ys))}))
                evts.append(Evenement(t1, "casse", 0.8, k, sx_, sy_))
                # rising cascade for the heir during the wave
                w = notes[heritier]
                for j in range(9):
                    evts.append(Evenement(t1 + 0.1 + j * m.get("vague", 0.7) / 9, "vague", 0.7, heritier, sx_, sy_,
                                          {"son": instr, "note": w[j % len(w)] + 12 * (j // len(w)), "gain": 0.7}))
                if vivantes.sum() == 1 and victoire_t is None:
                    victoire_t = round(t1, 4)
                    gagnant = int(np.nonzero(vivantes)[0][0])
                    carte_t = round(float(dl.max()) if len(dl) else t1, 4)
                    point_final = (cx0, cy0)
                    part_finale = float(part[k])
                    evts.append(Evenement(min(carte_t + 0.03, duree - 0.6), "victoire", 1.0, gagnant, 540, 810, {"notes": accord_victoire(m)}))
        # lead, based on the displayed percentages: a color must stay ahead for 0.4 s
        aff = np.round(part * 100).astype(int)
        top = int(np.argmax(np.where(vivantes, part, -1)))
        if lead is None:                           # first leader: ahead on screen for 0.4 s (no sound)
            if all(aff[top] > aff[j] for j in range(K) if j != top and vivantes[j]):
                if cand != top:
                    cand, cand_t = top, t1
                elif t1 - cand_t >= 0.4:
                    lead, cand = top, None
            else:
                cand = None
        elif victoire_t is None and top != lead and aff[top] > aff[lead]:
            if cand != top:
                cand, cand_t = top, t1
            elif t1 - cand_t >= 0.4:
                lead, cand = top, None
                tetes.append((round(t1, 3), top))
                if t1 - dernier_tete >= 1.5:          # marked sound, at most one every 1.5 s
                    dernier_tete = t1
                    n0 = _plier(notes[top][-1], 60, 71)
                    evts.append(Evenement(t1, "tete", 0.8, top, 540, Y_BARRES, {"son": "cloche", "note": n0, "gain": 0.5}))
                    evts.append(Evenement(t1 + 0.04, "tete", 0.7, top, 540, Y_BARRES, {"son": "glass", "note": _plier(n0 + 12, 72, 84), "gain": 0.35}))
        else:
            cand = None
        if victoire_t is not None:
            lead = gagnant
        b_ = np.stack([X, Y, KB, ID]).T.astype(np.float32) if len(KB) else np.zeros((0, 4), np.float32)
        frames.append({"g": g.copy(), "b": b_, "s": tuple(round(float(x), 4) for x in part), "lead": lead,
                       "viv": tuple(bool(v) for v in vivantes), "L": round(L, 4), "en_jeu": int(len(KB))})
    parts = np.array([f["s"] for f in frames])
    evts = [e for e in evts if e.t < duree]
    evts.sort(key=lambda e: e.t)
    sons = np.zeros(int(duree) + 1, int)
    for e in evts:
        if e.type == "conquete":
            sons[int(e.t)] += 1
    meta = {"victoire_t": victoire_t, "carte_t": carte_t, "seed": seed, "gagnant": gagnant, "elim_t": elim_t,
            "elim_par": elim_par, "tetes": tetes, "conq_s": conq_s.tolist(), "sons_s": sons.tolist(),
            "t_sprint": t_sprint, "t_cible": t_cible, "N": N, "K": K, "point_final": point_final, "part_finale": part_finale,
            "parts_s": parts[::fps].round(4).tolist(), "instrument": instr,
            "ecart_max": float(np.abs(parts[: int(t_sprint * fps)] - 1.0 / K).max()) if t_sprint > 0 else 0.0}
    return Enregistrement(fps, duree, frames, evts, meta)


# ------------------------------------------------------------------ director

def _fenetre(D):
    """Victory window: within the last 10%, 1.8 to 4 s before the end."""
    return max(0.9 * D, D - 4.0), D - 1.8


def score(enr, recette):
    meta = enr.meta
    D = enr.duree
    vt = meta.get("victoire_t")
    if vt is None:
        return -100.0
    lo, hi = _fenetre(D)
    s = 40.0
    if vt < lo:
        s -= 40 + 10 * (lo - vt)
    elif vt > hi:
        s -= 40 + 10 * (vt - hi)
    s -= 3 * abs(vt - meta["t_cible"])              # as close as possible to the target (~2.6 s of ending)
    K = meta["K"]
    tetes = [t for t, _ in meta["tetes"]]
    n = len(tetes)
    s += 4 * min(n, 7)                              # lead changes
    s -= 3 * max(0, n - D / 4)                      # not a lead change every 2 s (unreadable)
    if any(0.55 * D <= t <= vt for t in tetes):
        s += 6
    if any(0.75 * D <= t <= vt for t in tetes):
        s += 6                                      # late lead change
    if n and tetes[0] > 0.45 * D:
        s -= 8                                      # nothing moves during the first half
    tard = sum(1 for t in tetes if 0.6 * D <= t <= vt)
    s += 2 * min(tard, 4)
    s += 2 * min(3, len({k for _, k in meta["tetes"]}) - 1)   # several colors have led
    # spectacular victory: the last wave takes over a large share of the map
    s += min(6.0, 12 * meta.get("part_finale", 0.0))
    # winner comes from behind: it was not leading at three quarters
    fr = enr.frames[min(len(enr.frames) - 1, int(0.75 * D * enr.fps))]
    if fr["lead"] != meta["gagnant"]:
        s += 5
    # tight battle: nobody runs away before the sprint, but things move (visible gap)
    em = meta.get("ecart_max", 0.0)
    s -= 60 * max(0.0, em - (0.12 if K == 2 else 0.1))
    s -= 40 * max(0.0, 0.03 - em)
    # intermediate eliminations: late, spaced out
    ts = sorted(meta["elim_t"].values())
    if ts and ts[0] < 0.75 * D:
        s -= 20 * (0.75 * D - ts[0]) / D * 4
    for a, b in zip(ts, ts[1:]):
        if b - a < 1.6:
            s -= 6
    # sound escalation: notes per second between 80 and 92% of the video vs the first 5 seconds
    so = meta["sons_s"]
    debut = sum(so[:5]) / 5
    fin = sum(so[int(0.8 * D):int(0.92 * D)]) / max(1, int(0.92 * D) - int(0.8 * D))
    if fin < 1.8 * max(1.0, debut):
        s -= 15
    # no silence longer than one second in the texture before the victory
    if min(so[1:max(2, int(vt))]) == 0:
        s -= 12
    return round(s, 2)


def corriger(recette, enrs):
    m = recette["mecanique"]
    D = recette["duree"]
    vts = sorted(e.meta["victoire_t"] for e in enrs if e.meta["victoire_t"] is not None)
    lo, hi = _fenetre(D)
    if len(vts) < len(enrs) / 2:
        m["sprint"] = round(m["sprint"] + 2, 1)
        return f"no victory on {len(enrs) - len(vts)} seeds: sprint {m['sprint']} s"
    med = vts[len(vts) // 2]
    if med < lo:
        m["forme"] = round(min(3.0, m.get("forme", 1.6) + 0.4), 2)
        return f"victory too early ({med:.1f} s): line slower at the start (shape {m['forme']})"
    if med > hi:
        m["sprint"] = round(m["sprint"] + 2, 1)
        return f"victory too late ({med:.1f} s): the line starts rising earlier (sprint {m['sprint']} s)"
    tetes = sorted(len(e.meta["tetes"]) for e in enrs)
    # pas_renfort and K are written in the hook: never corrected here
    if tetes[len(tetes) // 2] > D / 4:
        m["tache0"] = round(max(1.5, m["tache0"] - 0.5), 2)
        return f"too many lead changes: smaller blob at the start ({m['tache0']})"
    if tetes[len(tetes) // 2] < 3:
        m["tache0"] = round(m["tache0"] + 0.5, 2)
        m["bonus"] = round(m.get("bonus", 0.4) + 0.15, 2)
        return f"few lead changes: blob {m['tache0']}, last-place bonus {m['bonus']}"
    ems = sorted(e.meta.get("ecart_max", 0) for e in enrs)
    if ems[len(ems) // 2] > 0.12:
        m["bonus"] = round(m.get("bonus", 0.4) + 0.15, 2)
        m["tache0"] = round(max(1.5, m["tache0"] - 0.5), 2)
        return f"one color runs away before the sprint: blob {m['tache0']}, bonus {m['bonus']}"
    m["sprint"] = round(m["sprint"] + 1, 1)
    return f"sprint {m['sprint']} s"


# ------------------------------------------------------------------ drawing

def _rgb(hexa):
    h = hexa.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


_CACHE = {}


def _grille(N, c):
    """Multiplier (side x side) that darkens the last row and column of pixels of each cell: crisp cells."""
    cle = ("grille", N, c)
    if cle not in _CACHE:
        cote = N * c
        a = np.ones((cote, cote), np.float32)
        if c >= 6:
            bord = (np.arange(cote) % c) == c - 1
            a[bord, :] *= 0.72
            a[:, bord] *= 0.72
        _CACHE[cle] = a[:, :, None]
    return _CACHE[cle]


def _evts(ctx):
    """Events used by the drawing, stored once per video."""
    memo = ctx["memo"]
    if "evts" not in memo:
        d = {}
        for e in ctx["enr"].evenements:
            if e.type in ("renfort", "elimination", "eclat", "tete") and not (e.type == "renfort" and "id" not in e.info) \
                    and not (e.type == "tete" and e.info.get("son") != "cloche"):
                d.setdefault(e.type, []).append(e)
        memo["evts"] = d
    return memo["evts"]


def _carte(c, etat, ctx, eqs):
    enr = ctx["enr"]
    meta = enr.meta
    N = meta["N"]
    cs = _cell(N)
    x0, y0 = _origine(N)
    i, t = ctx["i"], ctx["t"]
    pal = np.array([_rgb(h) for _, h in eqs], np.float32)
    g = etat["g"]
    img = pal[g]
    # cells repainted in the last 6 frames: white flash that fades out
    flash = np.zeros((N, N), np.float32)
    for j in range(6):
        if i - j - 1 < 0:
            break
        ch = enr.frames[i - j]["g"] != enr.frames[i - j - 1]["g"]
        flash = np.maximum(flash, ch * (0.62 * (1 - j / 6)))
    # victory: light waves starting from the last point of the battle
    ct = meta.get("carte_t")
    if ct is not None and t >= meta["victoire_t"]:
        yy, xx = np.mgrid[0:N, 0:N]
        cx0, cy0 = meta["point_final"]
        d = np.hypot(xx + 0.5 - cx0, yy + 0.5 - cy0) / N
        u = (d * 3.2 - (t - meta["victoire_t"]) * 1.6) % 1.0
        onde = np.clip(1 - np.abs(u - 0.5) * 6, 0, 1) ** 2 * min(1.0, (t - meta["victoire_t"]) / 0.4)
        flash = np.maximum(flash, 0.42 * onde)
    img = img + (255 - img) * flash[:, :, None]
    big = np.repeat(np.repeat(img, cs, axis=0), cs, axis=1) * _grille(N, cs)
    rgba = np.empty((N * cs, N * cs, 4), np.uint8)
    rgba[:, :, :3] = np.clip(big, 0, 255)
    rgba[:, :, 3] = 255
    im = R.skia.Image.fromarray(rgba)
    cote = N * cs
    # soft shadow under the map, then the map, then a thin border
    om = R.peinture("#000000", 0.45)
    om.setMaskFilter(R.skia.MaskFilter.MakeBlur(R.skia.kNormal_BlurStyle, 14))
    c.drawRect(R.skia.Rect.MakeXYWH(x0, y0 + 8, cote, cote), om)
    c.drawImage(im, x0, y0)
    c.drawRect(R.skia.Rect.MakeXYWH(x0 - 2, y0 - 2, cote + 4, cote + 4), R.peinture("#ffffff", 0.35, trait=3))


def _balles(c, etat, ctx, eqs):
    enr = ctx["enr"]
    m = ctx["recette"]["mecanique"]
    i = ctx["i"]
    r = m["r_px"]
    # trail: positions of the same balls over the previous 5 frames
    hist = []
    for j in range(1, 6):
        if i - j < 0:
            break
        hist.append({int(b[3]): (b[0], b[1]) for b in enr.frames[i - j]["b"]})
    for b in etat["b"]:
        x, y = _px(m, b[0], b[1])
        k, bid = int(b[2]), int(b[3])
        hexa = eqs[k][1]
        pts = [(x, y)]
        for h in hist:
            if bid in h:
                pts.append(_px(m, *h[bid]))
        for a_, (p, q) in enumerate(zip(pts, pts[1:])):
            pt = R.peinture("#ffffff", 0.32 * (1 - a_ / 5), trait=r * 1.3 * (1 - a_ / 6))
            pt.setStrokeCap(R.skia.Paint.kRound_Cap)
            c.drawLine(p[0], p[1], q[0], q[1], pt)
        c.drawCircle(x + 2, y + 3, r + 2, R.peinture("#000000", 0.45))
        c.drawCircle(x, y, r + 3, R.peinture("#ffffff"))
        c.drawCircle(x, y, r, R.peinture(hexa))
        c.drawCircle(x, y, r + 3, R.peinture("#000000", 0.55, trait=1.5))
        c.drawCircle(x - r * 0.32, y - r * 0.35, r * 0.3, R.peinture("#ffffff", 0.55))


def _effets(c, etat, ctx, eqs, noir):
    """Reinforcements ("+1" rising, ring), bursts of an eliminated color's balls."""
    t = ctx["t"] + 1.0 / ctx["enr"].fps             # frame i shows the state at (i+1)/fps, like the events
    ev = _evts(ctx)
    for e in ev.get("renfort", []):
        dt = t - e.t
        if 0 <= dt < 0.9:
            hexa = eqs[e.corps][1]
            c.drawCircle(e.x, e.y, 14 + 70 * dt, R.peinture("#ffffff", 0.9 * (1 - dt / 0.9), trait=5))
            a = min(1.0, dt / 0.12) * min(1.0, (0.9 - dt) / 0.3)
            R.texte(c, "+1", e.x, e.y - 34 - 50 * dt, 54, "#ffffff", hexa, alpha=a, ep=9)
    for e in ev.get("eclat", []):
        dt = t - e.t
        if 0 <= dt < 0.6:
            hexa = eqs[e.corps][1]
            for q in range(8):
                a = q * math.tau / 8
                rr = 16 + 140 * dt
                c.drawCircle(e.x + rr * math.cos(a), e.y + rr * math.sin(a), 6 * (1 - dt / 0.6) + 1, R.peinture(hexa, 1 - dt / 0.6))
            c.drawCircle(e.x, e.y, 14 + 90 * dt, R.peinture("#ffffff", 0.8 * (1 - dt / 0.6), trait=4))


def _couronne(c, x, y, s, hexa, a=1.0):
    p = R.skia.Path()
    p.moveTo(x - s, y + s * 0.55)
    p.lineTo(x - s, y - s * 0.35)
    p.lineTo(x - s * 0.5, y + s * 0.1)
    p.lineTo(x, y - s * 0.6)
    p.lineTo(x + s * 0.5, y + s * 0.1)
    p.lineTo(x + s, y - s * 0.35)
    p.lineTo(x + s, y + s * 0.55)
    p.close()
    c.drawPath(p, R.peinture("#000000", 0.6 * a, trait=5))
    c.drawPath(p, R.peinture(hexa, a))


def _droite(c, txt, x_droite, y, taille, hexa, noir, alpha=1.0):
    w = R._police(int(taille)).measureText(txt)
    R.texte(c, txt, x_droite - w, y, taille, hexa, noir, align="gauche", alpha=alpha)
    return w


def _bandeau(c, cx, cy, w, h, a):
    """Dark banner behind a text placed on the map (readable even on its own color)."""
    rr = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeXYWH(cx - w / 2, cy - h / 2, w, h), 28, 28)
    c.drawRRect(rr, R.peinture("#000000", 0.5 * a))


def _devant(etat, k):
    """True if color k is the recorded leader (0.4 s ahead on screen: the crown does not flicker and follows the
    bell; none before the first takeover of the lead)."""
    return etat["viv"][k] and etat["lead"] == k


def _pulse(ctx, k):
    """0..1: color k has just taken the lead (0.6 s)."""
    t = ctx["t"] + 1.0 / ctx["enr"].fps
    for e in _evts(ctx).get("tete", []):
        if e.corps == k and 0 <= t - e.t < 0.6:
            return 1 - (t - e.t) / 0.6
    return 0.0


def _billes(c, x, y, n, hexa, sens=1):
    for q in range(n):
        xx = x + sens * q * 20
        c.drawCircle(xx, y, 7.5, R.peinture("#ffffff"))
        c.drawCircle(xx, y, 5.5, R.peinture(hexa))


def _barres2(c, etat, ctx, eqs, blanc, noir):
    """Two colors: tug-of-war bar, red elimination zones advancing from both ends."""
    s = etat["s"]
    viv = etat["viv"]
    L = etat["L"] if all(viv) else 0.0           # victory clears the zones: the winner fills the bar
    x0, x1 = 110.0, 910.0
    W = x1 - x0
    y = Y_BARRES + 85
    h = 62
    xm = x0 + W * s[0]
    rr = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(x0, y, x1, y + h), 18, 18)
    c.save()
    c.clipRRect(rr, True)
    c.drawRect(R.skia.Rect.MakeLTRB(x0, y, xm, y + h), R.peinture(eqs[0][1]))
    c.drawRect(R.skia.Rect.MakeLTRB(xm, y, x1, y + h), R.peinture(eqs[1][1]))
    if L > 0.001:
        wl = W * L
        for (a_, b_) in ((x0, x0 + wl), (x1 - wl, x1)):
            c.save()
            c.clipRect(R.skia.Rect.MakeLTRB(a_, y, b_, y + h))
            c.drawRect(R.skia.Rect.MakeLTRB(a_, y, b_, y + h), R.peinture(ROUGE, 0.8))
            pz = R.peinture("#000000", 0.28, trait=5)           # hatching: forbidden zone
            for q in range(int(a_) - h, int(b_) + h, 22):
                c.drawLine(q, y + h, q + h, y, pz)
            c.restore()
    c.restore()
    c.drawRRect(rr, R.peinture("#ffffff", 0.85, trait=3))
    c.drawLine(x0 + W / 2, y - 10, x0 + W / 2, y + h + 10, R.peinture(blanc, 0.6, trait=3))
    c.drawLine(xm, y - 8, xm, y + h + 8, R.peinture("#ffffff", trait=7))
    c.drawLine(xm, y - 8, xm, y + h + 8, R.peinture("#000000", 0.5, trait=2))
    if L > 0.001:
        for xl in (x0 + W * L, x1 - W * L):
            c.drawLine(xl, y - 16, xl, y + h + 16, R.peinture(ROUGE, trait=5))
        if W * L > 70:
            R.texte(c, "OUT", x0 + W * L / 2, y + h / 2 + 12, 32, "#ffffff", "#000000", alpha=0.95)
            R.texte(c, "OUT", x1 - W * L / 2, y + h / 2 + 12, 32, "#ffffff", "#000000", alpha=0.95)
    # names and percentages above, balls in play below
    txs = [f"{eqs[0][0]} {round(s[0] * 100)}%" if viv[0] else f"{eqs[0][0]} OUT",
           f"{round(s[1] * 100)}%" + f" {eqs[1][0]}" if viv[1] else f"OUT {eqs[1][0]}"]
    base = 58.0                                   # both labels and the crown always fit in 800 px
    while base > 36 and sum(R._police(int(base * 1.12)).measureText(x) for x in txs) + 90 > W:
        base -= 2
    for k in (0, 1):
        hexa = eqs[k][1]
        tx = txs[k]
        ta = base * (1 + 0.12 * _pulse(ctx, k))
        if k == 0:
            w = R.texte(c, tx, x0, y - 22, ta, hexa, SOMBRE, align="gauche")
            xc = x0 + w + 34
        else:
            w = _droite(c, tx, x1, y - 22, ta, hexa, SOMBRE)
            xc = x1 - w - 34
        if _devant(etat, k):
            _couronne(c, xc, y - 44, 20, "#ffd23f")
    n0 = sum(1 for b in etat["b"] if int(b[2]) == 0)
    n1 = sum(1 for b in etat["b"] if int(b[2]) == 1)
    _billes(c, x0 + 10, y + h + 34, n0, eqs[0][1], 1)
    _billes(c, x1 - 10, y + h + 34, n1, eqs[1][1], -1)


def _barres_n(c, etat, ctx, eqs, blanc, noir):
    """3 or 4 colors: one row per color (name, bar, %), vertical red elimination line."""
    s, viv, L = etat["s"], etat["viv"], etat["L"]
    K = len(eqs)
    if sum(viv) == 1:
        L = 0.0
    h = 74 if K == 3 else 58
    y0 = Y_BARRES + 14
    xb0, xb1 = 300.0, 790.0
    echelle = 0.6
    nb = [sum(1 for b in etat["b"] if int(b[2]) == k) for k in range(K)]
    for k in range(K):
        nom, hexa = eqs[k]
        yc = y0 + h * k + h / 2
        a = 1.0 if viv[k] else 0.35
        if _devant(etat, k):
            rr = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(66, yc - h / 2 + 3, 930, yc + h / 2 - 3), 14, 14)
            c.drawRRect(rr, R.peinture(hexa, 0.16 + 0.25 * _pulse(ctx, k)))
            _couronne(c, 84, yc - 2, 15, "#ffd23f")
        R.texte(c, nom, 110, yc + 14, 40, hexa, SOMBRE, align="gauche", alpha=a)
        trk = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(xb0, yc - 15, xb1, yc + 15), 15, 15)
        c.drawRRect(trk, R.peinture(blanc, 0.12))
        w = (xb1 - xb0) * min(1.0, s[k] / echelle)
        if w > 1 and viv[k]:
            c.drawRRect(R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(xb0, yc - 15, xb0 + max(30.0, w), yc + 15), 15, 15),
                        R.peinture(hexa, a))
        for q in range(nb[k]):
            c.drawCircle(xb0 + 16 + q * 17, yc, 5, R.peinture("#ffffff", 0.9))
        pc = f"{round(s[k] * 100)}%" if viv[k] else "OUT"
        _droite(c, pc, 910, yc + 14, 40 * (1 + 0.12 * _pulse(ctx, k)), blanc if viv[k] else ROUGE, noir, alpha=1.0 if viv[k] else 0.8)
    if L > 0.001:
        xl = xb0 + (xb1 - xb0) * min(1.0, L / echelle)
        c.drawLine(xl, y0 - 6, xl, y0 + h * K + 4, R.peinture(ROUGE, trait=5))
        R.texte(c, "OUT LINE", xl, y0 - 12, 26, ROUGE, noir)


def dessiner(c, etat, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st, txt = rec["mecanique"], rec["style"], rec["texte"]
    t = ctx["t"]
    meta = enr.meta
    pal = PALETTES[st["palette"]]
    blanc = pal["texte"]
    noir = "#000000" if blanc != "#1d1d1d" else "#ffffff"
    eqs = equipes(m)
    _carte(c, etat, ctx, eqs)
    x0, y0 = _origine(m["N"])
    cote = _cell(m["N"]) * m["N"]
    c.save()
    c.clipRect(R.skia.Rect.MakeXYWH(x0, y0, cote, cote))
    _balles(c, etat, ctx, eqs)
    _effets(c, etat, ctx, eqs, noir)
    c.restore()
    _accroche(c, rec)
    if m["K"] == 2:
        _barres2(c, etat, ctx, eqs, blanc, noir)
    else:
        _barres_n(c, etat, ctx, eqs, blanc, noir)
    cx_c = GX0 + GCOTE / 2
    cy_c = GY0 + GCOTE / 2
    vt = meta.get("victoire_t")
    # intermediate eliminations: "BLUE IS OUT!", the most recent only, never with the final text
    te = t + 1.0 / enr.fps
    recentes = [e for e in _evts(ctx).get("elimination", []) if 0 <= te - e.t < 1.5 and (vt is None or te < vt)]
    for e in recentes[-1:]:
        dt = te - e.t
        nom, hexa = eqs[e.corps]
        a = min(1.0, dt / 0.15) * min(1.0, (1.5 - dt) / 0.4)
        ta = R.ajuster(f"{nom} IS OUT!", 720, 104) * (1 + 0.1 * math.exp(-dt * 8))
        _bandeau(c, cx_c, cy_c, 780, ta * 1.5, a)
        R.texte(c, f"{nom} IS OUT!", cx_c, cy_c + ta * 0.36, ta, hexa, SOMBRE, alpha=a)
    if vt is not None and te >= vt + 0.25:
        dt = te - vt - 0.25
        a = min(1.0, dt / 0.2)
        ech = 1 + 0.12 * math.exp(-dt * 5) * math.cos(dt * 14)
        nom, hexa = eqs[meta["gagnant"]]
        l2 = txt.get("final") or "TAKES THE MAP!"
        t1 = R.ajuster(nom, 700, 170) * ech
        t2 = R.ajuster(l2, 700, 92) * ech
        _bandeau(c, cx_c, cy_c + 10, 780, 330 * ech, a)
        R.texte(c, nom, cx_c, cy_c - 10, t1, hexa, SOMBRE, alpha=a, ep=max(10, t1 * 0.16))
        R.texte(c, l2, cx_c, cy_c + 95, t2, "#ffffff", SOMBRE, alpha=a)


# ------------------------------------------------------------------ texts

def accroches(m, rng):
    """Hooks written for this generator: the rule in one line, readable in 2 s."""
    K = m["K"]
    pas = f"{m['pas_renfort']:g}"
    noms = [n.capitalize() for n, _ in equipes(m)]
    cands = [
        "Each ball paints the map. Pick your color",
        f"{K} colors, 1 map. Every bounce steals cells",
        "Bounce off a color and it becomes yours",
        "The red line rises. Fall below it and you're out",
    ]
    if m.get("regle", "remontee") == "remontee":
        cands += [f"Last place gets a new ball every {pas} seconds", f"Every {pas} s the losing color gets one more ball"]
    else:
        cands += ["The losing color's balls always move faster", "Fall behind and your balls speed up"]
    if K == 2:
        cands += [f"{noms[0]} or {noms[1]}? Every bounce steals cells", f"{noms[0]} vs {noms[1]}. Only one keeps the map"]
    else:
        cands += [f"{K} colors fight for one map. Pick yours", f"{K} colors, one map. Stay above the red line"]
    return [a for a in cands if _taille_accroche(a, 54) and _taille_accroche(a, 64)]


def _taille_accroche(a, defaut):
    """Hook size closest to the style's one that gives 1 or 2 lines with no single word on the 2nd line
    (the R.accroche split is greedy: "... Pick your / color")."""
    for d in (0, -2, 2, -4, 4, -6, 6, -8, 8, -10):
        t = defaut + d
        ls = R.lignes(a, 900, t)
        if len(ls) == 1 or (len(ls) == 2 and len(ls[1].split()) >= 2):
            return t
    return None


def _accroche(c, rec):
    txt = rec["texte"]
    defaut = txt.get("taille", 64 if txt.get("style", "contour") != "etiquette" else 54)
    t = _taille_accroche(txt["accroche"], defaut) or defaut
    R.accroche(c, dict(rec, texte=dict(txt, taille=t)), y0=250)


def legende(r):
    m = r["mecanique"]
    noms = [n.lower() for n, _ in equipes(m)]
    if m["K"] == 2:
        return f"Team {noms[0]} or team {noms[1]}? Call the winner before the red line closes 👀"
    return f"{m['K']} colors, one survivor. Call it before the red line closes 👀"


def famille(r):
    return "escalade"


def _instrument(r, rng, fixe=()):
    s = r["son"]
    if "son.instrument" in fixe and s.get("instrument") in TESSITURES:
        return
    try:
        from ..audio.samples import disponibles
        dispo = set(disponibles())
    except Exception:
        dispo = set()
    ok = [i for i in INSTRUMENTS if not i.startswith("vcsl_") or i in dispo]
    if s.get("instrument") not in ok:
        s["instrument"] = rng.choice(ok)


def ajuster(r, rng):
    """The format plays its own notes (one pentatonic scale per team): no melody, no ticks, no reveal; note density
    rises with the game (set in simuler)."""
    s = r["son"]
    s["declencheurs"] = []
    s["texture"] = False
    s["revelation"] = False
    s["mode"] = "territoire"
    s["acceleration"] = 0.0
    s["ecart_texture"] = 0.04
    for k in ("melodie", "teaser", "progression"):
        s.pop(k, None)
    _instrument(r, rng)
    s["instrument_final"] = "glass"
    s["gains"] = {"conquete": 0.55, "tete": 0.95, "renfort": 0.7, "elimination": 1.0, "casse": 0.8, "eclat": 0.6,
                  "vague": 0.75, "victoire": 1.0, "apparition": 0.5}
    s["casse_gain"] = 0.45
    s["reverb"] = max(0.2, s.get("reverb", 0.2))
    if r["style"].get("palette") == "mono":        # colored maps: a mono background adds nothing
        r["style"]["palette"] = "neon"
    r["style"]["motif"] = "degrade"


def normaliser(r, fixe, rng):
    """A value set by hand (number of teams, instrument): layout and sprint for ITS number of teams."""
    m = r["mecanique"]
    K = m["K"]
    ok = ["bandes", "diagonale"] if K == 2 else (["secteurs", "bandes"] if K == 3 else ["quadrants", "secteurs"])
    if m.get("disposition") not in ok and "mecanique.disposition" not in fixe:
        m["disposition"] = rng.choice(ok)
    if "mecanique.sprint" not in fixe:
        m["sprint"] = {2: 12.0, 3: 15.0, 4: 18.0}.get(K, 15.0)
    if "mecanique.balles0" not in fixe:
        m["balles0"] = 2 if K == 2 else 1
    # variant coming from another format (which keeps son.mode and son.melodie): this format plays its own notes
    son = r["son"]
    son["mode"] = "territoire"
    for k in ("melodie", "teaser", "progression"):
        son.pop(k, None)
    for cle, val in (("declencheurs", []), ("texture", False), ("revelation", False)):
        if f"son.{cle}" not in fixe:
            son[cle] = val
    _instrument(r, rng, fixe)
