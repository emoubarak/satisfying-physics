"""Format "sable" (sand): rainbow sand poured by funnels fills a jar, a glass, a bottle or a flask, color layer
after color layer, up to the line ("FULL!").

Physics: cellular sand ("falling sand") on a grid of 290 x 372 cells of 3 px, using the Margolus neighborhood
(2 x 2 blocks shifted by one cell at each step, fully vectorized in numpy): a grain falls if the cell below is free,
otherwise it slides diagonally (piles at 45°), with a little randomly drawn friction; no grain passes between two
diagonal wall cells. 3 steps per frame: a grain falls 9 px per frame.
Closed-loop flow: at each step, the flow aims at exactly the number of grains missing to reach the line (capacity =
cells under the line reachable by falling), spread over an accelerating profile (x3.5 to x5.5); the funnels open
one by one and sweep their zone faster and faster. The color changes every capacity / N grains: layers of equal
volume, closer and closer in time. At the end, the funnels fill the hollows (leveling): the last grain lands and
the sand reaches the line 2.2 s before the end.

Sound (estimated "sand in bulk" recipe, never tested): not one sound per grain. Per frame, the grains that have just
landed give a few sound grains (`grain`, texture, proportional rate, amplitude as a square root); a rain of soft
notes whose pitch rises with the fill level (like a bottle being filled); a note at each new color (rising
pentatonic scale); a victory chord, a lid or stopper that snaps.
The recorded grains are frame-to-frame differences (cells that change) and a full frame every 300 frames: the
simulation that is played is exactly the one that is seen, without replaying it at render time.
"""
from __future__ import annotations

import colorsys
import functools
import math
import random

import numpy as np

from ..audio.melodies import gamme_pentatonique
from ..recording import Enregistrement, Evenement
from .. import render as R
from ..style import PALETTES

NOM = "sand"
SEUIL = 30.0
HASHTAGS = ["#sandart", "#fallingsand"]

C = 3                       # pixels per cell
GX, GY = 60, 380            # top-left corner of the grid on screen
GW, GH = 290, 372           # cells: x 60-930, y 380-1496 (nothing under the button column x > 930)
XC = 145.0                  # vessel axis (column), x = 495 px
R_BOT = 345                 # last inner row (bottom at y 1415)
R_EMIT = 22                 # row where grains are born (funnel outlets, y 446)
RAIL_Y = 396.0
SOUS = 3                    # Margolus steps per frame: a grain falls 3 cells (9 px) per frame
AVAL = 3                    # slide-only steps around the corners (sand does not pile up there)
EBOUL = 6                   # collapse passes per frame (pile slope brought down to 45° at most)
TAPES = (0.0, 0.32)         # final settling: two light taps on the vessel (s after the last grain lands)
TASSE = 0.6                 # minimum settling duration (s)
# sound of landed grains, per second at the final flow (proportional to landed grains): (rate, gain)
SON = {"grain": (8.0, 0.1), "picot": (11.0, 0.5), "eclat": (0.6, 4.4, 0.55)}
PRE = 2.6                   # seconds played before frame 0: a stream is already falling, a small pile colors the bottom
CLE = 300                   # one full grid frame every CLE frames (direct access for previews)
RAMPE = 1.0                 # gradual opening of a funnel (s)
LARG_MAX = {True: 9, False: 7}   # maximum stream width (cells), with or without a neck
OBJETS = {"bocal": "jar", "verre": "glass", "bouteille": "bottle", "fiole": "flask"}
COL = ("bouteille", "fiole")    # vessels with a neck: a single funnel above the neck


# ------------------------------------------------------------------ design space

def _instruments():
    out = ["kalimba", "glass"]
    try:
        from ..audio.samples import disponibles
        d = disponibles()
        out += [i for i in ("vcsl_glock", "vcsl_kalimba", "vcsl_marimba") if i in d]
    except Exception:
        pass
    return out


def espace(rng):
    forme = rng.choice(["bocal", "bocal", "verre", "bouteille", "fiole"])
    col = forme in COL
    instr = _instruments()
    return {
        "forme": forme,
        "couches": rng.choice([8, 10, 12, 12, 16]),       # number of colors (= layers of equal volume)
        "teintes": rng.choice(["arcenciel", "arcenciel", "pastel", "coucher", "ocean", "bonbon"]),
        "buses": 1 if col else rng.choice([2, 3, 3, 4]),  # funnels open at the end (one more at each step)
        "motif": "plat" if col else rng.choice(["plat", "vagues", "vagues"]),   # vagues: sand mountains
        "coins": 0 if col else rng.choice([0, 0, 1, 2, 3]),   # corner obstacles that split the streams
        # final flow / initial flow (ramp-up); a single funnel at the neck: 4.5 at most (at 5.5 over 62 s, the
        # bottle finished 1.5 to 1.9 s too late, measured)
        "debit": rng.choice([3.5, 4.5] if col else [3.5, 4.5, 5.5]),
        "frottement": rng.choice([0.1, 0.2, 0.3]),        # share of diagonal slides held back at each step
        "periode": [rng.choice([2.4, 2.8]), 0.9] if col else [rng.choice([4.5, 5.5, 6.5]), rng.choice([1.4, 1.8])],
        "niveau": 0.0,                                    # final share of the volume poured while filling the hollows (tuned)
        "instrument": rng.choice(instr),                  # note of each new color
        "eclat": rng.choice([i for i in instr if i != "vcsl_marimba"] or ["glass"]),   # rain of soft notes
        "tonique": rng.choice([0, 2, 5, 7, 9]),
        "note_grain": rng.choice([84, 88, 92]),
        "fin_apres": 2.2,                                 # the last grain lands 2.2 s before the end
        # end of pouring -> end of settling (tuned by corriger), measured on 10 recipes per shape
        "avance": {"bocal": 1.5, "verre": 1.2, "bouteille": 1.5, "fiole": 1.1}[forme],
    }


def famille(r):
    return "escalade"


# ------------------------------------------------------------------ geometry

def _profil(forme):
    """Inner height H (cells) and fill-line height, per shape."""
    return {"bocal": (262, 225), "verre": (262, 225), "bouteille": (300, 277), "fiole": (300, 244)}[forme]


def _w(forme, h):
    h = np.asarray(h, dtype=float)

    def coin(W, Rc):
        return W - Rc + np.sqrt(np.maximum(0.0, Rc ** 2 - (Rc - np.minimum(h, Rc)) ** 2))

    if forme == "bocal":
        return np.where(h < 24, coin(100.0, 24.0), 100.0)
    if forme == "verre":
        base = 74.0 + 32.0 * h / 262.0
        return np.where(h < 14, base - 14.0 + np.sqrt(np.maximum(0.0, 196.0 - (14.0 - np.minimum(h, 14)) ** 2)), base)
    if forme == "bouteille":
        u = np.clip((h - 140.0) / 110.0, 0, 1)              # cosine shoulder: slope >= 48° (no air pocket)
        corps = 26.0 + 62.0 * (1 + np.cos(np.pi * u)) / 2
        return np.where(h < 20, coin(88.0, 20.0), corps)
    if forme == "fiole":                                     # Erlenmeyer flask: walls at 64°, neck of 60 cells
        lin = 30.0 + 84.0 * np.clip(1 - h / 175.0, 0, 1)
        return np.where(h < 14, np.minimum(lin, coin(114.0, 14.0)), lin)
    raise ValueError(forme)


@functools.lru_cache(maxsize=16)
def _geometrie(forme, coins):
    from scipy.ndimage import binary_dilation
    H, hl = _profil(forme)
    r_top = R_BOT - H + 1
    r_ligne = R_BOT - hl + 1                       # rows >= r_ligne: below the line
    rows = np.arange(GH)
    cols = np.arange(GW)
    w = _w(forme, R_BOT - rows + 0.5)
    dedans = (np.abs(cols[None, :] + 0.5 - XC) < w[:, None]) & (rows[:, None] >= r_top) & (rows[:, None] <= R_BOT)
    yy, xx = np.mgrid[-3:4, -3:4]
    murs = binary_dilation(dedans, yy ** 2 + xx ** 2 <= 10) & ~dedans
    murs[:r_top] = False
    G0 = np.zeros((GH, GW), np.uint8)
    G0[murs] = 1
    G0[-1, :] = 1
    G0[:, 0] = 1
    G0[:, -1] = 1
    w_open = float(w[r_top])
    marge = 8.0
    plage = (XC - w_open + marge, XC + w_open - marge)          # possible funnel centers (columns)
    # obstacles: corners (solid 45° triangles) between the funnels and the opening, streams split in two
    triangles = []
    if coins:
        esp = 2 * w_open / (coins + 1)
        for j in range(coins):
            xw = XC + (j - (coins - 1) / 2) * esp
            r0, hw = 48, 9
            for r in range(r0, r0 + hw + 1):
                m_ = np.abs(cols + 0.5 - xw) <= (r - r0) + 0.5
                G0[r, m_] = 1
            triangles.append((float(xw), r0, hw))
    # cells reachable by falling (down or diagonal down) from the funnel row
    att = np.zeros((GH, GW), bool)
    a0, a1 = int(math.floor(plage[0])) - 3, int(math.ceil(plage[1])) + 3
    att[R_EMIT, a0:a1] = True
    for r in range(R_EMIT + 1, GH):
        p = att[r - 1]
        q = p.copy()
        q[1:] |= p[:-1]
        q[:-1] |= p[1:]
        att[r] = q & (G0[r] == 0)
    sous_trait = dedans & (rows[:, None] >= r_ligne)
    cap_mask = sous_trait & att
    c_l = np.nonzero(dedans[r_ligne])[0]
    # per column: first and last inner row (+1); a column with no interior: GH
    a_dedans = dedans.any(0)
    ciel = np.where(a_dedans, dedans.argmax(0), GH)
    fond_col = np.where(a_dedans, GH - dedans[::-1].argmax(0), GH)
    # outline on screen (inner edge), from top left to top right via the bottom
    hs = np.concatenate([np.linspace(H, 30, 60), np.linspace(30, 0, 40)])
    ws = _w(forme, hs)
    yb = GY + C * (R_BOT + 1)
    gauche = [(GX + C * (XC - wv), yb - C * hv) for hv, wv in zip(hs, ws)]
    droite = [(GX + C * (XC + wv), yb - C * hv) for hv, wv in zip(hs[::-1], ws[::-1])]
    return {
        "G0": G0, "dedans": dedans, "cap_mask": cap_mask, "capacite": int(cap_mask.sum()),
        "inaccessibles": int((sous_trait & ~att).sum()), "r_top": r_top, "r_ligne": r_ligne, "H": H,
        "w_open": w_open, "plage": plage, "triangles": triangles, "c_ligne": (int(c_l[0]), int(c_l[-1]) + 1),
        "contour": gauche + droite, "y_ligne": GY + C * r_ligne, "y_haut": GY + C * r_top, "y_fond": yb,
        "c_dedans": (int(np.nonzero(dedans.any(0))[0][0]), int(np.nonzero(dedans.any(0))[0][-1]) + 1),
        "ciel": ciel, "fond_col": fond_col,
    }


# ------------------------------------------------------------------ cellular automaton (Margolus neighborhood)

def _table(chute=True):
    """For each 2 x 2 block (states 0 empty, 1 sand, 2 wall; cells TL, TR, BL, BR) and a friction bit:
    where the content of each cell comes from after the step. chute=False: slides only (no avalanche)."""
    perm = np.zeros((162, 4), np.int64)
    bouge = np.zeros(162, bool)
    for fr in range(2):
        for k in range(81):
            s = [k % 3, (k // 3) % 3, (k // 9) % 3, (k // 27) % 3]
            src = [0, 1, 2, 3]

            def ech(i, j):
                s[i], s[j] = s[j], s[i]
                src[i], src[j] = src[j], src[i]

            if chute and s[0] == 1 and s[2] == 0:
                ech(0, 2)
            if chute and s[1] == 1 and s[3] == 0:
                ech(1, 3)
            if not fr:
                # diagonal slide; never between two diagonal wall cells (leak)
                if s[0] == 1 and s[2] != 0 and s[3] == 0 and s[1] != 2:
                    ech(0, 3)
                elif s[1] == 1 and s[3] != 0 and s[2] == 0 and s[0] != 2:
                    ech(1, 2)
            perm[k + 81 * fr] = src
            bouge[k + 81 * fr] = src != [0, 1, 2, 3]
    return perm, bouge


PERM, BOUGE = _table()
PERM_G, BOUGE_G = _table(chute=False)
ETAT = np.zeros(256, np.int64)
ETAT[1] = 2
ETAT[2:] = 1


def _pas(G, oy, ox, bits, y1, y0=0, perm=PERM, bouge=BOUGE):
    """One Margolus step on rows [oy, y1) (the rest is full or empty: nothing moves there). The vertical offset
    alternates (a grain falls one cell per step), the horizontal offset is drawn at random: with only the (0,0) and
    (1,1) offsets, a grain slides to the right on only one cell parity out of two, and piles hold at 60-75° instead
    of 45° (measured on the first try). Slides only (no fall) can be run on the band [y0, y1) of the pile surface:
    without enough slides, a stream poured in one place builds a 70° tower, because grains slide slower than they
    arrive."""
    y0 = max(0, y0 - y0 % 2) + oy
    h = (min(y1, GH) - y0) // 2
    w = (GW - ox) // 2
    if h <= 0:
        return
    sub = G[y0:y0 + 2 * h, ox:ox + 2 * w]
    A, B, Cc, D = sub[0::2, 0::2], sub[0::2, 1::2], sub[1::2, 0::2], sub[1::2, 1::2]
    idx = ETAT[A] + 3 * ETAT[B] + 9 * ETAT[Cc] + 27 * ETAT[D] + 81 * bits[:h, :w]
    ys, xs = np.nonzero(bouge[idx])
    if len(ys) == 0:
        return
    P = perm[idx[ys, xs]]
    v = np.stack([A[ys, xs], B[ys, xs], Cc[ys, xs], D[ys, xs]], 1)
    o_ = np.take_along_axis(v, P, 1)
    A[ys, xs] = o_[:, 0]
    B[ys, xs] = o_[:, 1]
    Cc[ys, xs] = o_[:, 2]
    D[ys, xs] = o_[:, 3]


def _ebouler(G, surf, geo, rr, tours=EBOUL):
    """Collapse on the pile profile: where a column rises 2 cells or more above its neighbor (slope > 45°), its top
    grain rolls onto the top of the neighbor. Without it, the Margolus slides (one cell per step, one block in four)
    cannot keep up with a stream of 800 grains/s: the pile rises as a 70° tower (measured). Vectorized over columns
    of the same parity (no conflicts), direction and parities drawn at each pass."""
    c0, c1 = geo["c_dedans"]
    ciel, dedans = geo["ciel"], geo["dedans"]
    for _ in range(tours):
        for sens in rr.sample((1, -1), 2):
            for p in rr.sample((0, 1), 2):
                cs = np.arange(c0 + p, c1 - 1, 2) if sens == 1 else np.arange(c0 + 1 + p, c1, 2)
                cd = cs + sens
                h, hd = surf[cs], surf[cd]
                ok = (hd - h >= 2) & (h + 1 >= ciel[cd]) & (h < GH - 1)
                if not ok.any():
                    continue
                cs, cd, h, hd = cs[ok], cd[ok], h[ok], hd[ok]
                rt = hd - 1
                ok = (G[h, cs] >= 2) & (G[rt, cd] == 0) & dedans[rt, cd]
                if not ok.any():
                    continue
                cs, cd, h, rt = cs[ok], cd[ok], h[ok], rt[ok]
                G[rt, cd] = G[h, cs]
                G[h, cs] = 0
                surf[cs] = h + 1
                surf[cd] = rt


def _tasser(G, geo, rr=None):
    """Settling (the vessel is tapped): the top grain of each column rising above the line fills the lowest
    supported hollow below the line, paired in column order (monotonic transport: each grain moves as little as
    possible). One grain per column and per frame: a bump of 15 grains flattens in 1/4 s.
    Returns the number of grains moved."""
    r_l = geo["r_ligne"]
    l0, l1 = geo["c_ligne"]
    haut = G[:r_l, l0:l1]
    dessus = (haut >= 2) & np.vstack([np.ones((1, l1 - l0), bool), haut[:-1] == 0])
    ye, xe = np.nonzero(dessus)
    if len(ye) == 0:
        return 0
    trous = geo["cap_mask"] & (G == 0)
    trous[:-1] &= G[1:] != 0                       # supported hollows (a settled grain below)
    yd, xd = np.nonzero(trous)
    if len(yd) == 0:
        return 0
    # the lowest of each column (one per column)
    ordre = np.lexsort((-yd, xd))
    yd, xd = yd[ordre], xd[ordre]
    prem = np.r_[True, xd[1:] != xd[:-1]]
    yd, xd = yd[prem], xd[prem]
    ordre = np.lexsort((ye, xe))
    ye, xe = ye[ordre], xe[ordre] + l0
    prem = np.r_[True, xe[1:] != xe[:-1]]
    ye, xe = ye[prem], xe[prem]
    n = min(len(ye), len(yd))
    if len(ye) > n:                                # keep the highest bumps
        k = np.sort(np.argsort(ye, kind="stable")[:n])
        ye, xe = ye[k], xe[k]
    if len(yd) > n:                                # and the deepest hollows
        k = np.sort(np.argsort(-yd, kind="stable")[:n])
        yd, xd = yd[k], xd[k]
    v = G[ye, xe].copy()
    G[ye, xe] = 0
    G[yd, xd] = v
    return int(n)


# ------------------------------------------------------------------ simulation

def _garage(b, k):
    """Waiting spot (column) of funnel k, closed, to the right of the range."""
    return b + 22 + 20 * (k - 1)


def _ouvertures(n):
    return {1: [], 2: [0.4], 3: [0.28, 0.55], 4: [0.22, 0.42, 0.62]}[n]


def _profil_debit(t, T_e, rho):
    """Flow weight at time t and remaining integral up to T_e (flow that accelerates as u^1.5)."""
    L = T_e + PRE
    u = min(1.0, max(0.0, (t + PRE) / L))
    g = 1 + (rho - 1) * u ** 1.5
    reste = L * ((1 - u) + (rho - 1) / 2.5 * (1 - u ** 2.5))
    return g, reste


def _gammes(m, instr):
    """Notes of the colors (pentatonic over two octaves, rising layer after layer) and of the rain."""
    base = {"vcsl_glock": 76, "vcsl_kalimba": 55, "vcsl_marimba": 57, "glass": 64, "kalimba": 60}.get(instr, 60)
    base += m.get("tonique", 0)
    if instr == "vcsl_glock" and base > 79:
        base -= 12
    g = gamme_pentatonique(base, 2)
    N = m["couches"]
    notes = [g[round(k * (len(g) - 1) / max(1, N - 1))] for k in range(N)]
    be = {"vcsl_glock": 79, "glass": 67, "kalimba": 67, "vcsl_kalimba": 60}.get(m.get("eclat"), 67) + m.get("tonique", 0)
    if m.get("eclat") == "vcsl_glock" and be > 81:
        be -= 12
    return notes, gamme_pentatonique(be, 3), base


def simuler(recette, seed, duree=None):
    m = recette["mecanique"]
    fps = recette.get("fps", 60)
    duree = duree or recette["duree"]
    geo = _geometrie(m["forme"], int(m.get("coins", 0)))
    rng = np.random.default_rng(seed)
    rr = random.Random(seed)
    G = geo["G0"].copy()
    cap = geo["capacite"]
    N = int(m["couches"])
    nb = int(m["buses"])
    cible = duree - m["fin_apres"]
    T_e = cible - m["avance"]
    rho = float(m["debit"])
    L = T_e + PRE
    R_fin = cap * rho / (L * (1 + (rho - 1) / 2.5))           # expected final flow (grains/s)
    t_ouv = [-PRE] + [f * T_e for f in _ouvertures(nb)]
    a, b = geo["plage"]
    col = m["forme"] in COL
    P0, P1 = m["periode"]
    phases = [rr.random() for _ in range(nb)]
    # closed funnels parked to the right of the range (in order), opening slides them to their zone
    x = [_garage(b, k) for k in range(nb)]
    x[0] = a + (b - a) * (0.25 + 0.5 * rr.random())
    acc = [0.0] * nb
    frott = float(m["frottement"])
    banque = (rng.random((48, GH // 2 + 1, GW // 2 + 1)) < frott).astype(np.int64)
    dedans = geo["dedans"]
    cap_mask = geo["cap_mask"]
    c0, c1 = geo["c_dedans"]
    notes, gamme_e, base_c = _gammes(m, m["instrument"])
    evts = []
    instr = m["instrument"]
    emis = 0
    couche = 0
    niveau_des = (1 - float(m.get("niveau", 0.0))) * cap
    niveler = False             # leveling: at the end of the volume, or as soon as a peak nears the line
    l0, l1 = geo["c_ligne"]
    r_l = geo["r_ligne"]
    bandes_coins = [(r0 - 4, r0 + hw + 3) for (_x, r0, hw) in geo["triangles"]][:1]
    surf = np.full(GW, R_BOT + 1)
    y1 = GH
    dt = 1.0 / (fps * SOUS)
    n_frames = int(round(duree * fps))
    n_pre = int(round(PRE * fps))
    frames = []
    prev = G.copy()
    pile_prec = 0
    acc_g = acc_e = acc_t = 0.0
    rs = random.Random(seed * 7919 + 1)              # sound randomness, separate from the physics one
    gamme_t = [n_ for n_ in gamme_pentatonique(72 + m.get("tonique", 0), 3) if 86 <= n_ <= 101]
    vt = None
    dernier_pose = 0.0
    trou = 0.0
    larg = [2] * nb
    pas_n = 0
    verse = [True] * nb
    sens = [1] * nb
    t_tasse = None
    ecart_avant = None
    deplaces = 0

    def zones(t):
        ws = [min(1.0, max(0.0, (t - to) / RAMPE)) if k else 1.0 for k, to in enumerate(t_ouv)]
        S = sum(ws)
        out, s = [], 0.0
        for wk in ws:
            out.append((a + (b - a) * s / S, a + (b - a) * (s + wk) / S))
            s += wk
        return ws, out

    for f in range(-n_pre, n_frames):
        t_img = (f + 1) / fps
        for s_ in range(SOUS):
            t = f / fps + (s_ + 1) * dt
            u = min(1.0, max(0.0, (t + PRE) / L))
            ws, zs = zones(t)
            per = P0 + (P1 - P0) * u ** 1.2
            reste = cap - emis
            if reste > 0:
                g, rest_int = _profil_debit(t, T_e, rho)
                debit = reste * g / max(rest_int, 1e-3) if t < T_e - 1e-3 else 1e9
            else:
                debit = 0.0
            for k in range(nb):
                lo, hi = zs[k]
                # margins in the zone: 3 cells on the wall side, 11 on the neighbor side (two 60 px hoppers
                # never overlap on the rail)
                m_lo = 3.0 if lo <= a + 0.5 else 11.0
                m_hi = 3.0 if hi >= b - 0.5 else 11.0
                if hi - lo < m_lo + m_hi:
                    m_lo = m_hi = (hi - lo) / 2
                phases[k] += dt / per
                verse[k] = True
                if niveler and ws[k] >= 1.0:
                    # leveling: the funnel sweeps its zone slowly above the hollows, fast above the bumps, and does
                    # not pour where the sand already exceeds the line (except to finish on time)
                    i0 = int(math.floor(lo))
                    zone = surf[i0:int(math.ceil(hi)) + 1].astype(float)
                    xi = min(len(zone) - 1, max(0, int(x[k]) - i0))
                    if len(zone) >= 5:
                        lisse = np.convolve(zone, np.ones(5) / 5, mode="same")
                        h0, h1 = float(lisse[2:-2].min()), float(lisse[2:-2].max())
                        prof = (lisse[xi] - h0) / (h1 - h0) if h1 - h0 >= 2 else 0.5
                    else:
                        prof = 0.5
                    v = 150.0 - 135.0 * prof
                    x[k] += sens[k] * v * dt
                    if x[k] >= hi - m_hi:
                        x[k], sens[k] = hi - m_hi, -1
                    elif x[k] <= lo + m_lo:
                        x[k], sens[k] = lo + m_lo, 1
                    verse[k] = t >= T_e or surf[min(GW - 1, int(x[k]))] >= r_l
                    continue
                ph = phases[k] % 1.0
                if m.get("motif") == "vagues":
                    forme_b = 0.5 - 0.5 * math.cos(2 * math.pi * ph)
                else:
                    forme_b = 1 - abs(2 * ph - 1)
                cible_x = lo + m_lo + (hi - lo - m_lo - m_hi) * forme_b
                vmax = 200.0
                if ws[k] <= 0:
                    cible_x = _garage(b, k)
                elif ws[k] < 1:
                    garer = _garage(b, k)
                    e = ws[k] * ws[k] * (3 - 2 * ws[k])
                    cible_x = garer + (cible_x - garer) * e
                    vmax = 400.0
                d = cible_x - x[k]
                sens[k] = 1 if d > 0 else -1
                x[k] += max(-vmax * dt, min(vmax * dt, d))
            # a funnel only pours above the opening (not while it leaves its waiting spot)
            we = [ws[k] if (a - 1 <= x[k] <= b + 1 and verse[k]) else 0.0 for k in range(nb)]
            S = sum(we) or 1.0
            for k in range(nb):
                if we[k] <= 0 or debit <= 0:
                    continue
                q = debit * we[k] / S
                # dense stream (~50% of cells filled): it widens as the flow rises
                larg[k] = int(min(LARG_MAX[col], max(3, math.ceil(min(q, 2500) / (0.5 * SOUS * fps)))))
                acc[k] = min(acc[k] + q * dt, 2.0 * larg[k])
                n = min(int(acc[k]), cap - emis)
                if n <= 0:
                    continue
                xc = int(round(x[k] - 0.5))
                cs = np.arange(xc - (larg[k] - 1) // 2, xc - (larg[k] - 1) // 2 + larg[k])
                # two outlet rows: a grain born on the bottom row of a block only leaves at the next step
                fen = G[R_EMIT - 1:R_EMIT + 1, cs]
                libres = np.flatnonzero(fen.ravel() == 0)
                if len(libres) == 0:
                    continue
                if len(libres) > n:
                    libres = rng.permutation(libres)[:n]
                G[R_EMIT - 1 + libres // len(cs), cs[libres % len(cs)]] = 2 + couche
                emis += len(libres)
                acc[k] -= len(libres)
                nc = min(N - 1, emis * N // cap)
                if nc != couche and emis < cap:
                    couche = nc
                    te = max(0.03, t)
                    xs_ = GX + C * x[k]
                    evts.append(Evenement(te, "couche", 0.85, couche, xs_, 420,
                                          {"son": instr, "note": notes[couche], "gain": 1.0}))
                    evts.append(Evenement(te, "couche", 0.6, couche, xs_, 420,
                                          {"son": instr, "note": notes[couche] - 12, "gain": 0.45}))
            _pas(G, pas_n % 2, rr.randrange(2), banque[rr.randrange(48)], y1)
            pas_n += 1
            for (q0, q1) in bandes_coins:              # the corners do not hold sand on their tip
                for _ in range(AVAL):
                    _pas(G, rr.randrange(2), rr.randrange(2), banque[rr.randrange(48)], q1, q0, PERM_G, BOUGE_G)
        # ---- frame state: grains in flight, landed grains, surface
        sub = G[:R_BOT + 2]
        vide = (sub == 0) & dedans[:R_BOT + 2]      # air outside the vessel (under a rounded corner) does not count
        cumul = np.logical_or.accumulate(vide[::-1], axis=0)[::-1]
        dessous = np.zeros_like(vide)
        dessous[:-1] = cumul[1:]
        sable = sub >= 2
        pose = sable & ~dessous
        en_vol = sable & dessous
        pile = int((pose & dedans[:R_BOT + 2]).sum())
        sur = pose.any(0)
        surf = np.where(sur, pose.argmax(0), geo["fond_col"])
        _ebouler(G, surf, geo, rr)
        bas_vol = int(np.nonzero(en_vol.any(1))[0][-1]) if en_vol.any() else 0
        y1 = min(GH, max(int(surf[c0:c1].max()), bas_vol, R_EMIT + 4) + 4)
        if not niveler and (emis >= niveau_des or int(surf[l0:l1].min()) <= r_l + (30 if col else 7)):
            niveler = True
        if f < 0:
            pile_prec = pile
            continue
        # ---- settling: everything has landed -> two light taps on the vessel, the sand reaches the line
        dx = 0.0
        if t_tasse is None and emis >= cap and not en_vol.any():
            t_tasse = t_img
            ecart_avant = float(np.abs(surf[l0:l1].astype(float) - r_l).mean())
            for q, tq in enumerate(TAPES):
                evts.append(Evenement(t_tasse + tq, "tape", 0.9, q, GX + C * XC, geo["y_fond"],
                                      {"son": "bois", "note": 50 + 5 * q, "gain": 1.0}))
                for j in range(3):
                    evts.append(Evenement(t_tasse + tq + 0.04 + 0.05 * j, "picot", 0.6, 0, GX + C * (XC + 30 * (j - 1)),
                                          1000, {"son": "bois", "note": gamme_t[(2 * j + q) % len(gamme_t)],
                                                 "texture": True, "gain": SON["picot"][1]}))
        if t_tasse is not None and vt is None:
            d_ = t_img - t_tasse
            tq = max(q_ for q_ in TAPES if q_ <= d_)
            dx = 7.0 * math.exp(-(d_ - tq) / 0.09) * math.sin(2 * math.pi * 12 * (d_ - tq))
            bouge = _tasser(G, geo) if d_ >= 0.03 else 1
            deplaces += bouge
            if (d_ >= TASSE and bouge == 0) or d_ >= TASSE + 0.5:
                vt = t_img
                evts.append(Evenement(vt + 0.03, "victoire", 1.0, 0, GX + C * XC, 900,
                                      {"notes": [base_c - 12, base_c - 5, base_c, base_c + 4, base_c + 7, base_c + 12]}))
                evts.append(Evenement(vt + 0.45, "couvercle", 0.9, 0, GX + C * XC, geo["y_haut"],
                                      {"son": "bois", "note": 62 if not col else 69, "gain": 1.0}))
        diff = np.flatnonzero(G != prev)
        fr = {"i": diff.astype(np.uint32), "v": G.ravel()[diff].copy(), "pct": min(1.0, pile / cap),
              "couche": couche, "buses": [(round(GX + C * x[k], 1), round(zones(t_img)[0][k], 3), larg[k])
                                          for k in range(nb)], "dx": round(dx, 2)}
        if f % CLE == 0:
            fr["k"] = G.copy()
        frames.append(fr)
        prev = G.copy()
        # ---- sound: grains that have just landed
        poses = max(0, pile - pile_prec)
        pile_prec = pile
        if poses > 0:
            dernier_pose = t_img
        elif f > 2 and vt is None and emis < cap:
            trou = max(trou, t_img - dernier_pose)
        if poses > 0 and vt is None:
            r_ = poses / max(1.0, R_fin / fps)                # 1 = final flow
            actifs = [k for k in range(nb) if zones(t_img)[0][k] > 0.5]
            ts_ = lambda: max(0.0, t_img - rs.uniform(0, 1.0 / fps))
            # 1) sand grain (2 to 5 ms noise): discreet, below the click-detection threshold of the audio check
            acc_g += SON["grain"][0] * r_ / fps
            while acc_g >= 1.0:
                acc_g -= 1.0
                k = rs.choice(actifs)
                evts.append(Evenement(ts_(), "grain", round(min(1.0, max(0.2, math.sqrt(r_))), 3), 0, GX + C * x[k],
                                      1300, {"son": "grain", "note": m["note_grain"] + rs.randint(-4, 4),
                                             "texture": True, "gain": SON["grain"][1]}))
            # 2) picots (spikes): small high wood knocks, tuned (pentatonic), rate proportional to landed grains,
            #    strength as a square root: they are what is heard "crackling"
            acc_t += SON["picot"][0] * r_ / fps
            while acc_t >= 1.0:
                acc_t -= 1.0
                k = rs.choice(actifs)
                evts.append(Evenement(ts_(), "picot", round(min(1.0, max(0.25, math.sqrt(r_))), 3), 0, GX + C * x[k],
                                      1300, {"son": "bois", "note": rs.choice(gamme_t), "texture": True,
                                             "gain": SON["picot"][1]}))
            # 3) rain of soft notes that rises with the fill level (like a bottle being filled)
            acc_e += (SON["eclat"][0] + SON["eclat"][1] * min(1.0, r_)) / fps
            while acc_e >= 1.0:
                acc_e -= 1.0
                k = rs.choice(actifs)
                p = min(1.0, pile / cap)
                i0 = int(round(p * (len(gamme_e) - 6)))
                evts.append(Evenement(ts_(), "eclat", 0.5, 0, GX + C * x[k], 1100,
                                      {"son": m["eclat"], "note": gamme_e[i0 + rs.randrange(6)], "texture": True,
                                       "gain": SON["eclat"][2]}))
    for k in range(1, nb):
        to = t_ouv[k]
        if 0 <= to < duree:
            evts.append(Evenement(to + 0.02, "ouverture", 0.7, k, GX + C * _garage(b, k), 420,
                                  {"son": "glass", "note": base_c + 24 if base_c + 24 <= 96 else base_c + 12, "gain": 0.8}))
    evts.append(Evenement(0.03, "couche", 0.85, 0, GX + C * x[0], 420, {"son": instr, "note": notes[0], "gain": 1.0}))
    evts.append(Evenement(0.03, "couche", 0.6, 0, GX + C * x[0], 420, {"son": instr, "note": notes[0] - 12, "gain": 0.45}))
    evts = sorted((e for e in evts if e.t < duree), key=lambda e: e.t)
    # final summary: gap between surface and line, cells left empty under the line, grains outside the vessel
    r_l = geo["r_ligne"]
    l0, l1 = geo["c_ligne"]
    ecart = np.abs(surf[l0:l1].astype(float) - r_l)
    sable = G >= 2
    meta = {"victoire_t": vt, "seed": seed, "capacite": cap, "emis": emis, "tasse_t": t_tasse,
            "ecart_avant": None if ecart_avant is None else round(ecart_avant, 2), "deplaces": deplaces,
            "ecart_max": float(ecart.max()), "ecart_moy": round(float(ecart.mean()), 2),
            "vides": int((cap_mask & (G == 0)).sum()), "hors": int((sable & ~dedans).sum()),
            "trou_son": round(trou, 2), "debit_fin": round(R_fin, 1), "pct_fin": round(min(1.0, pile_prec / cap), 4),
            "inaccessibles": geo["inaccessibles"]}
    return Enregistrement(fps, duree, frames, evts, meta)


# ------------------------------------------------------------------ director

def score(enr, recette):
    m = recette["mecanique"]
    me = enr.meta
    vt = me.get("victoire_t")
    if vt is None:
        return round(-100 + 50 * me.get("pct_fin", 0), 2)
    D = enr.duree
    cible = D - m.get("fin_apres", 2.2)
    s = 50 - 10 * abs(vt - cible)
    if vt < 0.9 * D:
        s -= 30
    if D - vt > 3.2 or D - vt < 1.4:
        s -= 15
    # the final settling should have little to correct (fill already almost flat), and end flat
    s -= 0.015 * me.get("deplaces", 0)
    s -= 3.0 * max(0.0, me["ecart_max"] - 1)
    s -= 1.0 * me["hors"]
    s -= 0.2 * max(0, me["vides"] - 10)
    s -= 8.0 * max(0.0, me["trou_son"] - 1.0)
    return round(s, 2)


def corriger(recette, enrs):
    m = recette["mecanique"]
    cible = recette["duree"] - m.get("fin_apres", 2.2)
    vts = sorted(e.meta["victoire_t"] for e in enrs if e.meta.get("victoire_t") is not None)
    if len(vts) < len(enrs) / 2:
        m["avance"] = round(m["avance"] + 1.0, 3)
        return f"the sand did not finish settling: pouring now ends {m['avance']} s earlier"
    med = vts[len(vts) // 2]
    if abs(med - cible) > 0.25:
        m["avance"] = round(m["avance"] + (med - cible), 3)
        return f"last grain landed at {med:.2f} s instead of {cible:.2f} s: lead {m['avance']} s"
    if m["forme"] not in COL:
        m["niveau"] = round(min(0.3, m.get("niveau", 0.15) + 0.04), 3)
        m["frottement"] = round(max(0.05, m["frottement"] - 0.05), 3)
        return f"surface not flat enough: leveling over {m['niveau']:.0%} of the volume, friction {m['frottement']}"
    m["frottement"] = round(max(0.05, m["frottement"] - 0.05), 3)
    return f"surface not flat enough: friction {m['frottement']}"


# ------------------------------------------------------------------ colors

def _couleurs(teintes, N):
    out = []
    for k in range(N):
        u = k / max(1, N - 1)
        if teintes == "pastel":
            h, s, v = 0.83 * u, 0.42, 1.0
        elif teintes == "coucher":
            h, s, v = (0.74 + 0.42 * u) % 1.0, 0.82, 1.0
        elif teintes == "ocean":
            h, s, v = 0.42 + 0.36 * u, (0.78 if k % 2 == 0 else 0.55), 1.0
        elif teintes == "bonbon":
            h, s, v = [0.93, 0.47, 0.78, 0.13, 0.58][k % 5] + 0.02 * (k // 5), 0.5, 1.0
        else:
            h, s, v = 0.83 * u, 0.85, 1.0
        if N >= 12 and teintes in ("arcenciel", "pastel", "coucher") and k % 2:
            v *= 0.82                                      # neighboring layers clearly separated
        r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
        out.append("#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255)))
    return out


@functools.lru_cache(maxsize=8)
def _lut(teintes, N):
    """RGBA color of (cell value, shade); the shade is fixed by position (sand grain)."""
    cols = _couleurs(teintes, N)
    lut = np.zeros((2 + N, 4, 4), np.uint8)
    for k, h in enumerate(cols):
        r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
        for j, f in enumerate((0.8, 0.9, 1.0, 1.08)):
            lut[2 + k, j] = (min(255, int(r * f)), min(255, int(g * f)), min(255, int(b * f)), 255)
    return lut.reshape(-1, 4)


@functools.lru_cache(maxsize=1)
def _nuances():
    return np.random.default_rng(12345).integers(0, 4, (GH, GW)).astype(np.int64)


# ------------------------------------------------------------------ drawing

def _grille(ctx, i):
    memo = ctx["memo"]
    frames = ctx["enr"].frames
    j = memo.get("sable_i")
    if j == i:
        return memo["sable_G"]
    if j is not None and j < i and i - j <= CLE:
        G, debut = memo["sable_G"], j + 1
    else:
        k = (i // CLE) * CLE
        G, debut = frames[k]["k"].copy(), k + 1
    plat = G.reshape(-1)
    for q in range(debut, i + 1):
        fr = frames[q]
        plat[fr["i"]] = fr["v"]
    memo["sable_G"] = G
    memo["sable_i"] = i
    return G


def _chemin(pts, fermer=False):
    p = R.skia.Path()
    p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    if fermer:
        p.close()
    return p


def _decale(pts, d):
    """Outline shifted outward by d px (normals computed point by point)."""
    out = []
    n = len(pts)
    for i, (x, y) in enumerate(pts):
        x0, y0 = pts[max(0, i - 1)]
        x1, y1 = pts[min(n - 1, i + 1)]
        tx, ty = x1 - x0, y1 - y0
        L = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / L, tx / L                     # path top left -> bottom -> top right: outward normal
        out.append((x + nx * d, y + ny * d))
    return out


def _lisse(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _entonnoir(c, x, y_off, poids, larg, hexa, blanc, alpha=1.0, demi=38):
    ouvert = poids > 0
    a = alpha * (1.0 if ouvert else 0.45)
    c.drawLine(x, RAIL_Y, x, RAIL_Y + 10 + y_off, R.peinture(blanc, 0.6 * a, trait=4))
    haut, bas = RAIL_Y + 6 + y_off, RAIL_Y + 46 + y_off
    lb = max(10.0, C * larg + 6)
    p = _chemin([(x - demi, haut), (x + demi, haut), (x + lb / 2, bas), (x - lb / 2, bas)], True)
    c.drawPath(p, R.peinture(hexa if ouvert else "#8a8a8a", a))
    pc = R.peinture(blanc, 0.85 * a, trait=4)
    pc.setStrokeJoin(R.skia.Paint.kRound_Join)
    c.drawPath(p, pc)
    c.drawLine(x - demi + 12, haut + 9, x - lb / 2 - 2, bas - 6, R.peinture("#ffffff", 0.35 * a, trait=3))


def dessiner(c, etat, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st, txt = rec["mecanique"], rec["style"], rec["texte"]
    t, i = ctx["t"], ctx["i"]
    pal = PALETTES[st["palette"]]
    clair = st["palette"] == "creme"
    blanc = pal["texte"]
    noir = "#000000" if not clair else "#ffffff"
    verre = "#ffffff" if not clair else "#1d1d1d"
    geo = _geometrie(m["forme"], int(m.get("coins", 0)))
    N = int(m["couches"])
    cols = _couleurs(m["teintes"], N)
    vt = enr.meta.get("victoire_t")
    fini = vt is not None and t >= vt
    contour = geo["contour"]
    interieur = _chemin(contour, True)
    dx = etat.get("dx", 0.0)
    c.save()
    c.translate(dx, 0)
    # glass: inner tint, sand, wall
    c.drawPath(interieur, R.peinture(verre, 0.05 if not clair else 0.06))
    G = _grille(ctx, i)
    Gv = G.astype(np.int64)
    # a free-falling stream advances by row pairs (Margolus blocks): one-cell gaps between two grains of the same
    # column are filled at draw time, otherwise the stream looks like a ladder
    trou = (Gv[1:-1] == 0) & (Gv[:-2] >= 2) & (Gv[2:] >= 2)
    Gv[1:-1][trou] = Gv[:-2][trou]
    rgba = _lut(m["teintes"], N)[Gv * 4 + _nuances()]
    img = R.skia.Image.fromarray(np.ascontiguousarray(rgba), colorType=R.skia.ColorType.kRGBA_8888_ColorType)
    c.drawImageRect(img, R.skia.Rect.MakeXYWH(GX, GY, GW * C, GH * C),
                    R.skia.SamplingOptions(R.skia.FilterMode.kNearest))
    paroi = _chemin(_decale(contour, 4.5))
    pp = R.peinture(verre, 0.8, trait=9)
    pp.setStrokeCap(R.skia.Paint.kRound_Cap)
    pp.setStrokeJoin(R.skia.Paint.kRound_Join)
    c.drawPath(paroi, pp)
    c.drawPath(_chemin(_decale(contour, 1.0)), R.peinture(verre, 0.35, trait=2))
    # highlight along the left wall
    ref = _decale(contour[:100], -14)[6:70]
    pr = R.peinture("#ffffff", 0.1, trait=5)
    pr.setStrokeCap(R.skia.Paint.kRound_Cap)
    c.drawPath(_chemin(ref), pr)
    for (xw, r0, hw) in geo["triangles"]:
        X = GX + C * xw
        tri = _chemin([(X, GY + C * r0 - 2), (X + C * (hw + 1), GY + C * (r0 + hw + 1)),
                       (X - C * (hw + 1), GY + C * (r0 + hw + 1))], True)
        c.drawPath(tri, R.peinture(blanc, 0.92))
        c.drawPath(tri, R.peinture(noir, 0.5, trait=2))
    # line to reach
    yl = geo["y_ligne"]
    l0, l1 = geo["c_ligne"]
    xa, xb = GX + C * l0 - 14, GX + C * l1 + 14
    if fini:
        a = min(1.0, (t - vt) / 0.2)
        c.drawLine(xa, yl, xb, yl, R.peinture(pal["accent"], a, trait=7))
    else:
        pd = R.peinture(blanc, 0.9, trait=5)
        pd.setPathEffect(R.skia.DashPathEffect.Make([18, 12], (t * 30) % 30))
        c.drawLine(xa, yl, xb, yl, pd)
    if m["forme"] in COL:
        R.texte(c, "FILL LINE", xb + 18, yl + 11, 30, blanc, noir, align="gauche", alpha=0.9)
    else:
        R.texte(c, "FILL LINE", GX + C * XC, yl - 16, 30, blanc, noir, alpha=0.85)
    c.restore()
    # rail and funnels (they rise after the finale)
    couche = etat["couche"]
    a_ent = 1.0 if not fini else max(0.0, 1 - (t - vt) / 0.5)
    if a_ent > 0:
        c.drawLine(80, RAIL_Y, 910, RAIL_Y, R.peinture(blanc, 0.3 * a_ent, trait=4))
        dy = 0.0 if not fini else -120 * (t - vt)
        for (xs, poids, larg) in etat["buses"]:
            _entonnoir(c, xs, dy, poids, larg, cols[couche], blanc, a_ent, 38 if len(etat["buses"]) <= 2 else 30)
    # color chart: one swatch per color, bottom to top (done, current, upcoming)
    yb, yh = geo["y_fond"] - 12, max(geo["y_ligne"] + 40, 760)
    pas = (yb - yh) / max(1, N - 1)
    tp = min(26.0, pas * 0.72)
    for k, h in enumerate(cols):
        y = yb - k * pas
        a_venir = not (k < couche or (fini and k <= couche) or k == couche)
        if k == couche and not fini:
            s_ = tp * (1.25 + 0.08 * math.sin(t * 8))
        else:
            s_ = tp * (0.8 if a_venir else 1.0)
        rr_ = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeXYWH(104 - s_ / 2, y - s_ / 2, s_, s_), s_ * 0.25, s_ * 0.25)
        # upcoming colors: empty squares outlined in their color; done and current: filled
        c.drawRRect(rr_, R.peinture(h, 0.85, trait=3) if a_venir else R.peinture(h, 1.0))
        if k == couche and not fini:
            c.drawRRect(rr_, R.peinture(blanc, 0.95, trait=3))
    # counter
    pct = 100 if fini else min(99, int(etat["pct"] * 100))
    R.texte(c, f"{pct}%", GX + C * XC, 1532, 68 if not fini else 76, pal["accent"] if fini else blanc, noir)
    if fini:
        _final(c, t - vt, geo, m, pal, blanc, noir, cols, interieur, txt)
    R.accroche(c, rec, y0=250)


def _final(c, d, geo, m, pal, blanc, noir, cols, interieur, txt):
    col = m["forme"] in COL
    xc = GX + C * XC
    yh = geo["y_haut"]
    # lid (jar, glass) or stopper (bottle, flask) that drops and snaps shut
    tc = 0.45
    if d >= 0.15:
        u = min(1.0, (d - 0.15) / (tc - 0.15))
        rebond = 0.0 if d < tc else 10 * math.exp(-(d - tc) / 0.08) * abs(math.sin((d - tc) * 30))
        if col:
            lw = 2 * C * geo["w_open"] + 18
            y_fin = yh - 22
            y = y_fin - 220 * (1 - u * u) - rebond
            p = _chemin([(xc - lw / 2, y), (xc + lw / 2, y), (xc + lw / 2 - 6, y + 46), (xc - lw / 2 + 6, y + 46)], True)
            c.drawPath(p, R.peinture("#c8925a", 1.0))
            c.drawPath(p, R.peinture("#6b4423", 0.9, trait=3))
            for q in range(3):
                c.drawCircle(xc - lw / 4 + q * lw / 4, y + 15 + 9 * (q % 2), 3, R.peinture("#8a5a30", 0.9))
        else:
            lw = 2 * C * geo["w_open"] + 44
            y_fin = yh - 30
            y = y_fin - 220 * (1 - u * u) - rebond
            rr_ = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeXYWH(xc - lw / 2, y, lw, 30), 10, 10)
            c.drawRRect(rr_, R.peinture(pal["accent"], 1.0))
            c.drawRRect(rr_, R.peinture(noir, 0.5, trait=3))
            c.drawRRect(R.skia.RRect.MakeRectXY(R.skia.Rect.MakeXYWH(xc - 40, y - 14, 80, 16), 6, 6),
                        R.peinture(pal["accent"], 1.0))
    # highlight sweeping across the glass
    if 0.5 <= d <= 1.7:
        u = (d - 0.5) / 1.2
        x0 = 120 + 900 * u
        c.save()
        c.clipPath(interieur, doAntiAlias=True)
        band = _chemin([(x0 - 60, yh - 50), (x0 + 30, yh - 50), (x0 - 270, geo["y_fond"] + 20),
                        (x0 - 360, geo["y_fond"] + 20)], True)
        c.drawPath(band, R.peinture("#ffffff", 0.28 * math.sin(math.pi * u)))
        c.restore()
    # final text
    fin = txt.get("final") or "FULL!"
    taille = R.ajuster(fin, 820, 150) * (1 + 0.25 * math.exp(-d / 0.12)) * (1 + 0.03 * math.sin(d * 7))
    a = min(1.0, d / 0.12)
    R.texte(c, fin, xc, 1010, taille, pal["accent"], noir, alpha=a)


# ------------------------------------------------------------------ texts and sound

def accroches(m, rng):
    N = m["couches"]
    obj = OBJETS[m["forme"]]
    out = [f"{N} colors of sand. Will it fill to the line?",
           f"{N} colors of sand, one {obj}. Will it stop at the line?",
           f"{N} layers of sand. The last one has to hit the line"]
    if m.get("buses", 1) >= 2:
        out.append(f"{m['buses']} funnels, {N} colors, one line to reach")
    return out


def legende(r):
    """A question whose answer is not on screen (the last color, though, can be read in the color chart)."""
    if r.get("graine_recette", 0) % 2:
        return "Will it overflow or stop exactly at the line? Guess before it fills 👀"
    return "Too much sand or not enough? Guess before the last grain lands 👀"


def normaliser(r, fixe, rng):
    """Shape fixed by hand (variant): the rest of the mechanics follows (neck = one funnel, no corners)."""
    m = r["mecanique"]
    if "mecanique.forme" not in fixe:
        return
    col = m["forme"] in COL
    defaut = {"buses": 1 if col else max(2, m.get("buses", 3)), "coins": 0 if col else m.get("coins", 0),
              "motif": "plat" if col else m.get("motif", "plat"), "debit": min(4.5, m["debit"]) if col else m["debit"],
              "avance": {"bocal": 1.5, "verre": 1.2, "bouteille": 1.5, "fiole": 1.1}[m["forme"]],
              "niveau": 0.08 if col else (0.17 if m.get("motif") == "vagues" else 0.1)}
    if col and "mecanique.periode" not in fixe:
        m["periode"] = [2.6, 0.9]
    for k, v in defaut.items():
        if f"mecanique.{k}" not in fixe:
            m[k] = v


def ajuster(r, rng):
    """The format plays its own sounds (grains, rain of notes, one note per color): no melody, no fill ticks, no
    reveal; the rain tightens with the fill level (acceleration)."""
    s = r["son"]
    s["declencheurs"] = []
    s["texture"] = False
    s["revelation"] = False
    s["mode"] = "sable"
    for k in ("melodie", "teaser", "progression"):
        s.pop(k, None)
    s["instrument"] = r["mecanique"]["instrument"]
    s["instrument_final"] = "glass" if r["mecanique"]["instrument"] != "vcsl_marimba" else "vcsl_marimba"
    s["acceleration"] = 0.6
    s["ecart_texture"] = 0.055
    s["gains"] = {"grain": 0.6, "picot": 0.5, "eclat": 0.45, "tape": 0.9, "couche": 0.9, "ouverture": 0.6, "couvercle": 0.8, "victoire": 0.85}
    s["reverb"] = 0.26
    s["reverb_duree"] = 2.0
    m = r["mecanique"]
    if not m.get("niveau"):
        m["niveau"] = 0.08 if m["forme"] in COL else (0.17 if m.get("motif") == "vagues" else 0.1)
    r["style"]["motif"] = "degrade"           # plain background: the 3 px grains stay sharp
    if r["style"].get("palette") == "creme" and m.get("teintes") == "pastel":
        m["teintes"] = "arcenciel"            # pastel sand on a cream background: too little contrast
