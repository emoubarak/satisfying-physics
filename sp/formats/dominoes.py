"""Format "dominos": a chain of dominoes, each bigger than the previous one (straight layout, factor 1.15 to
1.5, or in steps of 2 or 3 equal dominoes, 1.5 times bigger at each step). The first, tiny one is already tilted
at frame 0; the fall propagates and the last one, millions of times bigger, crashes on the floor 1.6 s before the end.
pymunk physics (2D, side view): upright rectangular dominoes (height/thickness 5.5 to 6, a real domino is
48 x 7.5 mm), gap proportional to size. With real gravity, the fall time grows as the square root of the size:
the small ones go off in a burst, the last ones take 10 s each (measured: slowing pace, long silences).
Hence a **playback speed** that follows the size of the falling domino: physical time advances at
speed x (h / h0)^0.5 x acceleration per second of video. The physics stays exact (only the slow motion changes);
the pace speeds up 3 to 3.6 times along the chain, then the last 2 or 3 giants slow down. Contact stiffness
(collision_bias, collision_slop) and the segmented floor follow the scale: the chain holds up to 1e13 times the
size of the first. The director tunes the speed (calibrated on the nominal geometry by `normaliser`, corrected
by `corriger`); seeds draw the gaps within +-5 % and the push.

Camera: smoothed scale and translation, precomputed in `simuler` (one per frame): the falling domino keeps about
its size on screen (0.75 to 1.35 times a size tuned on the factor), the following bigger ones on the right,
the trail of fallen ones shrinks on the left, a grid of powers of 10 tightens behind (the zoom-out is visible);
at the end the zoom-out stops on the giant. Sound: tuned wood clack + sustained note on each hit, from the
highest to the lowest (pentatonic), low bell on the giants, final hit, chord and shake.
"""
from __future__ import annotations

import functools
import json
import math
import random

import numpy as np
import pymunk

from ..recording import Enregistrement, Evenement
from .. import render as R
from ..style import PALETTES, hue
from ..audio.melodies import gamme_pentatonique

NOM = "dominoes"
SEUIL = 30.0
HASHTAGS = ["#dominoes", "#chainreaction"]

H0 = 20.0            # height of the first domino (simulation units)
G = 1000.0           # gravity (units/s^2); the video length is set by the playback speed
SOUS = 5             # physics substeps per frame
RMAX = 1.0e13        # max last/first size ratio (floor split at local scale, checked at 1.5x)
DERRIERE = 14        # a domino fallen more than 14 ranks behind the front leaves the physics (frozen)
Y_SOL = 1150.0       # floor on screen (px); counter and reflection below, TikTok caption under y 1560
X_ACTIF = 300.0      # foot of the falling domino on screen (left: the trail of fallen ones, ever smaller)
S_PX = (130.0, 300.0)  # on-screen height of the falling domino: small enough to show followers 1.8x bigger
GEANT_PX = 620.0     # on-screen height of the last domino (the zoom-out stops on it)
X_GEANT = 200.0      # foot of the giant on screen: lying down, it reaches x ~870
FONDU = (880.0, 950.0)   # the scene fades out on the right (TikTok button column x > 940)


def _instruments():
    """Instrument of the sustained note under each wood clack (wood alone is too dry to reach -14 LUFS)."""
    out = ["marimba", "kalimba", "glass", "glass"]       # VCSL xylophone and kalimba: too dry (-18.3 and -16.5 LUFS)
    try:
        from ..audio.samples import disponibles
        out += [i for i in ("vcsl_marimba",) if i in disponibles()]
    except Exception:
        pass
    return out


def espace(rng):
    trace = rng.choice(["droit", "droit", "droit", "paliers"])
    if trace == "droit":
        f = rng.choice([1.15, 1.2, 1.25, 1.3, 1.4, 1.5])
        groupe = 1
        N = min(_nmax(f, 1), rng.choice([75, 90]))        # 1 hit per 1.5 s at start, 0.5 s at end (1.5: 74 max)
    else:
        # in steps of 2 or 3 equal dominoes, 1.5 times bigger at each step (x2 tried: the chain breaks at the
        # first doubling on 3 seeds out of 4, and the long-short-short rhythm leaves 2.5 s holes)
        f = 1.5
        groupe = rng.choice([2, 3])
        N = groupe * min(_nmax(f, 1), rng.choice([36, 40]))
    return {
        "trace": trace,                              # droit: each domino f times bigger; paliers: by groups
        "facteur": f, "groupe": groupe, "N": N,
        "ratio": 6.0 if (f >= 1.3 or groupe > 1) else rng.choice([5.5, 6.0]),   # height / thickness
        # gap between two dominoes / height of the first of the two; at 1.4 and 1.5, 0.5 sometimes breaks at the 2nd
        "ecart": rng.choice([0.5, 0.55, 0.6]) if f < 1.4 else rng.choice([0.55, 0.6, 0.65]),
        "jitter": 0.05,                              # gaps drawn within +-5 % per seed (the director picks)
        "frott": 0.5,
        # pace 3 to 3.6 times faster at the end than at the start (measured: 1.8 times more sound attacks between
        # 80 and 92 % of the video than in the first 5 s), then slow motion on the last 2 or 3 giants (they are heavy)
        "accel": rng.choice([3.0, 3.6]),
        "ralenti_n": rng.choice([2, 3]),
        "ralenti": rng.choice([2.5, 3.0]),
        "vitesse": None,                             # playback speed (calibrated by normaliser / corriger)
        "fin_apres": 1.6,                            # the giant hits the floor 1.6 s before the end
        "couleurs": rng.choice(["degrade", "degrade", "ivoire", "alterne"]),
        "sol": rng.choice(["ligne", "reflet", "plein"]),
        "instrument": rng.choice(_instruments()),
    }


def _nmax(f, groupe):
    return groupe * int(1 + math.log(RMAX) / math.log(f))


def _hauteurs(m):
    return [H0 * m["facteur"] ** (k // m.get("groupe", 1)) for k in range(m["N"])]


def rapport(m):
    """How many times the last domino is bigger than the first (what the hook and counter announce)."""
    return m["facteur"] ** ((m["N"] - 1) // m.get("groupe", 1))


def _geometrie(m, rng=None):
    hs = _hauteurs(m)
    ws = [h / m["ratio"] for h in hs]
    j = m.get("jitter", 0.05)
    gaps = [m["ecart"] * hs[k] * (1 + (rng.uniform(-j, j) if rng else 0.0)) for k in range(len(hs) - 1)]
    xs = [0.0]
    for k in range(1, len(hs)):
        xs.append(xs[-1] + ws[k - 1] / 2 + gaps[k - 1] + ws[k] / 2)
    return hs, ws, gaps, xs


def _lisse(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _log_taux(m, lh, p):
    """Log of the playback speed (physical time per second of video) when the front is at p (lh = log h/h0)."""
    N = m["N"]
    a = math.log(m["accel"]) * min(1.0, p / max(1, N - 1))
    n_r = m["ralenti_n"]
    ral = math.log(m["ralenti"]) * _lisse((p - (N - 1 - n_r)) / n_r)
    depart = math.log(1.6) * (1 - _lisse(p / 3))      # the first 3 start fast (the 2nd, pushed by a single
    return 0.5 * lh + a - ral + depart               # small one, would otherwise take 1.5 s to fall)


# ------------------------------------------------------------------ physics

def _jouer(m, seed, fps, vitesse, n_frames, enregistrer=True):
    """Plays the chain. seed None: nominal geometry (calibration). Returns the hits timestamped in VIDEO time."""
    rng = random.Random(seed) if seed is not None else None
    hs, ws, gaps, xs = _geometrie(m, rng)
    N = len(hs)
    sp = pymunk.Space()
    sp.gravity = (0, -G)
    sp.iterations = 30
    # floor in segments at the scale of each domino: a single segment of 1e14 units would make the contact points
    # of the small dominoes imprecise (subtraction of large numbers)
    bornes = [-50 * H0] + [xs[k] - ws[k] / 2 - gaps[k - 1] / 2 for k in range(1, N)] + [xs[-1] + 4 * hs[-1]]
    for a_, b_ in zip(bornes, bornes[1:]):
        sol = pymunk.Segment(sp.static_body, (a_, 0), (b_, 0), 0.0)
        sol.friction = 0.9
        sol.elasticity = 0.05
        sol.collision_type = 2
        sp.add(sol)
    corps, idx = [], {}
    for k, (h, w, x) in enumerate(zip(hs, ws, xs)):
        masse = w * h
        b = pymunk.Body(masse, pymunk.moment_for_box(masse, (w, h)))
        b.position = (x, h / 2)
        s = pymunk.Poly.create_box(b, (w, h))
        s.friction = m.get("frott", 0.5)
        s.elasticity = 0.05
        s.collision_type = 1
        sp.add(b, s)
        corps.append(b)
        idx[s] = k
    # push: the first one is already tilted by 18 degrees and rotating (motion from frame 0, first hit ~0.6 s),
    # pivoting on its bottom right corner; stronger, it bounces off the second without toppling it (measured on
    # 6 seeds x 4 geometries)
    b0 = corps[0]
    th = math.radians(18 + (rng.uniform(-1, 1) if rng else 0.0))
    pivot = pymunk.Vec2d(xs[0] + ws[0] / 2, 0)
    b0.angle = -th
    b0.position = pivot + pymunk.Vec2d(-ws[0] / 2, hs[0] / 2).rotated(-th)
    b0.angular_velocity = -0.6 * math.sqrt(G / hs[0]) * (1 + (rng.uniform(-0.15, 0.15) if rng else 0.0))
    th_c = [math.asin(min(0.95, gaps[k] / hs[k])) for k in range(N - 1)]
    lh = [math.log(h / H0) for h in hs]
    etat = {"tv": 0.0, "front": 0}
    chocs, autres, au_sol, vus = {}, [], {}, set()

    def debut(arb, space, data):
        a, b = arb.shapes
        if a not in idx or b not in idx:
            return
        k1, k2 = sorted((idx[a], idx[b]))
        if (k1, k2) in vus:
            return
        vus.add((k1, k2))
        pts = arb.contact_point_set.points
        p = pts[0].point_a if pts else a.body.position
        vn = abs((a.body.velocity_at_world_point(p) - b.body.velocity_at_world_point(p)).dot(arb.normal))
        vnorm = vn / math.sqrt(G * hs[k1])
        if k2 == k1 + 1:
            chocs[k2] = (etat["tv"], vnorm, p.x, p.y)
            etat["front"] = max(etat["front"], k2)
        else:
            autres.append((etat["tv"], k1, k2, vnorm, p.x, p.y))

    def touche_sol(arb, space, data):
        s = arb.shapes[0] if arb.shapes[0] in idx else arb.shapes[1]
        k = idx.get(s)
        if k is None or k in au_sol:
            return
        for cp in arb.contact_point_set.points:
            loc = s.body.world_to_local(cp.point_a)
            if loc.y > 0.2 * hs[k]:                  # the top touches the floor (the foot was there from the start)
                v = abs(etat["omega"].get(k, s.body.angular_velocity)) * hs[k] / math.sqrt(G * hs[k])
                au_sol[k] = (etat["tv"], v, cp.point_a.x, cp.point_a.y)
                return

    sp.on_collision(1, 1, begin=debut)
    sp.on_collision(1, 2, post_solve=touche_sol)
    frames, progres = [], []
    crash = None
    retires = 0                                   # dominoes 0..retires-1 removed from the physics (frozen)
    for i in range(n_frames):
        k = etat["front"]
        while retires < k - DERRIERE:
            sp.remove(corps[retires], *corps[retires].shapes)
            retires += 1
        if k < N - 1:
            fr = min(1.0, abs(corps[k].angle) / th_c[k])
            l = lh[k] + fr * (lh[k + 1] - lh[k])
        else:
            fr = min(1.0, abs(corps[k].angle) / (math.pi / 2))
            l = lh[-1]
        p = k + fr
        progres.append(p)
        dt = vitesse * math.exp(_log_taux(m, l, p)) / fps / SOUS
        # same contact stiffness at every scale: chipmunk corrects 1 - collision_bias^dt of the penetration per step
        # (setting in seconds) and tolerates collision_slop (in units); the physics step and the size change by a
        # factor of 1e4 along the chain, so these two settings follow (otherwise the chain breaks around 1e6 times
        # the size of the first: measured at 1.5x, domino 36 on 6 seeds)
        sp.collision_bias = 0.97 ** (1 / dt)
        sp.collision_slop = 1e-4 * H0 * math.exp(l)
        for j in range(SOUS):
            etat["tv"] = (i + (j + 1) / SOUS) / fps
            etat["omega"] = {N - 1: corps[-1].angular_velocity}
            sp.step(dt)
        if crash is None and (N - 1) in au_sol:
            crash = au_sol[N - 1]
            if not enregistrer:
                break
        if enregistrer:
            fr_ = np.empty((N, 3), dtype=np.float32)
            for q, b in enumerate(corps):
                fr_[q] = (b.position.x, b.position.y, b.angle)
            frames.append(fr_)
    return {"hs": hs, "ws": ws, "gaps": gaps, "xs": xs, "chocs": chocs, "autres": autres, "au_sol": au_sol,
            "crash": crash, "frames": frames, "progres": progres}


def _cle(m, duree, fps):
    return json.dumps({k: v for k, v in sorted(m.items()) if k != "vitesse"}) + f"|{duree}|{fps}"


@functools.lru_cache(maxsize=32)
def _calibrer_cache(cle):
    m = json.loads(cle.split("|")[0])
    duree, fps = float(cle.split("|")[1]), int(cle.split("|")[2])
    return calibrer(m, duree, fps)


def calibrer(m, duree, fps=60):
    """Playback speed that makes the giant touch the floor at duree - fin_apres (nominal geometry, no seed).
    Video time is inversely proportional to the speed: two or three passes are enough."""
    cible = duree - m.get("fin_apres", 1.6)
    v = 0.27 * (m["N"] + 4) / cible
    for _ in range(6):
        res = _jouer(m, None, fps, v, int(cible * 1.7 * fps), enregistrer=False)
        if res["crash"] is None:
            if _arretee(res, fps):
                return round(v, 5)                  # the chain stops: to be fixed through the geometry (corriger)
            v *= 1.8                                # too slow to finish within the window
            continue
        vt = res["crash"][0]
        v *= vt / cible
        if abs(vt - cible) < 0.15:
            break
    return round(v, 5)


def _arretee(res, fps):
    """True if no hit has occurred for 8 s of video (broken chain), False if it is still advancing."""
    fin = len(res["progres"]) / fps
    dernier = max((t for t, *_ in res["chocs"].values()), default=0.0)
    return fin - dernier > 8


def _camera(m, res, n, fps):
    """Scale s (px per unit) and world abscissa X0 at the screen center, one smoothed pair per frame."""
    hs, xs, ws = res["hs"], res["xs"], res["ws"]
    N = len(hs)
    T = [0.0] + [res["chocs"][k][0] if k in res["chocs"] else None for k in range(1, N)]
    T.append(res["crash"][0] if res["crash"] else None)
    # progress in video time: linear between two hits; broken chain -> approaches k + 0.9
    ts = np.arange(n) / fps + 1.0 / fps
    p = np.zeros(n)
    for i, t in enumerate(ts):
        k = 0
        while k + 1 <= N and T[k + 1] is not None and T[k + 1] <= t:
            k += 1
        if k >= N:
            p[i] = N
            continue
        t0 = T[k]
        t1 = T[k + 1]
        if t1 is None:
            prec = (T[k] - T[k - 1]) if k > 0 and T[k - 1] is not None else 1.0
            p[i] = k + 0.9 * (1 - math.exp(-(t - t0) / max(0.3, prec)))
        else:
            p[i] = k + (t - t0) / max(1e-6, t1 - t0)
    # Gaussian smoothing (no lag: the whole video is known)
    sig = 0.35 * fps
    ker = np.exp(-0.5 * (np.arange(-int(3 * sig), int(3 * sig) + 1) / sig) ** 2)
    ker /= ker.sum()
    pad = len(ker) // 2
    ps = np.convolve(np.concatenate([np.full(pad, p[0]), p, np.full(pad, p[-1])]), ker, mode="valid")
    lhs = np.log(np.array(hs))
    idx = np.arange(N)
    cam = []
    s_geant = GEANT_PX / hs[-1]
    S = _s_px(m, hs, xs)
    for q in ps:
        qc = min(q, N - 1)
        h = math.exp(np.interp(qc, idx, lhs))
        x = float(np.interp(qc, idx, xs))
        # zoom out a bit slower than the growth: the falling domino goes from 0.75 S to 1.35 S on screen (the dominoes
        # really grow before the eyes, the on-screen activity rises); stops when the giant is GEANT_PX tall
        # (s = soft max of the two)
        Sq = S * (0.75 + 0.6 * min(1.0, max(0.0, q / max(1, N - 1))))
        s = ((Sq / h) ** 4 + s_geant ** 4) ** 0.25
        lam = _lisse((q - (N - 3.5)) / 2.5)
        xa = X_ACTIF + (X_GEANT - X_ACTIF) * lam
        cam.append((s, x + (540 - xa) / s))
    return cam, ps


def _s_px(m, hs, xs):
    """On-screen height of the falling domino: the domino 1.8 times bigger must fit before x 860 (otherwise, at 1.15,
    one only sees almost equal dominoes and the growth is not readable)."""
    N = len(hs)
    i0 = N // 2
    fe = m["facteur"] ** (1 / m.get("groupe", 1))
    q = i0 + math.log(1.8) / math.log(fe)
    if q > N - 1:
        return S_PX[1]
    dx = float(np.interp(q, np.arange(N), xs)) - xs[i0]
    return min(S_PX[1], max(S_PX[0], (860 - X_ACTIF) * hs[i0] / dx))


def simuler(recette, seed, duree=None):
    m = recette["mecanique"]
    fps = recette.get("fps", 60)
    duree = duree or recette["duree"]
    v = m.get("vitesse") or _calibrer_cache(_cle(m, duree, fps))
    n = int(round(duree * fps))
    res = _jouer(m, seed, fps, v, n, enregistrer=True)
    cam, ps = _camera(m, res, n, fps)
    hs, ws, xs = res["hs"], res["ws"], res["xs"]
    N = len(hs)
    rap = hs[-1] / hs[0]
    instr = recette.get("son", {}).get("instrument", m.get("instrument", "bois"))
    notes = _notes(hs, instr)
    evts = []

    def ecran(t, x, y):
        i = min(n - 1, max(0, int(t * fps)))
        s, X0 = cam[i]
        return 540 + (x - X0) * s, Y_SOL - y * s

    def gain(k):
        return 0.5 + 0.5 * math.log(hs[k] / hs[0]) / math.log(max(1.0001, rap))

    notes_bois = _notes(hs, "bois")

    def frappe(t, k, force, x, y):
        """One hit: tuned wood clack + the same note sustained by the instrument; the last 4 giants ring the low bell
        (its resonance lasts during their slow fall)."""
        sx, sy = ecran(t, x, y)
        g = gain(k)
        evts.append(Evenement(t, "contact", force, k, sx, sy, {"son": "bois", "note": notes_bois[k], "gain": round(g, 3)}))
        if instr != "bois":
            evts.append(Evenement(t, "note", force, k, sx, sy, {"son": instr, "note": notes[k], "gain": round(0.55 + 0.35 * g, 3)}))
        if k >= N - 4:
            evts.append(Evenement(t, "grave", force, k, sx, sy, {"son": "cloche", "note": (55, 52, 50, 48)[k - (N - 4)], "gain": 0.8}))

    frappe(0.02, 0, 0.55, xs[0] + ws[0] / 2, hs[0])   # the push
    for k, (t, vn, x, y) in sorted(res["chocs"].items(), key=lambda kv: kv[1][0]):
        frappe(t, k, round(min(1.0, 0.3 + 0.7 * vn / 0.9), 3), x, y)
    dernier_autre = -1.0
    for (t, k1, k2, vn, x, y) in sorted(res["autres"]):
        if t - dernier_autre < 0.12 or vn < 0.05:
            continue
        dernier_autre = t
        sx, sy = ecran(t, x, y)
        evts.append(Evenement(t, "contact2", round(min(1.0, vn), 3), k1, sx, sy,
                              {"son": "bois", "note": _notes(hs, "bois")[k1], "gain": 0.3}))
    vt = None
    if res["crash"]:
        vt, vn, x, y = res["crash"]
        sx, sy = ecran(vt, x, y)
        sx = 540 + (xs[-1] + ws[-1] / 2 + 0.5 * hs[-1] - cam[min(n - 1, int(vt * fps))][1]) * cam[min(n - 1, int(vt * fps))][0]
        evts.append(Evenement(vt, "crash", 1.0, N - 1, sx, sy, {"son": "cloche", "note": 48, "gain": 1.0}))
        evts.append(Evenement(vt, "crash", 1.0, N - 1, sx, sy, {"son": "bois", "note": 52, "gain": 1.0}))
        evts.append(Evenement(vt, "crash", 1.0, N - 1, sx, sy, {"son": "marimba", "note": 45, "gain": 0.9}))
        evts.append(Evenement(vt + 0.05, "victoire", 1.0, N - 1, 540, 900, {"notes": [48, 55, 60, 64, 67, 72]}))
    evts = [e for e in evts if e.t < duree]
    evts.sort(key=lambda e: e.t)
    # counter: falling domino (smoothed camera progress, no jumps)
    frames = []
    for i in range(n):
        fr = res["frames"][i] if i < len(res["frames"]) else res["frames"][-1]
        k = int(min(N - 1, max(0, math.floor(ps[i] + 1e-6))))
        frames.append({"d": fr, "cam": cam[i], "k": k})
    chocs_t = [res["chocs"][k][0] if k in res["chocs"] else None for k in range(1, N)]
    meta = {"victoire_t": vt, "seed": seed, "N": N, "hs": hs, "ws": ws, "xs": xs, "rapport": rap,
            "chocs": chocs_t, "vitesse": v, "tombes": sum(1 for c in chocs_t if c is not None),
            "sauts": sum(1 for (t, k1, k2, *_r) in res["autres"] if k2 > k1 + 1 and (k2 not in res["chocs"] or t < res["chocs"][k2][0])),
            "crash_x": (xs[-1] + ws[-1] / 2, hs[-1])}
    return Enregistrement(fps, duree, frames, evts, meta)


def _notes(hs, instr):
    """Note of each domino: the pitch DESCENDS with the size (small = high, giant = low), pentatonic scale,
    within the range of the instrument (wood below MIDI 48 is only a dull noise on a phone)."""
    lo, hi = {"bois": (50, 96), "marimba": (48, 84), "vcsl_marimba": (48, 84), "vcsl_xylo": (62, 96),
              "kalimba": (55, 91), "vcsl_kalimba": (48, 79), "glass": (60, 96)}.get(instr, (50, 90))
    g = [x for x in gamme_pentatonique(36, 6) if lo <= x <= hi]
    r = math.log(max(1.0001, hs[-1] / hs[0]))
    return [g[round((1 - math.log(h / hs[0]) / r) * (len(g) - 1))] for h in hs]


# ------------------------------------------------------------------ director

def score(enr, recette):
    m = recette["mecanique"]
    N = enr.meta["N"]
    vt = enr.meta["victoire_t"]
    if vt is None:
        return round(-100 + 60 * enr.meta["tombes"] / max(1, N - 1), 2)
    cible = enr.duree - m.get("fin_apres", 1.6)
    s = 50 - 12 * abs(vt - cible)
    if vt < 0.9 * enr.duree:
        s -= 30
    s -= 10 * enr.meta.get("sauts", 0)
    # regular pace: a domino that hesitates (gap 1.6 times longer than its neighbours) breaks the rhythm
    ts = [0.0] + [t for t in enr.meta["chocs"] if t is not None]
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    accrocs = 0
    n = m.get("groupe", 1)                        # in steps: compare with the same rank of the neighbouring step
    for k in range(n, len(gaps) - n):
        voisins = sorted([gaps[k - n], gaps[k + n]])
        if gaps[k] > 1.6 * voisins[1] or gaps[k] < 0.5 * voisins[0]:
            accrocs += 1
    s -= 3 * accrocs
    # no dead time before the final slow-down
    if gaps:
        corps_ = gaps[: max(1, len(gaps) - m.get("ralenti_n", 5))]
        if max(corps_) > 2.2:
            s -= 8 * (max(corps_) - 2.2)
    return round(s, 2)


def corriger(recette, enrs):
    m = recette["mecanique"]
    cible = recette["duree"] - m.get("fin_apres", 1.6)
    vts = sorted(e.meta["victoire_t"] for e in enrs if e.meta["victoire_t"] is not None)
    if len(vts) < len(enrs) / 2:
        # measured (1.5x, 6 seeds): thinner = easier to topple; gap 0.55 to 0.65 holds, 0.45 breaks at the 2nd
        m["ratio"] = round(min(7.5, m["ratio"] + 0.5), 2)
        m["ecart"] = round(m["ecart"] + max(-0.05, min(0.05, 0.6 - m["ecart"])), 3)
        m["vitesse"] = calibrer(m, recette["duree"], recette.get("fps", 60))
        return f"chain breaks ({len(enrs) - len(vts)} seeds out of {len(enrs)}): thinner dominoes (ratio {m['ratio']}), gap {m['ecart']}"
    med = vts[len(vts) // 2]
    if abs(med - cible) > 0.5:
        m["vitesse"] = round(m["vitesse"] * med / cible, 5)
        return f"giant falls at {med:.1f} s instead of {cible:.1f} s: playback speed {m['vitesse']}"
    m["jitter"] = round(max(0.01, m.get("jitter", 0.05) * 0.6), 3)
    return f"irregular pace: gaps drawn within +-{m['jitter'] * 100:.0f} %"


# ------------------------------------------------------------------ drawing

def _couleur(rec, k, N):
    m, st = rec["mecanique"], rec["style"]
    pal = PALETTES[st["palette"]]
    clair = st["palette"] == "creme"
    mode = m.get("couleurs", "degrade")
    if mode == "ivoire":
        return "#fbf8ef" if not clair else "#2b2b2b"
    if mode == "alterne" and pal["objets"] != "hue":
        return pal["objets"][k % 2]
    return hue(st.get("teinte0", 0.0) + st.get("etendue", 0.6) * k / max(1, N - 1), s=0.72 if not clair else 0.8,
               v=1.0 if not clair else 0.82)


def _points(k):
    """Number of pips (1 to 3) on top and bottom: one column, readable even when narrow."""
    return 1 + (k * 7 + 1) % 3, 1 + (k * 5 + 2) % 3


def _domino(c, sx, sy, a, w, h, hexa, pts_hexa, k, alpha=1.0):
    c.save()
    c.translate(sx, sy)
    c.rotate(-math.degrees(a))
    rr = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeXYWH(-w / 2, -h / 2, w, h), w * 0.16, w * 0.16)
    c.drawRRect(rr, R.peinture(hexa, alpha))
    if h > 8:
        c.drawRRect(rr, R.peinture("#000000", 0.35 * alpha, trait=max(1.0, w * 0.07)))
        c.drawLine(-w * 0.32, 0, w * 0.32, 0, R.peinture(pts_hexa, 0.8 * alpha, trait=max(1.0, w * 0.06)))
    if h > 40:
        haut, bas = _points(k)
        r = w * 0.15
        pas = h * 0.13
        for n_, sgn in ((haut, -1), (bas, 1)):
            for q in range(n_):
                y = sgn * h * 0.25 + (q - (n_ - 1) / 2) * pas
                c.drawCircle(0, y, r, R.peinture(pts_hexa, 0.9 * alpha))
    c.restore()


def _graduations(c, s, X0, dx, ysol, hexa):
    """Ruler under the floor, in units of the first domino (powers of 10): it slides and tightens during the
    zoom-out (the background does not move: without it, the zoom-out would not be visible)."""
    n0 = math.ceil(math.log10(28 / (H0 * s)))
    for n_, haut, a_max in ((n0, 12, 0.4), (n0 + 1, 22, 0.6)):
        d = H0 * 10 ** n_
        px = d * s
        a = a_max * min(1.0, max(0.0, (px - 28) / 70)) if n_ == n0 else a_max
        if a <= 0.01:
            continue
        p_ = R.peinture(hexa, a, trait=3)
        k0 = math.ceil((X0 - 560 / s) / d)
        k1 = math.floor((X0 + 560 / s) / d)
        for k in range(k0, k1 + 1):
            if n_ == n0 and k % 10 == 0:
                continue
            x = 540 + (k * d - X0) * s + dx
            c.drawLine(x, ysol + 2, x, ysol + haut, p_)


def _grille(c, s, X0, dx, ysol, hexa):
    """World grid behind the dominoes (powers of 10 of the first domino, two decades fading): its lines tighten
    during the whole zoom-out, as in "Powers of Ten". Without it, the middle frames of the video are identical
    from one second to the next (the camera keeps the falling domino at the same size)."""
    n0 = math.ceil(math.log10(35 / (H0 * s)))       # finest decade whose lines are 35 px apart or more
    c.save()
    c.clipRect(R.skia.Rect.MakeLTRB(0, 380, 1080, ysol))
    for n_ in (n0, n0 + 1, n0 + 2):
        d = H0 * 10 ** n_
        a = 0.14 * min(1.0, max(0.0, (d * s - 35) / 150))
        if a < 0.005:
            continue
        p_ = R.peinture(hexa, a, trait=2)
        for k in range(math.ceil((X0 - 560 / s) / d), math.floor((X0 + 560 / s) / d) + 1):
            if n_ == n0 + 2 or k % 10:                  # a shared line is drawn only by the coarser decade
                x = 540 + (k * d - X0) * s + dx
                c.drawLine(x, 380, x, ysol, p_)
        for j in range(1, math.floor((ysol - 380) / s / d) + 1):
            if n_ == n0 + 2 or j % 10:
                c.drawLine(0, ysol - j * d * s, 1080, ysol - j * d * s, p_)
    c.restore()


def _secousse(t, vt):
    if vt is None or t < vt or t > vt + 0.7:
        return 0.0, 0.0
    d = t - vt
    a = 18 * math.exp(-d / 0.17)
    return a * math.sin(d * 95), 0.7 * a * math.cos(d * 73)


def dessiner(c, etat, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st, txt = rec["mecanique"], rec["style"], rec["texte"]
    t = ctx["t"]
    meta = enr.meta
    pal = PALETTES[st["palette"]]
    clair = st["palette"] == "creme"
    blanc = pal["texte"]
    noir = "#000000" if blanc != "#1d1d1d" else "#ffffff"
    N = meta["N"]
    hs, ws = meta["hs"], meta["ws"]
    s, X0 = etat["cam"]
    vt = meta["victoire_t"]
    dx, dy = _secousse(t, vt)
    ysol = Y_SOL + dy
    D = etat["d"]
    # the scene (floor, reflection, dominoes, dust) in a layer, faded out on the right (TikTok button column)
    sol = m.get("sol", "ligne")
    # floor tinted with the color of the falling domino: it changes hue along the chain (a frame that is 90 % black
    # is dull: measured colorfulness 13.7, target 20)
    teinte = _couleur(rec, etat["k"], N) if m.get("couleurs") != "ivoire" else pal["accent"]
    a_sol = {"plein": 0.32, "reflet": 0.2, "ligne": 0.14}.get(sol, 0.14)
    deg = R.skia.GradientShader.MakeLinear([(0, ysol), (0, 1920)], [R.couleur(teinte, a_sol).toColor(), R.couleur(teinte, a_sol * 0.45).toColor()])
    c.drawRect(R.skia.Rect.MakeLTRB(0, ysol, 1080, 1920), R.skia.Paint(Shader=deg))
    c.saveLayer()
    _grille(c, s, X0, dx, ysol, blanc)
    vis = []
    for k in range(N):
        x, y, a = (float(v) for v in D[k])
        h_px, w_px = hs[k] * s, ws[k] * s
        sx = 540 + (x - X0) * s + dx
        if h_px < 0.8 or sx + h_px < -40 or sx - h_px > 1120:
            continue
        vis.append((k, sx, y * s, a, w_px, h_px))
    pts_hexa = "#1d1d1d" if m.get("couleurs") == "ivoire" and not clair else ("#fbf8ef" if m.get("couleurs") == "ivoire" else "#ffffff")
    if sol == "reflet":
        c.saveLayer()
        for (k, sx, yy, a, w_px, h_px) in vis:
            _domino(c, sx, ysol + yy, -a, w_px, h_px, _couleur(rec, k, N), pts_hexa, k, 1.0)
        masque = R.skia.GradientShader.MakeLinear([(0, ysol), (0, ysol + 230)],
                                                  [R.skia.Color4f(0, 0, 0, 0.32).toColor(), R.skia.Color4f(0, 0, 0, 0).toColor()])
        c.drawRect(R.skia.Rect.MakeLTRB(0, 0, 1080, 1920), R.skia.Paint(Shader=masque, BlendMode=R.skia.BlendMode.kDstIn))
        c.restore()
    c.drawLine(-10, ysol, 1090, ysol, R.peinture(blanc, 0.55, trait=4))
    _graduations(c, s, X0, dx, ysol, blanc)
    for (k, sx, yy, a, w_px, h_px) in vis:
        _domino(c, sx, ysol - yy, a, w_px, h_px, _couleur(rec, k, N), pts_hexa, k)
    # giant's dust (world space), after the impact
    if vt is not None and vt <= t < vt + 1.6:
        rng = random.Random(meta["seed"])
        x0, hg = meta["crash_x"]
        eg = ws[-1]
        poussiere = "#ffffff" if not clair else "#9a8f80"
        d = t - vt
        for q in range(46):
            px = x0 + rng.uniform(-0.05, 1.05) * hg
            vx = rng.uniform(-0.35, 0.45) * hg
            vy = rng.uniform(0.2, 0.8) * hg
            wx = px + vx * d
            wy = eg + vy * d - 1.2 * hg * d * d       # cloud rising from the top of the fallen giant
            if wy < 0:
                continue
            r_ = rng.uniform(0.008, 0.022) * hg * s * (1 + d)
            c.drawCircle(540 + (wx - X0) * s + dx, ysol - wy * s, r_, R.peinture(poussiere, 0.55 * (1 - d / 1.6)))
    fondu = R.skia.GradientShader.MakeLinear([(FONDU[0], 0), (FONDU[1], 0)],
                                             [R.skia.Color4f(0, 0, 0, 1).toColor(), R.skia.Color4f(0, 0, 0, 0).toColor()])
    c.drawRect(R.skia.Rect.MakeLTRB(0, 0, 1080, 1920), R.skia.Paint(Shader=fondu, BlendMode=R.skia.BlendMode.kDstIn))
    c.restore()
    # hook, counter (outside the camera)
    R.accroche(c, rec, y0=250)
    k = etat["k"]
    ms = _fmt(hs[k] / hs[0])
    R.texte(c, f"#{k + 1}/{N}", 90, Y_SOL + 120, 52, blanc, noir, align="gauche", alpha=0.92)
    n_ = m.get("groupe", 1)
    if k == 0:
        lab = f"x{m['facteur']:g} each" if n_ == 1 else f"x{m['facteur']:g} every {n_}"
    else:                                         # in steps, the 2nd is the size of the 1st: no "x1.0 bigger"
        lab = f"x{ms} bigger" if hs[k] > 1.01 * hs[0] else "same size"
    tl = R.ajuster(lab, 600, 52)                  # never over the number on the left (which reaches x ~280)
    w_ = R._police(int(tl)).measureText(lab)
    R.texte(c, lab, 920 - w_, Y_SOL + 120, tl, pal["accent"], noir, align="gauche", alpha=0.92)
    if vt is not None and t >= vt + 0.12:
        a = min(1.0, (t - vt - 0.12) / 0.25)
        fin = txt.get("final") or f"{_fois(meta['rapport']).upper()} BIGGER!"
        taille = R.ajuster(fin, 880, 130) * (1 + 0.08 * math.exp(-(t - vt) / 0.25))
        R.texte(c, fin, 540, 640, taille, pal["accent"], noir, alpha=a)


def _fmt(x):
    """Counter: exact value that climbs (1.25, 1.56, 37, 1,204, 290,741); "x1.2" for 1.25 would be wrong;
    beyond a billion, short form ("7.2 trillion": 18 digits would overflow onto "#89/89")."""
    if x >= 1e9:
        return _rond(x)
    return f"{x:.2f}".rstrip("0").rstrip(".") if x < 9.995 else f"{int(round(x)):,}"


def _rond(x):
    """Hook and final text: 2 significant digits ("290,000", "1.8 million")."""
    for seuil, mot in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if x >= seuil:
            v = x / seuil
            v = f"{v:.1f}".rstrip("0").rstrip(".") if v < 10 else f"{int(round(v, -len(str(int(v))) + 2)):,}"
            return f"{v} {mot}"
    if x >= 1000:
        e = 10 ** (len(str(int(x))) - 2)
        return f"{int(round(x / e) * e):,}"
    return f"{int(round(x))}"


def _fois(x):
    """'290,000x' but '2 million times' (never '2 millionx')."""
    r = _rond(x)
    return r + (" times" if "illion" in r else "x")


# ------------------------------------------------------------------ texts and sound

def accroches(m, rng):
    """Hooks written for this generator."""
    N, f, n = m["N"], m["facteur"], m.get("groupe", 1)
    fs = f"{f:g}"
    rs = _fois(rapport(m))
    if n == 1:
        return [f"Each domino is {fs}x bigger than the one before", f"Every domino is {fs}x the size of the previous",
                f"{N} dominoes, each {fs}x bigger. Wait for #{N}", f"Domino #{N} is {rs} bigger than #1",
                f"Can a tiny domino take down one {rs} its size?"]
    grandit = "double in size" if f == 2 else f"grow {fs}x"
    return [f"Every {n} dominoes they {grandit}. Wait for #{N}", f"The last domino is {rs} bigger than the first",
            f"Can a tiny domino take down one {rs} its size?"]


def legende(r):
    m = r["mecanique"]
    if r.get("graine_recette", 0) % 2:
        return f"Does the tiny first domino really bring down #{m['N']}? Guess before the end 👀"
    return f"The last one is {_fois(rapport(m))} bigger than the first. Does the chain make it? Guess first 👀"


def normaliser(r, fixe, rng):
    """What depends on a hand-fixed value: number of dominoes bounded by the factor, thickness, and the playback
    speed calibrated on the duration (the giant touches the floor 1.6 s before the end)."""
    m = r["mecanique"]
    if "mecanique.N" not in fixe:
        m["N"] = min(m["N"], _nmax(m["facteur"], m.get("groupe", 1)))
    if "mecanique.ratio" not in fixe and (m["facteur"] >= 1.3 or m.get("groupe", 1) > 1):
        m["ratio"] = max(m["ratio"], 6.0)
    if "mecanique.ecart" not in fixe and m["facteur"] >= 1.4:
        m["ecart"] = max(m["ecart"], 0.55)
    if "mecanique.vitesse" not in fixe:
        m["vitesse"] = calibrer(m, r["duree"], r.get("fps", 60))


def ajuster(r, rng):
    """The format plays its own notes (wood, high -> low with the size): no melody, no filler ticks, no reveal
    (nothing was teased)."""
    son = r["son"]
    son["declencheurs"] = []
    son["texture"] = False
    son["revelation"] = False
    son["mode"] = "dominos"
    for k in ("melodie", "teaser", "progression"):
        son.pop(k, None)
    son["instrument"] = r["mecanique"].get("instrument", "bois")
    son["instrument_final"] = "glass"
    r["style"]["motif"] = "degrade"               # plain background: the moving grid is drawn by the format
    # the wood clack (contact type: counted by check.py) stays discreet; the sustained note carries the loudness
    # (wood at 0.8: -18.3 LUFS, wood peaks shaved by the limiter; wood 0.3 + note 1.0: -15 to -16)
    son["gains"] = {"contact": 0.3, "note": 1.0, "grave": 0.75, "crash": 1.0, "contact2": 0.3, "victoire": 0.7}
    son["reverb"] = max(0.28, son.get("reverb", 0.2))   # room: the tail links the hits (no silent gap)
    son["reverb_duree"] = 2.2
