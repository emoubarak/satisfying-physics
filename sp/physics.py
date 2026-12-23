"""Custom deterministic 2D engine: balls, rotating rings with a gap, walls.

Why custom instead of pymunk for this family: the collision between a ball and an arc with a rotating gap must be
exact (the whole suspense is "does it pass or not"), and every hit must come out with its precise physical time
(t - penetration / normal speed) so the sound lands on the exact sample. Fixed substeps (1/960 s by default).

Screen coordinates (y points down), px and seconds. Positive gravity points down.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .recording import Evenement

TAU = 2 * math.pi


def wrap(a):
    """Angle wrapped into [-pi, pi]."""
    return (a + math.pi) % TAU - math.pi


@dataclass
class Balle:
    id: int
    x: float
    y: float
    vx: float
    vy: float
    r: float
    equipe: int = 0
    vivante: bool = True
    libre: bool = False          # escaped from all rings
    rebonds: int = 0
    nait: float = 0.0
    figee: bool = False          # frozen ball: immobile obstacle (infinite mass)
    sortie_t: float = -1.0


@dataclass
class Anneau:
    id: int
    cx: float
    cy: float
    R: float                    # mean radius
    ep: float                   # stroke thickness
    a0: float                   # angle of the gap centre at t=0 (rad, screen)
    omega: float                # rotation speed (rad/s)
    trou: float                 # angular width of the gap (rad); 0 = solid ring
    vivant: bool = True
    casse_t: float = -1.0
    teinte: int = 0
    cible_R: float | None = None   # for shrinking rings: target radius (soft approach)

    def angle_trou(self, t):
        return self.a0 + self.omega * t

    def dans_trou(self, ang, t, marge=0.0):
        if self.trou <= 0:
            return False
        return abs(wrap(ang - self.angle_trou(t))) < self.trou / 2 - marge

    def bouts(self, t):
        """Centres of the two arc ends (rounded caps)."""
        g = self.angle_trou(t)
        out = []
        for s in (-1, 1):
            a = g + s * self.trou / 2
            out.append((self.cx + self.R * math.cos(a), self.cy + self.R * math.sin(a), a))
        return out


@dataclass
class Monde:
    g: float = 1400.0             # gravity px/s²
    e_mur: float = 1.0            # restitution on the rings
    e_balle: float = 0.95
    sous_pas: int = 16
    fps: int = 60
    energie: str = "conservee"    # conservee: restore each ball's mechanical energy after every hit
    vmin: float = 650.0           # speed floor after a hit (keeps a ball from falling asleep)
    vmax: float = 3200.0
    bruit: float = 0.0            # small random angular perturbation at each bounce (rad), seeded
    collisions_balles: bool = True
    balles: list = field(default_factory=list)
    anneaux: list = field(default_factory=list)
    murs_ecran: bool = False      # free balls bounce on the screen edges
    t: float = 0.0
    evts: list = field(default_factory=list)
    rng: random.Random = field(default_factory=lambda: random.Random(0))
    _E: dict = field(default_factory=dict)

    # ---------- energy ----------
    def _energie(self, b):
        return 0.5 * (b.vx ** 2 + b.vy ** 2) + self.g * (2000 - b.y)

    def fixer_energie(self, b):
        self._E[b.id] = self._energie(b)

    def _restaurer(self, b):
        if self.energie != "conservee" or b.id not in self._E:
            return
        cin = self._E[b.id] - self.g * (2000 - b.y)
        v = math.hypot(b.vx, b.vy)
        if cin > 1 and v > 1e-6:
            k = math.sqrt(2 * cin) / v
            b.vx *= k
            b.vy *= k

    def _borner(self, b):
        v = math.hypot(b.vx, b.vy)
        if v < 1e-6:
            return
        k = 1.0
        if v < self.vmin:
            k = self.vmin / v
        elif v > self.vmax:
            k = self.vmax / v
        b.vx *= k
        b.vy *= k

    def _perturber(self, b):
        if self.bruit > 0:
            a = self.rng.gauss(0, self.bruit)
            c, s = math.cos(a), math.sin(a)
            b.vx, b.vy = c * b.vx - s * b.vy, s * b.vx + c * b.vy

    # ---------- hits ----------
    def _rebond(self, b, nx, ny, pen, vrel_n, e, typ, info=None, vmur=(0.0, 0.0)):
        """n points from the obstacle toward the ball. vrel_n < 0: the ball is approaching."""
        b.x += nx * pen
        b.y += ny * pen
        if vrel_n < 0:
            b.vx -= (1 + e) * vrel_n * nx
            b.vy -= (1 + e) * vrel_n * ny
            self._restaurer(b)
            self._perturber(b)
            self._borner(b)
            b.rebonds += 1
            tc = self.t - (pen / max(1.0, -vrel_n))
            force = min(1.0, -vrel_n / 2600.0)
            self.evts.append(Evenement(max(0.0, tc), typ, force, b.id, b.x - nx * b.r, b.y - ny * b.r, info or {}))
            return True
        return False

    def _anneau(self, b, a):
        dx, dy = b.x - a.cx, b.y - a.cy
        d = math.hypot(dx, dy) or 1e-9
        nx, ny = dx / d, dy / d
        ang = math.atan2(dy, dx)
        Rin, Rout = a.R - a.ep / 2, a.R + a.ep / 2
        hit = False
        if not a.dans_trou(ang, self.t):
            v_n = b.vx * nx + b.vy * ny
            if d < a.R and d + b.r > Rin:                       # inner wall, the ball is inside
                hit = self._rebond(b, -nx, -ny, d + b.r - Rin, -v_n, self.e_mur, "rebond", {"anneau": a.id})
            elif d >= a.R and d - b.r < Rout:                  # outer wall, the ball is outside
                hit = self._rebond(b, nx, ny, Rout - (d - b.r), v_n, self.e_mur, "rebond", {"anneau": a.id, "dehors": True})
        if a.trou > 0:                                          # rounded caps at the gap edges
            for (px, py, aa) in a.bouts(self.t):
                ddx, ddy = b.x - px, b.y - py
                dd = math.hypot(ddx, ddy) or 1e-9
                if dd < b.r + a.ep / 2:
                    mx, my = ddx / dd, ddy / dd
                    # speed of the tip (rotation): omega x (p - c)
                    ux, uy = -a.omega * (py - a.cy), a.omega * (px - a.cx)
                    vr = (b.vx - ux) * mx + (b.vy - uy) * my
                    hit |= self._rebond(b, mx, my, b.r + a.ep / 2 - dd, vr, self.e_mur, "rebond", {"anneau": a.id, "bord": True})
        return hit

    def _balle_balle(self, b1, b2):
        if b1.figee and b2.figee:
            return
        if b1.figee or b2.figee:
            f, b = (b1, b2) if b1.figee else (b2, b1)
            dx, dy = b.x - f.x, b.y - f.y
            d2 = dx * dx + dy * dy
            rr = b.r + f.r
            if d2 < rr * rr and d2 > 0:
                d = math.sqrt(d2)
                self._rebond(b, dx / d, dy / d, rr - d, b.vx * dx / d + b.vy * dy / d, self.e_mur, "rebond",
                             {"figee": f.id})
            return
        dx, dy = b2.x - b1.x, b2.y - b1.y
        d2 = dx * dx + dy * dy
        rr = b1.r + b2.r
        if d2 >= rr * rr or d2 == 0:
            return
        d = math.sqrt(d2)
        nx, ny = dx / d, dy / d
        pen = rr - d
        m1, m2 = b1.r ** 2, b2.r ** 2
        b1.x -= nx * pen * m2 / (m1 + m2)
        b1.y -= ny * pen * m2 / (m1 + m2)
        b2.x += nx * pen * m1 / (m1 + m2)
        b2.y += ny * pen * m1 / (m1 + m2)
        vrel = (b2.vx - b1.vx) * nx + (b2.vy - b1.vy) * ny
        if vrel < 0:
            j = -(1 + self.e_balle) * vrel / (1 / m1 + 1 / m2)
            b1.vx -= j * nx / m1
            b1.vy -= j * ny / m1
            b2.vx += j * nx / m2
            b2.vy += j * ny / m2
            for b in (b1, b2):
                self._restaurer(b)
                self._borner(b)
            self.evts.append(Evenement(self.t, "contact", min(1.0, -vrel / 2600.0), b1.id,
                                       (b1.x + b2.x) / 2, (b1.y + b2.y) / 2, {"autre": b2.id}))

    def pas(self, dt):
        for b in self.balles:
            if not b.vivante or b.figee:
                continue
            b.vy += self.g * dt
            b.x += b.vx * dt
            b.y += b.vy * dt
        self.t += dt
        vivants = [a for a in self.anneaux if a.vivant]
        for b in self.balles:
            if not b.vivante or b.figee:
                continue
            for a in vivants:
                self._anneau(b, a)
            if self.murs_ecran:
                for (cond, nx, ny, pen) in ((b.x - b.r < 0, 1, 0, b.r - b.x), (b.x + b.r > 1080, -1, 0, b.x + b.r - 1080),
                                            (b.y + b.r > 1920, 0, -1, b.y + b.r - 1920)):
                    if cond:
                        self._rebond(b, nx, ny, pen, b.vx * nx + b.vy * ny, 0.85, "rebond", {"ecran": True})
        if self.collisions_balles:
            vb = [b for b in self.balles if b.vivante]
            if len(vb) <= 80:
                for i in range(len(vb)):
                    for j in range(i + 1, len(vb)):
                        self._balle_balle(vb[i], vb[j])
            else:
                self._grille(vb)

    def _grille(self, vb):
        cell = 2 * max(b.r for b in vb) + 1   # frozen balls included (obstacles)
        g = {}
        for b in vb:
            g.setdefault((int(b.x // cell), int(b.y // cell)), []).append(b)
        for (cx, cy), L in g.items():
            for dx in (0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == -1:
                        continue
                    M = L if (dx, dy) == (0, 0) else g.get((cx + dx, cy + dy), [])
                    for i, b1 in enumerate(L):
                        for b2 in (M[i + 1:] if (dx, dy) == (0, 0) else M):
                            self._balle_balle(b1, b2)
