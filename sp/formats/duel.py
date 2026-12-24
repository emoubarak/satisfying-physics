"""Format "duel": two armed balls fight in an arena, hit points at the top, KO at the end.

Armed-ball fights. Everything here is original: generic weapon names, in-house vector drawings,
own escalation rules, no character names.

Mechanics (in-house 2D physics, deterministic, 360 steps per second): two balls in bold colors bounce at imposed
speed in a square or round arena; each carries a weapon spinning around it (sword, hammer, spear, axe, scythe,
orbiting boomerang). Weapon against ball = hit (damage depends on the weapon and the impact speed, knockback on
the victim); weapon against weapon = clash (sparks, metallic sound, both weapons spin the other way, the balls
move apart). Escalation (mecanique.escalade): `rage` (each hit received enlarges the victim's weapon:
comebacks), `taille` (each hit enlarges both weapons), `spin` (each hit makes them spin faster), `vitesse` (each
hit speeds both balls up); in addition speed and rotation grow with time.

Hit points: nothing that moves depends on HP (speed, rotation and size only follow time and the number of hits).
The simulation therefore plays the whole fight first, recording each hit (base damage), then picks the damage
scale so that the starting HP (150 to 500) reach zero on a hit placed 2.2 to 4 s before the end (last 10 %); the
rest is replayed from the KO instant without the loser (slow motion, burst, text). Comebacks (who leads on HP)
do not depend on this scale: they are what the director ranks (lead changes, winner behind after halftime, close
finish, accelerating pace).

Format-specific sound: hit = dull impact (low wood) + a note that rises as the victim's HP drop (pentatonic),
weapon clash = high bell + click, wall bounces as a texture (click), KO = glass burst + low thump, victory chord.
"""
from __future__ import annotations

import bisect
import copy
import math
import random

from ..recording import Recording, Event
from .. import render as R
from ..style import PALETTES
from ..audio.melodies import pentatonic_scale

NAME_LABEL = "duel"
THRESHOLD = 55.0
HASHTAGS = ["#weaponball", "#ballbattle"]

CX, CY = 500.0, 965.0      # arena center: left of center, away from the button column (x > 930)
HALF = 388.0               # inner half-width (box) or radius (circle): x 112-888
HALF_Y = 430.0             # half-height of the box: y 535-1395 (the circle keeps the radius DEMI)
SUBSTEPS = 6                   # physics substeps per frame (360 per second)
END_TARGET = 2.8            # KO aimed at D - 2.8 s
WINDOW = (2.2, 4.0)       # KO accepted between D - 4 and D - 2.2 s (last 10 %, 2 to 4 s from the end)
Y_NAMES, Y_BAR = 402.0, 420.0
BAR_HEIGHT = 40.0

# Weapons: hit capsules in units of the ball radius (x along the weapon from the center, y sideways, w half
# thickness), rotation speed (rad/s), base damage. Tuned by measurement (30 pairs x 12 seeds): each weapon deals
# 48 to 52 % of the damage of its fights; an unbalanced pair (spear against sword: the spear wins 94 % of 24
# seeds) is rebalanced by corriger (mecanique.equilibre)
WEAPONS = {
    "SWORD":     {"cap": [(1.05, 0, 2.8, 0, 0.19)], "omega": 8.0, "dmg": 6.0},
    "HAMMER":    {"cap": [(1.0, 0, 1.95, 0, 0.1), (2.22, -0.45, 2.22, 0.45, 0.28)], "omega": 6.2, "dmg": 8.6},
    "SPEAR":     {"cap": [(1.0, 0, 3.0, 0, 0.1), (3.0, 0, 3.55, 0, 0.18)], "omega": 6.7, "dmg": 5.4},
    "AXE":       {"cap": [(1.0, 0, 2.3, 0, 0.1), (2.04, 0.18, 2.04, 0.72, 0.32)], "omega": 7.4, "dmg": 7.4},
    "SCYTHE":    {"cap": [(1.0, 0, 2.7, 0, 0.09), (2.7, 0.1, 2.55, 0.72, 0.16), (2.55, 0.72, 1.95, 1.2, 0.12)],
                  "omega": 7.0, "dmg": 6.8},
    "BOOMERANG": {"cap": [(2.35, 0, 2.35, 0, 0.52)], "omega": 8.8, "dmg": 5.0},
}
WEAPON_ORDER = ["SWORD", "HAMMER", "SPEAR", "AXE", "SCYTHE", "BOOMERANG"]
SPIN_RAMP = 1.0          # weapon rotation grows with time: x(1 + RAMPE_SPIN) at the end
RAMP_ATTACK = 2.0            # so does the attraction
PIVOT = 0.9                # the weapon grows around this point (edge of the ball)

# bold color pairs (complementary), never taken from the palette: the "mono" palette would give two gray
# balls
PAIRS = [("#ff3b5c", "#2ec4ff"), ("#ff8a00", "#8b5cff"), ("#ffd400", "#d23cff"), ("#2ee67a", "#ff3fa4"),
          ("#00e0d0", "#ff5a36"), ("#ff2e88", "#3dff9e")]

ESCALATION_STEP = {"rage": 0.025, "taille": 0.012, "spin": 0.012, "vitesse": 0.012}
CEILINGS = {"rage": 2.0, "taille": 1.8, "spin": 1.8, "vitesse": 1.8}
CRITICAL = (0.1, 2.2)      # one hit in 10 lands 2.2 times harder (yellow number)


def design_space(rng):
    a = rng.choice(WEAPON_ORDER)
    b = rng.choice([n for n in WEAPON_ORDER if n != a])
    pair_of = list(rng.choice(PAIRS))
    if rng.random() < 0.5:
        pair_of.reverse()
    esc = rng.choice(["rage", "rage", "taille", "spin", "vitesse"])
    return {
        "arme_a": a, "arme_b": b, "couleur_a": pair_of[0], "couleur_b": pair_of[1],
        "arene": rng.choice(["carre", "carre", "cercle"]),
        "escalade": esc,
        "pas": ESCALATION_STEP[esc],
        "pv": rng.choice([300, 500, 800, 1000]),
        "rayon": rng.choice([56, 60, 64]),
        "v0": rng.choice([400, 450, 500]),           # starting ball speed (px/s)
        "rampe": rng.choice([0.6, 0.8]),             # x(1 + rampe) at the end, on top of the rule
        "attirance": rng.choice([1.6, 2.0, 2.4]),    # rad/s: each ball turns toward the other (tripled at the end)
        "equilibre": 1.0,                            # damage multiplier for B (set by corriger)
    }


# ------------------------------------------------------------------ geometry

def _capsules(name_of, x, y, th, size_px, R_):
    """Hit capsules of the weapon in screen coordinates: (x1, y1, x2, y2, w)."""
    c, s = math.cos(th), math.sin(th)
    out = []
    for (x1, y1, x2, y2, w) in WEAPONS[name_of]["cap"]:
        pts = []
        for (px, py) in ((x1, y1), (x2, y2)):
            lx = (PIVOT + (px - PIVOT) * size_px) * R_
            ly = py * size_px * R_
            pts.append((x + lx * c - ly * s, y + lx * s + ly * c))
        out.append((pts[0][0], pts[0][1], pts[1][0], pts[1][1], w * size_px * R_))
    return out


def _reach(name_of, size_px, R_):
    m = 0.0
    for (x1, y1, x2, y2, w) in WEAPONS[name_of]["cap"]:
        for (px, py) in ((x1, y1), (x2, y2)):
            lx = PIVOT + (px - PIVOT) * size_px
            m = max(m, math.hypot(lx, py * size_px) + w * size_px)
    return m * R_


def _near_segment(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    u = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
    qx, qy = x1 + u * dx, y1 + u * dy
    return math.hypot(px - qx, py - qy), qx, qy


def _seg_seg(a, b):
    """Distance between two segments and the midpoint of their closest approach."""
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    # clean crossing
    d1x, d1y, d2x, d2y = ax2 - ax1, ay2 - ay1, bx2 - bx1, by2 - by1
    den = d1x * d2y - d1y * d2x
    if abs(den) > 1e-9:
        u = ((bx1 - ax1) * d2y - (by1 - ay1) * d2x) / den
        v = ((bx1 - ax1) * d1y - (by1 - ay1) * d1x) / den
        if 0 <= u <= 1 and 0 <= v <= 1:
            return 0.0, ax1 + u * d1x, ay1 + u * d1y
    best = None
    for (px, py, s) in ((ax1, ay1, b), (ax2, ay2, b), (bx1, by1, a), (bx2, by2, a)):
        d, qx, qy = _near_segment(px, py, *s[:4])
        if best is None or d < best[0]:
            best = (d, (px + qx) / 2, (py + qy) / 2)
    return best


# ------------------------------------------------------------------ simulation

class _Fight:
    def __init__(self, m, duration, rng):
        self.m, self.D, self.rng = m, duration, rng
        self.R = float(m["rayon"])
        self.names_of = [m["arme_a"], m["arme_b"]]
        self.t = 0.0
        self.speed_v = 1.0                                # shared multiplier (vitesse rule)
        self.balls = []
        for k in range(2):
            x = CX + (-1 if k == 0 else 1) * 190 + rng.uniform(-20, 20)
            y = CY + rng.uniform(-130, 130)
            a = (0.0 if k == 0 else math.pi) + rng.uniform(-0.45, 0.45)     # they rush toward each other
            v = m["v0"]
            self.balls.append({"x": x, "y": y, "vx": v * math.cos(a), "vy": v * math.sin(a),
                                "th": rng.uniform(0, math.tau), "sg": 1.0 if k == 0 else -1.0,
                                "taille": 1.0, "spin": 1.0, "vivant": True, "contact": False, "dernier": -9.0,
                                "coups": 0, "recus": 0})
        self.impact_contact = False
        self.last_impact = -9.0
        self.last_contact = 0.0
        self.last_bump = -9.0
        self.blows, self.impacts, self.walls, self.bumps = [], [], [], []
        self.ko_t = None                              # KO instant (pass 2)

    # dynamic state (to resume pass 2 at the KO instant)
    def dynamic_state(self):
        return (copy.deepcopy(self.balls), self.t, self.speed_v, self.impact_contact, self.last_impact,
                self.last_bump, self.last_contact, self.rng.getstate(),
                (len(self.blows), len(self.impacts), len(self.walls), len(self.bumps)))

    def restore_state(self, e):
        (b, self.t, self.speed_v, self.impact_contact, self.last_impact, self.last_bump, self.last_contact, rs, lens) = e
        self.balls = copy.deepcopy(b)
        self.rng.setstate(rs)
        self.blows, self.impacts = self.blows[:lens[0]], self.impacts[:lens[1]]
        self.walls, self.bumps = self.walls[:lens[2]], self.bumps[:lens[3]]

    def target_speed(self):
        p = min(1.0, self.t / self.D)
        return self.m["v0"] * (1 + self.m["rampe"] * p ** 2) * self.speed_v

    def omega(self, k):
        p = min(1.0, self.t / self.D)
        b = self.balls[k]
        party = 1.6 if (self.ko_t is not None) else 1.0          # the winner whirls its weapon
        return WEAPONS[self.names_of[k]]["omega"] * (1 + SPIN_RAMP * p ** 2) * b["spin"] * b["sg"] * party

    def _walls(self, k, b):
        R_ = self.R
        touched = False
        if self.m["arene"] == "cercle":
            dx, dy = b["x"] - CX, b["y"] - CY
            d = math.hypot(dx, dy)
            if d > HALF - R_:
                nx, ny = dx / d, dy / d
                vn = b["vx"] * nx + b["vy"] * ny
                if vn > 0:
                    b["vx"] -= 2 * vn * nx
                    b["vy"] -= 2 * vn * ny
                    touched = True
                b["x"], b["y"] = CX + nx * (HALF - R_), CY + ny * (HALF - R_)
        else:
            if b["x"] < CX - HALF + R_:
                b["x"] = CX - HALF + R_
                touched = b["vx"] < 0
                b["vx"] = abs(b["vx"])
            elif b["x"] > CX + HALF - R_:
                b["x"] = CX + HALF - R_
                touched = b["vx"] > 0
                b["vx"] = -abs(b["vx"])
            if b["y"] < CY - HALF_Y + R_:
                b["y"] = CY - HALF_Y + R_
                touched = touched or b["vy"] < 0
                b["vy"] = abs(b["vy"])
            elif b["y"] > CY + HALF_Y - R_:
                b["y"] = CY + HALF_Y - R_
                touched = touched or b["vy"] > 0
                b["vy"] = -abs(b["vy"])
        if touched:
            a = self.rng.uniform(-0.07, 0.07)       # no periodic orbit
            c, s = math.cos(a), math.sin(a)
            b["vx"], b["vy"] = b["vx"] * c - b["vy"] * s, b["vx"] * s + b["vy"] * c
            self.walls.append((self.t, k, b["x"], b["y"]))

    def _escalation(self, att, vic):
        esc, step = self.m["escalade"], self.m["pas"]
        cap = CEILINGS[esc]
        if esc == "rage":
            v = self.balls[vic]
            v["taille"] = min(cap, v["taille"] + step)
        elif esc == "taille":
            for b in self.balls:
                b["taille"] = min(cap, b["taille"] + step)
        elif esc == "spin":
            for b in self.balls:
                b["spin"] = min(cap, b["spin"] + step)
        elif esc == "vitesse":
            self.speed_v = min(cap, self.speed_v + step)

    def step(self, dt):
        self.t += dt
        R_ = self.R
        lent = 1.0
        if self.ko_t is not None:                    # slow motion right after the KO
            lent = 0.3 + 0.7 * min(1.0, (self.t - self.ko_t) / 0.45)
        for k, b in enumerate(self.balls):
            if not b["vivant"]:
                continue
            b["x"] += b["vx"] * dt * lent
            b["y"] += b["vy"] * dt * lent
            b["th"] += self.omega(k) * dt * lent
            self._walls(k, b)
        A, B = self.balls
        n_blows = 0
        if A["vivant"] and B["vivant"]:
            dx, dy = B["x"] - A["x"], B["y"] - A["y"]
            d = math.hypot(dx, dy) or 1e-6
            nx, ny = dx / d, dy / d
            # the fighters seek each other: each velocity turns toward the opponent (faster and faster)
            # impatience: with no contact for over a second, they turn tighter (no mutual orbit)
            imp = 1 + 2.0 * max(0.0, min(1.0, (self.t - self.last_contact - 1.0) / 1.5))
            kap = self.m.get("attirance", 1.2) * (1 + RAMP_ATTACK * min(1.0, self.t / self.D)) * self.speed_v * imp * dt
            for b, ex, ey in ((A, nx, ny), (B, -nx, -ny)):
                report_c = b["vx"] * ey - b["vy"] * ex
                dot = b["vx"] * ex + b["vy"] * ey
                ang = math.atan2(report_c, dot)               # angle from the velocity to the target
                rot = max(-kap, min(kap, ang))
                c_, s_ = math.cos(rot), math.sin(rot)
                b["vx"], b["vy"] = b["vx"] * c_ - b["vy"] * s_, b["vx"] * s_ + b["vy"] * c_
            # ball against ball: elastic collision (equal masses)
            if d < 2 * R_:
                va = A["vx"] * nx + A["vy"] * ny
                vb = B["vx"] * nx + B["vy"] * ny
                if va - vb > 0:
                    A["vx"] += (vb - va) * nx
                    A["vy"] += (vb - va) * ny
                    B["vx"] += (va - vb) * nx
                    B["vy"] += (va - vb) * ny
                    self.last_contact = self.t
                    if self.t - self.last_bump > 0.15:
                        self.last_bump = self.t
                        self.bumps.append((self.t, (A["x"] + B["x"]) / 2, (A["y"] + B["y"]) / 2))
                rec = (2 * R_ - d) / 2
                A["x"] -= nx * rec
                A["y"] -= ny * rec
                B["x"] += nx * rec
                B["y"] += ny * rec
            pa = _reach(self.names_of[0], A["taille"], R_)
            pb = _reach(self.names_of[1], B["taille"], R_)
            caps = [None, None]
            # weapon against weapon: clash, both weapons spin the other way, the balls move apart
            impact = None
            if d < pa + pb:
                caps = [_capsules(self.names_of[0], A["x"], A["y"], A["th"], A["taille"], R_),
                        _capsules(self.names_of[1], B["x"], B["y"], B["th"], B["taille"], R_)]
                for ca in caps[0]:
                    for cb in caps[1]:
                        dd, mx, my = _seg_seg(ca, cb)
                        if dd < ca[4] + cb[4]:
                            impact = (mx, my)
                            break
                    if impact:
                        break
            if impact and not self.impact_contact and self.t - self.last_impact > 0.1:
                self.last_impact = self.last_contact = self.t
                self.impacts.append((self.t, impact[0], impact[1]))
                A["sg"] *= -1
                B["sg"] *= -1
                va = A["vx"] * nx + A["vy"] * ny
                if va > 0:
                    A["vx"] -= 2 * va * nx
                    A["vy"] -= 2 * va * ny
                vb = B["vx"] * nx + B["vy"] * ny
                if vb < 0:
                    B["vx"] -= 2 * vb * nx
                    B["vy"] -= 2 * vb * ny
            self.impact_contact = impact is not None
            # weapon against ball: hit (one per weapon entry, at least 0.2 s between two hits by the same weapon)
            if not impact:
                for att, vic, sgn in ((0, 1, 1.0), (1, 0, -1.0)):
                    a_, v_ = self.balls[att], self.balls[vic]
                    reach = pa if att == 0 else pb
                    contact = None
                    if d < reach + R_:
                        if caps[att] is None:
                            caps[att] = _capsules(self.names_of[att], a_["x"], a_["y"], a_["th"], a_["taille"], R_)
                        for cap in caps[att]:
                            dd, qx, qy = _near_segment(v_["x"], v_["y"], *cap[:4])
                            if dd < R_ + cap[4]:
                                contact = (qx, qy)
                                break
                    if contact and not a_["contact"] and self.t - a_["dernier"] > 0.2:
                        a_["dernier"] = self.last_contact = self.t
                        a_["coups"] += 1
                        v_["recus"] += 1
                        # tip speed at the impact point (rotation + translation) relative to the victim
                        rx, ry = contact[0] - a_["x"], contact[1] - a_["y"]
                        om = self.omega(att)
                        tx, ty = a_["vx"] - om * ry - v_["vx"], a_["vy"] + om * rx - v_["vy"]
                        rel = math.hypot(tx, ty)
                        f = max(0.7, min(1.6, 0.7 + 0.45 * rel / 900.0))
                        if self.rng.random() < CRITICAL[0]:      # critical hit: bigger damage (comebacks)
                            f *= CRITICAL[1]
                        base = WEAPONS[self.names_of[att]]["dmg"] * f * (self.m.get("equilibre", 1.0) if att == 1 else 1.0)
                        self.blows.append((self.t, att, vic, base, contact[0], contact[1], f))
                        n_blows += 1
                        # knockback: the victim moves away from the attacker, the attacker slightly backward
                        ex, ey = sgn * nx, sgn * ny            # from the attacker to the victim
                        sp = math.hypot(v_["vx"], v_["vy"]) or 1.0
                        ux, uy = 0.35 * v_["vx"] / sp + 0.65 * ex, 0.35 * v_["vy"] / sp + 0.65 * ey
                        u = math.hypot(ux, uy) or 1.0
                        v_["vx"], v_["vy"] = ux / u * sp, uy / u * sp
                        sa = math.hypot(a_["vx"], a_["vy"]) or 1.0
                        ux, uy = 0.75 * a_["vx"] / sa - 0.25 * ex, 0.75 * a_["vy"] / sa - 0.25 * ey
                        u = math.hypot(ux, uy) or 1.0
                        a_["vx"], a_["vy"] = ux / u * sa, uy / u * sa
                        self._escalation(att, vic)
                    a_["contact"] = contact is not None
        # imposed speed (escalation over time, never stops)
        target = self.target_speed()
        for b in self.balls:
            if b["vivant"]:
                s = math.hypot(b["vx"], b["vy"]) or 1.0
                b["vx"], b["vy"] = b["vx"] / s * target, b["vy"] / s * target
        return n_blows

    def image(self):
        return [(round(b["x"], 2), round(b["y"], 2), round(b["th"], 4), round(b["taille"], 3), b["vivant"])
                for b in self.balls]


def _calibrate(blows, pv, D):
    """Damage scale: the starting HP reach zero on a hit placed in the end window.
    Returns (scale, index of the KO hit, loser) or None."""
    lo, hi = D - WINDOW[1], D - WINDOW[0]
    target = D - END_TARGET
    best = None
    for j in range(260):
        s = 0.15 * (60.0 ** (j / 259))               # 0.15 to 9
        cum = [0, 0]
        ko = None
        for i, (t, att, vic, base, *_r) in enumerate(blows):
            cum[vic] += max(1, int(round(base * s)))
            if cum[vic] >= pv:
                ko = (i, vic, t)
                break
        if ko is None:
            continue
        i, vic, t = ko
        if not lo <= t <= hi:
            continue
        # hits in the same substep (double hit): the winner must not fall too
        cw = cum[1 - vic]
        for (t2, att2, vic2, base2, *_r) in blows[i + 1:]:
            if t2 > t + 1e-9:
                break
            if vic2 == 1 - vic:
                cw += max(1, int(round(base2 * s)))
        if cw >= pv:
            continue
        margin = (pv - cw) / pv
        note = abs(t - target) + 2.5 * margin
        if best is None or note < best[0]:
            best = (note, s, i, vic)
    return None if best is None else best[1:]


def simulate(recipe, seed, duration=None):
    m = recipe["mecanique"]
    fps = recipe.get("fps", 60)
    duration = duration or recipe["duree"]
    n_img = int(round(duration * fps))
    N = n_img * SUBSTEPS
    dt = 1.0 / (fps * SUBSTEPS)
    rng = random.Random(seed)
    cb = _Fight(m, duration, rng)
    images, instants = [], {}
    for n in range(1, N + 1):
        if cb.step(dt):
            instants[len(cb.blows) - 1] = (n, cb.dynamic_state(), len(images))
        if n % SUBSTEPS == 0:
            images.append(cb.image())
    pv = m["pv"]
    cal = _calibrate(cb.blows, pv, duration)
    s, i_ko, loser = (cal if cal else (1.0, None, None))
    ko_t = ko_pos = None
    if cal:
        # the KO hit may be followed by another in the same substep: resume at the end of that substep
        key = max(k for k in instants if k >= i_ko and cb.blows[k][0] == cb.blows[i_ko][0])
        n0, state, n_images = instants[key]
        cb.restore_state(state)
        ko_t = cb.t
        lb = cb.balls[loser]
        ko_pos = (round(lb["x"], 2), round(lb["y"], 2), round(lb["th"], 4), round(lb["taille"], 3))
        lb["vivant"] = False
        cb.ko_t = ko_t
        images = images[:n_images]
        for n in range(n0 + 1, N + 1):
            cb.step(dt)
            if n % SUBSTEPS == 0:
                images.append(cb.image())
    winner = None if loser is None else 1 - loser
    # HP frame by frame, displayed damage (integers)
    blows = []
    hp = [pv, pv]
    for (t, att, vic, base, x, y, f) in cb.blows:
        if ko_t is not None and t > ko_t + 1e-9:
            break
        d = max(1, int(round(base * s)))
        hp[vic] = max(0, hp[vic] - d)
        blows.append((round(t, 4), att, vic, d, round(x, 1), round(y, 1), hp[vic], round(f, 3)))
    blow_times = [c[0] for c in blows]
    frames = []
    j = 0
    hpc = [pv, pv]
    for i, b in enumerate(images):
        t = (i + 1) / fps
        while j < len(blows) and blows[j][0] <= t + 1e-9:
            hpc[blows[j][2]] = blows[j][6]
            j += 1
        frames.append({"t": t, "b": b, "hp": (hpc[0], hpc[1]), "en_jeu": sum(1 for x in b if x[4])})
    evts = _events_of(recipe, cb, blows, ko_t, ko_pos, loser, winner, duration)
    meta = {"victoire_t": ko_t, "seed": seed, "gagnant": None if winner is None else m["arme_a" if winner == 0 else "arme_b"],
            "gagnant_k": winner, "perdant": loser, "echelle": round(s, 4), "pv": pv,
            "coups": blows, "coups_t": blow_times, "chocs": [(round(t, 4), round(x, 1), round(y, 1)) for (t, x, y) in cb.impacts
                                                          if ko_t is None or t <= ko_t],
            "ko_pos": ko_pos, "noms": [m["arme_a"], m["arme_b"]], "couleurs": [m["couleur_a"], m["couleur_b"]],
            "rayon": cb.R}
    meta.update(_drama(frames, blows, cb.impacts, ko_t, winner, pv, duration))
    # same window as the ergonomics check (sp/ergonomics.py): sounds in the first 5 s versus 80-92 % of the video
    audible = [e.t for e in evts if e.type in ("impact", "choc", "mur") and (ko_t is None or e.t <= ko_t)]
    start_t = sum(1 for t in audible if t < 5.0) / 5.0
    end = sum(1 for t in audible if 0.8 * duration <= t < 0.92 * duration) / (0.12 * duration)
    meta["ratio_son"] = round(end / max(0.2, start_t), 2)
    return Recording(fps, duration, frames, evts, meta)


def _drama(frames, blows, impacts, ko_t, winner, pv, D):
    """Drama measurements (read by score and corriger, which do not receive the frames)."""
    out = {"changements": 0, "retard_gagnant": 0.0, "marge": 1.0, "ratio_escalade": 0.0, "trou_max": D,
           "degat_moyen": 0.0, "n_coups": len(blows), "n_chocs": len(impacts)}
    if ko_t is None or not blows:
        return out
    hyst = 0.03 * pv
    head_of, ch = 0, 0
    delay = 0.0
    for fr in frames:
        if fr["t"] > ko_t:
            break
        diff = fr["hp"][0] - fr["hp"][1]           # > 0: A leads
        if diff > hyst and head_of != 1:
            ch += head_of != 0
            head_of = 1
        elif diff < -hyst and head_of != -1:
            ch += head_of != 0
            head_of = -1
        if fr["t"] >= 0.5 * D:
            gap = (fr["hp"][1 - winner] - fr["hp"][winner]) / pv     # > 0: the future winner is behind
            delay = max(delay, gap)
    out["changements"] = ch
    out["retard_gagnant"] = round(delay, 3)
    out["marge"] = round(_final_hp(blows, winner, pv) / pv, 3)
    ts = sorted([c[0] for c in blows] + [c[0] for c in impacts if c[0] <= ko_t])
    q = ko_t / 4
    start_t = sum(1 for t in ts if t < q)
    end = sum(1 for t in ts if t >= ko_t - q)
    out["ratio_escalade"] = round(end / max(1, start_t), 2)
    pts = [0.0] + ts + [ko_t]                        # dead time: no hit and no weapon clash
    out["trou_max"] = round(max(b - a for a, b in zip(pts, pts[1:])), 2)
    out["degat_moyen"] = round(sum(c[3] for c in blows) / len(blows), 1)
    return out


def _final_hp(blows, k, pv):
    hp = pv
    for c in blows:
        if c[2] == k:
            hp = c[6]
    return hp


def _events_of(recipe, cb, blows, ko_t, ko_pos, loser, winner, D):
    sound = recipe.get("son", {})
    instr = sound.get("instrument", "marimba")
    base = 69 if instr == "vcsl_xylo" else 57
    scale_notes = pentatonic_scale(base, 2)              # A major pentatonic, 11 notes
    pv = recipe["mecanique"]["pv"]
    ev = [Event(0.1, "gong", 0.8, 0, CX, CY, {"son": "cloche", "note": 57, "gain": 0.9}),
          Event(0.1, "gong", 0.8, 0, CX, CY, {"son": "bois", "note": 45, "gain": 0.8})]
    for (t, att, vic, d, x, y, hp, f) in blows:
        force = round(min(1.0, 0.45 + 0.35 * f), 3)
        idx = min(len(scale_notes) - 1, int(round((1 - hp / pv) * (len(scale_notes) - 1))))
        ev.append(Event(t, "impact", force, vic, x, y, {"son": "bois", "note": 40 + 2 * vic, "gain": 1.0}))
        # the note follows the dull impact by 12 ms: two sharp attacks on the same sample went over 0 dBFS
        # after AAC encoding (-0.3 dBFS measured, xylophone hit hard + wood)
        ev.append(Event(t + 0.012, "touche", min(force, 0.8), vic, x, y, {"son": instr, "note": scale_notes[idx], "gain": 0.85}))
    # A, C#, E, F#: same scale as the hits; the FM bell above E6 went over -1 dBFS after AAC
    impact_notes = [81, 85, 88, 90]
    for k, (t, x, y) in enumerate(cb.impacts):
        if ko_t is not None and t > ko_t:
            break
        ev.append(Event(t, "choc", 0.7, 0, x, y, {"son": "cloche", "note": impact_notes[k % 4], "gain": 0.45}))
    for (t, k, x, y) in cb.walls:
        ev.append(Event(t, "mur", 0.5, k, x, y, {"son": "kalimba", "note": (81, 88)[k], "gain": 0.35, "texture": True}))
    for (t, x, y) in cb.bumps:
        if ko_t is not None and t > ko_t:
            break
        ev.append(Event(t, "bosse", 0.6, 0, x, y, {"son": "bois", "note": 57, "gain": 0.55}))
    if ko_t is not None:
        x, y = ko_pos[0], ko_pos[1]
        ev.append(Event(ko_t, "casse", 1.0, loser, x, y))
        ev.append(Event(ko_t, "ko", 1.0, loser, x, y, {"son": "bois", "note": 45, "gain": 0.8}))
        ev.append(Event(ko_t, "ko", 1.0, loser, x, y, {"son": "cloche", "note": 45, "gain": 0.8}))
        ev.append(Event(ko_t + 0.05, "victoire", 1.0, winner, 540, 960, {"notes": [57, 64, 69, 73, 76, 81]}))
    ev = [e for e in ev if e.t < D]
    ev.sort(key=lambda e: e.t)
    return ev


# ------------------------------------------------------------------ director

def score(enr, recipe):
    me = enr.meta
    vt = me.get("victoire_t")
    if vt is None:
        return -100.0
    D = enr.duration
    s = 20.0
    ch = me["changements"]
    s += 7 * min(5, ch)
    if ch == 0:
        s -= 15
    s += min(18.0, 60 * me["retard_gagnant"])           # the winner was behind after halftime (comeback)
    s += 15 * max(0.0, 1 - me["marge"] / 0.35)           # close finish: the winner has few HP left
    r = me["ratio_escalade"]
    s += 8 if r >= 1.8 else -12 * (1.8 - r)              # hits and clashes closer together at the end than at the start
    s -= 6 * max(0.0, me["trou_max"] - 4.0)              # no dead time between two hits
    s -= 15 * max(0.0, 2.2 - me.get("ratio_son", 2.2))   # sounds x1.8 at least at the check: margin at x2.2
    s -= 6 * abs(vt - (D - END_TARGET))
    if vt < 0.9 * D:
        s -= 40
    if me["degat_moyen"] < 3:
        s -= 10
    return round(s, 2)


def correct(recipe, enrs):
    m = recipe["mecanique"]
    ok = [e for e in enrs if e.meta.get("victoire_t") is not None]
    if len(ok) < len(enrs) / 3:
        m["v0"] = int(round(m["v0"] * 1.12))
        return f"too few KOs possible in the window ({len(ok)}/{len(enrs)}): faster balls ({m['v0']} px/s)"
    fa = sum(1 for e in ok if e.meta["gagnant_k"] == 0) / len(ok)
    if fa > 0.65:
        m["equilibre"] = round(m.get("equilibre", 1.0) * 1.2, 3)
        return f"{m['arme_a']} wins {fa:.0%} of seeds: damage of {m['arme_b']} x{m['equilibre']}"
    if fa < 0.35:
        m["equilibre"] = round(m.get("equilibre", 1.0) / 1.2, 3)
        return f"{m['arme_b']} wins {1 - fa:.0%} of seeds: damage of {m['arme_b']} x{m['equilibre']}"
    ch = sorted(e.meta["changements"] for e in ok)
    if ch[len(ch) // 2] < 2 and m["escalade"] != "rage":
        m["pas"] = round(m["pas"] * 1.3, 4)
        return f"few comebacks: stronger escalation ({m['pas']} per hit)"
    return "nothing"


# ------------------------------------------------------------------ drawing

def _p(hexa, a=1.0, stroke=None):
    p = R.paint_of(hexa, max(0.0, min(1.0, a)), stroke=stroke)
    if stroke:
        p.setStrokeCap(R.skia.Paint.kRound_Cap)
        p.setStrokeJoin(R.skia.Paint.kRound_Join)
    return p


def _poly(pts):
    path = R.skia.Path()
    path.moveTo(*pts[0])
    for q in pts[1:]:
        path.lineTo(*q)
    path.close()
    return path


STEEL, STEEL_EDGE, WEAPON_WOOD = "#eef3f8", "#7d8a9a", "#8a5a3c"


def _weapon(c, name_of, Rb, colours_of, a=1.0, th_propre=0.0):
    """Draw the weapon along +x (ball frame, already rotated and scaled). In-house drawings: light steel blade
    edged in gray, wooden handle, ring in the fighter's color."""
    k = Rb
    edge = _p(STEEL_EDGE, a, stroke=max(2.0, 0.06 * k))
    black = _p("#1b1b22", a, stroke=max(2.0, 0.05 * k))

    def round_i(x0, x1, w):
        r = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(x0 * k, -w * k, x1 * k, w * k), w * k, w * k)
        c.drawRRect(r, _p(WEAPON_WOOD, a))
        c.drawRRect(r, black)

    if name_of == "SWORD":
        round_i(0.8, 1.05, 0.1)
        lame = _poly([(1.08 * k, -0.21 * k), (2.5 * k, -0.18 * k), (2.95 * k, 0), (2.5 * k, 0.18 * k), (1.08 * k, 0.21 * k)])
        c.drawPath(lame, _p(STEEL, a))
        c.drawPath(lame, edge)
        c.drawLine(1.18 * k, 0, 2.4 * k, 0, _p("#aeb9c6", a, stroke=0.07 * k))
        keep_flag = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(0.96 * k, -0.44 * k, 1.13 * k, 0.44 * k), 0.07 * k, 0.07 * k)
        c.drawRRect(keep_flag, _p(colours_of, a))
        c.drawRRect(keep_flag, black)
    elif name_of == "HAMMER":
        round_i(0.8, 2.05, 0.1)
        c.drawRect(R.skia.Rect.MakeLTRB(0.95 * k, -0.12 * k, 1.2 * k, 0.12 * k), _p(colours_of, a))
        head_of = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(1.94 * k, -0.56 * k, 2.5 * k, 0.56 * k), 0.1 * k, 0.1 * k)
        c.drawRRect(head_of, _p("#c9d2dc", a))
        c.drawRRect(head_of, edge)
        c.drawRect(R.skia.Rect.MakeLTRB(2.13 * k, -0.56 * k, 2.31 * k, 0.56 * k), _p(colours_of, a))
    elif name_of == "SPEAR":
        round_i(0.8, 3.1, 0.09)
        c.drawRect(R.skia.Rect.MakeLTRB(2.88 * k, -0.13 * k, 3.06 * k, 0.13 * k), _p(colours_of, a))
        tip_point = _poly([(3.02 * k, -0.25 * k), (3.68 * k, 0), (3.02 * k, 0.25 * k), (3.14 * k, 0)])
        c.drawPath(tip_point, _p(STEEL, a))
        c.drawPath(tip_point, edge)
    elif name_of == "AXE":
        round_i(0.8, 2.38, 0.1)
        lame = R.skia.Path()
        lame.moveTo(1.76 * k, 0.08 * k)
        lame.lineTo(1.56 * k, 0.55 * k)
        lame.quadTo(2.04 * k, 1.12 * k, 2.52 * k, 0.55 * k)
        lame.lineTo(2.32 * k, 0.08 * k)
        lame.close()
        c.drawPath(lame, _p(STEEL, a))
        c.drawPath(lame, edge)
        c.drawRect(R.skia.Rect.MakeLTRB(1.72 * k, -0.13 * k, 2.36 * k, 0.06 * k), _p(colours_of, a))
    elif name_of == "SCYTHE":
        round_i(0.8, 2.78, 0.09)
        lame = R.skia.Path()
        lame.moveTo(2.78 * k, 0.0)
        lame.quadTo(3.02 * k, 1.0 * k, 1.82 * k, 1.36 * k)
        lame.quadTo(2.58 * k, 0.8 * k, 2.5 * k, 0.04 * k)
        lame.close()
        c.drawPath(lame, _p(STEEL, a))
        c.drawPath(lame, edge)
        c.drawRect(R.skia.Rect.MakeLTRB(2.4 * k, -0.13 * k, 2.8 * k, 0.13 * k), _p(colours_of, a))
    elif name_of == "BOOMERANG":
        c.save()
        c.translate(2.35 * k, 0)
        c.rotate(math.degrees(th_propre))
        v = R.skia.Path()
        v.moveTo(-0.55 * k, -0.34 * k)
        v.quadTo(0, 0.08 * k, 0.55 * k, -0.34 * k)
        c.drawPath(v, _p("#1b1b22", a, stroke=0.36 * k))
        c.drawPath(v, _p(colours_of, a, stroke=0.26 * k))
        c.drawPath(v, _p("#ffffff", 0.45 * a, stroke=0.07 * k))
        c.restore()


def _arena_shape(m):
    if m["arene"] == "cercle":
        p = R.skia.Path()
        p.addCircle(CX, CY, HALF)
        return p
    p = R.skia.Path()
    p.addRRect(R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(CX - HALF, CY - HALF_Y, CX + HALF, CY + HALF_Y), 26, 26))
    return p


def _arena(c, m, light, flash, danger=0.0):
    shape = _arena_shape(m)
    ca, cb_ = R.colour(m["couleur_a"]).toColor(), R.colour(m["couleur_b"]).toColor()
    c.drawPath(shape, _p("#ffffff" if light else "#000000", 0.45 if light else 0.32))
    sh = R.skia.GradientShader.MakeLinear([(CX - HALF, 0), (CX + HALF, 0)], [ca, cb_])
    hue_value = R.skia.Paint(AntiAlias=True, Shader=sh, Alphaf=min(1.0, 0.12 + 0.45 * flash))
    c.drawPath(shape, hue_value)
    if danger > 0:                                      # low HP: the edge beats like a heart, faster and faster
        c.drawPath(shape, _p("#ff2a3a", 0.55 * danger, stroke=30))
    glow_fx = R.skia.Paint(AntiAlias=True, Shader=sh, Style=R.skia.Paint.kStroke_Style, StrokeWidth=18, Alphaf=0.2)
    c.drawPath(shape, glow_fx)
    edge = R.skia.Paint(AntiAlias=True, Shader=sh, Style=R.skia.Paint.kStroke_Style, StrokeWidth=7)
    c.drawPath(shape, edge)
    return shape


def _bars(c, state, enr, t, i, pal, light):
    me = enr.meta
    pv = me["pv"]
    black = "#000000" if not light else "#ffffff"
    white = pal["texte"]
    x0, x1 = CX - HALF, CX + HALF
    middle = 30.0
    larg = (x1 - x0) / 2 - middle
    j = max(0, i - 24)                                  # HP 0.4 s earlier: the lost part stays white for a moment
    ghost = enr.frames[j]["hp"] if 0 <= j < len(enr.frames) else state["hp"]
    for k in range(2):
        colours_of = me["couleurs"][k]
        hp = state["hp"][k]
        g = max(hp, ghost[k])
        if k == 0:
            bx0 = x0
            sense = 1
        else:
            bx0 = x1
            sense = -1
        backdrop = R.skia.RRect.MakeRectXY(R.skia.Rect.MakeLTRB(min(bx0, bx0 + sense * larg), Y_BAR, max(bx0, bx0 + sense * larg),
                                                            Y_BAR + BAR_HEIGHT), 12, 12)
        c.drawRRect(backdrop, _p("#000000" if not light else "#ffffff", 0.55))
        c.save()
        c.clipRRect(backdrop, R.skia.ClipOp.kIntersect, True)
        lg = larg * g / pv
        lh = larg * hp / pv
        if lg > 0:
            c.drawRect(R.skia.Rect.MakeLTRB(min(bx0, bx0 + sense * lg), Y_BAR, max(bx0, bx0 + sense * lg), Y_BAR + BAR_HEIGHT), _p("#ffffff", 0.9))
        low = hp / pv < 0.25 and state["en_jeu"] == 2
        col = colours_of
        if lh > 0:
            c.drawRect(R.skia.Rect.MakeLTRB(min(bx0, bx0 + sense * lh), Y_BAR, max(bx0, bx0 + sense * lh), Y_BAR + BAR_HEIGHT), _p(col))
            if low:                                     # low HP: the bar blinks
                c.drawRect(R.skia.Rect.MakeLTRB(min(bx0, bx0 + sense * lh), Y_BAR, max(bx0, bx0 + sense * lh), Y_BAR + BAR_HEIGHT),
                           _p("#ffffff", 0.35 * (0.5 + 0.5 * math.sin(t * 18))))
            c.drawRect(R.skia.Rect.MakeLTRB(min(bx0, bx0 + sense * lh), Y_BAR + 4, max(bx0, bx0 + sense * lh), Y_BAR + 12), _p("#ffffff", 0.3))
        c.restore()
        c.drawRRect(backdrop, _p(white, 0.85, stroke=3))
        # name (above) and HP (in the bar, outer side)
        name_of = me["noms"][k]
        size_px = 46
        w = R._font_of(size_px).measureText(name_of)
        xn = x0 + 4 if k == 0 else x1 - 4 - w
        R.draw_text(c, name_of, xn, Y_NAMES, size_px, colours_of, black, align="gauche")
        txt = str(int(hp))
        wt = R._font_of(32).measureText(txt)
        xt = x0 + 16 if k == 0 else x1 - 16 - wt
        R.draw_text(c, txt, xt, Y_BAR + 31, 32, "#ffffff", "#000000", ep=5, align="gauche")
    R.draw_text(c, "VS", CX, Y_BAR + 32, 34, white, black)


def _shake(me, t, ko_t):
    """Arena offset: each hit shakes it a little (more for big hits), the KO a lot."""
    ts = me["coups_t"]
    j = bisect.bisect_right(ts, t)
    sx, sy = 0.0, 0.0
    mean_v = max(1.0, me.get("degat_moyen") or 1.0)
    for k in range(max(0, j - 4), j):
        c = me["coups"][k]
        dt = t - c[0]
        if dt > 0.3:
            continue
        a = min(9.0, 3.0 + 3.0 * c[3] / mean_v) * math.exp(-dt / 0.07)
        sx += a * math.cos(37.0 * k + 55 * dt)
        sy += a * math.sin(53.0 * k + 61 * dt)
    if ko_t is not None and 0 <= t - ko_t < 0.7:
        a = 12.0 * math.exp(-(t - ko_t) / 0.18)
        sx += a * math.cos(70 * (t - ko_t))
        sy += a * math.sin(83 * (t - ko_t))
    return max(-12.0, min(12.0, sx)), max(-12.0, min(12.0, sy))


def _shards(c, me, t, ko_t):
    """The defeated ball bursts: pieces of its color, white ring, its weapon falling."""
    dt = t - ko_t
    if dt < 0 or dt > 2.2:
        return
    x0, y0, th, ta = me["ko_pos"]
    k = me["perdant"]
    colours_of = me["couleurs"][k]
    Rb = me["rayon"]
    rng = random.Random(me["seed"] * 7 + 3)
    if dt < 0.45:
        u = dt / 0.45
        c.drawCircle(x0, y0, Rb * (1 + 2.6 * u), _p("#ffffff", 0.9 * (1 - u), stroke=10 * (1 - u) + 2))
        R.halo(c, x0, y0, Rb * (1.6 + 1.5 * u), colours_of, max(0.1, 1 - u))
    for q in range(30):
        a = math.tau * (q + rng.random()) / 30
        v = rng.uniform(380, 1100)
        tau = 0.5
        dist = v * tau * (1 - math.exp(-dt / tau))
        x = x0 + math.cos(a) * dist
        y = y0 + math.sin(a) * dist + 500 * dt * dt
        al = max(0.0, 1 - dt / 1.8)
        r = rng.uniform(0.18, 0.4) * Rb * (1 - 0.4 * dt / 2.2)
        rot = a + dt * rng.uniform(-9, 9)
        pts = [(x + r * math.cos(rot + w), y + r * math.sin(rot + w)) for w in (0, 2.3, 4.1)]
        c.drawPath(_poly(pts), _p(colours_of if q % 3 else "#ffffff", al))
    # the loser's weapon falls spinning
    vx = rng.uniform(-260, 260)
    xa = x0 + vx * dt
    ya = y0 - 520 * dt + 0.5 * 1800 * dt * dt
    if ya < CY + HALF + 200:
        c.save()
        c.translate(xa, ya)
        c.rotate(math.degrees(th + dt * 7))
        c.translate(PIVOT * Rb, 0)
        c.scale(ta, ta)
        c.translate(-PIVOT * Rb, 0)
        _weapon(c, me["noms"][k], Rb, colours_of, max(0.0, 1 - dt / 1.6), th * 1.5)
        c.restore()


def draw_frame(c, state, ctx):
    rec, enr = ctx["recette"], ctx["enr"]
    m, st, txt = rec["mecanique"], rec["style"], rec["texte"]
    me = enr.meta
    t = state["t"]                                      # frame i shows the state at (i + 1) / fps
    i = ctx["i"]
    pal = PALETTES[st["palette"]]
    light = st["palette"] == "creme"
    black = "#000000" if not light else "#ffffff"
    ko_t = me.get("victoire_t")
    Rb = me["rayon"]
    cols = me["couleurs"]
    ts = me["coups_t"]
    jc = bisect.bisect_right(ts, t)
    # arena flash at the KO
    flash = 0.0
    if ko_t is not None and 0 <= t - ko_t < 0.8:
        flash = (1 - (t - ko_t) / 0.8) ** 1.5
    danger = 0.0
    low = min(state["hp"]) / me["pv"]
    if state["en_jeu"] == 2 and low < 0.25:
        f = 1.5 + 3.5 * (1 - low / 0.25)                # beats per second
        danger = (0.4 + 0.6 * (1 - low / 0.25)) * (0.5 + 0.5 * math.cos(math.tau * f * t))
    sx, sy = _shake(me, t, ko_t)
    c.save()
    c.translate(sx, sy)
    shape = _arena(c, m, light, flash, danger)
    c.save()
    c.clipPath(shape, R.skia.ClipOp.kIntersect, True)
    # trails
    n_tr = int(st.get("trainee", 10) or 0)
    n_tr = max(5, min(12, n_tr))
    for k in range(2):
        if not state["b"][k][4]:
            continue
        pts = [enr.frames[f]["b"][k][:2] for f in range(max(0, i - n_tr), i)]
        R.trail_len(c, pts, Rb * 0.8, cols[k], alpha=0.3)
    # afterimages of the weapons (under the balls), balls, then the weapons on top: a striking weapon is
    # visible on the hit ball
    def put_path(k, x, y, th, ta):
        c.save()
        c.translate(x, y)
        c.rotate(math.degrees(th))
        c.translate(PIVOT * Rb, 0)
        c.scale(ta, ta)
        c.translate(-PIVOT * Rb, 0)

    for k in range(2):
        x, y, th, ta, alive_i = state["b"][k]
        if not alive_i:
            continue
        name_of = me["noms"][k]
        if name_of == "BOOMERANG":                          # boomerang orbit
            c.drawCircle(x, y, (PIVOT + (2.35 - PIVOT) * ta) * Rb, _p(cols[k], 0.18, stroke=2.5))
        for q, al in ((3, 0.1), (2, 0.16), (1, 0.24)):
            if i - q < 0:
                continue
            thq = enr.frames[i - q]["b"][k][2]
            if abs(thq - th) < 0.04:
                continue
            put_path(k, x, y, thq, ta)
            _weapon(c, name_of, Rb, cols[k], al, thq * 2.5)
            c.restore()
    for k in range(2):
        x, y, th, ta, alive_i = state["b"][k]
        if not alive_i:
            continue
        R.ball(c, x, y, Rb, cols[k], glow_fx=not light, shine=True, outline="#ffffff")     # additive glow: washed out on a light background
        # white flash when it is hit
        for q in range(max(0, jc - 3), jc):
            cp = me["coups"][q]
            if cp[2] == k and t - cp[0] < 0.14:
                c.drawCircle(x, y, Rb, _p("#ffffff", 0.85 * (1 - (t - cp[0]) / 0.14)))
    for k in range(2):
        x, y, th, ta, alive_i = state["b"][k]
        if not alive_i:
            continue
        put_path(k, x, y, th, ta)
        _weapon(c, me["noms"][k], Rb, cols[k], 1.0, th * 2.5)
        c.restore()
    # sparks from weapon clashes
    impacts = me["chocs"]
    for q in range(len(impacts) - 1, -1, -1):
        tc, xc, yc = impacts[q]
        if tc > t:
            continue
        dt = t - tc
        if dt > 0.35:
            break
        u = dt / 0.35
        if not light:
            R.halo(c, xc, yc, 16 * (1 - u) + 4, "#ffe9a0", 1.0)
        for s in range(9):
            a = 2.399 * s + q * 1.3
            r0, r1 = 8 + 120 * u, 30 + 150 * u
            c.drawLine(xc + r0 * math.cos(a), yc + r0 * math.sin(a), xc + r1 * math.cos(a), yc + r1 * math.sin(a),
                       _p("#fff6c8" if not light else "#e0a800", 1 - u, stroke=4 * (1 - u) + 1))
    # hit impacts: ring in the attacker's color
    for q in range(max(0, jc - 4), jc):
        cp = me["coups"][q]
        dt = t - cp[0]
        if dt < 0.3:
            u = dt / 0.3
            c.drawCircle(cp[4], cp[5], 12 + 60 * u, _p(cols[cp[1]], 0.9 * (1 - u), stroke=7 * (1 - u) + 1))
    if ko_t is not None:
        _shards(c, me, t, ko_t)
    c.restore()                                         # end of the arena clipping
    # jumping damage numbers
    mean_v = max(1.0, me.get("degat_moyen") or 1.0)
    for q in range(max(0, jc - 8), jc):
        cp = me["coups"][q]
        dt = t - cp[0]
        if dt > 0.9:
            continue
        tv, att, vic, d, x, y, hp, f = cp
        ix = min(len(enr.frames) - 1, max(0, int(round(tv * enr.fps)) - 1))
        vx, vy = enr.frames[ix]["b"][vic][:2]
        mont = 90 * (1 - math.exp(-dt / 0.18))
        pop = 1 + 0.45 * math.exp(-dt / 0.06)
        size_px = (46 + 26 * min(1.0, d / (2 * mean_v))) * pop
        a = 1.0 if dt < 0.55 else max(0.0, 1 - (dt - 0.55) / 0.35)
        xd = max(CX - HALF + 50, min(CX + HALF - 50, vx + (-1 if q % 2 else 1) * 28))
        yd = max(CY - (HALF_Y if m["arene"] != "cercle" else HALF) + 60, vy - Rb - 18 - mont)
        big_one = d >= 1.5 * mean_v
        R.draw_text(c, f"-{d}", xd, yd, size_px, "#ffe14d" if big_one else "#ffffff", "#000000", alpha=a)
    c.restore()                                         # end of the shake
    # fixed texts: hook, health bars, escalation
    R.hook(c, rec, y0=250)
    _bars(c, state, enr, t, i, pal, light)
    _stats(c, state, rec, enr, t, pal, light)
    # FIGHT! at the start
    if t < 0.9:
        a = 1.0 if t < 0.55 else max(0.0, 1 - (t - 0.55) / 0.35)
        size_px = 130 * (1 + 0.25 * math.exp(-t / 0.12))
        R.draw_text(c, "FIGHT!", CX, CY - 250, size_px, "#ffffff", "#000000", alpha=a)     # above the balls
    # ending
    if ko_t is not None and t >= ko_t + 0.25:
        dt = t - ko_t - 0.25
        a = min(1.0, dt / 0.2)
        sample_i = 1 + 0.35 * math.exp(-dt * 5) * math.cos(dt * 16)
        g = me["gagnant_k"]
        end = txt.get("final") or f"{me['noms'][g]} WINS!"
        size_px = R.adjust(end, 2 * HALF - 60, 128) * sample_i
        R.draw_text(c, end, CX, CY + 40, size_px, cols[g], black, ep=12, alpha=a)


def _stats(c, state, rec, enr, t, pal, light):
    """Below the arena: what the escalation rule does, in numbers (size, rotation or speed)."""
    m = rec["mecanique"]
    me = enr.meta
    black = "#000000" if not light else "#ffffff"
    y = CY + HALF_Y + 70
    esc = m["escalade"]
    if esc in ("rage", "taille"):
        vals = [state["b"][k][3] for k in range(2)]
        lib = "SIZE"
    elif esc == "spin":
        p = min(1.0, t / enr.duration)
        n = sum(1 for q in me["coups"] if q[0] <= t)
        vals = [(1 + SPIN_RAMP * p ** 2) * min(CEILINGS["spin"], 1 + m["pas"] * n)] * 2
        lib = "SPIN"
    else:
        p = min(1.0, t / enr.duration)
        n = sum(1 for q in me["coups"] if q[0] <= t)
        vals = [(1 + m["rampe"] * p ** 2) * min(CEILINGS["vitesse"], 1 + m["pas"] * n)] * 2
        lib = "SPEED"
    if abs(vals[0] - vals[1]) < 1e-6:
        R.draw_text(c, f"{lib} x{vals[0]:.2f}", CX, y, 44, pal["texte"], black)
        return
    for k in range(2):
        s_ = f"{lib} x{vals[k]:.2f}"
        w = R._font_of(42).measureText(s_)
        x = CX - HALF + 6 if k == 0 else CX + HALF - 6 - w
        R.draw_text(c, s_, x, y, 42, me["couleurs"][k], black, align="gauche")


# ------------------------------------------------------------------ texts and sound

def _title_of(n):
    return n.title()


def hooks(m, rng):
    A, B = _title_of(m["arme_a"]), _title_of(m["arme_b"])
    rule = {
        "rage": [f"Every hit you take makes your weapon bigger. {A} vs {B}",
                 f"{A} vs {B}. Getting hit makes your weapon grow"],
        "taille": [f"Every hit makes both weapons bigger. {A} or {B}?",
                   f"{A} vs {B}. Each hit grows both weapons"],
        "spin": [f"Every hit spins both weapons faster. {A} or {B}?",
                 f"{A} vs {B}. Each hit makes them spin faster"],
        "vitesse": [f"Every hit speeds both balls up. {A} or {B}?",
                    f"{A} vs {B}. Each hit makes them faster"],
    }[m["escalade"]]
    cands = rule + [f"{A} vs {B}. Pick your fighter", f"{A} or {B}? Pick one before the KO",
                     f"{m['pv']} HP each. {A} or {B}?"]
    return [a for a in cands if len(R.rows_of(a, 900, 64)) <= 2]


def caption(r):
    m = r["mecanique"]
    A, B = _title_of(m["arme_a"]), _title_of(m["arme_b"])
    return f"{A} or {B}? Call the winner before the KO 👀"


def family(r):
    return "escalade"


STRUCK_INSTRUMENTS = ["vcsl_marimba", "vcsl_marimba", "marimba", "vcsl_kalimba", "kalimba", "pluck", "vcsl_xylo"]


def adjust(r, rng):
    """The format plays its own sounds (hits, clashes, walls, KO): no recipe melody, no filler ticks in the mix,
    no reveal; the wall texture tightens over time (acceleration)."""
    s = r["son"]
    s["mode"] = "duel"
    for k in ("melodie", "teaser", "progression"):
        s.pop(k, None)
    s["declencheurs"] = []
    s["texture"] = False
    s["revelation"] = False
    s["acceleration"] = 0.6
    try:
        from ..audio.samples import available
        dispo = list(available())
    except Exception:
        dispo = []
    ok = [i for i in STRUCK_INSTRUMENTS if not i.startswith("vcsl_") or i in dispo] or ["marimba"]
    if s.get("instrument") not in ok:
        s["instrument"] = rng.choice(ok)
    s["instrument_final"] = "glass"
    s["casse_gain"] = 0.9
    # the low wood (impact) peaks high for little energy: keep it quiet or the limiter crushes all (-17 LUFS)
    s["gains"] = {"impact": 0.5, "touche": 0.85, "choc": 0.7, "mur": 0.6, "bosse": 0.5, "ko": 1.0, "gong": 0.8,
                  "casse": 1.0, "victoire": 0.75}
    s["reverb"] = max(0.3, s.get("reverb", 0.2))
    s["reverb_duree"] = 2.2


def normalise(r, fixed, rng):
    """After the manually fixed values (a variant from another format, which copies its mode, melody and
    instrument): the duel has no melody, it keeps its own sounds; a fixed instrument stays if it can play the
    hit notes (not the clash bell nor the glockenspiel, too high)."""
    s = r["son"]
    s["mode"] = "duel"
    for k in ("melodie", "teaser", "progression"):
        s.pop(k, None)
    for key, val in (("declencheurs", []), ("texture", False), ("revelation", False)):
        if f"son.{key}" not in fixed:
            s[key] = val
    if s.get("instrument") not in STRUCK_INSTRUMENTS + ["marimba", "kalimba", "glass"]:
        ok = [i for i in STRUCK_INSTRUMENTS if not i.startswith("vcsl_")] if "son.instrument" in fixed else STRUCK_INSTRUMENTS
        s["instrument"] = rng.choice(ok)
