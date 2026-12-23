"""A simulation is played once and recorded: per-frame states + timestamped events.

The image rendering and the sound both read this recording: the seed picked by the director is exactly the one
that is seen and heard (no re-simulation at render time, no possible drift).
Event times are physical times (s), never frame numbers.
"""
from __future__ import annotations

import gzip
import pickle
from dataclasses import dataclass, field


@dataclass
class Evenement:
    t: float                 # physical time in seconds
    type: str                # rebond, contact, casse, evasion, quasi, apparition, victoire, tic...
    force: float = 0.5       # 0..1, normalised hit intensity
    corps: int = 0           # id of the ball (or object) involved
    x: float = 540.0         # on-screen position (px), used for panning
    y: float = 960.0
    info: dict = field(default_factory=dict)


@dataclass
class Enregistrement:
    fps: int
    duree: float
    frames: list             # one state per frame (dict specific to the format)
    evenements: list         # list of Evenement sorted by t
    meta: dict = field(default_factory=dict)   # outcome, statistics, director score

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    def sauver(self, chemin):
        with gzip.open(chemin, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def charger(chemin) -> "Enregistrement":
        with gzip.open(chemin, "rb") as f:
            return _Lecteur(f).load()

    def compter(self, *types) -> int:
        return sum(1 for e in self.evenements if e.type in types)

    def densite(self, types=("rebond", "contact"), fenetre=1.0):
        """Number of events per second, per sliding window (used for scoring and checking)."""
        import math
        n = max(1, math.ceil(self.duree / fenetre))
        h = [0] * n
        for e in self.evenements:
            if e.type in types:
                h[min(n - 1, int(e.t / fenetre))] += 1
        return h


class _Lecteur(pickle.Unpickler):
    """Recordings saved before version 1.0.0 point to the module's old French name (sp.enregistrement)."""

    def find_class(self, module, name):
        if module == "sp.enregistrement":
            module = "sp.recording"
        return super().find_class(module, name)
