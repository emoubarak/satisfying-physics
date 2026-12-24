"""A simulation is played once and recorded: per-frame states + timestamped events.

The image rendering and the sound both read this recording: the seed picked by the director is exactly the one
that is seen and heard (no re-simulation at render time, no possible drift).
Event times are physical times (s), never frame numbers.
"""
from __future__ import annotations

import gzip
import pickle
from dataclasses import dataclass, field


# recordings saved by 1.0 name the classes, their fields and (before 1.0.0) the module in French
_CLASSES_1_0 = {"Enregistrement": "Recording", "Evenement": "Event"}
_FIELDS_1_0 = {"duree": "duration", "evenements": "events", "corps": "body"}


@dataclass
class Event:
    t: float                 # physical time in seconds
    type: str                # rebond, contact, casse, evasion, quasi, apparition, victoire, tic...
    force: float = 0.5       # 0..1, normalised hit intensity
    body: int = 0           # id of the ball (or object) involved
    x: float = 540.0         # on-screen position (px), used for panning
    y: float = 960.0
    info: dict = field(default_factory=dict)

    def __setstate__(self, state):
        self.__dict__.update({_FIELDS_1_0.get(k, k): v for k, v in state.items()})


@dataclass
class Recording:
    fps: int
    duration: float
    frames: list             # one state per frame (dict specific to the format)
    events: list         # list of Event sorted by t
    meta: dict = field(default_factory=dict)   # outcome, statistics, director score

    def __setstate__(self, state):
        self.__dict__.update({_FIELDS_1_0.get(k, k): v for k, v in state.items()})

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    def save(self, path_to):
        with gzip.open(path_to, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load_saved(path_to) -> "Recording":
        with gzip.open(path_to, "rb") as f:
            return _Reader(f).load()

    def count_events(self, *types) -> int:
        return sum(1 for e in self.events if e.type in types)

    def density(self, types=("rebond", "contact"), window=1.0):
        """Number of events per second, per sliding window (used for scoring and checking)."""
        import math
        n = max(1, math.ceil(self.duration / window))
        h = [0] * n
        for e in self.events:
            if e.type in types:
                h[min(n - 1, int(e.t / window))] += 1
        return h


class _Reader(pickle.Unpickler):
    """Reads recordings saved by 1.0 (French class names) and before (module sp.enregistrement)."""

    def find_class(self, module, name):
        if module == "sp.enregistrement":
            module = "sp.recording"
        if module == "sp.recording":
            name = _CLASSES_1_0.get(name, name)
        return super().find_class(module, name)
