"""Instruments synthesised in numpy (no sample bank needed, endless variations, perfect sync).

Modal synthesis: a hit = a sum of damped sinusoids (the natural modes of the struck object). Mode ratios:
- marimba: tuned bar, partial 2 ~ 4x (two octaves), partial 3 ~ 10x (bar tuning, Rossing,
  "Science of Percussion Instruments");
- vibraphone / "glass": nearly harmonic partials 1, 2.76, 5.40 (wine glass), slowly damped;
- FM bell (Chowning 1973): carrier/modulator in an inharmonic ratio 1:1.4, decaying index;
- pluck: Karplus-Strong; pop: sine with a gliss + short filtered noise; casse: granular noise.
Velocity sets volume and brightness (high partials rise faster than the fundamental).
Each sound is cached by (instrument, note, velocity step): a video with 1000 hits renders quickly.
"""
from __future__ import annotations

import functools

import numpy as np

SR = 48000


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _attack_env(n, a_ms=1.5):
    """Short half-cosine attack: removes the start click without softening the hit."""
    a = max(2, int(SR * a_ms / 1000))
    e = np.ones(n)
    a = min(a, n)
    e[:a] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
    return e


def _fin(x, f_ms=8):
    f = min(len(x), int(SR * f_ms / 1000))
    if f > 1:
        x[-f:] *= np.linspace(1, 0, f)
    return x


def modal(f0, modes, vel=0.7, duration=None):
    """modes: list of (ratio, amplitude, t60 in s)."""
    t60max = max(m[2] for m in modes)
    n = int(SR * (duration or min(3.0, t60max * 1.1)))
    t = np.arange(n) / SR
    out = np.zeros(n)
    shine = 0.35 + 0.65 * vel
    for k, (r, a, t60) in enumerate(modes):
        f = f0 * r
        if f > SR * 0.45:
            continue
        amp = a * (shine ** k)
        out += amp * np.sin(2 * np.pi * f * t + 0.3 * k) * np.exp(-6.91 * t / t60)
    out *= _attack_env(n)
    out /= max(1e-9, np.abs(out).max())
    return _fin(out * vel)


def marimba(m, vel=0.7):
    f0 = mtof(m)
    d = float(np.clip(1.6 - (m - 48) * 0.025, 0.35, 1.8))       # low notes ring longer
    return modal(f0, [(1.0, 1.0, d), (3.99, 0.35, d * 0.35), (9.85, 0.12, d * 0.12), (2.0, 0.04, d * 0.5)], vel)


def glass(m, vel=0.7):
    """Glass: (n,0) modes of a shell, f ∝ (n²-1)/sqrt(1+1/n²) -> 1 : 2.828 : 5.423 : 8.771 (French 1983)."""
    f0 = mtof(m)
    return modal(f0, [(1.0, 1.0, 1.8), (2.828, 0.4, 1.1), (5.423, 0.2, 0.6), (8.771, 0.08, 0.3)], vel)


def kalimba(m, vel=0.7):
    f0 = mtof(m)
    return modal(f0, [(1.0, 1.0, 1.1), (5.9, 0.25, 0.12), (13.2, 0.08, 0.04)], vel)


def bell(m, vel=0.7):
    """FM bell: carrier f0, modulator 1.4 f0, decaying index (Chowning)."""
    f0 = mtof(m)
    n = int(SR * 2.4)
    t = np.arange(n) / SR
    idx = (1.5 + 3.5 * vel) * np.exp(-t / 0.5)
    y = np.sin(2 * np.pi * f0 * t + idx * np.sin(2 * np.pi * 1.4 * f0 * t)) * np.exp(-6.91 * t / 2.2)
    y *= _attack_env(n)
    return _fin(y / np.abs(y).max() * vel)


def pluck(m, vel=0.7, seed=0):
    """Karplus-Strong: noise in a filtered delay line (plucked string)."""
    f0 = mtof(m)
    n = int(SR * 1.4)
    p = max(2, int(round(SR / f0)))
    rng = np.random.default_rng(seed + m)
    buf = rng.uniform(-1, 1, p)
    # softer pluck at low velocity: low-passed initial noise
    if vel < 0.6:
        buf = np.convolve(buf, [0.5, 0.5], mode="same")
    out = np.zeros(n)
    dec = 0.996
    for i in range(n):
        j = i % p
        out[i] = buf[j]
        buf[j] = dec * 0.5 * (buf[j] + buf[(j + 1) % p])
    out *= _attack_env(n, 0.5)
    return _fin(out / np.abs(out).max() * vel)


def pop(m=72, vel=0.7):
    """Bubble pop: very short upward-gliss sine + breath noise."""
    n = int(SR * 0.09)
    t = np.arange(n) / SR
    f = mtof(m) * (1 + 1.2 * t / 0.09)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) * np.exp(-t / 0.025)
    rng = np.random.default_rng(m)
    y += 0.15 * rng.standard_normal(n) * np.exp(-t / 0.006)
    y *= _attack_env(n, 0.4)
    return _fin(y / np.abs(y).max() * vel)


def boom(force=0.5, seed=0):
    """Merge explosion: low thump gliding downward + noise burst, longer and lower as the force (0-1, level
    reached) rises."""
    d = 0.25 + 0.75 * force
    n = int(SR * d)
    t = np.arange(n) / SR
    f = (110 - 60 * force) * np.exp(-t / (0.12 + 0.25 * force)) + 28
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.08 + 0.3 * force))
    rng = np.random.default_rng(seed)
    noise_amp = rng.standard_normal(n)
    k = max(3, int(SR / (900 + 2500 * (1 - force))))        # crude low-pass: lower for the big ones
    noise_amp = np.convolve(noise_amp, np.ones(k) / k, mode="same")
    y += (0.6 + 0.6 * force) * noise_amp / (np.abs(noise_amp).max() + 1e-9) * np.exp(-t / (0.05 + 0.2 * force))
    y *= _attack_env(n, 1.0)
    return _fin(y / np.abs(y).max() * (0.5 + 0.5 * force), f_ms=30)


def broken(vel=0.8, seed=0, duration=0.6):
    """Shatter (a ring bursting): random high glass grains + filtered breath noise."""
    n = int(SR * duration)
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    for _ in range(26):
        d0 = int(rng.exponential(0.06) * SR)
        if d0 >= n - 2000:
            continue
        f = rng.uniform(2200, 7500)
        L = int(SR * rng.uniform(0.03, 0.12))
        L = min(L, n - d0)
        tt = np.arange(L) / SR
        out[d0:d0 + L] += rng.uniform(0.2, 1.0) * np.sin(2 * np.pi * f * tt) * np.exp(-tt / rng.uniform(0.01, 0.04))
    t = np.arange(n) / SR
    noise_amp = rng.standard_normal(n)
    noise_amp = np.diff(noise_amp, prepend=0)                      # crude high-pass
    out += 0.35 * noise_amp * np.exp(-t / 0.05)
    out *= _attack_env(n, 0.3)
    return _fin(out / np.abs(out).max() * vel)


def breath(duration=1.2, rising=True, vel=0.5, seed=1):
    """Whoosh: filtered noise whose centre frequency glides (tension rise or pass-by)."""
    n = int(SR * duration)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    t = np.linspace(0, 1, n)
    fc = (300 + 3000 * t ** 2) if rising else (3000 - 2600 * t)
    y = np.zeros(n)
    s1 = s2 = 0.0
    for i in range(n):                                       # state-variable filter (band-pass)
        f = 2 * np.sin(np.pi * fc[i] / SR)
        hp = x[i] - s1 * 0.6 - s2
        s1 += f * hp
        s2 += f * s1
        y[i] = s1
    env = np.sin(np.pi * t) ** 1.5 if not rising else t ** 2 * (1 - t ** 8)
    y *= env
    return _fin(y / max(1e-9, np.abs(y).max()) * vel)


def final_chord(notes, instrument="glass", vel=0.9):
    """Victory chord: notes played as a fast arpeggio (30 ms) then held."""
    parts = [(i * int(SR * 0.03), sound(instrument, m, vel)) for i, m in enumerate(notes)]
    n = max(o + len(s) for o, s in parts)
    out = np.zeros(n)
    for o, s in parts:
        out[o:o + len(s)] += s
    return out / max(1e-9, np.abs(out).max()) * vel


def wood(m, vel=0.7):
    """Wood block / domino: free-free bar (1 : 2.7565 : 5.4039), very short damping."""
    f0 = mtof(m)
    return modal(f0, [(1.0, 1.0, 0.12), (2.7565, 0.5, 0.06), (5.4039, 0.25, 0.03)], vel, duration=0.25)


def click(m=84, vel=0.7):
    """Metronome tick: dry wood + a little very short breath noise."""
    n = int(SR * 0.06)
    t = np.arange(n) / SR
    rng = np.random.default_rng(m)
    y = wood(m, vel)[:n] + 0.25 * vel * rng.standard_normal(n) * np.exp(-t / 0.002)
    return _fin(y / (np.abs(y).max() + 1e-9) * vel)


def grain(m=90, vel=0.5, seed=0):
    """Sand grain: 2 to 5 ms of noise filtered around a frequency (estimated recipe)."""
    rng = np.random.default_rng(seed)
    n = int(SR * rng.uniform(0.002, 0.005))
    x = rng.standard_normal(n)
    t = np.arange(n) / SR
    f = mtof(m)
    y = x * np.sin(2 * np.pi * f * t) * np.exp(-t / 0.0015)
    return _fin(y / (np.abs(y).max() + 1e-9) * vel, 1)


INSTRUMENTS = {"marimba": marimba, "glass": glass, "kalimba": kalimba, "cloche": bell, "pluck": pluck,
               "pop": lambda m, vel: pop(m, vel), "bois": wood, "clic": lambda m, vel: click(m, vel),
               "grain": lambda m, vel: grain(m, vel, seed=m)}


@functools.lru_cache(maxsize=4096)
def _sound_cache(instrument, m, vq):
    if instrument.startswith("vcsl_"):
        from . import samples as samples_mod
        return samples_mod.note(instrument, m, vq)
    return INSTRUMENTS[instrument](m, vq / 8)


def sound(instrument, m, vel=0.7):
    """Cached sound, velocity quantised in 8 steps (inaudible, big time saver)."""
    vq = int(np.clip(round(vel * 8), 1, 8))
    return _sound_cache(instrument, int(m), vq)
