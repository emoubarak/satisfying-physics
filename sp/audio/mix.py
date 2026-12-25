"""Recording events -> 48 kHz stereo soundtrack, placed to the exact sample.

Steps: score (which note for which hit) -> placement at round(t * SR) -> pan from x -> anti-clipping gain from the
local density of hits -> short reverb -> target loudness (LUFS) -> peak limiter.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from . import synth
from .melodies import MELODIES, PROGRESSIONS, pentatonic_scale
from .synth import SR

RANGE_OF = {"marimba": (45, 84), "glass": (60, 96), "kalimba": (55, 91), "cloche": (55, 88),
             "pluck": (45, 84), "pop": (60, 96), "vcsl_marimba": (45, 84), "vcsl_glock": (79, 103),
             "vcsl_kalimba": (48, 79), "vcsl_xylo": (60, 96)}


def _transpose(notes, instrument):
    lo, hi = RANGE_OF.get(instrument, (48, 90))
    mid = (lo + hi) / 2
    dec = round((mid - (min(notes) + max(notes)) / 2) / 12) * 12
    return [n + dec for n in notes]


def in_range(m, instrument):
    """Bring a note into the instrument's range by octaves (a MIDI 42 bass note on a glockenspiel used to become a
    note stretched to 21 s)."""
    lo, hi = RANGE_OF.get(instrument, (40, 96))
    while m < lo:
        m += 12
    while m > hi:
        m -= 12
    return m


class Partition:
    """Picks the note of each hit according to the recipe's sound mode (son.mode)."""

    def __init__(self, cfg, duration, t_lib=None):
        self.cfg = cfg
        # teased melody: before t_lib only the opening motif (n notes) loops; at the finale the opening phrase is
        # finally released with its rhythm (viewers comment on tunes that never finish, then wait for them)
        self.teaser = int(cfg.get("teaser", 0) or 0)
        self.t_lib = t_lib if t_lib is not None else duration * 0.85
        self.k_lib = 0
        self.mode = cfg.get("mode", "melodie")
        self.instr = cfg.get("instrument", "marimba")
        self.i = 0
        self.duration = duration
        if self.mode == "melodie":
            self.notes = _transpose(MELODIES[cfg.get("melodie", "ode_joie")]["notes"], self.instr)
        elif self.mode == "harmonie":
            self.chords = PROGRESSIONS[cfg.get("progression", "canon")]["accords"]
            self.per_chord = int(cfg.get("chocs_par_accord", 8))
        else:
            self.scale_notes = pentatonic_scale(cfg.get("base", 60), 3)

    def note(self, e):
        return [in_range(m, self.instr) for m in self._note(e)]

    def _note(self, e):
        k = self.i
        self.i += 1
        if self.mode == "melodie":
            if self.teaser:
                if e.t < self.t_lib:
                    # the loop always restarts from the beginning but goes a little further as the video goes on:
                    # the motif alone at first, almost the whole tune just before the finale (60 s of the same
                    # motif sounded very repetitive in listening tests)
                    p = max(0.0, min(1.0, e.t / max(1e-6, self.t_lib)))
                    L = self.teaser + int((len(self.notes) - self.teaser) * p ** 1.5)
                    pos = getattr(self, "_pos", 0)
                    self._pos = pos + 1
                    return [self.notes[pos % L]]
                j = self.teaser + self.k_lib
                self.k_lib += 1
                return [self.notes[j % len(self.notes)]]
            return [self.notes[k % len(self.notes)]]
        if self.mode == "harmonie":
            ac = self.chords[(k // self.per_chord) % len(self.chords)]
            high = ac[1:]
            m = high[k % len(high)] + 12 * ((k // len(high)) % 2)
            notes = [m]
            if k % self.per_chord == 0:
                notes.append(ac[0] + 12)            # bass note on each chord change
            return notes
        if self.mode == "combo":                     # Peggle style: each close hit goes one note up, 1 s of calm resets
            if e.t - getattr(self, "_last", -9) > self.cfg.get("combo_reset", 1.0):
                self._combo = 0
            self._last = e.t
            g = self.scale_notes
            c = self._combo
            self._combo += 1
            return [g[c % len(g)] - (12 if (c // len(g)) % 2 else 0)]
        if self.mode == "montee":                    # pitch follows the progress of the video
            p = min(0.999, e.t / max(1e-6, self.duration))
            g = self.scale_notes
            centre = int(p * (len(g) - 4))
            return [g[centre + (k % 4)]]
        # speed: the harder the hit, the higher the note
        g = self.scale_notes
        return [g[int(np.clip(e.force, 0, 0.999) * len(g))]]


def _ir(duration=1.6, seed=7):
    n = int(SR * duration)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for c in range(2):
        x = rng.standard_normal(n) * np.exp(-6.91 * t / duration)
        # darken the tail (high frequencies die faster)
        x = fftconvolve(x, np.exp(-np.arange(64) / 6.0) / 6.0, mode="same") * (t / duration) + x * (1 - t / duration)
        ir[:, c] = x
    ir[: int(SR * 0.012)] = 0                      # pre-delay
    return ir / np.sqrt((ir ** 2).sum(axis=0, keepdims=True))


def _pan(x, width=1080.0, pan_amount=0.7):
    p = np.clip((x / width - 0.5) * 2 * pan_amount, -1, 1)
    a = (p + 1) * np.pi / 4
    return np.cos(a), np.sin(a)


def _limiter(y, ceiling_db=-1.5, attack=0.002, release_time=0.08):
    ceiling = 10 ** (ceiling_db / 20)
    peak_db = np.abs(y).max(axis=1)
    need = np.minimum(1.0, ceiling / np.maximum(peak_db, 1e-9))
    # look-ahead: the gain goes down before the peak (sliding minimum window) and comes back slowly
    la = max(1, int(SR * attack))
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(need, size=2 * la + 1)
    a_r = np.exp(-1 / (SR * release_time))
    out = np.empty_like(g)
    cur = 1.0
    for i in range(len(g)):                       # exponential release (plain loop, about 1 s per minute of audio)
        cur = g[i] if g[i] < cur else g[i] + (cur - g[i]) * a_r
        out[i] = cur
    return y * out[:, None]


def mix(enr, cfg, wav_path, lufs=-14.0):
    """cfg = recipe['son']. Writes the WAV and returns a short report (peak, loudness, number of sounds)."""
    import pyloudnorm as pyln
    import soundfile as sf

    n = int(SR * (enr.duration + 2.5))
    buf = np.zeros((n, 2))
    t_lib = enr.meta.get("victoire_t")
    if t_lib is not None and cfg.get("teaser"):
        t_lib = max(0.0, t_lib - float(cfg.get("teaser_avance", 3.0)))   # the melody is released just before the finale
    share = Partition(cfg, enr.duration, t_lib)
    instr = cfg.get("instrument", "marimba")
    triggers = set(cfg.get("declencheurs", ["rebond"]))
    gains = {"rebond": 0.8, "contact": 0.55, "casse": 0.9, "evasion": 0.9, "victoire": 1.0, "apparition": 0.45,
             "quasi": 0.4, "tic": 0.35, "fige": 0.7, "fusion": 0.85}
    gains.update(cfg.get("gains", {}))
    time_s = np.array([e.t for e in enr.events]) if enr.events else np.zeros(0)
    nb = 0
    # readable melody: at most one melody note every `ecart` s; extra hits become a discreet texture (a small high
    # tick) instead of racing through the melody
    gap = float(cfg.get("ecart_melodie", 0.085))
    texture = cfg.get("texture", True)
    final_one = last_texture = last_pop = -1e9
    last_generated = {}
    played = []                                   # (t, note): record of what was played (check.json)
    # reveal: at the finale the tune plays with its original rhythm when transcribed (equal notes otherwise), up to
    # the last phrase ending that fits before the end; meanwhile hits no longer play the melody
    vt = enr.meta.get("victoire_t")
    reveal = []
    if vt is not None and share.mode == "melodie" and cfg.get("revelation", True):
        mel = MELODIES[cfg.get("melodie", "ode_joie")]
        durations = mel.get("durees") or [1] * len(share.notes)
        unit_name = float(cfg.get("revelation_tempo", mel.get("unite", 0.17)))
        t_ = vt + 0.35
        phrase_end = 0
        for i_, (m_, d_) in enumerate(zip(share.notes, durations)):   # original rhythm of the tune
            if t_ + 0.6 >= enr.duration:                  # the last note needs 0.6 s to ring
                break
            reveal.append((t_, m_))
            if d_ >= 3 or i_ == len(share.notes) - 1:   # long note = end of phrase
                phrase_end = len(reveal)
            t_ += d_ * unit_name
        if phrase_end:                                 # cut at the last complete phrase
            reveal = reveal[:phrase_end]
    reveal_end = reveal[-1][0] if reveal else -1
    for e in enr.events:
        sounds_list = []
        if e.type in triggers and reveal and vt <= e.t <= reveal_end + 0.2:
            continue
        if e.type in triggers:
            big_one = e.type == "fusion" and e.info.get("niveau", 0) >= int(cfg.get("niveau_prioritaire", 99))
            # build-up: the minimum gap between two melody notes shrinks as the video goes on
            # (son.acceleration = 0.6: 2.5 times more notes possible at the end than at the start)
            gap_t = gap * (1 - float(cfg.get("acceleration", 0.0)) * min(1.0, e.t / max(1e-6, enr.duration)))
            if e.t - final_one >= gap_t or big_one:     # a big merge always plays its note
                final_one = e.t
                for m in share.note(e):
                    sounds_list.append(synth.sound(instr, m, 0.35 + 0.65 * e.force))
                    played.append((round(e.t, 3), m))
            elif texture and e.t - last_texture >= 0.14:          # at most about 7 soft ticks per second
                last_texture = e.t
                sounds_list.append(synth.sound("kalimba", 84 + (e.body % 3) * 2, 0.2 + 0.25 * e.force) * 0.2)
        elif e.type in ("rebond", "contact") and texture and e.force > 0.25 and e.t - last_texture >= 0.14:
            last_texture = e.t
            sounds_list.append(synth.sound("kalimba", 84 + (e.body % 3) * 2, 0.2 + 0.25 * e.force) * 0.2)
        elif e.type == "casse":
            sounds_list.append(synth.broken(0.6 + 0.4 * e.force, seed=e.body * 13 + int(e.t * 100)) * cfg.get("casse_gain", 0.5))
            if cfg.get("note_casse", True):
                pass
        elif e.type == "evasion":
            sounds_list.append(synth.sound("glass", 84 + (e.body % 3) * 2, 0.8))
        elif e.type == "victoire" and cfg.get("accord_final", True):
            sounds_list.append(synth.final_chord(e.info.get("notes", [60, 64, 67, 72, 76]), cfg.get("instrument_final", "glass")))
        if e.info.get("son"):
            # generic sound described by the format: {"son": instrument, "note": midi} (pendulum, metronome, domino,
            # grain of sand...); "melodique": true -> the note comes from the score (melody, scale) instead
            note = e.info.get("note", 72)
            if e.info.get("melodique") and e.type in triggers:
                pass                                            # already played by the score above
            elif e.info.get("texture") and e.t - last_generated.get(e.info["son"], -9) < float(cfg.get("ecart_texture", 0.05)) * (
                    1 + 2 * float(cfg.get("acceleration", 0.0)) / 0.6 * (1 - min(1.0, e.t / max(1e-6, vt or enr.duration)))):
                # build-up: the rain of small sounds is 3 times less dense at the start than at the finale
                pass                                            # rain of small sounds: at most about 20 per second per instrument
            else:
                last_generated[e.info["son"]] = e.t
                sounds_list.append(synth.sound(e.info["son"], int(note), 0.25 + 0.75 * e.force) * float(e.info.get("gain", 1.0)))
        if e.type == "fusion":
            k = int(e.info.get("niveau", 2))
            if "fusion" not in triggers and cfg.get("note_fusion", True):   # otherwise the note comes from the melody
                g_ = pentatonic_scale(48, 4)
                sounds_list.append(synth.sound(cfg.get("instrument_fusion", "glass"), g_[min(len(g_) - 1, 3 + k)], 0.6 + 0.4 * e.force))
            if k >= 6 or e.t - last_pop >= 0.16:
                last_pop = e.t
                sounds_list.append(synth.pop(70 + 2 * k, 0.5) * 0.6)
        elif e.type == "fige":
            sounds_list.append(synth.sound("marimba", 40 + (e.body % 3) * 2, 0.7))
        elif e.type == "apparition" and e.t - last_pop >= 0.12:
            last_pop = e.t
            sounds_list.append(synth.pop(72 + (e.body * 5) % 24, 0.6))
        elif e.type == "tic":
            sounds_list.append(synth.sound("kalimba", e.info.get("note", 84), 0.5))
        if not sounds_list:
            continue
        # anti-clipping gain: many hits within 60 ms -> each hit softer
        dens = np.count_nonzero(np.abs(time_s - e.t) < 0.03) if len(time_s) else 1
        g = gains.get(e.type, 0.6) * min(1.0, 2.2 / np.sqrt(max(1, dens)))
        gl, gr = _pan(e.x)
        # frame i shows the physical state at (i+1)/fps: the sound is moved one frame earlier to match the image
        # nothing before 80 ms: the AAC encoder overshoots by about 3 dB on a sound placed on its very first frame
        i0 = max(int(SR * 0.08), int(round((e.t - 1.0 / enr.fps) * SR)))
        for s in sounds_list:
            L = min(len(s), n - i0)
            if L <= 0:
                continue
            buf[i0:i0 + L, 0] += g * gl * s[:L]
            buf[i0:i0 + L, 1] += g * gr * s[:L]
            nb += 1
    for (tr, m) in reveal:
        s_ = synth.sound(instr, m, 0.85)
        i0 = max(0, int(round((tr - 1.0 / enr.fps) * SR)))
        L = min(len(s_), n - i0)
        if L > 0:
            buf[i0:i0 + L] += 0.9 * s_[:L, None] * np.array([0.707, 0.707])
            nb += 1
            played.append((round(tr, 3), m))
    wet = float(cfg.get("reverb", 0.22))
    if wet > 0:
        ir = _ir(float(cfg.get("reverb_duree", 1.6)))
        rev = np.stack([fftconvolve(buf[:, c], ir[:, c])[:n] for c in range(2)], axis=1)
        buf = buf * (1 - wet * 0.5) + rev * wet
    # cut to the video duration, fade out
    n_fin = int(SR * (enr.duration))
    buf = buf[:n_fin]
    f = int(SR * 0.4)
    buf[-f:] *= np.linspace(1, 0, f)[:, None]
    meter = pyln.Meter(SR)
    l0 = meter.integrated_loudness(buf) if np.abs(buf).max() > 0 else -70
    if np.isfinite(l0) and l0 > -70:
        buf = buf * 10 ** ((lufs - l0) / 20)
    # headroom for the AAC encoder (it overshoots by 2 to 3 dB on a chord that starts on the first sample: +1.8 dBFS
    # measured on a pendulum test): 10 ms fade in and a -2 dBFS ceiling (son.plafond_db, lowered by the renderer
    # when a test encode still peaks too high)
    f0 = int(SR * 0.01)
    buf[:f0] *= np.linspace(0, 1, f0)[:, None]
    buf = _limiter(buf, ceiling_db=float(cfg.get("plafond_db", -2.0)))
    l1 = meter.integrated_loudness(buf)
    # limiting dense peaks (pluck, hundreds of hits) lowers the loudness: restore the target under the same
    # ceiling instead of shipping a quieter mix, so a ceiling lowered by the renderer keeps the same LUFS
    for _ in range(3):
        if not np.isfinite(l1) or l1 >= lufs - 0.3:
            break
        buf = _limiter(buf * 10 ** ((lufs - l1) / 20), ceiling_db=float(cfg.get("plafond_db", -2.0)))
        l1 = meter.integrated_loudness(buf)
    sf.write(wav_path, buf.astype(np.float32), SR, subtype="PCM_24")
    # notes played (melody and reveal), read back by tools/listen.py on the final MP4 audio
    import json as _json
    from pathlib import Path as _P
    _P(wav_path).with_suffix(".notes.json").write_text(_json.dumps(
        {"instrument": instr, "victoire_t": vt, "liberation_t": share.t_lib if share.teaser else None,
         "notes": [{"t": t, "midi": int(m), "revelation": bool(vt is not None and t >= vt + 0.3)} for (t, m) in sorted(played)]}))
    names_of = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    name_of = lambda m: f"{names_of[m % 12]}{m // 12 - 1}"
    before_it = [name_of(m) for (t, m) in played if t < (share.t_lib if share.teaser else (vt or 1e9))][:24]
    after = [name_of(m) for (t, m) in sorted(played) if vt is not None and t >= vt][:24]
    return {"sons": nb, "sons_par_s": round(nb / max(1e-6, enr.duration), 1), "lufs": round(float(l1), 1), "crete_dbfs": round(float(20 * np.log10(np.abs(buf).max() + 1e-12)), 2),
            "notes_debut": before_it, "notes_final": after, "liberation_s": round(share.t_lib, 2) if share.teaser else None}
