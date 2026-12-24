#!/usr/bin/env python3
"""Check the sound of a rendered video on the final audio of the MP4 (after AAC encoding), without listening:

1. every planned melody note (audio.notes.json, written by the mixer): does its attack show up on time (energy
   around its frequency rising by at least 6 dB within 30 ms) and is the pitch heard just after the right note
   (same pitch class, any octave)? The final reveal, where the tune must be recognised, is counted apart;
2. offset between the MP4 audio and the mixed WAV (should be 0);
3. peak per channel (saturation above -0.1 dBFS) and clicks (sudden jump in a quiet passage);
4. silences longer than 1.5 s.

Usage: .venv/bin/python tools/listen.py <render folder>    -> listen.json
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
FPS = 60
NAMES_LIST = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def audio(mp4):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.float32).reshape(-1, 2).astype(np.float64)


def spectrum(x, a, b, n=1 << 14):
    seg = x[max(0, int(a * SR)):int(b * SR)]
    if len(seg) < 256:
        return None, None
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    return X, np.fft.rfftfreq(n, 1 / SR)


def note_energy(x, a, b, midi_note):
    X, f = spectrum(x, a, b)
    if X is None:
        return 0.0
    f0 = 440 * 2 ** ((midi_note - 69) / 12)
    e = 0.0
    for h in (1, 2, 4):                                  # fundamental and nearby partials (marimba: 1, 4)
        ok = (f > f0 * h * 2 ** (-1 / 24)) & (f < f0 * h * 2 ** (1 / 24))
        e += float((X[ok] ** 2).sum())
    return e


def pitch_class(x, t):
    X, f = spectrum(x, t + 0.02, t + 0.14, 1 << 15)
    if X is None:
        return None
    ok = (f > 150) & (f < 2500)
    chroma = np.zeros(12)
    np.add.at(chroma, np.round(69 + 12 * np.log2(f[ok] / 440.0)).astype(int) % 12, X[ok] ** 2)
    return int(np.argmax(chroma))


def main(folder):
    d = Path(folder)
    st = audio(d / "video.mp4")
    x = st.mean(axis=1)
    notes = d / "audio.notes.json"
    info = json.loads(notes.read_text())
    res = {k: {"planned": 0, "attack": 0, "right_note": 0} for k in ("melodie", "revelation")}
    detail = []
    for nte in info["notes"]:
        k = "revelation" if nte["revelation"] else "melodie"
        tp = nte["t"] - 1.0 / FPS                      # the mixer places the sound one frame early (frame i = state (i+1)/fps)
        res[k]["planned"] += 1
        before_it = note_energy(x, tp - 0.045, tp - 0.005, nte["midi"])
        after = note_energy(x, tp, tp + 0.03, nte["midi"])
        if after > 4 * before_it:                          # +6 dB
            res[k]["attack"] += 1
        c = pitch_class(x, tp)
        if c == nte["midi"] % 12:
            res[k]["right_note"] += 1
        if k == "revelation":
            detail.append(f"{nte['t']:.2f}s {NAMES_LIST[nte['midi'] % 12]}->{NAMES_LIST[c] if c is not None else '?'}")
    offset_by = None
    wav = d / "audio.wav"
    if wav.exists():
        w, _ = sf.read(wav)
        a = w[SR * 20:SR * 25, 0]
        lags = range(-2400, 2401, 4)
        offset_by = max(lags, key=lambda L: float(np.dot(a, st[SR * 20 + L:SR * 25 + L, 0])))
    peaks_db = [round(20 * np.log10(np.abs(st[:, c]).max() + 1e-12), 2) for c in (0, 1)]
    sat = int(np.sum(np.abs(st) > 10 ** (-0.1 / 20)))
    clicks = 0
    for c in (0, 1):
        d2 = np.abs(np.diff(st[:, c], 2))
        local = np.sqrt(np.convolve(st[:, c] ** 2, np.ones(480) / 480, mode="same"))[2:]
        clicks += int(np.sum((d2 > 0.3) & (local < 0.05)))
    env = np.sqrt(np.convolve(x ** 2, np.ones(4800) / 4800, mode="same"))[::480]
    longest = cur = 0
    for v in env < 10 ** (-50 / 20):
        cur = cur + 1 if v else 0
        longest = max(longest, cur)
    report = {"melody_notes": res["melodie"], "reveal_notes": res["revelation"], "reveal_detail": detail,
               "mp4_wav_offset_samples": offset_by, "channel_peaks_dbfs": peaks_db,
               "clipped_samples": sat, "suspect_clicks": clicks, "longest_silence_s": round(longest * 0.01, 2)}
    (d / "listen.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "reveal_detail"}, ensure_ascii=False))
    print("reveal:", " ".join(detail))


if __name__ == "__main__":
    main(sys.argv[1])
