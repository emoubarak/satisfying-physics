#!/usr/bin/env python3
"""Look at any video before making one like it: a sheet of frames, the rhythm of its sound and its loudness.

Usage: .venv/bin/python tools/reference.py video.mp4 [...]   -> video.sheet.jpg, video.analysis.json

- sheet: 0, 0.5, 1, 2 and 3 s, then every 4 s and the last half second (where does the climax fall?);
- rhythm: sound onsets (spectral flux) per second overall and per 5 s slice (does it escalate?);
- integrated loudness and true peak (ffmpeg ebur128), share of non-silent frames.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SR = 22050


def duration(mp4):
    o = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4],
                       capture_output=True, text=True).stdout
    return float(o.strip() or 0)


def sheet(mp4, d):
    times = [0, 0.5, 1, 2, 3] + list(np.arange(7, d - 1, 4).round(1)) + [round(d - 0.5, 1)]
    frames = []
    for t in times:
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", mp4, "-frames:v", "1", "-vf", "scale=216:384",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
        if len(r.stdout) == 216 * 384 * 3:
            frames.append((t, Image.frombytes("RGB", (216, 384), r.stdout)))
    n = 10
    page = Image.new("RGB", (n * 222, ((len(frames) + n - 1) // n) * 404), "white")
    draw = ImageDraw.Draw(page)
    for k, (t, im) in enumerate(frames):
        x, y = (k % n) * 222, (k // n) * 404
        page.paste(im, (x + 3, y + 18))
        draw.text((x + 5, y + 3), f"{t:.1f}s", fill="black")
    out = str(Path(mp4).with_suffix(".sheet.jpg"))
    page.save(out, quality=85)
    return out


def onsets(mp4):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True)
    x = np.frombuffer(r.stdout, dtype=np.float32)
    if len(x) < SR:
        return {}
    hop, win = 256, 1024
    n = (len(x) - win) // hop
    frames = np.lib.stride_tricks.as_strided(x, (n, win), (x.strides[0] * hop, x.strides[0]))
    spec = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1))
    flux = np.maximum(0, np.diff(np.log1p(spec * 10), axis=0)).sum(axis=1)
    flux = (flux - np.median(flux)) / (np.std(flux) + 1e-9)
    peaks, last = [], -1e9   # above a fixed threshold, at least 50 ms apart
    for i in range(1, len(flux) - 1):
        if flux[i] > 1.5 and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1] and (i - last) * hop / SR > 0.05:
            peaks.append(i * hop / SR)
            last = i
    d = len(x) / SR
    rms = np.sqrt((frames ** 2).mean(axis=1))
    return {"onsets": len(peaks), "per_s": round(len(peaks) / d, 2),
            "per_s_by_5s": [round(sum(1 for p in peaks if a <= p < a + 5) / 5, 1) for a in np.arange(0, d, 5)],
            "first_onset_s": round(peaks[0], 2) if peaks else None,
            "non_silent_share": round(float((rms > 0.01).mean()), 2)}


def loudness(mp4):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", mp4, "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    i = re.findall(r"I:\s+(-?[\d.]+) LUFS", r)
    p = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r)
    return (float(i[-1]) if i else None), (float(p[-1]) if p else None)


def main(videos):
    for mp4 in videos:
        d = duration(mp4)
        lufs, peak = loudness(mp4)
        res = {"video": mp4, "duration_s": round(d, 2), "lufs": lufs, "true_peak": peak, **onsets(mp4),
               "sheet": sheet(mp4, d)}
        Path(mp4).with_suffix(".analysis.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1:])
