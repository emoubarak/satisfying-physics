"""Ergonomics of a vertical video watched on a phone, measured frame by frame (any MP4):
what the eye receives, when, and where.

Measurements (on frames downscaled to 270x480, 10 per second):
- activity: mean difference between successive frames (on-screen motion), curve per second;
  - motion from the first second; longest dead time (activity < 15 % of the median);
  - escalation: slope of the activity over time (rank correlation); peak position (activity smoothed over 3 s);
- where the action happens: vertical and horizontal centre of mass of the motion, share of the motion in the areas
  covered by the TikTok interface (top < 120 px, right > 930 px between y 700 and 1500, bottom > 1560 px, on
  1080x1920; consensus of third-party guides, no official figure);
- colour: Hasler and Susstrunk (2003) "colorfulness"; RMS contrast of the luminance;
- sound: onsets per second (start, middle, end) and position of the density peak.

Usage: .venv/bin/python tools/ergonomics.py <video.mp4> [...]  -> one JSON line per video + <video>.ergonomics.json
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

W, H, FPS = 270, 480, 10
SR = 22050


def images(mp4):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-vf", f"fps={FPS},scale={W}:{H}", "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-"], capture_output=True)
    n = len(r.stdout) // (W * H * 3)
    return np.frombuffer(r.stdout[: n * W * H * 3], dtype=np.uint8).reshape(n, H, W, 3).astype(np.float32)


def attacks(mp4):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True)
    x = np.frombuffer(r.stdout, dtype=np.float32)
    if len(x) < SR:
        return np.zeros(0), 0.0
    hop, win = 256, 1024
    fr = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    S = np.abs(np.fft.rfft(fr * np.hanning(win), axis=1))
    flux = np.maximum(0, np.diff(np.log1p(S * 10), axis=0)).sum(axis=1)
    flux = (flux - np.median(flux)) / (np.std(flux) + 1e-9)
    pics = [i * hop / SR for i in range(1, len(flux) - 1) if flux[i] > 1.5 and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]]
    return np.array(pics), len(x) / SR


def rank_i(a):
    return np.argsort(np.argsort(a)).astype(float)


def analyse_video(mp4):
    im = images(mp4)
    n = len(im)
    d = n / FPS
    diff = np.abs(np.diff(im, axis=0)).mean(axis=3)                  # (n-1, H, W)
    act = diff.mean(axis=(1, 2))                                      # activity per frame
    per_second = [float(act[int(s * FPS):int((s + 1) * FPS)].mean()) for s in range(int(d))] if n > FPS else [0.0]
    med = float(np.median(act)) + 1e-9
    calm = act < 0.15 * med
    longest = cur = 0
    for v in calm:
        cur = cur + 1 if v else 0
        longest = max(longest, cur)
    smoothed = np.convolve(act, np.ones(3 * FPS) / (3 * FPS), mode="same")
    pic = float(np.argmax(smoothed) / max(1, len(smoothed)))
    slope = float(np.corrcoef(rank_i(np.arange(len(per_second))), rank_i(np.array(per_second)))[0, 1]) if len(per_second) > 3 else 0.0
    # where the screen moves
    m = diff.sum(axis=0)
    m = m / (m.sum() + 1e-9)
    ys, xs = np.mgrid[0:H, 0:W]
    cy, cx = float((m * ys).sum() / H), float((m * xs).sum() / W)
    sx, sy = W / 1080, H / 1920
    high = m[: int(120 * sy)].sum()
    right = m[int(700 * sy):int(1500 * sy), int(930 * sx):].sum()
    low = m[int(1560 * sy):].sum()
    # colour and contrast (on 20 evenly spread frames)
    idx = np.linspace(0, n - 1, min(20, n)).astype(int)
    cf, ct = [], []
    for i in idx:
        r, g, b = im[i, ..., 0], im[i, ..., 1], im[i, ..., 2]
        rg, yb = r - g, 0.5 * (r + g) - b
        cf.append(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        ct.append(lum.std() / 255)
    pics, da = attacks(mp4)
    tr = lambda a, b: round(float(np.sum((pics >= a) & (pics < b)) / max(1e-9, b - a)), 2)
    # "end" = just before the peak (80 to 92 % of the video), not the last seconds (often the party after the finale)
    sound = {"attaques_par_s_debut5": tr(0, 5), "attaques_par_s_milieu": tr(da / 2 - 2.5, da / 2 + 2.5),
           "attaques_par_s_fin5": tr(0.8 * da, 0.92 * da)}
    if len(pics):
        h, _ = np.histogram(pics, bins=max(1, int(da)), range=(0, da))
        hl = np.convolve(h, np.ones(3) / 3, mode="same")
        sound["pic_densite_son"] = round(float(np.argmax(hl) / len(hl)), 2)
    res = {
        "video": str(mp4), "duree_s": round(d, 1),
        "mouvement_1re_s": round(float(act[:FPS].mean() / med), 2),
        "plus_long_temps_mort_s": round(longest / FPS, 1),
        "escalade_activite": round(slope, 2), "pic_activite": round(pic, 2),
        "activite_par_s": [round(v / med, 2) for v in per_second],
        "centre_action_y": round(cy, 2), "centre_action_x": round(cx, 2),
        "mouvement_sous_interface": {"haut": round(float(high), 3), "droite_boutons": round(float(right), 3),
                                     "bas_legende": round(float(low), 3)},
        "couleur_hasler": round(float(np.mean(cf)), 1), "contraste_rms": round(float(np.mean(ct)), 3),
        **sound,
    }
    Path(str(mp4)).with_suffix(".ergonomics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


# mouvement_1re_s: low threshold (0.1), motion from frame 0 is enough. The escalation targets are heuristics:
# rising activity, a peak late in the video and many more sounds at the end than at the start.
TARGETS = {
    "escalade": {"escalade_activite_min": 0.3, "pic_activite_min": 0.75, "ratio_son_fin_debut_min": 1.8},
    "ordre": {},
    "commun": {"plus_long_temps_mort_max": 1.5, "mouvement_1re_s_min": 0.1, "droite_boutons_max": 0.03,
               "bas_legende_max": 0.05, "haut_max": 0.02, "couleur_min": 20.0},
}


def judge(res, family):
    """Gaps to the targets (list of sentences). famille: "escalade" or "ordre"."""
    c = {**TARGETS["commun"], **TARGETS.get(family, {})}
    e = []
    if res["plus_long_temps_mort_s"] > c["plus_long_temps_mort_max"]:
        e.append(f"dead time of {res['plus_long_temps_mort_s']} s (max {c['plus_long_temps_mort_max']})")
    if res["mouvement_1re_s"] < c["mouvement_1re_s_min"]:
        e.append(f"little motion in the 1st second ({res['mouvement_1re_s']}, min {c['mouvement_1re_s_min']})")
    mi = res["mouvement_sous_interface"]
    if mi["droite_boutons"] > c["droite_boutons_max"]:
        e.append(f"{mi['droite_boutons']:.0%} of the motion under the TikTok buttons (max {c['droite_boutons_max']:.0%})")
    if mi["bas_legende"] > c["bas_legende_max"]:
        e.append(f"{mi['bas_legende']:.0%} of the motion under the caption (max {c['bas_legende_max']:.0%})")
    if mi["haut"] > c["haut_max"]:
        e.append(f"{mi['haut']:.0%} of the motion under the top tabs")
    if res["couleur_hasler"] < c["couleur_min"]:
        e.append(f"dull image (colour {res['couleur_hasler']}, min {c['couleur_min']})")
    if "escalade_activite_min" in c and res["escalade_activite"] < c["escalade_activite_min"]:
        e.append(f"the intensity does not rise (escalation {res['escalade_activite']}, min {c['escalade_activite_min']})")
    if "pic_activite_min" in c and res["pic_activite"] < c["pic_activite_min"]:
        e.append(f"activity peak too early ({res['pic_activite']:.0%} of the video, min {c['pic_activite_min']:.0%})")
    if "ratio_son_fin_debut_min" in c:
        r = res["attaques_par_s_fin5"] / max(0.2, res["attaques_par_s_debut5"])
        if r < c["ratio_son_fin_debut_min"]:
            e.append(f"the sound does not intensify (x{r:.1f} between start and end, min x{c['ratio_son_fin_debut_min']})")
    return e
