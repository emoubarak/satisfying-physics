#!/usr/bin/env python3
"""Phone-viewing measures of one or more videos (see sp/ergonomics.py).
Usage: .venv/bin/python tools/ergonomics.py <video.mp4> [...]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sp.ergonomics import analyse_video  # noqa: E402

NAMES = {"duree_s": "duration_s", "mouvement_1re_s": "motion_first_second", "plus_long_temps_mort_s": "longest_dead_time_s",
         "escalade_activite": "activity_escalation", "pic_activite": "activity_peak", "centre_action_y": "action_centre_y",
         "centre_action_x": "action_centre_x", "mouvement_sous_interface": "motion_under_interface",
         "haut": "top", "droite_boutons": "right_buttons", "bas_legende": "bottom_caption", "couleur_hasler": "colorfulness",
         "contraste_rms": "rms_contrast", "attaques_par_s_debut5": "onsets_per_s_first5", "attaques_par_s_milieu": "onsets_per_s_middle",
         "attaques_par_s_fin5": "onsets_per_s_last5", "pic_densite_son": "sound_density_peak"}


def english(x):
    if isinstance(x, dict):
        return {NAMES.get(k, k): english(v) for k, v in x.items() if k != "activite_par_s"}
    return x


for v in sys.argv[1:]:
    print(json.dumps(english(analyse_video(v)), ensure_ascii=False))
