"""The keys of recipe files and of --fix / --axis / --test, in English.

Version 1.0 wrote French keys, and the engine still uses those names in memory: they are translated once, at the
edges (reading and writing recipe.json, command line paths). Both spellings are accepted everywhere. Values (melody
names, patterns, modes), the sound ids under `sound.gains` and recording contents are stored values: unchanged.
"""
from __future__ import annotations

# engine name -> file name, per section ("" is the top level). A name that is not listed is the same in both.
TOP = {"axes_fixes": "fixed_axes", "axes_testes": "tested_axes", "duree": "duration", "graine_recette": "recipe_seed",
       "legende": "caption", "mecanique": "mechanics", "son": "sound", "texte": "text"}

SOUND = {"casse_gain": "break_gain", "declencheurs": "triggers", "ecart_melodie": "melody_gap",
         "ecart_texture": "texture_gap", "instrument_cable": "cable_instrument", "instrument_final": "final_instrument",
         "melodie": "melody", "niveau_prioritaire": "priority_level", "revelation": "reveal",
         "reverb_duree": "reverb_duration"}

STYLE = {"anneaux": "rings", "balle": "ball", "balles_arcenciel": "rainbow_balls", "contour_fige": "frozen_outline",
         "etendue": "hue_span", "lueur": "glow", "motif": "pattern", "r_affiche_min": "min_shown_radius",
         "teinte0": "start_hue", "trainee": "trail"}

TEXT = {"accroche": "hook", "compteur": "counter", "echec": "failure", "langue": "language", "taille": "size",
        "victoire": "victory"}

MECHANICS = {
    "_duree": "_duration", "acc": "speedup", "accel": "acceleration_rate", "acceleration_chute": "fall_acceleration",
    "aimant": "magnet", "amplitude": "amplitude", "anneaux": "rings", "arene": "arena_shape", "arme_a": "weapon_a",
    "arme_b": "weapon_b", "attirance": "attraction", "avance": "lead", "balles": "balls", "balles0": "start_balls",
    "billes": "marbles", "bond": "jump", "boss_unique": "single_boss", "bruit": "noise", "buses": "nozzles",
    "chrono": "timer", "cible": "target", "clous": "pegs", "coins": "corners", "colonnes": "columns", "corps": "body",
    "cote": "side", "couches": "layers", "couleur_a": "colour_a", "couleur_b": "colour_b", "couleurs": "colours",
    "couvercle": "lid", "debit": "flow_rate", "depart": "start", "deplacement": "movement",
    "dispersion": "spread", "disposition": "layout", "ecart": "gap", "eclat": "burst", "ep": "thickness",
    "equilibre": "balance", "escalade": "escalation", "facteur": "factor", "fin": "ending", "fin_apres": "end_after",
    "fin_avant": "end_before", "fin_jeu": "game_end", "fin_texte": "end_text", "forme": "shape", "frein": "brake",
    "frott": "drag", "frottement": "friction", "gamme": "scale", "grossit": "grows", "groupe": "group",
    "instrument_case": "cell_instrument", "instrument_clou": "peg_instrument", "intervalle": "interval",
    "issue": "outcome", "lien": "link", "longueur": "length", "marge_tube": "tube_margin", "max_balles": "max_balls",
    "montee": "rise", "motif": "pattern", "naissances": "births", "niveau": "level", "niveaux_chute": "drop_levels",
    "note_base": "base_note", "note_grain": "grain_note", "obstacles": "obstacles", "omega_pente": "omega_slope",
    "p_naissance": "birth_probability", "pas": "step", "pas_renfort": "reinforcement_step", "pente0": "slope0",
    "pente1": "slope1", "periode": "period", "piege": "trap", "plafond": "ceiling", "pv": "hit_points",
    "r_balle": "ball_radius", "r_balle_eff": "effective_ball_radius", "r_balle_max": "max_ball_radius",
    "r_bille": "marble_radius", "r_clou": "peg_radius", "r_px": "radius_px", "ralenti": "slow_motion",
    "ralenti_n": "slow_motion_count", "rampe": "ramp", "rangees": "rows", "rayon": "radius", "rebond": "bounce",
    "recharge": "reload", "regle": "rule", "saut": "hop", "saut_boss": "boss_hop", "sens": "direction",
    "seuil_elim": "elimination_threshold", "sol": "floor", "son_ecart0": "sound_gap0", "son_ecart1": "sound_gap1",
    "souffle": "breath", "spirale_deg": "spiral_deg", "tache0": "blob0", "tache1": "blob1", "teintes": "hues",
    "tiges": "rods", "tonique": "tonic", "trainee": "trail", "trou_deg": "hole_deg", "trou_pente": "hole_slope",
    "trou_var": "hole_variation", "vague": "wave", "verrou": "lock", "vitesse": "speed", "vue": "view",
}

SECTIONS = {"mecanique": MECHANICS, "son": SOUND, "style": STYLE, "texte": TEXT}
_SECTION_NAME = {TOP.get(name, name): name for name in SECTIONS}            # file or engine section -> engine section
_SECTION_NAME.update({name: name for name in SECTIONS})
_BACK = {name: {new: old for old, new in table.items()} for name, table in {"": TOP, **SECTIONS}.items()}
_LISTS_OF_PATHS = ("axes_fixes", "axes_testes")


def path_to_engine(path: str) -> str:
    """"mechanics.rule" or "mecanique.regle" -> "mecanique.regle"."""
    head, dot, rest = str(path).partition(".")
    head = _BACK[""].get(head, head)
    if dot and head in SECTIONS:
        first, dot2, deeper = rest.partition(".")
        rest = _BACK[head].get(first, first) + dot2 + deeper
    return head + dot + rest


def path_to_file(path: str) -> str:
    """"mecanique.regle" -> "mechanics.rule"."""
    head, dot, rest = path_to_engine(path).partition(".")
    if dot and head in SECTIONS:
        first, dot2, deeper = rest.partition(".")
        rest = SECTIONS[head].get(first, first) + dot2 + deeper
    return TOP.get(head, head) + dot + rest


def _translate(recipe: dict, names, section_of, path) -> dict:
    out = {}
    for key, value in recipe.items():
        section = section_of(key)
        if section in SECTIONS and isinstance(value, dict):
            value = {names[section].get(k, k): v for k, v in value.items()}
        elif section in _LISTS_OF_PATHS and isinstance(value, list):
            value = [path(v) for v in value]
        out[names[""].get(key, key)] = value
    return out


def to_engine(recipe: dict) -> dict:
    """A recipe read from a file, English or 1.0 (French) keys, as the engine uses it."""
    return _translate(recipe, _BACK, lambda key: _BACK[""].get(key, key), path_to_engine)


def to_file(recipe: dict) -> dict:
    return _translate(recipe, {"": TOP, **SECTIONS}, lambda key: key, path_to_file)
