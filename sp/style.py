"""Palettes, backgrounds and colours. A style = one axis of cosmetic variation (picked at random, logged)."""
from __future__ import annotations

import colorsys

PALETTES = {
    # background, object colours (order = teams), text colour, accent
    "neon":    {"fond": ["#07070c", "#121225"], "objets": ["#ff2e88", "#00e5ff", "#ffe600", "#7cff4f", "#b14cff", "#ff8a00"], "texte": "#ffffff", "accent": "#ffe600"},
    "pastel":  {"fond": ["#0e0d14", "#1b1830"], "objets": ["#ffb3c7", "#a0e7e5", "#fbe7a1", "#b4f8c8", "#cdb4ff", "#ffcfa3"], "texte": "#ffffff", "accent": "#fbe7a1"},
    "sunset":  {"fond": ["#0b0612", "#2a0f2e"], "objets": ["#ff5e62", "#ff9966", "#ffd166", "#ef476f", "#f78c6b", "#ffc6ff"], "texte": "#fff4e6", "accent": "#ffd166"},
    "ocean":   {"fond": ["#020b14", "#06263d"], "objets": ["#00d4ff", "#4dffb8", "#7aa2ff", "#00ffa3", "#b8f2ff", "#3df5ff"], "texte": "#e8fbff", "accent": "#4dffb8"},
    "mono":    {"fond": ["#000000", "#0d0d0d"], "objets": ["#ffffff", "#bdbdbd", "#ffffff", "#e0e0e0", "#9e9e9e", "#f5f5f5"], "texte": "#ffffff", "accent": "#ffffff"},
    "arcenciel": {"fond": ["#050508", "#101018"], "objets": "hue", "texte": "#ffffff", "accent": "#ffffff"},
    "creme":   {"fond": ["#f4efe6", "#e9e1d3"], "objets": ["#e63946", "#1d3557", "#2a9d8f", "#f4a261", "#6d597a", "#264653"], "texte": "#1d1d1d", "accent": "#e63946"},
}


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def hue(t, s=0.85, v=1.0):
    r, g, b = colorsys.hsv_to_rgb(t % 1.0, s, v)
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))


def object_colour(palette, i, n=None):
    p = PALETTES[palette]
    if p["objets"] == "hue":
        return hue(i / max(1, n or 12))
    return p["objets"][i % len(p["objets"])]


def light_colour(palette):
    return palette == "creme"


COLOUR_NAMES = {
    "#ff2e88": "PINK", "#00e5ff": "CYAN", "#ffe600": "YELLOW", "#7cff4f": "GREEN", "#b14cff": "PURPLE",
    "#ff8a00": "ORANGE", "#ff5e62": "RED", "#ff9966": "ORANGE", "#ffd166": "YELLOW", "#ef476f": "PINK",
    "#00d4ff": "BLUE", "#4dffb8": "MINT", "#7aa2ff": "BLUE", "#e63946": "RED", "#1d3557": "NAVY",
    "#2a9d8f": "TEAL", "#f4a261": "ORANGE", "#ffb3c7": "PINK", "#a0e7e5": "AQUA", "#fbe7a1": "YELLOW",
    "#b4f8c8": "GREEN", "#cdb4ff": "LILAC", "#ffcfa3": "PEACH", "#ffffff": "WHITE",
}


def colour_name(hexa):
    """English name of a colour (lookup table, otherwise from its hue): "PINK WINS!"."""
    if hexa.lower() in COLOUR_NAMES:
        return COLOUR_NAMES[hexa.lower()]
    r, g, b = hex_rgb(hexa)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if s < 0.2:
        return "WHITE" if v > 0.6 else "GREY"
    for bound, name_of in ((0.04, "RED"), (0.11, "ORANGE"), (0.18, "YELLOW"), (0.45, "GREEN"), (0.54, "CYAN"),
                       (0.7, "BLUE"), (0.8, "PURPLE"), (0.95, "PINK"), (1.01, "RED")):
        if h < bound:
            return name_of
    return "RED"
