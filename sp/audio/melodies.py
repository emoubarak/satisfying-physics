"""Melodies played note by note on the hits: public-domain works only.

Why: a recognised melody gets people commenting ("what is this sound?", "Fur Elise!"), but replaying a copyrighted
composition yourself (TV theme, pop song) does not free the copyright of the composition.
Rule: composer dead for more than 70 years (EU) and work published before 1930 (US), or a traditional tune.
We play the score ourselves (no existing recording). Notes are MIDI numbers (60 = middle C).

Each entry: notes (the melody), durees + unite (original rhythm, in units and seconds per unit: a tune is only
recognised from 4 to 7 notes if its rhythm is kept), and the status. Without `durees`, the final reveal plays
equal notes.
"""

# Chords as MIDI numbers (low root + chord), progressions for the arpeggios
_C, _D, _E, _F, _G, _A, _B = 60, 62, 64, 65, 67, 69, 71

MELODIES = {
    "ode_joie": {
        "titre": "Ode to Joy (Beethoven, Symphony No. 9, 1824)", "statut": "Beethoven died in 1827",
        "notes": [64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 64, 62, 62,
                  64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 62, 60, 60,
                  62, 62, 64, 60, 62, 64, 65, 64, 60, 62, 64, 65, 64, 62, 60, 62, 55,
                  64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 62, 60, 60],
        # eighth notes: quarter notes = 2, the phrase ending "E. D D" = 3, 1, 4
        "durees": [2] * 12 + [3, 1, 4] + [2] * 12 + [3, 1, 4] + [2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 1, 1, 2, 2, 2, 2, 4]
                  + [2] * 12 + [3, 1, 4],
        "unite": 0.2,
    },
    "fur_elise": {
        "titre": "Für Elise (Beethoven, 1810)", "statut": "Beethoven died in 1827",
        "notes": [76, 75, 76, 75, 76, 71, 74, 72, 69, 60, 64, 69, 71, 64, 68, 71, 72,
                  64, 76, 75, 76, 75, 76, 71, 74, 72, 69, 60, 64, 69, 71, 64, 72, 71, 69],
        # original rhythm in sixteenth notes (rests included in the duration), 3/8 "poco moto"
        "durees": [1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3,
                   1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 4],
        "unite": 0.14,
        "verifie": "motif E D# E D# E B D C A cross-checked against two public piano tutorial sites",
    },
    "roi_montagne": {
        "titre": "In the Hall of the Mountain King (Grieg, 1875)", "statut": "Grieg died in 1907",
        # B minor; the piece speeds up: ideal for rising tension
        "notes": [59, 61, 62, 64, 66, 62, 66, 65, 61, 65, 64, 60, 64,
                  59, 61, 62, 64, 66, 62, 66, 71, 69, 66, 62, 66, 69,
                  66, 68, 70, 71, 73, 70, 73, 74, 70, 74, 73, 70, 73,
                  66, 68, 70, 71, 73, 70, 73, 74, 70, 74, 73],
    },
    "korobeiniki": {
        "titre": "Korobeiniki (Russian folk song, 1861, the Tetris tune)",
        "statut": "traditional tune, poem by Nekrasov who died in 1878; play the tune, never a video game arrangement",
        "notes": [76, 71, 72, 74, 72, 71, 69, 69, 72, 76, 74, 72, 71, 72, 74, 76, 72, 69, 69,
                  74, 77, 81, 79, 77, 76, 72, 76, 74, 72, 71, 71, 72, 74, 76, 72, 69, 69],
    },
    "marche_turque": {
        "titre": "Rondo alla turca (Mozart, sonata K. 331, 1784)", "statut": "Mozart died in 1791",
        "notes": [71, 69, 68, 69, 72, 74, 72, 71, 72, 76, 77, 76, 75, 76, 83, 81, 80, 81, 83, 81, 80, 81, 84],
    },
    "menuet_sol": {
        "titre": "Minuet in G (Petzold, Notebook for Anna Magdalena Bach, 1725)", "statut": "Petzold died in 1733",
        "notes": [74, 67, 69, 71, 72, 74, 67, 67, 76, 72, 74, 76, 78, 79, 67, 67,
                  72, 74, 72, 71, 69, 71, 72, 71, 69, 67, 66, 67, 69, 71, 67, 71, 69],
    },
    "petite_musique": {
        "titre": "Eine kleine Nachtmusik (Mozart, K. 525, 1787)", "statut": "Mozart died in 1791",
        "notes": [67, 62, 67, 62, 67, 62, 67, 71, 74, 72, 69, 72, 69, 72, 69, 66, 69, 62],
    },
    "twinkle": {
        "titre": "Ah! vous dirai-je, maman (French air, 18th century)", "statut": "traditional tune",
        "notes": [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60,
                  67, 67, 65, 65, 64, 64, 62, 67, 67, 65, 65, 64, 64, 62,
                  60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60],
    },
    "entertainer": {
        "titre": "The Entertainer (Scott Joplin, 1902)", "statut": "published in 1902, Joplin died in 1917",
        "notes": [62, 63, 64, 72, 64, 72, 64, 72, 72, 74, 75, 76, 72, 74, 76, 71, 74, 72,
                  62, 63, 64, 72, 64, 72, 64, 72, 69, 67, 66, 69, 72, 76, 74, 72, 69, 74],
    },
    "jingle_bells": {
        "titre": "Jingle Bells (James Lord Pierpont, 1857)", "statut": "Pierpont died in 1893",
        "notes": [64, 64, 64, 64, 64, 64, 64, 67, 60, 62, 64, 65, 65, 65, 65, 65, 64, 64, 64, 64,
                  62, 62, 64, 62, 67, 64, 64, 64, 64, 64, 64, 64, 67, 60, 62, 64,
                  65, 65, 65, 65, 65, 64, 64, 64, 67, 67, 65, 62, 60],
    },
    "shchedryk": {
        "titre": "Shchedryk (Leontovych, 1916, the tune of \"Carol of the Bells\")",
        "statut": "Leontovych died in 1921; do not use the English lyrics of 1936",
        "notes": [70, 69, 70, 67] * 4 + [74, 72, 74, 70] * 2 + [70, 69, 70, 67] * 2,
    },
}

# Chord progressions ("harmonie" mode: each hit plays one note of the current chord, going up)
PROGRESSIONS = {
    "canon": {"titre": "Canon in D (Pachelbel, around 1700)", "statut": "Pachelbel died in 1706",
              "accords": [[50, 62, 66, 69], [45, 61, 64, 69], [47, 62, 66, 71], [42, 61, 66, 69],
                          [43, 62, 67, 71], [38, 62, 66, 69], [43, 62, 67, 71], [45, 61, 64, 69]]},
    "clair_lune_sonate": {"titre": "Moonlight Sonata, 1st movement (Beethoven, 1801)", "statut": "Beethoven died in 1827",
                          "accords": [[37, 56, 61, 64], [35, 56, 61, 64], [33, 57, 61, 64], [30, 57, 62, 66],
                                      [32, 56, 60, 66], [32, 56, 61, 64], [32, 56, 61, 63], [37, 56, 60, 63]]},
    "pentatonique": {"titre": "pentatonic scale (no work)", "statut": "free",
                     "accords": [[48, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84]]},
}

PENTA = [0, 2, 4, 7, 9]


def gamme_pentatonique(base=60, octaves=3):
    return [base + 12 * o + d for o in range(octaves) for d in PENTA] + [base + 12 * octaves]
