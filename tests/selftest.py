"""Regression tests (scenarios from the code review of the engine). Run from the repository root:
    .venv/bin/python tests/selftest.py
Every line must start with OK; the last line gives the count. No video render (one 8-second test
compilation of synthetic clips), no network, about one minute."""
import sys, math, tempfile, json, glob, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("SP_HOME", tempfile.mkdtemp(prefix="sp-tests-"))
from sp import recipe as RC
from sp.formats import arena as arena_mod, escape as escape_i, merge as merge_i
from sp.audio import mix as mixdown, synth
RESULTS = []


def ok(c, msg):
    RESULTS.append(bool(c))
    print(("OK   " if c else "FAIL ") + msg)


# 1. arena double: final count frozen
r = RC.draw('arena', 11, fixed={'mecanique.regle': 'double', 'duree': 30})
e = arena_mod.simulate(r, 3)
end = e.frames[-1]
ok(end.get('final') is not None and end['final'] > 0, f"arena double: final count {end.get('final')} (> 0)")
# 2. escape: rings announced = rings drawn
bad_ones = 0
for g in range(60):
    r = RC.draw('escape', 5 + g * 7)
    n = escape_i.geometry(r['mecanique'])[0]
    if r['mecanique']['anneaux'] != n or (str(n) + ' rings' not in r['texte']['accroche'] and 'rings' in r['texte']['accroche']):
        bad_ones += 1
ok(bad_ones == 0, f"escape: hooks give the right number of rings ({bad_ones} wrong out of 60)")
# 3. freeze rule: an ending
r = RC.draw('arena', 12, fixed={'mecanique.regle': 'fige', 'duree': 30})
e = arena_mod.simulate(r, 2)
ok(any(x.type == 'victoire' for x in e.events) and e.meta['casse_t'] is not None, "arena freeze: final tally present")
# 4. escape fail: nothing breaks after the timer
r = RC.draw('escape', 29, fixed={'mecanique.issue': 'echec', 'mecanique.balles': 1})
after = 0
for sd in range(6):
    e = escape_i.simulate(r, 1000 + sd)
    ch = r['mecanique']['chrono']
    after += sum(1 for t in e.meta['casses'].values() if t > ch)
ok(after == 0, f"escape: rings broken after the timer = {after}")
# 5. teams: a winner, close outcome
try:
    RC.draw('escape', 31, fixed={'mecanique.balles': 3, 'mecanique.issue': 'echec'}); ok(False, "teams + fail accepted")
except ValueError:
    ok(True, "escape teams + fail fixed by hand: refused")
r = RC.draw('escape', 31, fixed={'mecanique.balles': 3})
ok(r['mecanique']['issue'] == 'juste', "escape teams drawn: outcome \"juste\" (close)")
e = escape_i.simulate(r, 4)
ok(e.meta['victoire_t'] is None or e.meta['gagnant'] is not None, f"escape teams: winner {e.meta['gagnant']}")
# 6. notes never stretched beyond 4 s
from sp.audio import samples as samples_mod
for ins in (['vcsl_glock'] if 'vcsl_glock' in samples_mod.available() else []) + ['glass', 'cloche']:
    lmax = max(len(synth.sound(ins, mixdown.in_range(m, ins), 0.8)) for m in range(30, 100, 5)) / 48000
    ok(lmax < 4.0, f"{ins}: longest note {lmax:.1f} s")
# 7. variants (from a freshly drawn recipe, no render needed)
p = RC.draw('merge', 8)
v = RC.variant(p, {'mecanique.K': '10', 'son.melodie': 'ode_joie'})
ok('1024' in v['texte']['accroche'] and v['axes_testes'] == ['mecanique.K', 'son.melodie'] and v['graine_recette'] != p['graine_recette'],
   f"variant K=10: \"{v['texte']['accroche']}\", axes {v['axes_testes']}")
v2 = RC.variant(p, {'format': 'arena'})
ok(v2['format'] == 'arena' and 'regle' in v2['mecanique'] and v2['son'].get('melodie') == p['son'].get('melodie'), "variant format=arena: new recipe, sound kept")
# 8. cross-checks: rings fixed by hand brought back to a passable number, a fixed rule gets its own parameters,
#    teams with distinct names, a format variant gets a recomputed duration
r = RC.draw('escape', 3, fixed={'mecanique.anneaux': 44})
ok(str(r['mecanique']['anneaux']) in r['texte']['accroche'] or 'rings' not in r['texte']['accroche'], f"escape rings=44 fixed: {r['mecanique']['anneaux']} drawn, hook \"{r['texte']['accroche']}\"")
r = RC.draw('arena', 5, fixed={'mecanique.regle': 'double'})
ok(r['mecanique']['plafond'] in (90, 120, 160) and r['mecanique']['r_balle'] in (10, 12, 14), f"arena double fixed: cap {r['mecanique']['plafond']}, ball radius {r['mecanique']['r_balle']}")
from sp.style import colour_name
names_ok = True
for g in range(40):
    r = RC.draw('escape', 500 + g, fixed={'mecanique.balles': 3})
    names_of = {colour_name(escape_i.team_colour(r, k, 3)) for k in range(3)}
    names_ok &= len(names_of) == 3
ok(names_ok, "teams: 3 distinct colour names over 40 draws")
v3 = RC.variant(p, {'format': 'escape'})
ok(abs(v3['duree'] - (v3['mecanique']['chrono'] + 2.5)) < 1e-6, f"variant format=escape: duration {v3['duree']} for a {v3['mecanique']['chrono']} s timer")
# 9. Galton: the bell curve, finale before the end, bins that do not overflow
from sp.formats import galton
r = RC.draw('galton', 2); r['mecanique']['intervalle'] = 52.0 / r['mecanique']['billes']   # accelerating flow: mean factor 1.1
e = galton.simulate(r, 5)
high = min(b[1] for b in e.frames[-1]['b'])
ok(e.meta['victoire_t'] is not None and e.meta['victoire_t'] < r['duree'] and high > e.meta['y_cases'],
   f"galton: finale at {e.meta['victoire_t'] and round(e.meta['victoire_t'], 1)} s, highest pile y={round(high)} below the top of the bins y={round(e.meta['y_cases'])}")
# 10. pendulums: final realignment, one distinct note per pendulum, ending locked on the line
from sp.formats import pendulums as pendulum_list
r = RC.draw('pendulums', 7); e = pendulum_list.simulate(r, 1); m = r['mecanique']
ok(e.meta['accord_final'] == m['n'] and e.meta['victoire_t'] >= 0.9 * e.duration and len(set(e.meta['notes'])) == m['n'], f"pendulums: {e.meta['accord_final']}/{m['n']} notes in the final chord")
ok(e.frames[-1]['s'] == (1.0,) * m['n'] and r['son']['declencheurs'] == [] and not r['son']['revelation'], "pendulums: ending locked on the line, format's own notes")
# 11. metronomes: late sync (short ending), at most 25 sounds per second, no melody
from sp.formats import metronomes
import numpy as np
r = RC.draw('metronomes', 9); e = metronomes.simulate(r, 9005)
mx = np.bincount(np.array([x.t for x in e.events if x.info.get('son')]).astype(int)).max()
ok(e.meta['frac_v'] is not None and 0.88 < e.meta['frac_v'] < 0.98 and mx <= 25, f"metronomes: IN SYNC at {e.meta['frac_v']:.0%}, at most {mx} sounds per second")
ok(r['son']['declencheurs'] == [] and r['son']['mode'] == 'metronome' and '#guessthesong' not in r['hashtags'], "metronomes: no melody")
# 12. dominoes: full chain, giant down in the last 10 %, notes lower and lower
from sp.formats import dominoes as domino_list
r = RC.draw('dominoes', 4); e = domino_list.simulate(r, 1); vt = e.meta['victoire_t']
notes = [x.info['note'] for x in e.events if x.type == 'note']
ok(vt is not None and 0.9 * e.duration <= vt <= e.duration - 1 and e.meta['tombes'] == r['mecanique']['N'] - 1, f"dominoes: full chain, giant down at {vt and round(vt, 1)} s")
ok(notes == sorted(notes, reverse=True) and RC.hook_is_free(r['texte']['accroche']), "dominoes: notes lower and lower, hook not blocked")
# 13. a fixed hook that copies a blocked hook
try:
    RC.draw('arena', 1, fixed={'texte.accroche': 'Each ball has only 4 seconds to escape'}); ok(False, "copied hook accepted")
except ValueError:
    ok(True, "copied hook refused")
# 14. duel: KO in the last moments, replayed identically, format's own sounds
from sp.formats import duel
r = RC.draw('duel', 22); sd = next(s for s in range(40) if duel.simulate(r, s).meta['victoire_t'])
e, e2 = duel.simulate(r, sd), duel.simulate(r, sd); vt = e.meta['victoire_t']
ok(vt >= 0.9 * e.duration and e.duration - vt <= 4 and e.frames[-1] == e2.frames[-1] and vt == e2.meta['victoire_t'], f"duel: KO at {vt:.1f} s of {e.duration} s, replayed identically")
ok(r['son']['declencheurs'] == [] and r['son']['mode'] == 'duel' and '#guessthesong' not in r['hashtags'], "duel: no melody, own sounds")
# 15. colour war: victory in the last 10 %, one colour at 100 %, format's own notes
from sp.formats import territory as territory_mod
r = RC.draw('territory', 3); e = territory_mod.simulate(r, 3001); vt = e.meta['victoire_t']
ok(vt is not None and 0.9 * e.duration <= vt <= e.duration - 1.8 and max(e.frames[-1]['s']) == 1.0, f"colour war: {territory_mod.teams(r['mecanique'])[e.meta['gagnant']][0]} takes the map at {vt and round(vt, 1)} s")
ok(r['son']['declencheurs'] == [] and '#guessthesong' not in r['hashtags'] and RC.hook_is_free(r['texte']['accroche']), "colour war: own notes, hook not blocked")
# 16. sand: full to the line in the last 10 %, no grain outside the container
from sp.formats import sand as sand_mod
r = RC.draw('sand', 3); e = sand_mod.simulate(r, 2); me = e.meta; vt = me['victoire_t']
ok(vt is not None and vt >= 0.9 * e.duration and me['hors'] == 0 and me['ecart_max'] <= 1 and me['vides'] <= 10,
   f"sand: full to the line at {vt} s of {e.duration} (outside {me['hors']}, empty {me['vides']}, gap {me['ecart_max']})")
ok(all(RC.hook_is_free(a) for a in sand_mod.hooks(r['mecanique'], None)), "sand: hooks not blocked")
# 17. two-line hook: balanced break, after the end of a sentence when possible
from sp import render as R
ok(R.rows_of('12 colors of sand. Will it fill to the line?', 900, 54) == ['12 colors of sand.', 'Will it fill to the line?'], "hook: no single word on the second line")
# 18. marble race: finish in the last 10 %, N-2 eliminations, distinct names, own notes
from sp.formats import race as race_data
r = RC.draw('race', 3); e = race_data.simulate(r, 1); vt = e.meta['victoire_t']; N = r['mecanique']['N']
ok(vt is not None and 0.9 * e.duration <= vt <= e.duration - 1.5 and len(e.meta['elims']) == N - 2, f"marble race: finish at {vt} s, {len(e.meta['elims'])} eliminations")
ok(len({n for n, _ in e.meta['billes']}) == N and RC.hook_is_free(r['texte']['accroche']) and r['son']['declencheurs'] == [], "marble race: distinct names, hook not blocked, own notes")
# 19. chaos: every pendulum breaks away before the rewind, energy conserved, exact return to the start
from sp.formats import chaos
r = RC.draw('chaos', 10); e = chaos.simulate(r, 10); M = e.meta
ok(M['t_tous'] is not None and M['t_tous'] < M['t_r'] and M['derive_energie'] < 1e-3, f"chaos: all broke away at {M['t_tous']:.1f} s (rewind at {M['t_r']:.1f} s), energy drift {M['derive_energie']:.0e}")
ok(M['victoire_t'] >= 0.9 * e.duration and abs(e.frames[-1]['a'][:, -1] - M['pose']).max() < 1e-6 and all(RC.hook_is_free(a) for a in chaos.hooks(r['mecanique'], None)), "chaos: exact return to the start, hooks not blocked")

# 20. neutral default draw: every shipped format can be drawn, none favoured
ok(set(RC.ACTIVE_FORMATS) == set(RC.FORMAT_WEIGHTS) and len(set(RC.FORMAT_WEIGHTS.values())) == 1 and len(RC.ACTIVE_FORMATS) == 12,
   f"default draw: {len(RC.ACTIVE_FORMATS)} formats, equal weights")
ok('mono' not in RC.COSMETICS['style.palette'], "default draw: no grey (mono) palette")
# 21. arena double/collision: a take whose ball count never multiplies is refused by the director
r = RC.draw('arena', 31, fixed={'mecanique.regle': 'collision'})
e = arena_mod.simulate(r, 5)
pic = max(f['en_jeu'] for f in e.frames)
sc = arena_mod.score(e, r)
ok(pic >= 0.5 * r['mecanique']['plafond'] or sc < arena_mod.THRESHOLD, f"arena collision: peak {pic} balls (cap {r['mecanique']['plafond']}), score {sc}")

# 22. the French format names of the original engine stay accepted (aliases), the canonical names are English
ok(RC.format_name('sable') == 'sand' and RC.module('pendules').NAME_LABEL == 'pendulums' and RC.draw('arene', 3)['format'] == 'arena'
   and all(RC.module(f).NAME_LABEL == f for f in RC.ACTIVE_FORMATS), "format names: English canonical names, French aliases accepted")
# 23. a recording saved before the English rename (module sp.enregistrement) still loads
import gzip, pickle
from sp.recording import Recording
_f = Path(tempfile.mkdtemp(prefix="sp-old-")) / "enregistrement.pkl.gz"
_b = pickle.dumps(Recording(60, 1.0, [{}], []), protocol=0).replace(b"sp.recording", b"sp.enregistrement")
_f.write_bytes(gzip.compress(_b))
ok(b"sp.enregistrement" in _b and Recording.load_saved(_f).fps == 60, "old recording (sp.enregistrement) loads")

# 24. a melody asked with --fix is always played: the drawn sound mode (harmony or combo 2 times out of 5) gives way
rs = [RC.draw('arena', 700 + g, fixed={'son.melodie': 'korobeiniki'}) for g in range(12)]
ok(all(r['son']['mode'] == 'melodie' and r['son']['melodie'] == 'korobeiniki' for r in rs), "fixed melody: melody mode on 12 draws")
ph = next(r for r in (RC.draw('galton', 900 + g) for g in range(60)) if r['son']['mode'] == 'harmonie')
v4 = RC.variant(ph, {'son.melodie': 'ode_joie'})
v5 = RC.variant(ph, {'format': 'arena', 'son.melodie': 'ode_joie'})
ok(v4['son']['mode'] == 'melodie' and v4['son']['melodie'] == 'ode_joie' and v5['son']['mode'] == 'melodie',
   "variant of a harmony video with a new melody: melody mode")
# 25. an unknown value of an enumerated axis is refused at once, with the valid values
try:
    RC.draw('arena', 1, fixed={'son.melodie': 'nimp'}); ok(False, "unknown melody accepted")
except ValueError as x:
    ok('ode_joie' in str(x), "unknown melody refused with the list of melodies")

# 26. compilation: plan keys in English or French, clip window ending 2 s after the finale read from check.json
#     (or controle.json for render folders made before 1.0.0), titles in English from old French recipes
from sp import compilation as CP
_cp = Path(tempfile.mkdtemp(prefix="sp-compile-"))
for name, chk, rec in (("en", {"outcome": {"victoire_t": 2.5}}, {"format": "pendulums", "texte": {"accroche": "18 pendulums"}}),
                       ("fr", {"issue": {"victoire_t": 2.0}}, {"format": "fusion", "mecanique": {"K": 10}, "texte": {"accroche": "Will it reach 1024?"}})):
    (_cp / name).mkdir()
    (_cp / name / ("check.json" if name == "en" else "controle.json")).write_text(json.dumps(chk))
    (_cp / name / ("recipe.json" if name == "en" else "recette.json")).write_text(json.dumps(rec))
pl = CP._in_english({"titre": "x", "fondu": 0.3, "segments": [{"accroche": "h", "duree": 3, "vedette": 0, "lignes": [{"texte": "t", "taille": 50, "couleur": [1, 2, 3, 255]}]}]})
ok(pl["crossfade"] == 0.3 and pl["segments"][0]["hook"] == "h" and pl["segments"][0]["duration"] == 3 and pl["segments"][0]["featured"] == 0
   and pl["segments"][0]["lines"][0] == {"text": "t", "size": 50, "colour": [1, 2, 3, 255]}, "compile plan: French keys accepted")
ok(CP._finale(_cp / "en") == 2.5 and CP._finale(_cp / "fr") == 2.0 and CP._window({}, 3.0, 6.0, 2.5) == 1.5
   and CP._window({}, 3.0, 6.0, None) == 3.0 and CP._window({"start": 0.5}, 3.0, 6.0, 2.5) == 0.5,
   "compile: window ends 2 s after the finale (check.json and controle.json)")
_d, _st, _cut = CP._clip_plan([{}, {}], [72.0, 62.0], [69.28, 58.02])            # whole videos side by side
_d1, _st1, _ = CP._clip_plan([{}], [62.0], [58.02])
_d2, _, _cut2 = CP._clip_plan([{}], [62.0], [58.02], asked=70)
ok(_d == 60.02 and _st == [11.26, 0.0] and abs((69.28 - _st[0]) - (58.02 - _st[1])) < 0.01 and not _cut
   and _d1 == 60.02 and _st1 == [0.0] and _d2 == 60.02 and _cut2,
   f"compile: default windows end 2 s after each finale, finales side by side land together ({_d} s from {_st})")
try:
    CP._loudnorm_json('{"input_i": "-inf", "input_tp": "-inf", "input_lra": "0.00", "input_thresh": "-70.00", "target_offset": "inf"}')
    ok(False, "silent clip: loudness correction attempted")
except ValueError:
    ok(True, "compile: a silent clip skips the loudness correction")
ok(CP.video_title(_cp / "en") == "Pendulum wave" and CP.video_title(_cp / "fr") == "Merge to 1024",
   f"compile: English titles ({CP.video_title(_cp / 'en')}, {CP.video_title(_cp / 'fr')})")
# 27. compilation layout: columns inside the frame and apart, titles fit their column without breaking a word
cols_ok = all(0 <= x and x + w <= 1920 and 0 <= y and y + h <= 1080 for n in (1, 2, 3) for x, y, w, h in CP._columns(n))
cols_ok &= all(a[0] + a[2] < b[0] for n in (2, 3) for a, b in zip(CP._columns(n), CP._columns(n)[1:]))
from PIL import Image as _Im, ImageDraw as _Dr
_d = _Dr.Draw(_Im.new("RGBA", (8, 8)))
fits = all(_d.textlength(l, font=f) <= 600 and set(l.split()) <= set(t.upper().split())
           for t in list(CP.TITLES.values()) + ["Merge to 2048"] for l, f in CP._fit(t.upper(), 76, "Black", 600, chars=12))
ok(cols_ok and fits, "compile layout: columns inside 1920x1080, titles fit without breaking a word")

# 28. compilation end to end on two synthetic 4-second clips, one of them 16:9 (about 15 s): solo, side by side and end card,
#     -14 LUFS, chapters, the intermediate files removed
import subprocess
for name in ("en", "fr"):                        # the second clip is 16:9: it must come out cropped to 9:16
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=s={'1080x1920' if name == 'en' else '1280x720'}:r=30:d=4", "-f", "lavfi",
                    "-i", f"sine=f={440 if name == 'en' else 660}:d=4:sample_rate=48000", "-shortest", "-c:v", "libx264",
                    "-preset", "ultrafast", "-c:a", "aac", str(_cp / name / "video.mp4")], check=True)
_layout = {"segments": [{"title": "Pendulum wave", "hook": "18 pendulums", "clips": [{"src": str(_cp / "en")}]},
                      {"title": "Side by side", "duration": 3, "clips": [str(_cp / "en"), str(_cp / "fr")]},
                      {"lines": CP.END_LINES, "chapter": "Thanks for watching!", "duration": 3, "clips": [{"src": str(_cp / "fr")}]}]}
_info = CP.build_from_plan(_layout, _cp / "out" / "c.mp4")
_wh = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                      str(_cp / "out" / "c.mp4")], capture_output=True, text=True).stdout.strip()
ok(_wh == "1920,1080" and abs(_info["duration_s"] - 9.0) < 0.2 and abs(_info["lufs"] + 14) <= 1 and _info["true_peak_dbfs"] <= -1
   and _info["chapters"] == ["0:00 Pendulum wave", "0:04 Side by side", "0:06 Thanks for watching!"]
   and _info["segments"][0]["clips"][0]["from_s"] == 0.0 and _info["segments"][1]["clips"][0]["from_s"] == 1.0
   and not list((_cp / "out").glob("c-segments*"))
   and (_cp / "out" / "c.chapters.txt").exists() and (_cp / "out" / "c.contact_sheet.jpg").exists(),
   f"compile: {_wh}, {_info['duration_s']} s, {_info['lufs']} LUFS, peak {_info['true_peak_dbfs']} dBTP, chapters {_info['chapters']}")

# 29. work folders and format weights from the environment
from sp import config as CFG
_old = {k: os.environ.get(k) for k in ("SP_RENDERS", "SP_SAMPLES", "SP_FORMAT_WEIGHTS")}
os.environ["SP_RENDERS"], os.environ["SP_SAMPLES"] = "/tmp/sp-test-renders", "/tmp/sp-test-bank"
ok(str(CFG.renders()) == "/tmp/sp-test-renders" and str(CFG.samples()) == "/tmp/sp-test-bank",
   f"SP_RENDERS and SP_SAMPLES move renders/ and the bank: {CFG.renders()}, {CFG.samples()}")
os.environ["SP_FORMAT_WEIGHTS"] = '{"pendulums": 0.34, "dominoes": 0.33, "arena": 0.33}'
_w = RC._weights()
_draws = __import__("random").Random(7).choices(RC.ACTIVE_FORMATS, [_w.get(f, 1.0) for f in RC.ACTIVE_FORMATS], k=1000)
ok(set(_draws) == {"pendulums", "dominoes", "arena"} and all(250 < _draws.count(f) < 420 for f in set(_draws)),
   f"SP_FORMAT_WEIGHTS: only the listed formats are drawn, about a third each ({ {f: _draws.count(f) for f in sorted(set(_draws))} })")
os.environ["SP_FORMAT_WEIGHTS"] = "not json"
ok(set(RC._weights().values()) == {1.0}, "SP_FORMAT_WEIGHTS: an unusable value falls back to equal weights")
for k, v in _old.items():
    os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

# 53. a segment can add an ffmpeg audio filter ("af") before the loudness measurement
from sp import compilation as _CP
_g = _CP._audio_graph({"af": "dynaudnorm=f=300:g=15:m=5"}, 1, 0)
ok("dynaudnorm=f=300:g=15:m=5" in _g and _g.endswith("[a0]") and "dynaudnorm" not in _CP._audio_graph({}, 1, 0),
   f"compile: a segment's \"af\" filter goes into the audio graph ({_g[:90]}...)")

# 28. compilation: a crossfade of 0 is a straight cut (the file is the sum of the segments), a real one still overlaps
import subprocess as _sp
_fd = Path(tempfile.mkdtemp(prefix="sp-fondu-"))
for _n, _f in (("a", 440), ("b", 660)):
    _sp.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=4", "-f", "lavfi", "-i",
             f"sine=f={_f}:d=4:sample_rate=48000", "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "pcm_s16le",
             "-ar", "48000", str(_fd / (_n + ".mp4"))], check=True)
_layout = lambda f: {"crossfade": f, "segments": [{"title": "One", "clips": [str(_fd / "a.mp4")]},
                                                {"title": "Two", "clips": [str(_fd / "b.mp4")]}]}
_i0 = CP.build_from_plan(_layout(0), _fd / "c0.mp4")
_i1 = CP.build_from_plan(_layout(1.0), _fd / "c1.mp4")
_s0 = sum(s["duration_s"] for s in _i0["segments"])
_s1 = sum(s["duration_s"] for s in _i1["segments"])
ok(abs(CP._probe(_fd / "c0.mp4")[0] - _s0) < 0.05 and abs(CP._probe(_fd / "c1.mp4")[0] - (_s1 - 1.0)) < 0.05
   and [c.split(" ", 1)[0] for c in _i0["chapters"]][:2] == ["0:00", _i0["chapters"][1].split(" ", 1)[0]],
   f"compile: crossfade 0 keeps all {_s0:.1f} s of the segments ({_i0['duration_s']} s in the file), crossfade 1 s loses one overlap")

# 29. arena: the launch pop sounds at t=0 on every rule (no silent start, ticket content#15)
bad = 0
for rule in ("double", "collision", "chrono", "fige"):
    for seed in (3, 17, 42):
        r = RC.draw('arena', seed * 7 + 1, fixed={'mecanique.regle': rule, 'duree': 30})
        e = arena_mod.simulate(r, seed * 13 + 5)
        trig = set(r['son'].get('declencheurs') or []) | {"apparition"}
        first = min((x.t for x in e.events if x.type in trig), default=99)
        bad += first > 0.4
ok(bad == 0, f"arena: first sound <= 0.4 s on every rule/seed ({bad} late)")

# 30. sand finale: the stopper starts under the hook text, never over the words (content#17)
bad = 0
for shape in ("bouteille", "fiole"):
    r = RC.draw('sand', 3, fixed={'mecanique.forme': shape})
    e = sand_mod.simulate(r, 2)
    vt = e.meta['victoire_t']
    png = str(Path(tempfile.mkdtemp(prefix="sp-bouchon-")) / "frame.png")
    R.frame_png(e, r, sand_mod, min(e.n_frames - 1, int((vt + 0.2) * e.fps)), png)
    a = np.asarray(_Im.open(png).convert("RGB")).astype(int)
    cork = np.array([200, 146, 90])          # stopper paint #c8925a
    bad += int((np.abs(a[:400, 300:780] - cork).max(axis=2) < 40).sum())
ok(bad == 0, f"sand: no stopper pixel over the hook band at the finale ({bad} pixels)")

# 31. mix: loudness held at target under a lowered limiter ceiling (content#14, dense pluck hits)
from sp import check as _check
r = RC.draw('arena', 5, fixed={'mecanique.regle': 'collision', 'duree': 20})
r['son']['instrument'] = 'pluck'
r['son']['plafond_db'] = -6.0
e = arena_mod.simulate(r, 9)
_wav = str(Path(tempfile.mkdtemp(prefix="sp-pluck-")) / "son.wav")
rep = mixdown.mix(e, r['son'], _wav)
ok(abs(rep['lufs'] - (-14.0)) <= 0.5, f"mix pluck: loudness {rep['lufs']} LUFS held near -14 under a lowered ceiling")
_wav_true = _check.loudness_of(_wav)[1]
ok(_wav_true is not None and _wav_true <= -1.0, f"mix pluck: WAV true peak {_wav_true} dBFS under -1")
# the AAC peak itself is guaranteed by the renderer's measured test-encode loop (cli.render_one), not a fixed ceiling

n_ok = sum(RESULTS)
print(f"\n{n_ok}/{len(RESULTS)} OK")
sys.exit(0 if n_ok == len(RESULTS) else 1)
