# Compilation edge cases: a crossfade of 0, balanced line breaks for a long word, ffmpeg encoding of a silent segment.
#   .venv/bin/python tests/selftest_compilation.py
# Three compilations of a few seconds (synthetic clips), no network.
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("SP_HOME", tempfile.mkdtemp(prefix="sp-fondu-tests-"))
from sp import compilation as CP
from sp.check import loudness_of

RESULTS = []


def ok(c, msg):
    RESULTS.append(bool(c))
    print(("OK   " if c else "FAIL ") + msg)


def clip(dst, w, h, freq, silent=False, d=4.0):
    """A synthetic clip with a real audio track (a tone, or silence when silent)."""
    audio = "anullsrc=r=48000:cl=stereo" if silent else f"sine=f={freq}:d={d}:sample_rate=48000"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r=30:d={d}",
                    "-f", "lavfi", "-i", audio, "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "pcm_s16le", "-ar", "48000", str(dst)], check=True)
    return dst


d = Path(tempfile.mkdtemp(prefix="sp-fondu-"))
clip(d / "a.mp4", 1080, 1920, 440)
clip(d / "b.mp4", 1280, 720, 660)
clip(d / "silent.mp4", 1080, 1920, 0, silent=True)
plan = lambda fade: {"crossfade": fade, "segments": [
    {"title": "First", "hook": "18 pendulums", "clips": [{"src": str(d / "a.mp4")}]},
    {"title": "Side by side", "duration": 3, "clips": [str(d / "a.mp4"), str(d / "b.mp4")]},
    {"lines": CP.END_LINES, "chapter": "Thanks for watching!", "duration": 3, "clips": [{"src": str(d / "b.mp4")}]}]}

# 1. "crossfade": 0 means no overlap: nothing is lost between the segments, and each chapter starts where it should.
info = CP.build_from_plan(plan(0), d / "out" / "c0.mp4")
lengths = [s["duration_s"] for s in info["segments"]]
total = sum(lengths)
starts = [s["start_s"] for s in info["segments"]]
cum, expected = 0.0, []
for length in lengths:
    expected.append(round(cum, 2))
    cum += length
probed = CP._probe(d / "out" / "c0.mp4")[0]
ok(abs(probed - total) < 0.15 and starts == expected and info["chapters"] == ["0:00 First", "0:04 Side by side", "0:07 Thanks for watching!"],
   f"crossfade 0: {total:.1f} s of segments kept ({info['duration_s']} s in the file), chapters {info['chapters']}")

# 2. a requested fade bigger than half the shortest segment still gives way, the plan keeps its segments intact
info2 = CP.build_from_plan(plan(1.5), d / "out" / "c1.mp4")
ok(abs(CP._probe(d / "out" / "c1.mp4")[0] - sum(s["duration_s"] for s in info2["segments"]) + 1.5 * 2) < 0.15,
   f"crossfade 1.5 s: the file is the sum of the segments minus one overlap per boundary ({info2['duration_s']} s)")

# 3. a segment whose sound is silence: encoded by ffmpeg without the loudness pass, still the asked length with audio
(d / "seg").mkdir(parents=True, exist_ok=True)
seg, before, _ = CP._segment({"clips": [{"src": str(d / "silent.mp4")}], "duration": 4}, 0, {}, d / "seg")
lufs, _ = loudness_of(seg)
has_audio = CP._probe(seg)[1]
ok(before is None and abs(CP._probe(seg)[0] - 4.0) < 0.1 and has_audio and lufs is not None,
   f"silent segment: loudness skipped ({before}), {CP._probe(seg)[0]:.2f} s encoded, audio track {has_audio}, {lufs} LUFS")

# 4. the plan of a silent compilation still masters to silence without crashing
info3 = CP.build_from_plan({"crossfade": 0, "segments": [{"title": "Silent", "duration": 4, "clips": [str(d / "silent.mp4")]}] * 3},
                         d / "out" / "c2.mp4")
ok(abs(info3["duration_s"] - 12.0) < 0.15 and CP._probe(d / "out" / "c2.mp4")[1],
   f"silent compilation: {info3['duration_s']} s, {len(info3['issues'])} loudness issue(s) reported, audio track kept")

# 5. _balanced: never more lines than a plain wrap, never a line past the width, never a word cut in two
import textwrap
bad = 0
for t in ("Counterintuitively fast", "The giant domino falls last in the tube",
          "12 colors of sand. Will it fill to the line?", "Every bounce steals cells from the other colour"):
    for w in (10, 12, 16, 22, 30):
        lines = CP._balanced(t, w)
        if " ".join(lines) != t or len(lines) > len(textwrap.wrap(t, w)) \
           or any(len(l) > w and max(len(x) for x in l.split()) <= w for l in lines):
            bad += 1
ok(bad == 0 and CP._balanced("Counterintuitively fast", 22) == ["Counterintuitively", "fast"],
   f"_balanced: {bad} bad cut(s) over 4 texts x 5 widths, (\"Counterintuitively fast\", 22) -> {CP._balanced('Counterintuitively fast', 22)}")

n_ok = sum(RESULTS)
print(f"\n{n_ok}/{len(RESULTS)} OK")
sys.exit(0 if n_ok == len(RESULTS) else 1)
