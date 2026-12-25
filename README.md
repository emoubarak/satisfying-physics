# satisfying-physics

![Two renders from this code: a pendulum wave and a number merge](docs/demo.gif)

The GIF above (no sound) shows five seconds of two recordings made with `./sim batch --format pendulums --seed 7 --seeds 12 --preview` and the same for `merge`.

**Make vertical "satisfying" physics videos with a sound on every hit, computed from code on your own machine: no generative AI, no per-video fee.**
For people who make short videos.

- Twelve formats, from escape rings to pendulum waves, rendered at 1080x1920, 60 fps, 62 to 72 s.
- A director plays each recipe on several seeds without rendering and keeps the best-scoring take.
- Every render is checked (duration, resolution, loudness, true peak, silence at the start, contact sheet).

## Install

```bash
git clone https://github.com/emoubarak/satisfying-physics.git && cd satisfying-physics
./installer.sh                                    # .venv with the exact versions of uv.lock
mkdir -p ~/.local/bin
ln -s "$PWD/satisfying-physics" ~/.local/bin/satisfying-physics
satisfying-physics install                        # writes config.toml; there is no service
satisfying-physics doctor
```

First run, without rendering the video (3 PNG frames and the sound, about 10 s on a 16-thread x86 desktop):

```
$ ./sim batch --format pendulums --n 1 --seed 7 --preview
2026-12-25-001: pendulums, 68 s, "15 pendulums let go at once. Watch the line come back", sound pentatonique/kalimba, palette neon
[2026-12-25-001] director: pendulums, 24 seeds per round
  round 1: 24 seeds in 1 s, best score 52.31 (seed 7012), top scores [52.31, 50.44, 49.45, 49.17, 48.63]
[2026-12-25-001] best take: seed 7012, score 52.31, finale at 66.1 s
[2026-12-25-001] sound: 946 sounds, -14.2 LUFS (5 s)
[2026-12-25-001] preview frames: ~/satisfying-physics/renders/2026-12-25-001/preview-00081.png, ...
[2026-12-25-001] preview sound: ~/satisfying-physics/renders/2026-12-25-001/audio.wav
```

### Requirements

- Linux (the only system it was run on), Python 3.12, [uv](https://github.com/astral-sh/uv) for the installer
- `ffmpeg` and `ffprobe` with libx264
- `libEGL.so.1`, which skia loads: present on a desktop; on a server or in a container install `libegl1` (Debian, Ubuntu) or `libglvnd-egl` (Fedora)
- `git`, only to download the optional recorded instruments

## Use

`satisfying-physics <verb>` does the same as `./sim <verb>`, and adds `install`, `uninstall`, `doctor`, `config`, `status`.

```bash
./sim formats                                  # list the formats, show the work folder
./sim batch --format pendulums --n 1 --seed 7  # draw, direct, render, check
./sim batch --format merge --seed 7 --preview  # 3 PNG frames and the sound instead of the video
./sim render <id>                              # render an already directed recipe
./sim variant <id> --axis sound.melody=ode_joie # then: ./sim direct <new id> && ./sim render <new id>
./sim compile <id1> <id2>                      # 16:9 compilation
./sim samples download                         # optional instruments, about 150 MB
```

Videos go to `~/satisfying-physics/renders/<id>/`: `recipe.json`, `recording.pkl.gz`, `audio.wav`, `video.mp4`, `cover.png`, `caption.txt`, `contact_sheet.jpg`, `check.json`.

## Features

- Twelve formats:

| Format | What happens |
|---|---|
| `escape` | a ball escapes a stack of rotating rings, each exit breaks a ring |
| `arena` | one ring with a gap and a rule that escalates |
| `merge` | numbered balls fall and merge up to 512, 1024 or 2048 |
| `pendulums` | 12 to 24 pendulums drift apart and line up again at the end |
| `metronomes` | 16 to 49 metronomes on a moving board drift into one beat (Kuramoto model) |
| `dominoes` | a chain of dominoes, each bigger than the last |
| `galton` | a Galton board whose balls build a bell curve |
| `race` | a marble race where the last marble is eliminated each round |
| `territory` | bouncing balls paint the cells of a map until one colour takes it |
| `duel` | two armed balls fight with health bars |
| `chaos` | 150 to 1000 double pendulums from almost the same start fan out, then rewind |
| `sand` | coloured sand (cellular automaton) fills a jar up to a line |

- Synthesized instruments, optional recorded instruments (VCSL, CC0), public domain or traditional melodies played note by note on the hits.
- A director that plays a recipe on several seeds without rendering, scores each take and keeps the best one, adjusting the mechanics when none passes.
- A check after each render (duration, resolution, loudness, true peak, silence at the start, contact sheet) written to `check.json`.
- Variants of a video with one or two settings changed, and 16:9 compilations of several videos.

## Configuration

`~/.config/satisfying-physics/config.toml` (`SATISFYING_PHYSICS_HOME` moves the folder, `SATISFYING_PHYSICS_CONFIG` names the file) holds `work_folder`, `renders`, `samples`, `hook_sources`, `stats_command`, `[format_weights]` and `[engine]`. `--workdir` and the variables below win over it.

| Variable | Effect | Default |
|---|---|---|
| `SP_HOME` (or `--workdir`) | work folder | `~/satisfying-physics` |
| `SP_RENDERS` | renders folder | `<work folder>/renders` |
| `SP_SAMPLES` | instrument bank | `<work folder>/samples/vcsl` |
| `SP_FORMAT_WEIGHTS` | JSON of format weights for the random draw | equal weights |

A recording is a pickle file: only load the ones you produced yourself.

### Recipe keys

These names are used by `recipe.json`, `--fix` and `--axis`:

| Key | Meaning |
|---|---|
| `duration` | length in seconds |
| `mechanics.*` | physics and rules of the format |
| `sound.mode`, `sound.melody` | sound mode, melody |
| `text.hook`, `text.style` | hook (title on screen) and its style |
| `style.pattern`, `style.trail`, `style.start_hue` | background pattern, trail length, starting hue |

Recipes, journals and command lines of version 1.0, with French keys (`mecanique.regle`, `son.melodie`, `duree`), are still accepted. Some values remain French names (`melodie`, `roi_montagne`): they are stored values.

### Compilation plan

`./sim compile --plan plan.json` builds each segment as written:

```json
{"segments": [
  {"title": "Pendulum wave", "hook": "18 pendulums", "clips": ["<id1>"]},
  {"title": "Side by side", "duration": 20, "clips": ["<id1>", "<id2>"]}
]}
```

A clip is a video id, a render folder or a video file; a segment holds one to three. Other keys: `crossfade`, `fps`, `lines`, `chapter`, `featured`, `background`, `audio` (`"mix"`), `af` (ffmpeg audio filter), and `start` on a clip.

## Journal of posted videos (optional)

```bash
./sim publish <id> https://example.com/post/123   # after you posted it yourself
./sim stats                                       # reads the numbers through your own collector
./sim analyze                                     # which settings did better; no verdict under 5 videos per value
```

The journal is `<work folder>/journal.tsv`. The tool reads no platform and posts nothing: `stats` runs the command in `SP_STATS_COMMAND` with the post URLs and expects one JSON object per line (`url`, `views`, `likes`, `comments`, `saves`, `shares`, `followers`).

`SP_HOOK_SOURCES` (files or globs, `:` separated, relative to the work folder) rebuilds `<work folder>/blocked-hooks.txt` before each command from your own lists, or from the `caption` column of TSV files.

## Tools

- `.venv/bin/python tools/ergonomics.py <video.mp4>`: motion, position of the action, colour and sound density measured on any video.
- `.venv/bin/python tools/reference.py <video.mp4>`: a sheet of frames, sound onsets and loudness of any video.
- `.venv/bin/python tools/listen_model.py <render folder> --model <model>`: asks an audio model what it hears. Optional, needs an `[engine]` of type `openai` that takes audio (`base_url`, `model`, `api_key_env`, optional `extra_body`), or `SP_LLM_URL` and `SP_LLM_KEY`; billed by your provider. There is no default endpoint.
- `.venv/bin/python tools/listen.py <render folder>`: checks on the final audio that each melody note is at its time and pitch.

## Scope

- Owns: simulating, directing, rendering and checking the videos, and a journal of what you posted.
- Does not: post videos, read any platform itself, or use generative AI to make them.

## Data sources

External pages checked 2026-12-24.

- Recipes, melodies, blocked hooks, renders and journal: local files.
- Recorded instruments (optional): `git clone` of [VCSL](https://github.com/sgossner/VCSL), CC0.
- Post statistics (optional): whatever your command returns. The platform's terms apply to how it collects them.
- Audio review (optional): the video's sound sent to the endpoint you configured (`[engine]` or `SP_LLM_URL`).

## Works with

- Works with the VCSL instruments if downloaded; without them, the synthesized instruments are used.
- Works with your own statistics command (`SP_STATS_COMMAND`) if set; without it, type the numbers into `journal.tsv`.
- Works with an audio model for `tools/listen_model.py` if `[engine]` or `SP_LLM_URL` is set; without it, that tool does not run.

## Tests

```bash
.venv/bin/python tests/selftest.py        # 54 checks on the engine
.venv/bin/python tests/selftest_compilation.py  # 5 checks on compilation edge cases
.venv/bin/python tests/test_recipe_keys.py     # English keys, files of 1.0
.venv/bin/python tests/test_cli.py             # common verbs, config, engine setting
.venv/bin/python tests/test_journal.py          # journal and hook sources
```

They need `ffmpeg` and no network. GitHub Actions runs the same commands (`.github/workflows/tests.yml`).

## Design choices and trade-offs

- **Simulate first, render later.** A take is a recording of states and timed events. The director can score many seeds cheaply, and the image and sound are built from the same data.
- **A custom 2D engine for balls and rings** (`sp/physics.py`), because the collision with a rotating gap has to be exact and each hit needs its precise time for the sound. Formats with stacking or friction use pymunk instead.
- **Skia on the CPU, raw frames piped to ffmpeg.** No GPU and no intermediate images, at the price of render time.
- **One module per format** (`sp/formats/`), each providing its design space, simulation, score, correction, drawing and hooks. The modules are large and share little.
- **Blocked hooks.** `data/blocked-hooks.txt` lists overused titles that the generator refuses; add yours in `<work folder>/blocked-hooks.txt`.

## Known limits

- Rendering is much slower than directing: a 68 s video took 104 s to render on a 16-thread x86 desktop (about 6 minutes of CPU time).
- The score of the director is a set of heuristics written per format; it does not predict how a video performs.
- A draw can fail: a take that starts with silence or misses its ending is rejected, and you run it again with another seed.
- Some stored values (sound modes, melody and pattern names) are French words.
- `tools/listen.py` compares pitches in a dense mix: on a `merge` take it confirmed the pitch of 22 melody notes out of 152 (90 attacks detected), so read its counts as a relative measure.
- On-screen text is in English only.
- TikTok safe zones are approximations hard coded for 1080x1920.
- The melodies were chosen as public domain or traditional; check the rules of your country and platform before publishing.

## License

The code is under the MIT licence (`LICENSE`). The TikTok Sans font in `assets/fonts` is under the SIL Open Font License 1.1 (`assets/fonts/OFL.txt`). The optional VCSL samples are CC0 and are not included.
