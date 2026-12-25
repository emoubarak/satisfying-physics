---
name: satisfying-physics
description: Make vertical "satisfying" physics simulation videos (balls, merges, pendulums, dominoes, marble races and more) with a sound on every hit, computed locally. Use to draw, render, vary, compile or analyse such videos.
---

# satisfying-physics

- Is it set up: `satisfying-physics doctor --json`; `satisfying-physics config` shows the folders.
- Formats: `satisfying-physics formats`.
- Sand colours are their own axis, `mecanique.teintes` (`arcenciel`, `pastel`, `coucher`, `ocean`,
  `bonbon`), drawn at random if not fixed. `style.palette` colours the background and décor only, never
  the sand: "rainbow sand" means variant `--axis mecanique.teintes=arcenciel`, not `style.palette=arcenciel`.
- Judge before rendering: `satisfying-physics batch --format merge --seed 7 --preview` (3 frames and the sound).
- One video: `satisfying-physics batch --format pendulums`; a change of one setting: `variant <id> --axis K=V`,
  then `direct <new id>` and `render <new id>`. A full render takes minutes: say so first.
- 16:9 compilation: `satisfying-physics compile <id1> <id2>`.
- After the user posted it: `publish <id> <url>`, later `stats` and `analyze`. The tool never posts.

The same seed gives the same simulation: keep the recipe to remake a video.
