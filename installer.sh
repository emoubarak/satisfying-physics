#!/usr/bin/env bash
# Create .venv (Python 3.12, needs uv) with the generator's dependencies.
set -e
cd "$(dirname "$(readlink -f "$0")")"
uv venv --python 3.12 .venv -q
uv pip install --python .venv/bin/python -q -r requirements.txt   # exact versions, as in uv.lock
.venv/bin/python -c "import skia" 2>/dev/null || { .venv/bin/python -c "import skia" 2>&1 | tail -1
  echo "A system library is missing: libegl1 on Debian and Ubuntu, libglvnd-egl on Fedora. Install it and run this again."; exit 1; }
.venv/bin/python -c "import skia, numpy, scipy, soundfile, pyloudnorm, pymunk; print('ok')"
