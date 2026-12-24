#!/usr/bin/env bash
# Create .venv (Python 3.12, needs uv) with the generator's dependencies.
set -e
cd "$(dirname "$(readlink -f "$0")")"
uv venv --python 3.12 .venv -q
uv pip install --python .venv/bin/python -q -r requirements.txt   # exact versions, as in uv.lock
.venv/bin/python -c "import skia, numpy, scipy, soundfile, pyloudnorm, pymunk; print('ok')"
