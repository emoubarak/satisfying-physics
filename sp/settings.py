"""config.toml of satisfying-physics, turned into the variables the engine reads. --workdir and a variable already set
win. Standard library only: it runs before the engine computes its paths."""
from __future__ import annotations

import json
import os
import tomllib

KEYS = {"work_folder": "SP_HOME", "renders": "SP_RENDERS", "samples": "SP_SAMPLES",
        "format_weights": "SP_FORMAT_WEIGHTS", "hook_sources": "SP_HOOK_SOURCES", "stats_command": "SP_STATS_COMMAND"}


def config_path() -> str:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    home = os.environ.get("SATISFYING_PHYSICS_HOME") or os.path.join(base, "satisfying-physics")
    return os.environ.get("SATISFYING_PHYSICS_CONFIG") or os.path.join(os.path.expanduser(home), "config.toml")


def load() -> dict:
    try:
        with open(config_path(), "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SystemExit(f"satisfying-physics: cannot read {config_path()}: {error}") from error


def apply(environ=os.environ) -> None:
    cfg = load()
    for key, variable in KEYS.items():
        value = cfg.get(key)
        if value in (None, "", {}) or environ.get(variable):
            continue
        environ[variable] = json.dumps(value) if isinstance(value, dict) else str(value)
