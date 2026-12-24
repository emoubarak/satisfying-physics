"""The common verbs, config.toml and the engine setting of tools/listen_model.py. No render, no network."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "sp"), str(ROOT / "tools")]
import engine  # noqa: E402
import settings  # noqa: E402


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("XDG_", "SP_", "SATISFYING_"))}
        self.env["HOME"] = str(self.home)

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "satisfying-physics"), *args], capture_output=True,
                              text=True, env=self.env)

    def test_common_verbs(self):
        self.assertEqual(self.run_tool("install").returncode, 0)
        self.assertIn("name", json.loads(self.run_tool("doctor", "--json").stdout)[0])
        self.assertEqual(json.loads(self.run_tool("status", "--json").stdout)["units"], [])
        self.assertEqual(self.run_tool("uninstall").returncode, 0)

    def test_a_set_variable_wins_over_the_file(self):
        path = self.home / "config.toml"
        path.write_text('work_folder = "/w"\nrenders = "/r"\n[format_weights]\nduel = 1.0\n')
        os.environ["SATISFYING_PHYSICS_CONFIG"] = str(path)
        try:
            environ = {"SP_HOME": "/set"}
            settings.apply(environ)
        finally:
            del os.environ["SATISFYING_PHYSICS_CONFIG"]
        self.assertEqual(environ, {"SP_HOME": "/set", "SP_RENDERS": "/r", "SP_FORMAT_WEIGHTS": '{"duel": 1.0}'})


class Engine(unittest.TestCase):
    TABLE = {"type": "openai", "base_url": "http://127.0.0.1:1/v1/", "model": "m", "api_key_env": "K"}

    def test_no_default(self):
        with self.assertRaisesRegex(engine.EngineError, "no engine configured"):
            engine.resolve({}, "m", {})

    def test_command_engine_is_refused(self):
        with self.assertRaisesRegex(engine.EngineError, "sends audio"):
            engine.resolve({"type": "command", "command": ["x"]}, "m", {})

    def test_table_then_overrides(self):
        self.assertEqual(engine.resolve(self.TABLE, None, {"K": "s"}), ("http://127.0.0.1:1/v1/chat/completions", "m", "s"))
        env = {"SP_LLM_URL": "http://h/chat", "SP_LLM_KEY": "k"}
        self.assertEqual(engine.resolve({}, "other", env), ("http://h/chat", "other", "k"))

    def test_missing_key(self):
        with self.assertRaisesRegex(engine.EngineError, "K is not set"):
            engine.resolve(self.TABLE, None, {})


if __name__ == "__main__":
    unittest.main()
