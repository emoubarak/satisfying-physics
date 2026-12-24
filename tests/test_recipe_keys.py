"""English recipe keys, and recipes and recordings of version 1.0 still read."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sp import recipe as RC  # noqa: E402
from sp import recipe_keys as K  # noqa: E402
from sp.recording import Recording  # noqa: E402

OLD = json.loads((ROOT / "tests" / "fixtures" / "recipes-1.0.json").read_text(encoding="utf-8"))


class Keys(unittest.TestCase):
    def test_each_table_is_reversible(self):
        for name, table in {"top": K.TOP, **K.SECTIONS}.items():
            self.assertEqual(len(set(table.values())), len(table), name)
            self.assertFalse({new for old, new in table.items() if new != old} & set(table), name)

    def test_every_1_0_recipe_round_trips(self):
        for fmt, old in OLD.items():
            new = K.to_file(old)
            self.assertIn("mechanics", new, fmt)
            for french in ("mecanique", "son", "texte", "duree", "graine_recette", "legende"):
                self.assertNotIn(french, new, fmt)
            self.assertEqual(K.to_engine(new), old, fmt)
            self.assertEqual(K.to_engine(old), old, fmt)          # a 1.0 file passes through

    def test_saved_in_english_loaded_in_either(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = OLD["escape"]
            RC.save(old, tmp)
            self.assertIn("hook", json.loads((Path(tmp) / "recipe.json").read_text())["text"])
            self.assertEqual(RC.load_saved(tmp), old)
            (Path(tmp) / "recipe.json").unlink()
            (Path(tmp) / "recette.json").write_text(json.dumps(old))
            self.assertEqual(RC.load_saved(tmp), old)

    def test_both_spellings_on_the_command_line(self):
        french = RC.draw("arena", 7, fixed={"mecanique.regle": "collision", "duree": "65"})
        english = RC.draw("arena", 7, fixed={"mechanics.rule": "collision", "duration": "65"})
        self.assertEqual(french, english)
        self.assertEqual(english["mecanique"]["regle"], "collision")
        self.assertEqual(K.path_to_file("son.melodie"), "sound.melody")
        self.assertEqual(K.path_to_engine("sound.gains.casse"), "son.gains.casse")


class Recordings(unittest.TestCase):
    def test_a_1_0_recording_loads(self):
        rec = Recording.load_saved(ROOT / "tests" / "fixtures" / "recording-1.0.pkl.gz")
        self.assertEqual((type(rec).__name__, rec.fps, len(rec.frames), len(rec.events)), ("Recording", 60, 3, 5))
        self.assertGreater(rec.duration, 0)
        self.assertEqual(type(rec.events[0].body), int)


if __name__ == "__main__":
    unittest.main()
