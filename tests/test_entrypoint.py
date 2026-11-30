"""Exercise CPU-side commands without an implicit repository PYTHONPATH."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class EntrypointTests(unittest.TestCase):
    def test_inference_and_entropy_help_from_outside_repository(self):
        with tempfile.TemporaryDirectory() as folder:
            for procedure in ("inference", "entropy"):
                with self.subTest(procedure=procedure):
                    env = dict(os.environ, PROCEDURE=procedure, PYTHONDONTWRITEBYTECODE="1")
                    env.pop("PYTHONPATH", None)
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "src/run.py"), "--help"],
                        cwd=folder, env=env, text=True, capture_output=True, timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("--model_name_or_path", result.stdout)


if __name__ == "__main__":
    unittest.main()
