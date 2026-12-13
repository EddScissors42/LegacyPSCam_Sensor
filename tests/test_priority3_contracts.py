"""
Contract & structural invariant tests for Priority 3:
  - config.json template parity with DEFAULT_CONFIG
  - CLI --mode choices parity (including phone_ctrl)
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class TestPriority3Contracts(unittest.TestCase):
    def test_config_json_template_matches_default_config_keys(self):
        from sensor.config_manager import DEFAULT_CONFIG

        template = json.loads((ROOT_DIR / "config.json").read_text(encoding="utf-8"))
        missing = [k for k in DEFAULT_CONFIG if k not in template]
        extra = [k for k in template if k not in DEFAULT_CONFIG]
        self.assertEqual(missing, [], f"config.json missing DEFAULT_CONFIG keys: {missing}")
        self.assertEqual(extra, [], f"config.json has unknown keys not in DEFAULT_CONFIG: {extra}")

    def test_cli_mode_choices_include_all_five_devices(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT_DIR / "main.py"), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for mode in ("pscam", "webcam", "phone_cam", "ds4", "phone_ctrl"):
            self.assertIn(mode, proc.stdout)


if __name__ == "__main__":
    unittest.main()
