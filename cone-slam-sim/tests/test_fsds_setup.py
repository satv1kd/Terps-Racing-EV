import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class FSDSSetupTest(unittest.TestCase):
    def test_entry_point_prefers_the_configured_client_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            configured = temporary / 'FSDS checkout' / 'python'
            installed = temporary / 'on-python-path'
            for directory, message in [
                (configured, 'Loaded the configured FSDS client'),
                (installed, 'Loaded the fallback FSDS client'),
            ]:
                package = directory / 'fsds'
                package.mkdir(parents=True)
                (package / '__init__.py').write_text(
                    f'class FSDSClient:\n    def __init__(self):\n        raise SystemExit({message!r})\n',
                    encoding='utf-8',
                )

            result = subprocess.run(
                [sys.executable, 'main.py'],
                cwd=Path(__file__).resolve().parents[1],
                env={**os.environ, 'FSDS_LIB_PATH': str(configured), 'PYTHONPATH': str(installed)},
                capture_output=True,
                text=True,
                timeout=10,
            )

        self.assertEqual(result.stderr.strip(), 'Loaded the configured FSDS client')
