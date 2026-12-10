"""
Every ``sieve-*`` entry point answers ``--version`` with the package release number.

The Nextflow modules record this output in ``versions.yml``.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src import __version__


def _entry_points() -> dict:
    """Read the [project.scripts] table of pyproject.toml (tomllib needs Python 3.11)."""
    table = re.search(r'^\[project\.scripts\]\n(.*?)(?=^\[)', (ROOT / 'pyproject.toml').read_text(),
                      re.M | re.S).group(1)
    return dict(re.findall(r'^(sieve-[\w-]+)\s*=\s*"([^"]+)"', table, re.M))


ENTRY_POINTS = _entry_points()


@pytest.mark.parametrize('command, target', sorted(ENTRY_POINTS.items()))
def test_entry_point_reports_version(command, target):
    module = target.split(':')[0]
    result = subprocess.run(
        [sys.executable, '-c', f'import sys; sys.argv = [{command!r}, "--version"]; '
                               f'from {module} import main; main()'],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == __version__
