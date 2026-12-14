"""The package version is the release version: the release workflow checks the tag against
pyproject.toml, and the API reports industrial_pulse.__version__, so the two must agree."""

import tomllib
from pathlib import Path

import industrial_pulse


def test_package_version_matches_pyproject() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    version = tomllib.loads(pyproject.read_text())["project"]["version"]
    assert industrial_pulse.__version__ == version
