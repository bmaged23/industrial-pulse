"""Check that an image's model libraries are exactly the versions uv.lock picks for that image.

A model trained in the Airflow image is loaded by the app image, so both must use the same
numerics and model-file libraries. Used by the release workflow before anything is published:

    uv run --no-project --with packaging==26.4 python scripts/ci/check_image_libs.py IMAGE PYTHON

uv.lock can hold two versions of a library for different Pythons or systems (scipy for Python 3.11
and 3.12, PyTorch for macOS and Linux). The one that applies is chosen with the image's own
environment markers, so a library installed for the wrong Python also fails the check.
"""

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from packaging.markers import Marker

LIBS = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "lightgbm",
    "torch",
    "captum",
    "pyarrow",
    "joblib",
]

# Runs inside the image, whose Python may not have `packaging`: the marker environment is built
# the way packaging.markers.default_environment() builds it.
PROBE = (
    f"LIBS = {LIBS!r}\n"
    + """
import importlib.metadata as m, json, os, platform, sys
v = sys.implementation.version
iver = f"{v.major}.{v.minor}.{v.micro}"
if v.releaselevel != "final":
    iver += v.releaselevel[0] + str(v.serial)
env = {
    "implementation_name": sys.implementation.name,
    "implementation_version": iver,
    "os_name": os.name,
    "platform_machine": platform.machine(),
    "platform_release": platform.release(),
    "platform_system": platform.system(),
    "platform_version": platform.version(),
    "python_full_version": platform.python_version(),
    "platform_python_implementation": platform.python_implementation(),
    "python_version": ".".join(platform.python_version_tuple()[:2]),
    "sys_platform": sys.platform,
}
found = {}
for n in LIBS:
    try:
        found[n] = m.version(n)
    except m.PackageNotFoundError:
        found[n] = None
print(json.dumps({"env": env, "found": found}))
"""
)


def locked_for(packages: list[dict[str, Any]], name: str, env: dict[str, str]) -> set[str]:
    """Versions of `name` that uv.lock installs in an environment with these markers."""
    out = set()
    for p in packages:
        markers = p.get("resolution-markers")
        if p["name"] == name and (not markers or any(Marker(m).evaluate(env) for m in markers)):
            out.add(p["version"])
    return out


def main(image: str, python: str) -> int:
    lock = tomllib.loads((Path(__file__).resolve().parents[2] / "uv.lock").read_text())
    run = ["docker", "run", "--rm", "--entrypoint", python, image, "-c", PROBE]
    probe = json.loads(subprocess.run(run, check=True, capture_output=True, text=True).stdout)
    env, found = probe["env"], probe["found"]
    print(f"{image}: Python {env['python_full_version']} on {env['sys_platform']}")
    bad = 0
    for name in LIBS:
        want, got = locked_for(lock["package"], name, env), found[name]
        same = want == {got}  # exactly one locked version applies, and it is the one installed
        bad += not same
        shown = " or ".join(sorted(want)) or "-"
        print(f"{'ok ' if same else 'BAD'} {name:<13} lock {shown:<12} image {got}")
    if bad:
        print(f"{image}: {bad} model libraries differ from uv.lock", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
