"""Check that an image's model libraries are exactly the versions in uv.lock.

A model trained in the Airflow image is loaded by the app image, so both must use the same
numerics and model-file libraries. Used by the release workflow before anything is published:

    python3 scripts/ci/check_image_libs.py IMAGE PYTHON_IN_IMAGE
"""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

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
PROBE = (
    "import json, importlib.metadata as m\n"
    "out = {}\n"
    f"for n in {LIBS!r}:\n"
    "    try: out[n] = m.version(n)\n"
    "    except m.PackageNotFoundError: out[n] = None\n"
    "print(json.dumps(out))"
)


def main(image: str, python: str) -> int:
    lock = tomllib.loads((Path(__file__).resolve().parents[2] / "uv.lock").read_text())
    locked = {p["name"]: p["version"] for p in lock["package"]}
    run = ["docker", "run", "--rm", "--entrypoint", python, image, "-c", PROBE]
    found = json.loads(subprocess.run(run, check=True, capture_output=True, text=True).stdout)
    bad = 0
    for name in LIBS:
        want, got = locked.get(name), found.get(name)
        same = want == got
        bad += not same
        print(f"{'ok ' if same else 'BAD'} {name:<13} lock {want!s:<12} image {got}")
    if bad:
        print(f"{image}: {bad} model libraries differ from uv.lock", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
