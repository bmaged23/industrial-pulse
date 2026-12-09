"""Download, verify and safely extract the NASA C-MAPSS archive.

Source: NASA Prognostics Center of Excellence, "PCoE Turbofan Engine Degradation Simulation",
Zenodo record 15346912. The raw archive is never committed to git; `data/manifest.json` records
where it came from and its checksums.
"""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from industrial_pulse.utils.runinfo import file_hash, utc_now, write_json

ARCHIVE_NAME = "CMAPSSData.zip"
ARCHIVE_URL = "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1"
ALT_SOURCE_URL = "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/"
ARCHIVE_MD5 = "79a22f36e80606c69d0e9e4da5bb2b7a"
CITATION = (
    "A. Saxena, K. Goebel, D. Simon and N. Eklund, 'Damage Propagation Modeling for Aircraft "
    "Engine Run-to-Failure Simulation', Proc. 1st Int. Conf. on Prognostics and Health "
    "Management (PHM08), Denver CO, 2008. Data: NASA PCoE, Zenodo record 15346912."
)
EXPECTED_MEMBERS = tuple(
    f"{kind}_{subset}.txt"
    for subset in ("FD001", "FD002", "FD003", "FD004")
    for kind in ("train", "test", "RUL")
)


class DataAcquisitionError(RuntimeError):
    pass


def download(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "industrial-pulse-data-fetch"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise DataAcquisitionError(
            f"Download failed from {url}: {exc}. Download the archive manually from "
            f"{ALT_SOURCE_URL} and pass it with --archive."
        ) from exc
    tmp.replace(dest)
    return dest


def verify_archive(path: Path, expected_md5: str = ARCHIVE_MD5) -> dict[str, str | int]:
    if not path.is_file():
        raise DataAcquisitionError(f"Archive not found: {path}")
    md5 = file_hash(path, "md5")
    if md5 != expected_md5:
        raise DataAcquisitionError(
            f"MD5 mismatch for {path}: got {md5}, expected {expected_md5}. "
            "The file is corrupt or not the published archive."
        )
    return {"md5": md5, "sha256": file_hash(path, "sha256"), "bytes": path.stat().st_size}


def _safe_member_name(name: str) -> str:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        raise DataAcquisitionError(f"Unsafe path in archive (path traversal): {name!r}")
    return p.name


def safe_extract(
    archive: Path, out_dir: Path, members: tuple[str, ...] = EXPECTED_MEMBERS
) -> list[Path]:
    """Extract only the expected text files, rejecting any traversal paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(archive) as zf:
        by_name: dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            base = _safe_member_name(info.filename)
            if base:
                by_name[base] = info
        missing = [m for m in members if m not in by_name]
        if missing:
            raise DataAcquisitionError(f"Archive is missing expected files: {missing}")
        for name in members:
            target = out_dir / name
            with zf.open(by_name[name]) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            written.append(target)
    return written


def fetch(
    raw_dir: Path,
    manifest_path: Path,
    archive: Path | None = None,
    url: str = ARCHIVE_URL,
) -> dict:
    """Fetch (or accept a manually supplied) archive, verify, extract and write a manifest."""
    target = raw_dir / ARCHIVE_NAME
    source = url
    if archive is not None:
        archive = Path(archive)
        if archive.resolve() != target.resolve():
            raw_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archive, target)
        source = f"manual:{archive.name}"
    elif not target.exists():
        download(url, target)
    else:
        source = f"{url} (cached)"
    sums = verify_archive(target)
    extracted = safe_extract(target, raw_dir / "CMAPSSData")
    manifest = {
        "dataset": "NASA C-MAPSS (Turbofan Engine Degradation Simulation)",
        "archive": ARCHIVE_NAME,
        "source_url": source,
        "zenodo_record": "https://zenodo.org/records/15346912",
        "retrieved_at": utc_now(),
        "citation": CITATION,
        "terms_note": "Raw data is not redistributed in this repository.",
        **sums,
        "files": {p.name: file_hash(p) for p in extracted},
    }
    write_json(manifest_path, manifest)
    return manifest
