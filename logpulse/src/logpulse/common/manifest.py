"""Reproducibility manifest writer (run_manifest.json) for LogPulse."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from logpulse.common.io import PROJECT_ROOT, config_hash, write_json

TRACKED_PACKAGES = [
    "pandas",
    "numpy",
    "scikit-learn",
    "scipy",
    "pyarrow",
    "drain3",
    "PyYAML",
    "pytest",
    "plotly",
    "streamlit",
]


def get_git_commit(repo_dir: Path = PROJECT_ROOT) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect_library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def write_run_manifest(
    output_path: Path,
    dataset_name: str,
    stage: str,
    config: dict[str, Any],
    input_files: list[Path],
    row_counts: dict[str, int],
    start_time_utc: datetime,
    end_time_utc: datetime | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    end_dt = end_time_utc or datetime.now(timezone.utc)
    manifest: dict[str, Any] = {
        "dataset_name": dataset_name,
        "stage": stage,
        "git_commit": get_git_commit(),
        "config_hash": config_hash(config),
        "random_seed": int(config.get("project", {}).get("random_seed", 42)),
        "start_time_utc": start_time_utc.isoformat(),
        "end_time_utc": end_dt.isoformat(),
        "duration_s": round((end_dt - start_time_utc).total_seconds(), 3),
        "library_versions": collect_library_versions(),
        "input_files": [
            {
                "name": p.name,
                "path": str(p),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in input_files
            if p.exists()
        ],
        "row_counts": row_counts,
    }
    if extra:
        manifest.update(extra)
    write_json(manifest, output_path)
    return manifest
