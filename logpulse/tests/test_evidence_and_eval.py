"""Phase 5 verification tests: schemas, zero-orphan referential integrity, and log_id traceability."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pyarrow.parquet as pq
import pytest

from logpulse.common.io import PROCESSED_DIR
from logpulse.common.schemas import (
    ANOMALY_RESULTS_SCHEMA,
    DETECTOR_SCORES_SCHEMA,
    EVIDENCE_RECORDS_SCHEMA,
    validate_table,
)

DATASETS = ["apache", "linux", "openstack", "hdfs"]


def _verify_log_ids_exist(ds_dir: Path, required_log_ids: set[str]) -> set[str]:
    """Return subset of required_log_ids NOT found in structured_logs (must be empty!)."""
    remaining = set(required_log_ids)
    if not remaining:
        return remaining
    parts_dir = ds_dir / "structured_logs_parts"
    paths = sorted(parts_dir.glob("part_*.parquet")) if parts_dir.exists() else [ds_dir / "structured_logs.parquet"]
    for p in paths:
        col = pq.read_table(p, columns=["log_id"]).column("log_id").to_pylist()
        remaining.difference_update(col)
        if not remaining:
            break
    return remaining


@pytest.mark.parametrize("ds", DATASETS)
def test_detection_and_evidence_schemas(ds: str) -> None:
    ds_dir = PROCESSED_DIR / ds
    det = pq.read_table(ds_dir / "detector_scores.parquet")
    anom = pq.read_table(ds_dir / "anomaly_results.parquet")
    ev = pq.read_table(ds_dir / "evidence_records.parquet")

    validate_table(det, DETECTOR_SCORES_SCHEMA, name=f"{ds}.detector_scores")
    validate_table(anom, ANOMALY_RESULTS_SCHEMA, name=f"{ds}.anomaly_results")
    validate_table(ev, EVIDENCE_RECORDS_SCHEMA, name=f"{ds}.evidence_records")
    assert det.num_rows > 0
    assert anom.num_rows > 0
    assert ev.num_rows > 0


@pytest.mark.parametrize("ds", DATASETS)
def test_zero_orphan_referential_integrity(ds: str) -> None:
    ds_dir = PROCESSED_DIR / ds
    ew_uids = set(pq.read_table(ds_dir / "event_windows.parquet", columns=["unit_id"]).column("unit_id").to_pylist())
    anom = pq.read_table(ds_dir / "anomaly_results.parquet", columns=["anomaly_id", "unit_id", "evidence_ids", "explanation"])
    ev = pq.read_table(ds_dir / "evidence_records.parquet", columns=["evidence_id", "anomaly_id", "log_id"])

    anom_ids = set(anom.column("anomaly_id").to_pylist())
    anom_uids = set(anom.column("unit_id").to_pylist())
    ev_ids = set(ev.column("evidence_id").to_pylist())
    ev_aids = set(ev.column("anomaly_id").to_pylist())
    ev_lids = set(ev.column("log_id").to_pylist())

    # 1. Every anomaly points to an existing unit_id
    assert anom_uids.issubset(ew_uids)

    # 2. Every evidence record points to an existing anomaly_id (no orphan evidence)
    assert ev_aids == anom_ids

    # 3. Every anomaly references >=1 evidence_id and all referenced evidence_ids exist
    for ev_list, expl in zip(anom.column("evidence_ids").to_pylist(), anom.column("explanation").to_pylist()):
        assert len(ev_list) >= 1
        assert all(eid in ev_ids for eid in ev_list)
        assert isinstance(expl, str) and len(expl) > 20

    # 4. Every evidence record log_id exists in structured_logs (0 missing logs!)
    missing_logs = _verify_log_ids_exist(ds_dir, ev_lids)
    assert missing_logs == set(), f"Orphan log_ids in {ds}: {list(missing_logs)[:5]}"


def test_day1_summary_and_eval_reports_exist() -> None:
    summary = json.loads((PROCESSED_DIR / "day1_summary.json").read_text(encoding="utf-8"))
    assert set(summary["datasets"].keys()) == set(DATASETS)
    for ds in DATASETS:
        rep = json.loads((PROCESSED_DIR / ds / "evaluation_report.json").read_text(encoding="utf-8"))
        assert rep["dataset_name"] == ds
        assert len(rep["documented_rules"]) >= 2
