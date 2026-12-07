"""Phase 3b verification tests: labels isolation, unit construction, splits, baseline flag, and referential integrity."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from logpulse.common.io import PROCESSED_DIR
from logpulse.common.schemas import (
    EVENT_WINDOWS_SCHEMA,
    LABELS_SCHEMA,
    UNIT_TEMPLATE_COUNTS_SCHEMA,
    validate_table,
)

DATASETS = ["apache", "linux", "openstack", "hdfs"]


@pytest.mark.parametrize("ds", DATASETS)
def test_processed_unit_schemas_and_no_label_leakage(ds: str) -> None:
    ds_dir = PROCESSED_DIR / ds
    ew = pq.read_table(ds_dir / "event_windows.parquet")
    utc = pq.read_table(ds_dir / "unit_template_counts.parquet")
    lbl = pq.read_table(ds_dir / "labels.parquet")

    validate_table(ew, EVENT_WINDOWS_SCHEMA, name=f"{ds}.event_windows")
    validate_table(utc, UNIT_TEMPLATE_COUNTS_SCHEMA, name=f"{ds}.unit_template_counts")
    validate_table(lbl, LABELS_SCHEMA, name=f"{ds}.labels")

    forbidden = {"label", "ground_truth", "anomaly_label", "source_file"}
    assert forbidden.isdisjoint(set(ew.schema.names))
    assert forbidden.isdisjoint(set(utc.schema.names))
    assert ew.num_rows > 0
    assert utc.num_rows > 0


@pytest.mark.parametrize("ds", DATASETS)
def test_baseline_flag_strictly_matches_train_split(ds: str) -> None:
    ew = pq.read_table(PROCESSED_DIR / ds / "event_windows.parquet", columns=["split", "is_baseline"])
    splits = ew.column("split").to_pylist()
    baselines = ew.column("is_baseline").to_pylist()
    assert all((sp == "train") == is_b for sp, is_b in zip(splits, baselines))
    assert any(baselines)
    assert not all(baselines)


@pytest.mark.parametrize("ds", ["apache", "linux", "hdfs"])
def test_strict_time_order_splits(ds: str) -> None:
    ew = pq.read_table(PROCESSED_DIR / ds / "event_windows.parquet", columns=["window_start", "split"])
    ws = ew.column("window_start").to_pylist()
    sp = ew.column("split").to_pylist()
    train_ts = [t for t, s in zip(ws, sp) if s == "train"]
    val_ts = [t for t, s in zip(ws, sp) if s == "val"]
    test_ts = [t for t, s in zip(ws, sp) if s == "test"]
    assert max(train_ts) <= min(val_ts)
    assert max(val_ts) <= min(test_ts)


@pytest.mark.parametrize("ds", DATASETS)
def test_referential_integrity_and_new_templates_rule(ds: str) -> None:
    ds_dir = PROCESSED_DIR / ds
    ew = pq.read_table(
        ds_dir / "event_windows.parquet",
        columns=["unit_id", "n_logs", "n_new_templates", "split", "is_baseline"],
    )
    utc = pq.read_table(ds_dir / "unit_template_counts.parquet")

    ew_uids = set(ew.column("unit_id").to_pylist())
    utc_uids = set(utc.column("unit_id").to_pylist())
    assert utc_uids == ew_uids

    # Sum of counts in unit_template_counts must equal sum of n_logs in event_windows
    assert pc.sum(utc.column("count")).as_py() == pc.sum(ew.column("n_logs")).as_py()

    # Every train unit without unseen (-1) templates must have n_new_templates == 0;
    # any train unit with n_new_templates > 0 must contain template_id == -1 (e.g. HDFS after 500k learn cutoff).
    unseen_uids = set(
        utc.filter(pc.equal(utc.column("template_id"), -1)).column("unit_id").to_pylist()
    )
    uids = ew.column("unit_id").to_pylist()
    splits = ew.column("split").to_pylist()
    n_new = ew.column("n_new_templates").to_pylist()
    for uid, s, nn in zip(uids, splits, n_new):
        if s == "train":
            if uid in unseen_uids:
                assert nn == 1
            else:
                assert nn == 0


def test_hdfs_blocks_unique_and_100pct_labelled() -> None:
    ds_dir = PROCESSED_DIR / "hdfs"
    ew = pq.read_table(ds_dir / "event_windows.parquet", columns=["unit_type", "entity_id", "split"])
    lbl = pq.read_table(ds_dir / "labels.parquet")

    assert set(ew.column("unit_type").to_pylist()) == {"entity"}
    eids = ew.column("entity_id").to_pylist()
    assert len(eids) == len(set(eids)) == 575_061

    lbl_keys = set(lbl.column("unit_key").to_pylist())
    assert lbl_keys == set(eids)


def test_openstack_units_and_file_plus_entity_labels() -> None:
    ds_dir = PROCESSED_DIR / "openstack"
    ew = pq.read_table(ds_dir / "event_windows.parquet", columns=["unit_type", "entity_id", "split"])
    lbl = pq.read_table(ds_dir / "labels.parquet").to_pylist()

    utypes = set(ew.column("unit_type").to_pylist())
    assert utypes == {"entity", "window"}

    ent_rows = [(e, s) for ut, e, s in zip(ew.column("unit_type").to_pylist(), ew.column("entity_id").to_pylist(), ew.column("split").to_pylist()) if ut == "entity"]
    eids = [e for e, _ in ent_rows]
    assert len(eids) == len(set(eids)) == 2069
    eid_to_split = dict(ent_rows)

    file_lbls = [r for r in lbl if r["label_level"] == "file"]
    ent_lbls = [r for r in lbl if r["label_level"] == "entity"]
    assert len(file_lbls) == 3
    assert {r["unit_key"]: r["label"] for r in file_lbls} == {
        "openstack_normal1.log": 0,
        "openstack_normal2.log": 0,
        "openstack_abnormal.log": 1,
    }
    anom_ent = [r["unit_key"] for r in ent_lbls if r["label"] == 1]
    assert len(anom_ent) == 4
    # All 4 injected anomalous instances must reside strictly in the test split (abnormal file)
    assert all(eid_to_split[u] == "test" for u in anom_ent)
