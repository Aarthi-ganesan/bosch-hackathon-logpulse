"""Phase 2 & Pre-Flight contract tests: PyArrow schemas, adapters, TZ fix, continuation, manifest, and spec export."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pyarrow.parquet as pq
import pytest

from export_spec_view import SPEC_VIEW_COLUMNS, export_spec_view
from logpulse.adapters.registry import get_adapter
from logpulse.common.io import load_config, records_to_table, write_parquet
from logpulse.common.manifest import write_run_manifest
from logpulse.common.schemas import (
    ALL_SCHEMAS,
    STRUCTURED_LOGS_SCHEMA,
    VALID_PARSE_STATUS,
    VALID_TIMESTAMP_QUALITY,
    empty_table,
    validate_table,
)


@pytest.mark.parametrize("name,schema", list(ALL_SCHEMAS.items()))
def test_empty_table_validates(name: str, schema) -> None:
    tbl = empty_table(schema)
    assert tbl.num_rows == 0
    validate_table(tbl, schema, name=name)


def test_schema_vocabularies_include_preflight_values() -> None:
    assert {"tz_adjusted", "tz_suspect", "inherited"}.issubset(VALID_TIMESTAMP_QUALITY)
    assert "continuation" in VALID_PARSE_STATUS
    assert "ts_raw" in STRUCTURED_LOGS_SCHEMA.names
    assert not STRUCTURED_LOGS_SCHEMA.field("template_id").nullable


def test_adapters_parse_real_and_edge_lines() -> None:
    cases = [
        (
            "hdfs",
            "081109 203519 145 INFO dfs.DataNode$PacketResponder: Received block blk_-1608999687919862906 of size 91178 from /10.250.10.6",
            "ok",
            "081109 203519",
            "blk_-1608999687919862906",
            91178.0,
        ),
        (
            "hdfs",
            "081109 204524 19 INFO dfs.FSDataset: Deleting block blk_-8213344449220111733 file /mnt/hadoop/dfs/data/current/subdir39/blk_-8213344449220111733",
            "ok",
            "081109 204524",
            "blk_-8213344449220111733",
            None,
        ),
        (
            "apache",
            "[Thu Jun 09 07:11:21 2005] [error] [client 204.100.200.22] Directory index forbidden by rule: /var/www/html/",
            "ok",
            "Thu Jun 09 07:11:21 2005",
            "204.100.200.22",
            None,
        ),
        (
            "linux",
            "Sep 28 09:08:56 combo last message repeated 2 times",
            "ok",
            "Sep 28 09:08:56",
            None,
            None,
        ),
        (
            "openstack",
            'nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-38101a0b-2096-447d-96ea-a692162415ae 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] 10.11.10.1 "GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829',
            "ok",
            "2017-05-16 00:00:00.008",
            None,
            0.2477829,
        ),
        (
            "openstack",
            "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 03:19:45.356 2931 ERROR oslo_service.periodic_task",
            "ok",
            "2017-05-16 03:19:45.356",
            None,
            None,
        ),
    ]
    rows = []
    for i, (ds, raw, exp_status, exp_ts_raw, exp_ent, exp_val) in enumerate(cases, 1):
        adapter = get_adapter(ds, load_config(ds))
        row = adapter.parse_line(f"{ds}.log", i, raw)
        assert row["parse_status"] == exp_status
        assert row["raw_line"] == raw
        assert row["ts_raw"] == exp_ts_raw
        assert row["entity_id"] == exp_ent
        assert row["value"] == exp_val
        assert row["template_id"] == -1
        rows.append(row)

    tbl = records_to_table(rows, STRUCTURED_LOGS_SCHEMA)
    validate_table(tbl, STRUCTURED_LOGS_SCHEMA, name="sample_rows")
    assert tbl.num_rows == len(cases)


def test_apache_continuation_inherits_timestamp() -> None:
    adapter = get_adapter("apache", load_config("apache"))
    r1 = adapter.parse_line(
        "Apache.log", 1, "[Sat Jul 02 12:46:09 2005] [error] [client 63.119.14.138] Directory index forbidden"
    )
    r2 = adapter.parse_line("Apache.log", 2, "script not found or unable to stat")
    r3 = adapter.parse_line("Apache.log", 3, "totally unparseable garbage")

    assert r2["parse_status"] == "continuation"
    assert r2["timestamp_quality"] == "inherited"
    assert r2["timestamp"] == r1["timestamp"]
    assert r2["ts_raw"] is None
    assert r2["raw_line"] == "script not found or unable to stat"
    assert r3["parse_status"] == "failed"
    assert r3["timestamp"] is None

    tbl = records_to_table([r1, r2, r3], STRUCTURED_LOGS_SCHEMA)
    validate_table(tbl, STRUCTURED_LOGS_SCHEMA, name="apache_cont")


def test_linux_named_tz_adjustment_edt_and_est() -> None:
    adapter = get_adapter("linux", load_config("linux"))
    r_local = adapter.parse_line("Linux.log", 1, "Jun  9 06:07:13 combo named: named startup succeeded")
    r_edt = adapter.parse_line("Linux.log", 2, "Jun  9 10:07:13 combo named[2250]: starting BIND 9.2.3")
    r_est_ref = adapter.parse_line("Linux.log", 3, "Dec  9 09:43:13 combo kernel: test")
    r_est = adapter.parse_line("Linux.log", 4, "Dec  9 14:43:14 combo named[2250]: shutting down")

    assert r_local["timestamp_quality"] == "inferred_year"
    assert r_edt["timestamp_quality"] == "tz_adjusted"
    assert r_edt["timestamp"] == datetime(2005, 6, 9, 6, 7, 13)
    assert r_est_ref["timestamp_quality"] == "inferred_year"
    assert r_est["timestamp_quality"] == "tz_adjusted"
    assert r_est["timestamp"] == datetime(2005, 12, 9, 9, 43, 14)

    tbl = records_to_table([r_local, r_edt, r_est_ref, r_est], STRUCTURED_LOGS_SCHEMA)
    validate_table(tbl, STRUCTURED_LOGS_SCHEMA, name="linux_tz")


def test_export_spec_view_fallbacks_isolated(tmp_path: Path) -> None:
    adapter = get_adapter("linux", load_config("linux"))
    row = adapter.parse_line("Linux.log", 1, "Jun  9 06:06:20 combo kernel: Initializing CPU#0")
    assert row["level_norm"] is None
    assert row["entity_id"] is None

    in_path = tmp_path / "structured_logs.parquet"
    out_path = tmp_path / "parsed_linux.parquet"
    write_parquet(records_to_table([row], STRUCTURED_LOGS_SCHEMA), in_path, STRUCTURED_LOGS_SCHEMA)

    export_spec_view("linux", input_path=in_path, output_path=out_path)
    out_tbl = pq.read_table(out_path)
    assert out_tbl.schema.names == SPEC_VIEW_COLUMNS
    rec = out_tbl.to_pylist()[0]
    assert rec["level"] == "OTHER"
    assert rec["entity_id"] == "kernel"
    assert rec["ts_raw"] == "Jun  9 06:06:20"

    # Confirm main structured_logs.parquet still has NO fallbacks
    orig = pq.read_table(in_path).to_pylist()[0]
    assert orig["level_norm"] is None
    assert orig["entity_id"] is None


def test_run_manifest_writer(tmp_path: Path) -> None:
    dummy_in = tmp_path / "sample.log"
    dummy_in.write_text("line1\n", encoding="utf-8")
    manifest_p = tmp_path / "run_manifest.json"
    m = write_run_manifest(
        output_path=manifest_p,
        dataset_name="linux",
        stage="unit_test",
        config=load_config("linux"),
        input_files=[dummy_in],
        row_counts={"structured_logs": 1},
        start_time_utc=datetime.now(timezone.utc),
    )
    loaded = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert loaded["config_hash"] == m["config_hash"]
    assert len(loaded["input_files"]) == 1
    assert len(loaded["input_files"][0]["sha256"]) == 64
    assert loaded["row_counts"]["structured_logs"] == 1
