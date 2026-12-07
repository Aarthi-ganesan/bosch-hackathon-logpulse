"""Frozen PyArrow data contracts for LogPulse (Section 5)."""

from __future__ import annotations

import pyarrow as pa

VALID_TIMESTAMP_QUALITY = frozenset(
    {"parsed", "inferred_year", "tz_adjusted", "tz_suspect", "inherited", "missing"}
)
VALID_PARSE_STATUS = frozenset({"ok", "partial", "continuation", "failed"})

CAT_TYPE = pa.dictionary(pa.int8(), pa.string())
TS_MS = pa.timestamp("ms")

STRUCTURED_LOGS_SCHEMA = pa.schema(
    [
        pa.field("log_id", pa.string(), nullable=False),
        pa.field("dataset_name", CAT_TYPE, nullable=False),
        pa.field("source_file", pa.string(), nullable=False),
        pa.field("line_no", pa.int64(), nullable=False),
        pa.field("raw_line", pa.string(), nullable=False),
        pa.field("ts_raw", pa.string(), nullable=True),
        pa.field("timestamp", TS_MS, nullable=True),
        pa.field("timestamp_quality", CAT_TYPE, nullable=False),
        pa.field("service_or_component", pa.string(), nullable=True),
        pa.field("host", pa.string(), nullable=True),
        pa.field("process_id", pa.int64(), nullable=True),
        pa.field("level_raw", pa.string(), nullable=True),
        pa.field("level_norm", CAT_TYPE, nullable=True),
        pa.field("severity_source", CAT_TYPE, nullable=False),
        pa.field("entity_id", pa.string(), nullable=True),
        pa.field("entity_type", CAT_TYPE, nullable=True),
        pa.field("entity_ids_all", pa.list_(pa.string()), nullable=False),
        pa.field("request_id", pa.string(), nullable=True),
        pa.field("message", pa.string(), nullable=False),
        pa.field("template_id", pa.int32(), nullable=False),
        pa.field("template", pa.string(), nullable=True),
        pa.field("parameters", pa.list_(pa.string()), nullable=False),
        pa.field("error_code", pa.string(), nullable=True),
        pa.field("resource", pa.string(), nullable=True),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("value_name", pa.string(), nullable=True),
        pa.field("parse_status", CAT_TYPE, nullable=False),
    ]
)

TEMPLATES_SCHEMA = pa.schema(
    [
        pa.field("dataset_name", CAT_TYPE, nullable=False),
        pa.field("template_id", pa.int32(), nullable=False),
        pa.field("template", pa.string(), nullable=False),
        pa.field("count_total", pa.int64(), nullable=False),
        pa.field("count_train", pa.int64(), nullable=False),
        pa.field("first_seen_ts", TS_MS, nullable=True),
        pa.field("last_seen_ts", TS_MS, nullable=True),
        pa.field("level_distribution", pa.string(), nullable=False),
        pa.field("miner_name", pa.string(), nullable=False),
        pa.field("miner_version", pa.string(), nullable=False),
        pa.field("config_hash", pa.string(), nullable=False),
    ]
)

LABELS_SCHEMA = pa.schema(
    [
        pa.field("dataset_name", CAT_TYPE, nullable=False),
        pa.field("label_level", CAT_TYPE, nullable=False),
        pa.field("unit_key", pa.string(), nullable=False),
        pa.field("label", pa.int8(), nullable=False),
        pa.field("label_source", pa.string(), nullable=False),
        pa.field("label_confidence", CAT_TYPE, nullable=False),
    ]
)

EVENT_WINDOWS_SCHEMA = pa.schema(
    [
        pa.field("unit_id", pa.string(), nullable=False),
        pa.field("dataset_name", CAT_TYPE, nullable=False),
        pa.field("unit_type", CAT_TYPE, nullable=False),
        pa.field("entity_id", pa.string(), nullable=True),
        pa.field("service_or_component", pa.string(), nullable=True),
        pa.field("window_start", TS_MS, nullable=True),
        pa.field("window_end", TS_MS, nullable=True),
        pa.field("n_logs", pa.int32(), nullable=False),
        pa.field("n_error", pa.int32(), nullable=False),
        pa.field("n_warn", pa.int32(), nullable=False),
        pa.field("error_rate", pa.float32(), nullable=True),
        pa.field("warn_rate", pa.float32(), nullable=True),
        pa.field("n_unique_templates", pa.int32(), nullable=False),
        pa.field("n_new_templates", pa.int32(), nullable=False),
        pa.field("duration_s", pa.float32(), nullable=True),
        pa.field("value_mean", pa.float32(), nullable=True),
        pa.field("value_max", pa.float32(), nullable=True),
        pa.field("first_log_id", pa.string(), nullable=False),
        pa.field("last_log_id", pa.string(), nullable=False),
        pa.field("split", CAT_TYPE, nullable=False),
        pa.field("is_baseline", pa.bool_(), nullable=False),
    ]
)

UNIT_TEMPLATE_COUNTS_SCHEMA = pa.schema(
    [
        pa.field("unit_id", pa.string(), nullable=False),
        pa.field("template_id", pa.int32(), nullable=False),
        pa.field("count", pa.int32(), nullable=False),
    ]
)

DETECTOR_SCORES_SCHEMA = pa.schema(
    [
        pa.field("unit_id", pa.string(), nullable=False),
        pa.field("detector_name", pa.string(), nullable=False),
        pa.field("detector_family", CAT_TYPE, nullable=False),
        pa.field("raw_score", pa.float64(), nullable=False),
        pa.field("calibrated_score", pa.float32(), nullable=False),
        pa.field("fired", pa.bool_(), nullable=False),
        pa.field("threshold_used", pa.float64(), nullable=True),
        pa.field("observed_value", pa.float64(), nullable=True),
        pa.field("baseline_value", pa.float64(), nullable=True),
        pa.field("model_version", pa.string(), nullable=False),
        pa.field("params_hash", pa.string(), nullable=False),
    ]
)

ANOMALY_RESULTS_SCHEMA = pa.schema(
    [
        pa.field("anomaly_id", pa.string(), nullable=False),
        pa.field("dataset_name", CAT_TYPE, nullable=False),
        pa.field("unit_id", pa.string(), nullable=False),
        pa.field("entity_id", pa.string(), nullable=True),
        pa.field("service_or_component", pa.string(), nullable=True),
        pa.field("timestamp", TS_MS, nullable=True),
        pa.field("time_window_start", TS_MS, nullable=True),
        pa.field("time_window_end", TS_MS, nullable=True),
        pa.field("anomaly_category", CAT_TYPE, nullable=False),
        pa.field("anomaly_score", pa.float32(), nullable=False),
        pa.field("risk_level", CAT_TYPE, nullable=False),
        pa.field("s_statistical", pa.float32(), nullable=True),
        pa.field("s_ml", pa.float32(), nullable=True),
        pa.field("s_pattern", pa.float32(), nullable=True),
        pa.field("s_rule", pa.float32(), nullable=True),
        pa.field("detection_methods", pa.list_(pa.string()), nullable=False),
        pa.field("rule_override", pa.bool_(), nullable=False),
        pa.field("explanation", pa.string(), nullable=False),
        pa.field("evidence_ids", pa.list_(pa.string()), nullable=False),
        pa.field("ground_truth", pa.int8(), nullable=True),
        pa.field("split", CAT_TYPE, nullable=False),
        pa.field("fusion_version", pa.string(), nullable=False),
    ]
)

EVIDENCE_RECORDS_SCHEMA = pa.schema(
    [
        pa.field("evidence_id", pa.string(), nullable=False),
        pa.field("anomaly_id", pa.string(), nullable=False),
        pa.field("log_id", pa.string(), nullable=False),
        pa.field("rank", pa.int16(), nullable=False),
        pa.field("timestamp", TS_MS, nullable=True),
        pa.field("message", pa.string(), nullable=False),
        pa.field("template_id", pa.int32(), nullable=True),
        pa.field("observed_value", pa.float64(), nullable=True),
        pa.field("baseline_value", pa.float64(), nullable=True),
        pa.field("deviation", pa.float64(), nullable=True),
        pa.field("detector_name", pa.string(), nullable=False),
        pa.field("reason", pa.string(), nullable=False),
    ]
)

ALL_SCHEMAS: dict[str, pa.Schema] = {
    "structured_logs": STRUCTURED_LOGS_SCHEMA,
    "templates": TEMPLATES_SCHEMA,
    "labels": LABELS_SCHEMA,
    "event_windows": EVENT_WINDOWS_SCHEMA,
    "unit_template_counts": UNIT_TEMPLATE_COUNTS_SCHEMA,
    "detector_scores": DETECTOR_SCORES_SCHEMA,
    "anomaly_results": ANOMALY_RESULTS_SCHEMA,
    "evidence_records": EVIDENCE_RECORDS_SCHEMA,
}


def empty_table(schema: pa.Schema) -> pa.Table:
    """Create a schema-valid empty PyArrow table."""
    arrays = [pa.array([], type=field.type) for field in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def validate_table(table: pa.Table, expected_schema: pa.Schema, name: str = "table") -> None:
    """Strictly validate column names, order, types, and non-null constraints."""
    if table.schema.names != expected_schema.names:
        raise ValueError(
            f"[{name}] column mismatch: got {table.schema.names}, expected {expected_schema.names}"
        )
    for field in expected_schema:
        col = table.column(field.name)
        actual_type = table.schema.field(field.name).type
        if actual_type != field.type:
            raise TypeError(
                f"[{name}.{field.name}] type mismatch: got {actual_type}, expected {field.type}"
            )
        if not field.nullable and col.null_count > 0:
            raise ValueError(
                f"[{name}.{field.name}] non-nullable field has {col.null_count} nulls"
            )
    if "timestamp_quality" in table.schema.names and table.num_rows > 0:
        vals = set(table.column("timestamp_quality").to_pylist()) - {None}
        bad = vals - VALID_TIMESTAMP_QUALITY
        if bad:
            raise ValueError(f"[{name}.timestamp_quality] invalid values: {sorted(bad)}")
    if "parse_status" in table.schema.names and table.num_rows > 0:
        vals = set(table.column("parse_status").to_pylist()) - {None}
        bad = vals - VALID_PARSE_STATUS
        if bad:
            raise ValueError(f"[{name}.parse_status] invalid values: {sorted(bad)}")
