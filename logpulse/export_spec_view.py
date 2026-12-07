"""Export a simplified 9-column spec view from structured_logs.parquet.

Writes data/processed/parsed_<dataset>.parquet with ONLY these columns:
  dataset, line_id, ts_raw, timestamp, level, entity_id, message, template_id, template

Fallbacks applied ONLY in this export (never in main structured_logs.parquet):
  - level: level_norm with null -> "OTHER"
  - entity_id: real entity_id with null -> service_or_component

Usage:
  python export_spec_view.py --dataset hdfs
  python export_spec_view.py --dataset apache --input data/interim/apache/sample_2k/structured_logs.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from logpulse.common.io import PROCESSED_DIR

SPEC_VIEW_COLUMNS = [
    "dataset",
    "line_id",
    "ts_raw",
    "timestamp",
    "level",
    "entity_id",
    "message",
    "template_id",
    "template",
]

SPEC_VIEW_SCHEMA = pa.schema(
    [
        pa.field("dataset", pa.string(), nullable=False),
        pa.field("line_id", pa.string(), nullable=False),
        pa.field("ts_raw", pa.string(), nullable=True),
        pa.field("timestamp", pa.timestamp("ms"), nullable=True),
        pa.field("level", pa.string(), nullable=False),
        pa.field("entity_id", pa.string(), nullable=True),
        pa.field("message", pa.string(), nullable=False),
        pa.field("template_id", pa.int32(), nullable=False),
        pa.field("template", pa.string(), nullable=True),
    ]
)


def _read_structured_input(input_path: Path) -> pa.Table:
    if input_path.is_dir():
        parts = sorted(input_path.glob("*.parquet"))
        if not parts:
            raise FileNotFoundError(f"No parquet parts found in {input_path}")
        return pa.concat_tables([pq.read_table(p) for p in parts])
    return pq.read_table(input_path)


def export_spec_view(dataset_name: str, input_path: Path | None = None, output_path: Path | None = None) -> Path:
    if input_path is None:
        parts_dir = PROCESSED_DIR / dataset_name / "structured_logs_parts"
        single_file = PROCESSED_DIR / dataset_name / "structured_logs.parquet"
        input_path = parts_dir if parts_dir.exists() else single_file

    if output_path is None:
        output_path = PROCESSED_DIR / f"parsed_{dataset_name}.parquet"

    tbl = _read_structured_input(input_path)

    dataset_col = tbl.column("dataset_name").cast(pa.string())
    line_id_col = tbl.column("log_id").cast(pa.string())
    ts_raw_col = tbl.column("ts_raw").cast(pa.string())
    timestamp_col = tbl.column("timestamp").cast(pa.timestamp("ms"))

    # Export-only fallback 1: level = level_norm with null -> "OTHER"
    level_str = tbl.column("level_norm").cast(pa.string())
    level_col = pc.fill_null(level_str, "OTHER")

    # Export-only fallback 2: entity_id falls back to service_or_component
    ent_col = tbl.column("entity_id").cast(pa.string())
    svc_col = tbl.column("service_or_component").cast(pa.string())
    entity_out = pc.coalesce(ent_col, svc_col)

    message_col = tbl.column("message").cast(pa.string())
    template_id_col = tbl.column("template_id").cast(pa.int32())
    template_col = tbl.column("template").cast(pa.string())

    out_tbl = pa.Table.from_arrays(
        [
            dataset_col,
            line_id_col,
            ts_raw_col,
            timestamp_col,
            level_col,
            entity_out,
            message_col,
            template_id_col,
            template_col,
        ],
        schema=SPEC_VIEW_SCHEMA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_tbl, output_path, compression="snappy")
    return output_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export 9-column spec view from structured_logs.")
    ap.add_argument("--dataset", required=True, choices=["hdfs", "apache", "linux", "openstack"])
    ap.add_argument("--input", type=Path, default=None, help="Optional input parquet file or parts directory.")
    ap.add_argument("--output", type=Path, default=None, help="Optional output path (default: data/processed/parsed_<dataset>.parquet).")
    args = ap.parse_args()
    out = export_spec_view(args.dataset, input_path=args.input, output_path=args.output)
    print(f"Exported spec view -> {out}")


if __name__ == "__main__":
    main()
