"""Config loading, hashing, and schema-validated Parquet/JSON I/O helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from logpulse.common.schemas import validate_table

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(dataset_name: str) -> dict[str, Any]:
    default_cfg = yaml.safe_load((CONFIGS_DIR / "default.yaml").read_text(encoding="utf-8")) or {}
    ds_path = CONFIGS_DIR / f"{dataset_name}.yaml"
    ds_cfg = yaml.safe_load(ds_path.read_text(encoding="utf-8")) if ds_path.exists() else {}
    return deep_merge(default_cfg, ds_cfg or {})


def config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def records_to_table(records: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    """Build a strictly typed PyArrow Table from row dicts, casting dictionary/timestamp columns."""
    if not records:
        arrays = [pa.array([], type=f.type) for f in schema]
        return pa.Table.from_arrays(arrays, schema=schema)

    cols: dict[str, list[Any]] = {f.name: [] for f in schema}
    for r in records:
        for name, buf in cols.items():
            buf.append(r.get(name))

    arrays = []
    for field in schema:
        vals = cols[field.name]
        if pa.types.is_dictionary(field.type):
            arr = pa.array(vals, type=pa.string()).dictionary_encode()
            if arr.type != field.type:
                arr = arr.cast(field.type)
        else:
            arr = pa.array(vals, type=field.type)
        arrays.append(arr)
    table = pa.Table.from_arrays(arrays, schema=schema)
    validate_table(table, schema)
    return table


def write_parquet(table: pa.Table, path: Path, schema: pa.Schema, name: str = "table") -> None:
    validate_table(table, schema, name=name)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="snappy")


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
