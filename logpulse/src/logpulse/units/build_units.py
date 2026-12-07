"""Phase 3b unit builder: builds labels.parquet, event_windows.parquet, and unit_template_counts.parquet.

Unit rules (frozen in Step 8):
  - HDFS: block session (entity); time-ordered by block first-seen; each block lives in ONE split.
  - OpenStack: instance session (entity) where instance ID exists, else 5min time window (window);
    file-based split (normal1 + first 80% normal2 -> train, tail 20% normal2 -> val, abnormal -> test).
  - Apache & Linux: 1h time window (window); strictly time-ordered 60/20/20 split.

Anti-leakage guarantees:
  - labels.parquet is written strictly separately and NEVER joined into event_windows or unit_template_counts.
  - is_baseline is True ONLY for training units (split == 'train').
  - n_new_templates is counted strictly against templates observed in training units only (plus template_id == -1).
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from logpulse.adapters.registry import ADAPTER_CLASSES, get_adapter
from logpulse.common.io import (
    PROCESSED_DIR,
    RAW_DIR,
    load_config,
    records_to_table,
    write_json,
    write_parquet,
)
from logpulse.common.logging import get_logger
from logpulse.common.manifest import write_run_manifest
from logpulse.common.schemas import (
    EVENT_WINDOWS_SCHEMA,
    LABELS_SCHEMA,
    UNIT_TEMPLATE_COUNTS_SCHEMA,
    validate_table,
)

logger = get_logger("logpulse.build_units")


def _parse_window_seconds(spec: str) -> int:
    s = spec.strip().lower()
    if s.endswith("min"):
        return int(s[:-3]) * 60
    if s.endswith("m"):
        return int(s[:-1]) * 60
    if s.endswith("h"):
        return int(s[:-1]) * 3600
    if s.endswith("s"):
        return int(s[:-1])
    raise ValueError(f"Unsupported window specification: {spec!r}")


def _floor_timestamp(ts: datetime, window_s: int) -> datetime:
    epoch_s = int((ts - datetime(1970, 1, 1)).total_seconds())
    floored = (epoch_s // window_s) * window_s
    return datetime(1970, 1, 1) + timedelta(seconds=floored)


class _UnitAcc:
    __slots__ = (
        "unit_id",
        "unit_type",
        "entity_id",
        "window_start",
        "window_end",
        "min_ts",
        "max_ts",
        "n_logs",
        "n_error",
        "n_warn",
        "val_sum",
        "val_cnt",
        "val_max",
        "first_log_id",
        "last_log_id",
        "first_key",
        "last_key",
        "svc_counts",
        "tmpl_counts",
        "first_source_file",
        "first_line_no",
    )

    def __init__(
        self,
        unit_id: str,
        unit_type: str,
        entity_id: str | None,
        window_start: datetime | None,
        window_end: datetime | None,
    ) -> None:
        self.unit_id = unit_id
        self.unit_type = unit_type
        self.entity_id = entity_id
        self.window_start = window_start
        self.window_end = window_end
        self.min_ts: datetime | None = None
        self.max_ts: datetime | None = None
        self.n_logs = 0
        self.n_error = 0
        self.n_warn = 0
        self.val_sum = 0.0
        self.val_cnt = 0
        self.val_max: float | None = None
        self.first_log_id = ""
        self.last_log_id = ""
        self.first_key: tuple[datetime, str] | None = None
        self.last_key: tuple[datetime, str] | None = None
        self.svc_counts: Counter[str] = Counter()
        self.tmpl_counts: Counter[int] = Counter()
        self.first_source_file: str = ""
        self.first_line_no: int = 0

    def add(
        self,
        log_id: str,
        ts: datetime | None,
        svc: str | None,
        level_norm: str | None,
        tid: int,
        val: float | None,
        source_file: str = "",
        line_no: int = 0,
    ) -> None:
        self.n_logs += 1
        if level_norm in ("ERROR", "CRITICAL"):
            self.n_error += 1
        elif level_norm == "WARN":
            self.n_warn += 1

        if svc:
            self.svc_counts[svc] += 1
        self.tmpl_counts[tid] += 1

        if val is not None:
            self.val_sum += val
            self.val_cnt += 1
            if self.val_max is None or val > self.val_max:
                self.val_max = val

        if ts is not None:
            if self.min_ts is None or ts < self.min_ts:
                self.min_ts = ts
            if self.max_ts is None or ts > self.max_ts:
                self.max_ts = ts
            key = (ts, log_id)
            if self.first_key is None or key < self.first_key:
                self.first_key = key
                self.first_log_id = log_id
                self.first_source_file = source_file
                self.first_line_no = line_no
            if self.last_key is None or key > self.last_key:
                self.last_key = key
                self.last_log_id = log_id
        else:
            if not self.first_log_id:
                self.first_log_id = log_id
                self.first_source_file = source_file
                self.first_line_no = line_no
            self.last_log_id = log_id


def _iter_structured_batches(ds_dir: Path, columns: list[str]):
    parts_dir = ds_dir / "structured_logs_parts"
    if parts_dir.exists():
        parts = sorted(parts_dir.glob("part_*.parquet"))
        for p in parts:
            yield pq.read_table(p, columns=columns)
    else:
        yield pq.read_table(ds_dir / "structured_logs.parquet", columns=columns)


def _assign_time_splits(
    units: list[_UnitAcc],
    train_frac: float,
    val_frac: float,
) -> dict[str, str]:
    """Order units strictly by (window_start or min_ts, first_log_id) and assign train/val/test."""
    ordered = sorted(
        units,
        key=lambda u: (u.window_start or u.min_ts or datetime.min, u.first_log_id),
    )
    n = len(ordered)
    n_train = int(n * train_frac)
    n_val = int(n * (train_frac + val_frac))
    splits: dict[str, str] = {}
    for idx, u in enumerate(ordered):
        if idx < n_train:
            splits[u.unit_id] = "train"
        elif idx < n_val:
            splits[u.unit_id] = "val"
        else:
            splits[u.unit_id] = "test"
    return splits


def _assign_openstack_splits(
    units: list[_UnitAcc],
    cfg: dict[str, Any],
) -> dict[str, str]:
    """File-based split matching Task 4: normal1 + first 80% normal2 -> train, tail 20% normal2 -> val, abnormal -> test."""
    ls = cfg["parsing"]["learn_split"]
    match_only_names = {Path(p).name for p in ls.get("match_only_files", [])}
    holdout_rel = ls.get("holdout_file")
    holdout_name = Path(holdout_rel).name if holdout_rel else None
    holdout_cutoff: int | None = None
    if holdout_rel:
        hp = RAW_DIR / holdout_rel
        with hp.open("rb") as f:
            n_lines = sum(1 for _ in f)
        frac = float(ls.get("holdout_tail_fraction", 0.20))
        holdout_cutoff = int(n_lines * (1.0 - frac))

    splits: dict[str, str] = {}
    for u in units:
        sf = u.first_source_file
        if sf in match_only_names:
            splits[u.unit_id] = "test"
        elif holdout_name and sf == holdout_name and holdout_cutoff is not None and u.first_line_no > holdout_cutoff:
            splits[u.unit_id] = "val"
        else:
            splits[u.unit_id] = "train"
    return splits


def _build_parquet_tables(
    dataset_name: str,
    units: list[_UnitAcc],
    splits: dict[str, str],
    has_original_severity: bool,
) -> tuple[pa.Table, pa.Table, set[int]]:
    # 1. Determine training template set strictly from split == 'train' units ONLY
    train_templates: set[int] = set()
    for u in units:
        if splits[u.unit_id] == "train":
            for tid in u.tmpl_counts:
                if tid >= 0:
                    train_templates.add(tid)

    # Order output deterministically by (window_start or min_ts, unit_id)
    ordered = sorted(
        units,
        key=lambda u: (u.window_start or u.min_ts or datetime.min, u.unit_id),
    )

    # Columnar buffers for event_windows
    c_unit_id: list[str] = []
    c_ds: list[str] = []
    c_utype: list[str] = []
    c_eid: list[str | None] = []
    c_svc: list[str | None] = []
    c_wstart: list[datetime | None] = []
    c_wend: list[datetime | None] = []
    c_nlogs: list[int] = []
    c_nerr: list[int] = []
    c_nwarn: list[int] = []
    c_erate: list[float | None] = []
    c_wrate: list[float | None] = []
    c_nuniq: list[int] = []
    c_nnew: list[int] = []
    c_dur: list[float | None] = []
    c_vmean: list[float | None] = []
    c_vmax: list[float | None] = []
    c_first: list[str] = []
    c_last: list[str] = []
    c_split: list[str] = []
    c_base: list[bool] = []

    # Columnar buffers for unit_template_counts
    tc_uid: list[str] = []
    tc_tid: list[int] = []
    tc_cnt: list[int] = []

    for u in ordered:
        sp = splits[u.unit_id]
        is_base = sp == "train"
        w_start = u.window_start if u.unit_type == "window" else u.min_ts
        w_end = u.window_end if u.unit_type == "window" else u.max_ts
        dur = (
            float((u.max_ts - u.min_ts).total_seconds())
            if (u.unit_type == "entity" and u.min_ts is not None and u.max_ts is not None)
            else (
                float((w_end - w_start).total_seconds())
                if (w_start is not None and w_end is not None)
                else None
            )
        )
        dom_svc = u.svc_counts.most_common(1)[0][0] if u.svc_counts else None
        n_uniq = len(u.tmpl_counts)
        n_new = sum(1 for tid in u.tmpl_counts if tid < 0 or tid not in train_templates)

        c_unit_id.append(u.unit_id)
        c_ds.append(dataset_name)
        c_utype.append(u.unit_type)
        c_eid.append(u.entity_id)
        c_svc.append(dom_svc)
        c_wstart.append(w_start)
        c_wend.append(w_end)
        c_nlogs.append(u.n_logs)
        c_nerr.append(u.n_error)
        c_nwarn.append(u.n_warn)
        if has_original_severity and u.n_logs > 0:
            c_erate.append(float(u.n_error / u.n_logs))
            c_wrate.append(float(u.n_warn / u.n_logs))
        else:
            c_erate.append(None)
            c_wrate.append(None)
        c_nuniq.append(n_uniq)
        c_nnew.append(n_new)
        c_dur.append(dur)
        c_vmean.append(float(u.val_sum / u.val_cnt) if u.val_cnt > 0 else None)
        c_vmax.append(float(u.val_max) if u.val_max is not None else None)
        c_first.append(u.first_log_id)
        c_last.append(u.last_log_id)
        c_split.append(sp)
        c_base.append(is_base)

        for tid, cnt in sorted(u.tmpl_counts.items()):
            tc_uid.append(u.unit_id)
            tc_tid.append(int(tid))
            tc_cnt.append(int(cnt))

    def _cat(vals: list[str], field: pa.Field) -> pa.Array:
        return pa.array(vals, type=pa.string()).dictionary_encode().cast(field.type)

    ew_arrays = [
        pa.array(c_unit_id, type=pa.string()),
        _cat(c_ds, EVENT_WINDOWS_SCHEMA.field("dataset_name")),
        _cat(c_utype, EVENT_WINDOWS_SCHEMA.field("unit_type")),
        pa.array(c_eid, type=pa.string()),
        pa.array(c_svc, type=pa.string()),
        pa.array(c_wstart, type=pa.timestamp("ms")),
        pa.array(c_wend, type=pa.timestamp("ms")),
        pa.array(c_nlogs, type=pa.int32()),
        pa.array(c_nerr, type=pa.int32()),
        pa.array(c_nwarn, type=pa.int32()),
        pa.array(c_erate, type=pa.float32()),
        pa.array(c_wrate, type=pa.float32()),
        pa.array(c_nuniq, type=pa.int32()),
        pa.array(c_nnew, type=pa.int32()),
        pa.array(c_dur, type=pa.float32()),
        pa.array(c_vmean, type=pa.float32()),
        pa.array(c_vmax, type=pa.float32()),
        pa.array(c_first, type=pa.string()),
        pa.array(c_last, type=pa.string()),
        _cat(c_split, EVENT_WINDOWS_SCHEMA.field("split")),
        pa.array(c_base, type=pa.bool_()),
    ]
    ew_table = pa.Table.from_arrays(ew_arrays, schema=EVENT_WINDOWS_SCHEMA)
    validate_table(ew_table, EVENT_WINDOWS_SCHEMA, name=f"{dataset_name}.event_windows")

    utc_arrays = [
        pa.array(tc_uid, type=pa.string()),
        pa.array(tc_tid, type=pa.int32()),
        pa.array(tc_cnt, type=pa.int32()),
    ]
    utc_table = pa.Table.from_arrays(utc_arrays, schema=UNIT_TEMPLATE_COUNTS_SCHEMA)
    validate_table(utc_table, UNIT_TEMPLATE_COUNTS_SCHEMA, name=f"{dataset_name}.unit_template_counts")

    return ew_table, utc_table, train_templates


def build_dataset_units(dataset_name: str, processed_root: Path = PROCESSED_DIR) -> dict[str, Any]:
    start_dt = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    cfg = load_config(dataset_name)
    ds_dir = processed_root / dataset_name
    units_cfg = cfg["units"]
    splits_cfg = cfg["splits"]
    train_frac = float(splits_cfg["train_fraction"])
    val_frac = float(splits_cfg["val_fraction"])

    primary_type = units_cfg["primary_unit_type"]
    fallback_type = units_cfg.get("fallback_unit_type")
    win_spec = units_cfg.get("window_size") or units_cfg.get("fallback_window_size") or "1h"
    win_s = _parse_window_seconds(win_spec)
    win_delta = timedelta(seconds=win_s)

    cols_needed = [
        "log_id",
        "source_file",
        "line_no",
        "timestamp",
        "service_or_component",
        "level_norm",
        "entity_ids_all",
        "template_id",
        "value",
    ]

    acc_map: dict[str, _UnitAcc] = {}
    observed_entities: set[str] = set()
    rows_seen = 0
    rows_skipped_no_ts = 0
    multi_entity_explosions = 0

    for batch_idx, tbl in enumerate(_iter_structured_batches(ds_dir, cols_needed), 1):
        c_log_id = tbl.column("log_id").to_pylist()
        c_sf = tbl.column("source_file").to_pylist()
        c_lno = tbl.column("line_no").to_pylist()
        c_ts = tbl.column("timestamp").to_pylist()
        c_svc = tbl.column("service_or_component").to_pylist()
        c_lvl = tbl.column("level_norm").to_pylist()
        c_eids = tbl.column("entity_ids_all").to_pylist()
        c_tid = tbl.column("template_id").to_pylist()
        c_val = tbl.column("value").to_pylist()

        for log_id, sf, lno, ts, svc, lvl, eids, tid, val in zip(
            c_log_id, c_sf, c_lno, c_ts, c_svc, c_lvl, c_eids, c_tid, c_val
        ):
            rows_seen += 1
            if primary_type == "entity":
                if eids:
                    if len(eids) > 1:
                        multi_entity_explosions += len(eids) - 1
                    for eid in eids:
                        observed_entities.add(eid)
                        uid = f"{dataset_name}:entity:{eid}"
                        acc = acc_map.get(uid)
                        if acc is None:
                            acc = _UnitAcc(uid, "entity", eid, None, None)
                            acc_map[uid] = acc
                        acc.add(log_id, ts, svc, lvl, tid, val, source_file=sf, line_no=lno)
                elif fallback_type == "time_window":
                    if ts is None:
                        rows_skipped_no_ts += 1
                        continue
                    ws = _floor_timestamp(ts, win_s)
                    uid = f"{dataset_name}:window:{ws.isoformat()}"
                    acc = acc_map.get(uid)
                    if acc is None:
                        acc = _UnitAcc(uid, "window", None, ws, ws + win_delta)
                        acc_map[uid] = acc
                    acc.add(log_id, ts, svc, lvl, tid, val, source_file=sf, line_no=lno)
            else:
                if ts is None:
                    rows_skipped_no_ts += 1
                    continue
                ws = _floor_timestamp(ts, win_s)
                uid = f"{dataset_name}:window:{ws.isoformat()}"
                acc = acc_map.get(uid)
                if acc is None:
                    acc = _UnitAcc(uid, "window", None, ws, ws + win_delta)
                    acc_map[uid] = acc
                acc.add(log_id, ts, svc, lvl, tid, val, source_file=sf, line_no=lno)

        if batch_idx % 10 == 0:
            logger.info(
                "[%s] processed %d parts (%d rows, %d units so far, %.1fs)",
                dataset_name,
                batch_idx,
                rows_seen,
                len(acc_map),
                time.perf_counter() - t0,
            )

    units_list = list(acc_map.values())
    if dataset_name == "openstack":
        splits = _assign_openstack_splits(units_list, cfg)
    else:
        splits = _assign_time_splits(units_list, train_frac=train_frac, val_frac=val_frac)

    has_orig_sev = dataset_name != "linux"
    ew_table, utc_table, train_templates = _build_parquet_tables(
        dataset_name=dataset_name,
        units=units_list,
        splits=splits,
        has_original_severity=has_orig_sev,
    )

    ew_path = ds_dir / "event_windows.parquet"
    utc_path = ds_dir / "unit_template_counts.parquet"
    write_parquet(ew_table, ew_path, EVENT_WINDOWS_SCHEMA, name=f"{dataset_name}.event_windows")
    write_parquet(utc_table, utc_path, UNIT_TEMPLATE_COUNTS_SCHEMA, name=f"{dataset_name}.unit_template_counts")

    # Build/refresh strictly separate labels.parquet
    adapter = get_adapter(dataset_name, cfg)
    if dataset_name == "openstack":
        label_rows = adapter.label_loader(all_instance_ids=observed_entities)
    else:
        label_rows = adapter.label_loader()
    labels_table = records_to_table(label_rows, LABELS_SCHEMA)
    labels_path = ds_dir / "labels.parquet"
    write_parquet(labels_table, labels_path, LABELS_SCHEMA, name=f"{dataset_name}.labels")

    split_counts = Counter(splits.values())
    utype_counts = Counter(u.unit_type for u in units_list)
    units_with_new_tmpl = sum(
        1 for u in units_list if any(tid < 0 or tid not in train_templates for tid in u.tmpl_counts)
    )
    label_summary = Counter((r["label_level"], r["label_confidence"], r["label"]) for r in label_rows)

    report = {
        "dataset_name": dataset_name,
        "duration_s": round(time.perf_counter() - t0, 3),
        "rows_consumed": rows_seen,
        "rows_skipped_no_ts": rows_skipped_no_ts,
        "multi_entity_explosions": multi_entity_explosions,
        "total_units": len(units_list),
        "unit_type_counts": dict(utype_counts),
        "split_counts": dict(split_counts),
        "baseline_units": split_counts.get("train", 0),
        "train_template_vocab_size": len(train_templates),
        "units_with_new_templates": units_with_new_tmpl,
        "unit_template_counts_rows": utc_table.num_rows,
        "labels_rows": len(label_rows),
        "labels_breakdown": {
            f"{lvl}:{conf}:label={val}": cnt for (lvl, conf, val), cnt in sorted(label_summary.items())
        },
        "window_size_used": win_spec if (primary_type == "time_window" or fallback_type == "time_window") else None,
        "split_strategy": (
            "file_based (normal1 + first 80% normal2 -> train, tail 20% normal2 -> val, abnormal -> test)"
            if dataset_name == "openstack"
            else "time_ordered_60_20_20 (entity-level first-seen for HDFS)"
        ),
    }
    write_json(report, ds_dir / "units_report.json")

    input_files: list[Path] = []
    parts_dir = ds_dir / "structured_logs_parts"
    if parts_dir.exists():
        input_files.append(ds_dir / "templates.parquet")
    else:
        input_files.append(ds_dir / "structured_logs.parquet")
    lbl_rel = cfg["paths"].get("label_file")
    if lbl_rel:
        input_files.append(RAW_DIR / lbl_rel)

    write_run_manifest(
        output_path=ds_dir / "units_manifest.json",
        dataset_name=dataset_name,
        stage="build_units",
        config=cfg,
        input_files=input_files,
        row_counts={
            "event_windows": ew_table.num_rows,
            "unit_template_counts": utc_table.num_rows,
            "labels": labels_table.num_rows,
        },
        start_time_utc=start_dt,
    )

    logger.info(
        "[%s] units=%d (%s) | splits=%s | utc_rows=%d | labels=%d | train_tmpls=%d | units_w_new_tmpl=%d | %.2fs",
        dataset_name,
        len(units_list),
        dict(utype_counts),
        dict(split_counts),
        utc_table.num_rows,
        len(label_rows),
        len(train_templates),
        units_with_new_tmpl,
        report["duration_s"],
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Build labels, event_windows, and unit_template_counts.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", choices=sorted(ADAPTER_CLASSES))
    group.add_argument("--all", action="store_true")
    args = ap.parse_args()

    targets = ["apache", "linux", "openstack", "hdfs"] if args.all else [args.dataset]
    for ds in targets:
        build_dataset_units(ds)


if __name__ == "__main__":
    main()
