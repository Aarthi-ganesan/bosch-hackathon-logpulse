"""LogPulse Phase 3 parsing & template mining entry point.

Usage:
  python parse_logs.py --dataset hdfs --sample-2k
  python parse_logs.py --all --sample-2k
  python parse_logs.py --dataset apache --full
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from logpulse.adapters.registry import ADAPTER_CLASSES, get_adapter
from logpulse.common.io import (
    INTERIM_DIR,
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
    LABELS_SCHEMA,
    STRUCTURED_LOGS_SCHEMA,
    TEMPLATES_SCHEMA,
)
from logpulse.parsing.template_miner import DatasetTemplateMiner

logger = get_logger("logpulse.parse_logs")


def _load_reference_template_count(config: dict[str, Any], sample_2k: bool) -> int | None:
    key = "reference_templates_2k" if sample_2k else "reference_templates_full"
    rel = config["paths"].get(key)
    if not rel:
        return None
    path = RAW_DIR / rel
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", errors="replace") as f:
        return max(0, sum(1 for _ in csv.reader(f)) - 1)


def _count_file_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def _dataset_assumptions(dataset_name: str, cfg: dict[str, Any], sample_2k: bool) -> list[str]:
    assumptions: list[str] = []
    if dataset_name == "hdfs":
        assumptions.append("2-digit year '08' interpreted as 2008; timezone-naive cluster local time.")
        ls = cfg["parsing"].get("learn_split") or {}
        if not sample_2k and ls.get("mode") == "first_n_lines":
            assumptions.append(
                f"Drain3 learns on first {ls.get('learn_max_lines')} lines only and matches remaining lines (unseen=-1)."
            )
    elif dataset_name == "apache":
        assumptions.append(
            "Headerless CGI stderr lines ('script not found or unable to stat') inherit nearest preceding parsed timestamp (timestamp_quality='inherited', parse_status='continuation') assuming file order ~ time order within ~7s jitter."
        )
    elif dataset_name == "linux":
        yr = cfg["parsing"].get("inferred_start_year", 2005)
        assumptions.append(
            f"Raw syslog lacks year; start year inferred as {yr} with automatic Dec->Jan rollover."
        )
        assumptions.append(
            "Chrooted `named` lines (with PID) log in UTC while host logs in US Eastern local time (EDT=-4h Apr 3-Oct 30 2005, EST=-5h otherwise); shifted to host local time with timestamp_quality='tz_adjusted'."
        )
    elif dataset_name == "openstack":
        assumptions.append(
            "File-based learning split used because abnormal file dates (2017-05-14) precede normal files (2017-05-16/17); Drain3 learns on normal files only (holding out tail 20% of normal2 in full mode) and matches abnormal without learning (unseen=-1)."
        )
        assumptions.append(
            "Source filename, logrecord date suffix, and absolute date are strictly excluded from downstream features to prevent label leakage."
        )
    return assumptions


def parse_dataset(
    dataset_name: str,
    sample_2k: bool = True,
    extract_params: bool = True,
    sim_th: float | None = None,
    linux_year: int | None = None,
    max_lines: int | None = None,
) -> dict[str, Any]:
    start_dt = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    cfg = load_config(dataset_name)
    if sim_th is not None:
        cfg["parsing"]["drain3"]["sim_th"] = float(sim_th)
    if linux_year is not None and dataset_name == "linux":
        cfg["parsing"]["inferred_start_year"] = int(linux_year)

    adapter = get_adapter(dataset_name, cfg)
    miner = DatasetTemplateMiner(dataset_name, cfg)

    if sample_2k:
        out_dir = INTERIM_DIR / dataset_name / "sample_2k"
    elif max_lines is not None:
        out_dir = INTERIM_DIR / dataset_name / f"slice_{max_lines}"
    else:
        out_dir = PROCESSED_DIR / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    structured_path = out_dir / "structured_logs.parquet"
    parts_dir = out_dir / "structured_logs_parts"
    templates_path = out_dir / "templates.parquet"
    labels_path = out_dir / "labels.parquet"
    report_path = out_dir / "parse_report.json"
    manifest_path = out_dir / "run_manifest.json"

    learn_split = cfg["parsing"].get("learn_split") or {}
    split_mode = learn_split.get("mode", "all")
    write_parts = bool(learn_split.get("write_parquet_parts", False)) and not sample_2k
    chunk_size = int(learn_split.get("chunk_rows", cfg["parsing"].get("chunk_size", 200_000)))

    # Precompute file-based holdout line cutoffs when applicable (OpenStack)
    match_only_names = {Path(p).name for p in learn_split.get("match_only_files", [])}
    holdout_name = Path(learn_split["holdout_file"]).name if learn_split.get("holdout_file") else None
    holdout_cutoff_line: int | None = None
    if split_mode == "file_based" and holdout_name and not sample_2k:
        holdout_path = RAW_DIR / learn_split["holdout_file"]
        if holdout_path.exists():
            n_lines = _count_file_lines(holdout_path)
            frac = float(learn_split.get("holdout_tail_fraction", 0.20))
            holdout_cutoff_line = int(n_lines * (1.0 - frac))

    learn_max_lines: int | None = None
    if split_mode == "first_n_lines" and not sample_2k:
        learn_max_lines = int(learn_split.get("learn_max_lines", 500_000))

    total_lines = 0
    lines_ok = 0
    lines_continuation = 0
    lines_failed = 0
    lines_learned = 0
    lines_matched_only = 0
    unseen_template_lines = 0
    failed_examples: list[dict[str, Any]] = []
    level_counts: Counter[str] = Counter()
    ts_quality_counts: Counter[str] = Counter()
    entity_lines = 0
    value_lines = 0

    writer: pq.ParquetWriter | None = None
    part_idx = 0
    chunk_rows: list[dict[str, Any]] = []
    if write_parts:
        parts_dir.mkdir(parents=True, exist_ok=True)
        for stale in parts_dir.glob("part_*.parquet"):
            stale.unlink()

    def flush_chunk(rows: list[dict[str, Any]], tmap: dict[int, str] | None = None) -> None:
        nonlocal writer, part_idx
        if not rows:
            return
        if tmap is not None:
            for r in rows:
                tid = r["template_id"]
                if tid >= 0 and tid in tmap:
                    r["template"] = tmap[tid]
        tbl = records_to_table(rows, STRUCTURED_LOGS_SCHEMA)
        if write_parts:
            part_path = parts_dir / f"part_{part_idx:04d}.parquet"
            write_parquet(tbl, part_path, STRUCTURED_LOGS_SCHEMA, name=f"{dataset_name}.part_{part_idx:04d}")
            part_idx += 1
        else:
            if writer is None:
                writer = pq.ParquetWriter(structured_path, STRUCTURED_LOGS_SCHEMA, compression="snappy")
            writer.write_table(tbl)

    try:
        for source_file, line_no, raw_line in adapter.read_raw(sample_2k=sample_2k):
            if max_lines is not None and total_lines >= max_lines:
                break
            total_lines += 1
            if total_lines % 1_000_000 == 0:
                logger.info(
                    "[%s] progress: %d lines (%.1fs, unseen=%d, parts=%d)",
                    dataset_name,
                    total_lines,
                    time.perf_counter() - t0,
                    unseen_template_lines,
                    part_idx,
                )
            row = adapter.parse_line(source_file, line_no, raw_line)
            ts_quality_counts[row["timestamp_quality"]] += 1

            status = row["parse_status"]
            if status in {"ok", "continuation"}:
                if status == "ok":
                    lines_ok += 1
                else:
                    lines_continuation += 1

                # Decide learn vs match-only
                is_match_only = False
                if split_mode == "file_based":
                    if source_file in match_only_names:
                        is_match_only = True
                    elif holdout_name and source_file == holdout_name and holdout_cutoff_line is not None and line_no > holdout_cutoff_line:
                        is_match_only = True
                elif split_mode == "first_n_lines" and learn_max_lines is not None and total_lines > learn_max_lines:
                    is_match_only = True

                if is_match_only:
                    lines_matched_only += 1
                    tid, tmpl, params = miner.match_message(
                        row["message"],
                        timestamp=row["timestamp"],
                        level_norm=row["level_norm"],
                        extract_params=extract_params,
                    )
                    if tid == -1:
                        unseen_template_lines += 1
                else:
                    lines_learned += 1
                    tid, tmpl, params = miner.mine_message(
                        row["message"],
                        timestamp=row["timestamp"],
                        level_norm=row["level_norm"],
                        extract_params=extract_params,
                    )

                row["template_id"] = tid
                row["template"] = tmpl
                row["parameters"] = params
                level_counts[row["level_norm"] or "NONE"] += 1
                if row["entity_id"] is not None:
                    entity_lines += 1
                if row["value"] is not None:
                    value_lines += 1
            else:
                lines_failed += 1
                row["template_id"] = -1
                if len(failed_examples) < 20:
                    failed_examples.append(
                        {"source_file": source_file, "line_no": line_no, "raw_line": raw_line[:300]}
                    )

            chunk_rows.append(row)
            if len(chunk_rows) >= chunk_size:
                flush_chunk(chunk_rows)
                chunk_rows = []

        tmap = miner.final_template_map()
        if chunk_rows:
            flush_chunk(chunk_rows, tmap=tmap)
            chunk_rows = []
    finally:
        if writer is not None:
            writer.close()

    # Write templates.parquet
    tmpl_rows = miner.build_template_records()
    tmpl_table = records_to_table(tmpl_rows, TEMPLATES_SCHEMA)
    write_parquet(tmpl_table, templates_path, TEMPLATES_SCHEMA, name=f"{dataset_name}.templates")

    # Write labels.parquet (strictly separate from features!)
    label_rows = adapter.label_loader()
    label_table = records_to_table(label_rows, LABELS_SCHEMA)
    write_parquet(label_table, labels_path, LABELS_SCHEMA, name=f"{dataset_name}.labels")

    lines_usable = lines_ok + lines_continuation
    top_20 = [
        {
            "rank": idx,
            "template_id": r["template_id"],
            "count": r["count_total"],
            "count_train": r["count_train"],
            "share": round(r["count_total"] / lines_usable, 5) if lines_usable else 0.0,
            "template": r["template"],
        }
        for idx, r in enumerate(tmpl_rows[:20], 1)
    ]

    ref_count = _load_reference_template_count(cfg, sample_2k=sample_2k)
    unseen_denom = lines_matched_only if lines_matched_only > 0 else lines_usable
    mode_label = "sample_2k" if sample_2k else (f"slice_{max_lines}" if max_lines is not None else "full")
    report = {
        "dataset_name": dataset_name,
        "mode": mode_label,
        "duration_s": round(time.perf_counter() - t0, 3),
        "output_dir": str(out_dir),
        "lines_total": total_lines,
        "lines_parsed": lines_ok,
        "lines_continuation": lines_continuation,
        "lines_failed": lines_failed,
        "parse_success_rate": round(lines_usable / total_lines, 6) if total_lines else 0.0,
        "strict_header_parse_rate": round(lines_ok / total_lines, 6) if total_lines else 0.0,
        "failed_examples": failed_examples,
        "timestamp_quality_counts": dict(ts_quality_counts.most_common()),
        "learn_split_mode": split_mode,
        "lines_learned": lines_learned,
        "lines_matched_only": lines_matched_only,
        "unseen_template_lines": unseen_template_lines,
        "unseen_template_pct": round(100.0 * unseen_template_lines / unseen_denom, 4) if unseen_denom else 0.0,
        "template_count": len(tmpl_rows),
        "reference_template_count": ref_count,
        "miner_name": miner.miner_name,
        "miner_version": miner.miner_version,
        "config_hash": miner.cfg_hash,
        "level_counts_norm": dict(level_counts.most_common()),
        "entity_coverage_fraction": round(entity_lines / lines_usable, 6) if lines_usable else 0.0,
        "numeric_value_coverage_fraction": round(value_lines / lines_usable, 6) if lines_usable else 0.0,
        "labels_loaded": len(label_rows),
        "assumptions": _dataset_assumptions(dataset_name, cfg, sample_2k=sample_2k),
        "top_20_templates": top_20,
    }
    write_json(report, report_path)

    # Write run_manifest.json for reproducibility
    input_paths = [p for p, _ in adapter.get_input_files(sample_2k=sample_2k)]
    lbl_rel = cfg["paths"].get("label_file")
    if lbl_rel:
        input_paths.append(RAW_DIR / lbl_rel)
    write_run_manifest(
        output_path=manifest_path,
        dataset_name=dataset_name,
        stage=f"parse_logs_{report['mode']}",
        config=cfg,
        input_files=input_paths,
        row_counts={
            "structured_logs": total_lines,
            "templates": len(tmpl_rows),
            "labels": len(label_rows),
        },
        start_time_utc=start_dt,
        extra={"parquet_parts_written": part_idx if write_parts else 0},
    )

    logger.info(
        "[%s | %s] total=%d (ok=%d, cont=%d, fail=%d) | rate=%.4f | templates=%d (ref=%s) | unseen=%d (%.3f%%) | %.2fs",
        dataset_name,
        report["mode"],
        total_lines,
        lines_ok,
        lines_continuation,
        lines_failed,
        report["parse_success_rate"],
        report["template_count"],
        ref_count,
        unseen_template_lines,
        report["unseen_template_pct"],
        report["duration_s"],
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Run LogPulse parser + Drain3 template miner.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", choices=sorted(ADAPTER_CLASSES))
    group.add_argument("--all", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sample-2k", action="store_true", default=True)
    mode.add_argument("--full", action="store_true")
    ap.add_argument("--no-params", action="store_true", help="Skip Drain3 parameter extraction for speed on huge files.")
    ap.add_argument("--sim-th", type=float, default=None, help="Override Drain3 similarity threshold.")
    ap.add_argument("--linux-year", type=int, default=None, help="Override inferred start year for Linux syslog.")
    ap.add_argument("--max-lines", type=int, default=None, help="Optional line cap for slice runs (writes to interim/<ds>/slice_<N>).")
    args = ap.parse_args()

    is_sample = not args.full
    targets = ["hdfs", "apache", "linux", "openstack"] if args.all else [args.dataset]
    for ds in targets:
        parse_dataset(
            ds,
            sample_2k=is_sample,
            extract_params=not args.no_params,
            sim_th=args.sim_th,
            linux_year=args.linux_year,
            max_lines=args.max_lines,
        )


if __name__ == "__main__":
    main()
