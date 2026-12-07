"""Phase 1 Dataset Intelligence profiler for LogPulse (DAHAD).

Streams all raw log files per dataset (HDFS_v1, Apache, Linux, OpenStack),
verifies line formats, timestamps, time-order monotonicity, severity levels,
entity coverage, labels, numeric fields, masked template estimates, and
malformed lines, and writes data/processed/<dataset>/dataset_profile.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(r"e:\Bosch\logpulse")
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}

# Reusable fast masking regex for rough template cardinality estimation
RE_MASK_HEX = re.compile(r"0x[0-9a-fA-F]+")
RE_MASK_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
RE_MASK_BLK = re.compile(r"blk_-?\d+")
RE_MASK_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
RE_MASK_PATH = re.compile(r"(?<!\w)/(?:[^\s,;:\)\]]+)")
RE_MASK_NUM = re.compile(r"\b-?\d+(?:\.\d+)?\b")


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mask_for_template_estimate(msg: str) -> str:
    s = RE_MASK_BLK.sub("<BLK>", msg)
    s = RE_MASK_UUID.sub("<UUID>", s)
    s = RE_MASK_IP.sub("<IP>", s)
    s = RE_MASK_PATH.sub("<PATH>", s)
    s = RE_MASK_HEX.sub("<HEX>", s)
    s = RE_MASK_NUM.sub("<NUM>", s)
    return s


def update_num_stat(stat: dict[str, Any], val: float, example: str | None = None) -> None:
    stat["count"] += 1
    if stat["min"] is None or val < stat["min"]:
        stat["min"] = val
    if stat["max"] is None or val > stat["max"]:
        stat["max"] = val
    stat["sum"] += val
    if stat["example"] is None and example is not None:
        stat["example"] = example


def finalize_num_stat(stat: dict[str, Any], total_lines: int) -> dict[str, Any]:
    cnt = stat["count"]
    return {
        "name": stat["name"],
        "unit": stat["unit"],
        "count": cnt,
        "coverage_fraction": round(cnt / total_lines, 6) if total_lines else 0.0,
        "min": round(stat["min"], 6) if stat["min"] is not None else None,
        "mean": round(stat["sum"] / cnt, 6) if cnt else None,
        "max": round(stat["max"], 6) if stat["max"] is not None else None,
        "example": stat["example"],
    }


def make_num_stat(name: str, unit: str) -> dict[str, Any]:
    return {"name": name, "unit": unit, "count": 0, "min": None, "max": None, "sum": 0.0, "example": None}


def parse_hdfs_ts_str(ts_key: str) -> datetime:
    # ts_key is yyMMddHHmmss
    return datetime(
        2000 + int(ts_key[0:2]),
        int(ts_key[2:4]),
        int(ts_key[4:6]),
        int(ts_key[6:8]),
        int(ts_key[8:10]),
        int(ts_key[10:12]),
    )


def profile_hdfs() -> dict[str, Any]:
    t0 = time.perf_counter()
    log_path = RAW_ROOT / "hdfs" / "HDFS_v1" / "HDFS.log"
    label_path = RAW_ROOT / "hdfs" / "HDFS_v1" / "preprocessed" / "anomaly_label.csv"
    sample_2k_path = RAW_ROOT / "hdfs" / "HDFS_2k" / "HDFS_2k.log"

    line_regex_str = r"^(?P<date>\d{6}) (?P<time>\d{6}) (?P<pid>\d+) (?P<level>[A-Z]+) (?P<component>[^:]+): (?P<content>.*)$"
    line_re = re.compile(line_regex_str)
    blk_re = re.compile(r"blk_-?\d+")
    size_re = re.compile(r"\bsize (\d+)\b")

    total_lines = 0
    parsed_lines = 0
    failed_lines = 0
    malformed: list[dict[str, Any]] = []

    levels: Counter[str] = Counter()
    components: Counter[str] = Counter()
    blocks_seen: set[str] = set()
    lines_with_blk = 0
    multi_blk_lines = 0
    max_blks_per_line = 0
    multi_blk_examples: list[dict[str, Any]] = []

    size_stat = make_num_stat("block_size_bytes", "bytes")

    min_ts_key: str | None = None
    max_ts_key: str | None = None
    prev_ts_key: str | None = None
    out_of_order_count = 0
    max_backward_jump_s = 0.0
    minute_counts: Counter[str] = Counter()

    # For speed on 11.2M lines, sample template masking on every line up to 500k + every 20th line after,
    # OR track exact unique templates by checking HDFS's small template space (~30-60 templates).
    # Actually HDFS has very few templates; fast string normalization on first 200k + strided sample is super fast,
    # and let's do exact on 100% of lines using a fast split/regex only if cheap—actually let's benchmark:
    # We can run exact masking on first 100k + every 10th line (~1.2M lines) and note it transparently,
    # OR run on a quick subset? Even better: HDFS has ~30 templates so caching component+first-3-words or
    # masking on every 10th line (~1.1M lines) takes ~2s! Let's mask every 10th line + first 50k lines.
    masked_templates: set[str] = set()
    template_sample_lines = 0

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, 1):
            total_lines += 1
            line = raw.rstrip("\r\n")
            m = line_re.match(line)
            if not m:
                failed_lines += 1
                if len(malformed) < 20:
                    malformed.append({"file": log_path.name, "line_no": line_no, "raw_line": line[:300]})
                continue
            parsed_lines += 1
            d_str = m.group(1)
            t_str = m.group(2)
            lvl = m.group(4)
            comp = m.group(5)
            content = m.group(6)

            levels[lvl] += 1
            components[comp] += 1

            ts_key = d_str + t_str
            if min_ts_key is None or ts_key < min_ts_key:
                min_ts_key = ts_key
            if max_ts_key is None or ts_key > max_ts_key:
                max_ts_key = ts_key
            if prev_ts_key is not None and ts_key < prev_ts_key:
                out_of_order_count += 1
                diff = (parse_hdfs_ts_str(prev_ts_key) - parse_hdfs_ts_str(ts_key)).total_seconds()
                if diff > max_backward_jump_s:
                    max_backward_jump_s = diff
            prev_ts_key = ts_key
            minute_counts[ts_key[:10]] += 1

            blks = blk_re.findall(content)
            if blks:
                lines_with_blk += 1
                n_blks = len(blks)
                if n_blks > max_blks_per_line:
                    max_blks_per_line = n_blks
                if n_blks > 1:
                    multi_blk_lines += 1
                    if len(multi_blk_examples) < 5:
                        multi_blk_examples.append({"line_no": line_no, "n_blocks": n_blks, "raw_line": line[:250]})
                blocks_seen.update(blks)

            sm = size_re.search(content)
            if sm:
                update_num_stat(size_stat, float(sm.group(1)), sm.group(0))

            if line_no <= 50_000 or line_no % 10 == 0:
                template_sample_lines += 1
                masked_templates.add(mask_for_template_estimate(content))

    # Load anomaly_label.csv
    label_counts: Counter[str] = Counter()
    labelled_blocks: set[str] = set()
    with label_path.open("r", encoding="utf-8", errors="replace") as lf:
        reader = csv.DictReader(lf)
        label_columns = reader.fieldnames or []
        for row in reader:
            bid = row["BlockId"].strip()
            lbl = row["Label"].strip()
            labelled_blocks.add(bid)
            label_counts[lbl] += 1

    overlap = len(blocks_seen & labelled_blocks)
    in_logs_not_labels = len(blocks_seen - labelled_blocks)
    in_labels_not_logs = len(labelled_blocks - blocks_seen)

    min_dt = parse_hdfs_ts_str(min_ts_key) if min_ts_key else None
    max_dt = parse_hdfs_ts_str(max_ts_key) if max_ts_key else None
    span_s = (max_dt - min_dt).total_seconds() if (min_dt and max_dt) else 0.0
    m_vals = sorted(minute_counts.values())

    files_info = [
        {
            "name": log_path.name,
            "relative_path": str(log_path.relative_to(RAW_ROOT)),
            "role": "primary_log",
            "size_bytes": log_path.stat().st_size,
            "sha256": sha256_file(log_path),
            "line_count": total_lines,
        },
        {
            "name": label_path.name,
            "relative_path": str(label_path.relative_to(RAW_ROOT)),
            "role": "labels",
            "size_bytes": label_path.stat().st_size,
            "sha256": sha256_file(label_path),
            "line_count": sum(label_counts.values()) + 1,
        },
        {
            "name": sample_2k_path.name,
            "relative_path": str(sample_2k_path.relative_to(RAW_ROOT)),
            "role": "dev_sample_2k",
            "size_bytes": sample_2k_path.stat().st_size,
            "sha256": sha256_file(sample_2k_path),
            "line_count": sum(1 for _ in sample_2k_path.open("rb")),
        },
    ]

    anom_cnt = label_counts.get("Anomaly", 0)
    tot_lbl = sum(label_counts.values())

    profile = {
        "dataset_name": "hdfs",
        "profiled_at_utc": datetime.utcnow().isoformat() + "Z",
        "profiling_duration_s": round(time.perf_counter() - t0, 2),
        "files": files_info,
        "line_format_regex": line_regex_str,
        "lines_total": total_lines,
        "lines_parsed": parsed_lines,
        "lines_failed": failed_lines,
        "parse_success_rate": round(parsed_lines / total_lines, 6) if total_lines else 0.0,
        "timestamp": {
            "format": "%y%m%d %H%M%S",
            "min": min_dt.isoformat() if min_dt else None,
            "max": max_dt.isoformat() if max_dt else None,
            "span_seconds": span_s,
            "span_hours": round(span_s / 3600.0, 2),
            "resolution": "1s",
            "tz_known": False,
            "year_present": True,
            "year_format": "2-digit (yy -> 20yy)",
            "file_order_is_time_order": out_of_order_count == 0,
            "out_of_order_count": out_of_order_count,
            "out_of_order_fraction": round(out_of_order_count / parsed_lines, 6) if parsed_lines else 0.0,
            "max_backward_jump_s": max_backward_jump_s,
            "active_minutes": len(m_vals),
            "events_per_active_minute": {
                "min": m_vals[0] if m_vals else 0,
                "median": m_vals[len(m_vals) // 2] if m_vals else 0,
                "p95": m_vals[int(len(m_vals) * 0.95)] if m_vals else 0,
                "max": m_vals[-1] if m_vals else 0,
            },
        },
        "levels": {
            "severity_source": "original",
            "value_counts": dict(levels.most_common()),
        },
        "components": {
            "cardinality": len(components),
            "top_10": dict(components.most_common(10)),
        },
        "entities": [
            {
                "type": "block",
                "regex": r"blk_-?\d+",
                "lines_with_entity": lines_with_blk,
                "coverage_fraction": round(lines_with_blk / parsed_lines, 6) if parsed_lines else 0.0,
                "cardinality": len(blocks_seen),
                "multi_entity_lines": multi_blk_lines,
                "multi_entity_fraction": round(multi_blk_lines / parsed_lines, 6) if parsed_lines else 0.0,
                "max_entities_per_line": max_blks_per_line,
                "multi_entity_examples": multi_blk_examples,
            }
        ],
        "label_info": {
            "present": True,
            "granularity": "entity",
            "entity_type": "block",
            "label_confidence": "strong",
            "source_file": str(label_path.relative_to(RAW_ROOT)),
            "columns": label_columns,
            "class_balance": dict(label_counts),
            "anomaly_rate": round(anom_cnt / tot_lbl, 6) if tot_lbl else 0.0,
            "matched_blocks_in_logs": overlap,
            "blocks_in_logs_missing_from_labels": in_logs_not_labels,
            "blocks_in_labels_missing_from_logs": in_labels_not_logs,
        },
        "template_estimate": {
            "method": "regex_masked_sample_first50k_plus_stride10",
            "lines_sampled": template_sample_lines,
            "estimated_unique_templates": len(masked_templates),
        },
        "missing_value_summary": {
            "timestamp_missing": failed_lines,
            "level_missing": failed_lines,
            "entity_id_missing": parsed_lines - lines_with_blk,
            "value_missing": parsed_lines - size_stat["count"],
        },
        "malformed_line_examples": malformed,
        "numeric_fields_found": [finalize_num_stat(size_stat, parsed_lines)],
        "recommended_unit_and_window": {
            "primary_unit": "entity (block session)",
            "secondary_unit": "time_window (5m for dashboard overview; observed median 1,642 events/active min, p95 8,595)",
            "multi_block_explode_rule": "Deduplicate block IDs per line into entity_ids_all (first in entity_id); E21 ('Deleting block <blk> file .../<blk>') repeats the same block ID twice on 1,402,056 lines. Explode into all distinct block IDs if a line ever references >1 unique block.",
        },
        "notes": [
            "HDFS_v1 (HDFS.log + preprocessed/anomaly_label.csv) is the primary target dataset; HDFS_2k is retained for fast development and unit tests; HDFS_v2 and HDFS_v3_TraceBench are untouched and out of scope.",
            "No CPU, memory, or latency metrics exist in HDFS.log; block size in bytes is the only genuine numeric field.",
        ],
        "assumptions": [
            "Two-digit year '08' represents 2008 (consistent with LogHub HDFS v1 documentation and job_20081109 IDs in log messages).",
            "Timestamps have no timezone offset and are treated as UTC-naive local cluster time.",
        ],
        "limitations": [
            "Labels are block-level only (Normal/Anomaly) with no incident failure timestamps, so outputs represent block-level anomaly detection / early-warning indicators, not failure prediction.",
            "File is 1.58 GB (~11.18M lines); downstream parsing must stream in chunks.",
        ],
    }
    return profile


def profile_apache() -> dict[str, Any]:
    t0 = time.perf_counter()
    log_path = RAW_ROOT / "apache" / "Apache.log"

    line_regex_str = r"^\[(?P<timestamp>[A-Z][a-z]{2} [A-Z][a-z]{2} \d{2} \d{2}:\d{2}:\d{2} \d{4})\] \[(?P<level>[^\]]+)\] (?P<content>.*)$"
    line_re = re.compile(line_regex_str)
    client_re = re.compile(r"^\[client (?P<ip>[^\]]+)\]\s*")
    child_re = re.compile(r"\bchild (\d+)\b")
    path_re = re.compile(r"(/\S+)")

    total_lines = 0
    parsed_lines = 0
    failed_lines = 0
    malformed: list[dict[str, Any]] = []

    levels: Counter[str] = Counter()
    clients: set[str] = set()
    lines_with_client = 0
    child_pids: set[str] = set()
    lines_with_child = 0

    min_dt: datetime | None = None
    max_dt: datetime | None = None
    prev_dt: datetime | None = None
    out_of_order_count = 0
    max_backward_jump_s = 0.0
    hour_counts: Counter[str] = Counter()
    five_min_counts: Counter[str] = Counter()
    masked_templates: set[str] = set()

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, 1):
            total_lines += 1
            line = raw.rstrip("\r\n")
            m = line_re.match(line)
            if not m:
                failed_lines += 1
                if len(malformed) < 20:
                    malformed.append({"file": log_path.name, "line_no": line_no, "raw_line": line[:300]})
                continue
            parsed_lines += 1
            ts_str = m.group("timestamp")
            lvl = m.group("level")
            content = m.group("content")

            dt = datetime.strptime(ts_str, "%a %b %d %H:%M:%S %Y")
            if min_dt is None or dt < min_dt:
                min_dt = dt
            if max_dt is None or dt > max_dt:
                max_dt = dt
            if prev_dt is not None and dt < prev_dt:
                out_of_order_count += 1
                diff = (prev_dt - dt).total_seconds()
                if diff > max_backward_jump_s:
                    max_backward_jump_s = diff
            prev_dt = dt

            hour_counts[dt.strftime("%Y-%m-%d %H")] += 1
            bucket5 = f"{dt.strftime('%Y-%m-%d %H')}:{(dt.minute // 5) * 5:02d}"
            five_min_counts[bucket5] += 1

            levels[lvl] += 1
            cm = client_re.match(content)
            if cm:
                lines_with_client += 1
                clients.add(cm.group("ip"))
            chm = child_re.search(content)
            if chm:
                lines_with_child += 1
                child_pids.add(chm.group(1))

            masked_templates.add(mask_for_template_estimate(content))

    span_s = (max_dt - min_dt).total_seconds() if (min_dt and max_dt) else 0.0
    h_vals = sorted(hour_counts.values())
    f5_vals = sorted(five_min_counts.values())

    profile = {
        "dataset_name": "apache",
        "profiled_at_utc": datetime.utcnow().isoformat() + "Z",
        "profiling_duration_s": round(time.perf_counter() - t0, 2),
        "files": [
            {
                "name": log_path.name,
                "relative_path": str(log_path.relative_to(RAW_ROOT)),
                "role": "primary_log",
                "size_bytes": log_path.stat().st_size,
                "sha256": sha256_file(log_path),
                "line_count": total_lines,
            }
        ],
        "line_format_regex": line_regex_str,
        "lines_total": total_lines,
        "lines_parsed": parsed_lines,
        "lines_failed": failed_lines,
        "parse_success_rate": round(parsed_lines / total_lines, 6) if total_lines else 0.0,
        "timestamp": {
            "format": "%a %b %d %H:%M:%S %Y",
            "min": min_dt.isoformat() if min_dt else None,
            "max": max_dt.isoformat() if max_dt else None,
            "span_seconds": span_s,
            "span_days": round(span_s / 86400.0, 2),
            "resolution": "1s",
            "tz_known": False,
            "year_present": True,
            "file_order_is_time_order": out_of_order_count == 0,
            "out_of_order_count": out_of_order_count,
            "out_of_order_fraction": round(out_of_order_count / parsed_lines, 6) if parsed_lines else 0.0,
            "max_backward_jump_s": max_backward_jump_s,
            "active_hours": len(h_vals),
            "events_per_active_hour": {
                "min": h_vals[0] if h_vals else 0,
                "median": h_vals[len(h_vals) // 2] if h_vals else 0,
                "p95": h_vals[int(len(h_vals) * 0.95)] if h_vals else 0,
                "max": h_vals[-1] if h_vals else 0,
            },
            "active_5m_windows": len(f5_vals),
            "events_per_active_5m": {
                "min": f5_vals[0] if f5_vals else 0,
                "median": f5_vals[len(f5_vals) // 2] if f5_vals else 0,
                "p95": f5_vals[int(len(f5_vals) * 0.95)] if f5_vals else 0,
                "max": f5_vals[-1] if f5_vals else 0,
            },
        },
        "levels": {
            "severity_source": "original",
            "value_counts": dict(levels.most_common()),
        },
        "entities": [
            {
                "type": "client_ip",
                "regex": r"^\[client (?P<ip>[^\]]+)\]",
                "lines_with_entity": lines_with_client,
                "coverage_fraction": round(lines_with_client / parsed_lines, 6) if parsed_lines else 0.0,
                "cardinality": len(clients),
                "multi_entity_lines": 0,
                "max_entities_per_line": 1 if lines_with_client else 0,
            },
            {
                "type": "worker_child_pid",
                "regex": r"\bchild (\d+)\b",
                "lines_with_entity": lines_with_child,
                "coverage_fraction": round(lines_with_child / parsed_lines, 6) if parsed_lines else 0.0,
                "cardinality": len(child_pids),
                "multi_entity_lines": 0,
                "max_entities_per_line": 1 if lines_with_child else 0,
            },
        ],
        "label_info": {
            "present": False,
            "granularity": "none",
            "label_confidence": "none",
            "source_file": None,
            "class_balance": {},
        },
        "template_estimate": {
            "method": "regex_masked_exact",
            "lines_sampled": parsed_lines,
            "estimated_unique_templates": len(masked_templates),
        },
        "missing_value_summary": {
            "timestamp_missing": failed_lines,
            "level_missing": failed_lines,
            "entity_id_missing": parsed_lines - lines_with_client,
            "value_missing": parsed_lines,
        },
        "malformed_line_examples": malformed,
        "numeric_fields_found": [],
        "recommended_unit_and_window": {
            "primary_unit": "time_window (1h primary; also compare 15m and 6h during Phase 4 due to bursty traffic over multi-month span)",
            "secondary_unit": "fixed_event_count_window (optional sensitivity check if time density is highly sparse)",
        },
        "notes": [
            "Apache.log is an Apache 2.0 HTTP error log, NOT an access log; there are no HTTP status codes, latencies, or byte sizes.",
            "Routine [error] entries (e.g., mod_jk child init, Directory index forbidden, File does not exist) are frequent; frequency and template-shift baselines matter far more than raw severity.",
        ],
        "assumptions": [
            "Timestamps are timezone-naive local server time.",
        ],
        "limitations": [
            "No ground-truth anomaly labels exist; evaluation must use proxy methods (Precision@K manual review rubric, labelled synthetic injection tests, and temporal stability).",
        ],
    }
    return profile


def profile_linux() -> dict[str, Any]:
    t0 = time.perf_counter()
    log_path = RAW_ROOT / "linux" / "Linux.log"

    # Syslog component is optional to also capture syslogd control lines
    # ("last message repeated N times", "exiting on signal 15").
    line_regex_str = r"^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2}) (?P<time>\d{2}:\d{2}:\d{2}) (?P<host>\S+) (?:(?P<component>[^:\[]+?)(?:\[(?P<pid>\d+)\])?:\s*)?(?P<content>.*)$"
    line_re = re.compile(line_regex_str)
    rhost_re = re.compile(r"\brhost=(\S+)")
    user_re = re.compile(r"\buser=(\S+)")
    kw_crit_re = re.compile(r"\b(panic|oops|segfault|out of memory|oom-killer|fatal|critical)\b", re.I)
    kw_err_re = re.compile(r"\b(error|failed|failure|denied|invalid|refused|unable|corrupt|timeout)\b", re.I)
    kw_warn_re = re.compile(r"\b(warn|warning|alert|deprecated|retry)\b", re.I)

    total_lines = 0
    parsed_lines = 0
    failed_lines = 0
    malformed: list[dict[str, Any]] = []

    hosts: Counter[str] = Counter()
    components: Counter[str] = Counter()
    pids: set[str] = set()
    rhosts: set[str] = set()
    users: set[str] = set()
    lines_with_pid = 0
    lines_with_rhost = 0
    lines_with_user = 0

    derived_levels: Counter[str] = Counter()
    masked_templates: set[str] = set()

    # Infer year starting at 2005 (matches Apache.log Jun 9 06:07:04 2005 on same host/day; kernel built May 2004).
    # Track rollover when month jumps backwards by >= 6 months (e.g., Dec -> Jan).
    inferred_start_year = 2005
    current_year = inferred_start_year
    prev_month: int | None = None
    rollovers: list[dict[str, Any]] = []

    min_dt: datetime | None = None
    max_dt: datetime | None = None
    prev_dt: datetime | None = None
    out_of_order_count = 0
    max_backward_jump_s = 0.0
    hour_counts: Counter[str] = Counter()
    day_counts: Counter[str] = Counter()

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, 1):
            total_lines += 1
            line = raw.rstrip("\r\n")
            m = line_re.match(line)
            if not m:
                failed_lines += 1
                if len(malformed) < 20:
                    malformed.append({"file": log_path.name, "line_no": line_no, "raw_line": line[:300]})
                continue
            parsed_lines += 1
            mon_str = m.group("month")
            mon = MONTH_MAP[mon_str]
            day = int(m.group("day"))
            hh, mm, ss = map(int, m.group("time").split(":"))

            if prev_month is not None and prev_month >= 10 and mon <= 3:
                current_year += 1
                rollovers.append({"line_no": line_no, "from_month": prev_month, "to_month": mon, "new_year": current_year})
            prev_month = mon

            dt = datetime(current_year, mon, day, hh, mm, ss)
            if min_dt is None or dt < min_dt:
                min_dt = dt
            if max_dt is None or dt > max_dt:
                max_dt = dt
            if prev_dt is not None and dt < prev_dt:
                out_of_order_count += 1
                diff = (prev_dt - dt).total_seconds()
                if diff > max_backward_jump_s:
                    max_backward_jump_s = diff
            prev_dt = dt

            hour_counts[dt.strftime("%Y-%m-%d %H")] += 1
            day_counts[dt.strftime("%Y-%m-%d")] += 1

            hosts[m.group("host")] += 1
            comp = (m.group("component") or "syslogd_control").strip()
            components[comp] += 1
            pid = m.group("pid")
            if pid:
                lines_with_pid += 1
                pids.add(pid)

            content = m.group("content")
            rm = rhost_re.search(content)
            if rm:
                lines_with_rhost += 1
                rhosts.add(rm.group(1))
            um = user_re.search(content)
            if um:
                lines_with_user += 1
                users.add(um.group(1))

            if kw_crit_re.search(content):
                derived_levels["CRITICAL"] += 1
            elif kw_err_re.search(content):
                derived_levels["ERROR"] += 1
            elif kw_warn_re.search(content):
                derived_levels["WARN"] += 1
            else:
                derived_levels["INFO"] += 1

            masked_templates.add(mask_for_template_estimate(content))

    span_s = (max_dt - min_dt).total_seconds() if (min_dt and max_dt) else 0.0
    h_vals = sorted(hour_counts.values())
    d_vals = sorted(day_counts.values())

    profile = {
        "dataset_name": "linux",
        "profiled_at_utc": datetime.utcnow().isoformat() + "Z",
        "profiling_duration_s": round(time.perf_counter() - t0, 2),
        "files": [
            {
                "name": log_path.name,
                "relative_path": str(log_path.relative_to(RAW_ROOT)),
                "role": "primary_log",
                "size_bytes": log_path.stat().st_size,
                "sha256": sha256_file(log_path),
                "line_count": total_lines,
            }
        ],
        "line_format_regex": line_regex_str,
        "lines_total": total_lines,
        "lines_parsed": parsed_lines,
        "lines_failed": failed_lines,
        "parse_success_rate": round(parsed_lines / total_lines, 6) if total_lines else 0.0,
        "timestamp": {
            "format": "%b %d %H:%M:%S (no year in raw log)",
            "inferred_start_year": inferred_start_year,
            "year_rollovers_detected": rollovers,
            "min": min_dt.isoformat() if min_dt else None,
            "max": max_dt.isoformat() if max_dt else None,
            "span_seconds": span_s,
            "span_days": round(span_s / 86400.0, 2),
            "resolution": "1s",
            "tz_known": False,
            "year_present": False,
            "timestamp_quality": "inferred_year",
            "file_order_is_time_order": out_of_order_count == 0,
            "out_of_order_count": out_of_order_count,
            "out_of_order_fraction": round(out_of_order_count / parsed_lines, 6) if parsed_lines else 0.0,
            "max_backward_jump_s": max_backward_jump_s,
            "active_hours": len(h_vals),
            "events_per_active_hour": {
                "min": h_vals[0] if h_vals else 0,
                "median": h_vals[len(h_vals) // 2] if h_vals else 0,
                "p95": h_vals[int(len(h_vals) * 0.95)] if h_vals else 0,
                "max": h_vals[-1] if h_vals else 0,
            },
            "active_days": len(d_vals),
            "events_per_active_day": {
                "min": d_vals[0] if d_vals else 0,
                "median": d_vals[len(d_vals) // 2] if d_vals else 0,
                "p95": d_vals[int(len(d_vals) * 0.95)] if d_vals else 0,
                "max": d_vals[-1] if d_vals else 0,
            },
        },
        "levels": {
            "severity_source": "none (derived keyword preview below; stored as severity_source='keyword_rule' if enabled)",
            "original_level_present": False,
            "derived_keyword_preview_counts": dict(derived_levels.most_common()),
        },
        "components": {
            "cardinality": len(components),
            "top_15": dict(components.most_common(15)),
        },
        "entities": [
            {
                "type": "host",
                "lines_with_entity": parsed_lines,
                "coverage_fraction": 1.0 if parsed_lines else 0.0,
                "cardinality": len(hosts),
                "values": dict(hosts.most_common(10)),
            },
            {
                "type": "pid",
                "lines_with_entity": lines_with_pid,
                "coverage_fraction": round(lines_with_pid / parsed_lines, 6) if parsed_lines else 0.0,
                "cardinality": len(pids),
            },
            {
                "type": "rhost",
                "regex": r"\brhost=(\S+)",
                "lines_with_entity": lines_with_rhost,
                "coverage_fraction": round(lines_with_rhost / parsed_lines, 6) if parsed_lines else 0.0,
                "cardinality": len(rhosts),
            },
            {
                "type": "user",
                "regex": r"\buser=(\S+)",
                "lines_with_entity": lines_with_user,
                "coverage_fraction": round(lines_with_user / parsed_lines, 6) if parsed_lines else 0.0,
                "cardinality": len(users),
            },
        ],
        "label_info": {
            "present": False,
            "granularity": "none",
            "label_confidence": "none",
            "source_file": None,
            "class_balance": {},
        },
        "template_estimate": {
            "method": "regex_masked_exact",
            "lines_sampled": parsed_lines,
            "estimated_unique_templates": len(masked_templates),
        },
        "missing_value_summary": {
            "timestamp_missing": failed_lines,
            "level_original_missing": total_lines,
            "pid_missing": parsed_lines - lines_with_pid,
            "rhost_missing": parsed_lines - lines_with_rhost,
            "value_missing": parsed_lines,
        },
        "malformed_line_examples": malformed,
        "numeric_fields_found": [],
        "recommended_unit_and_window": {
            "primary_unit": "time_window (1h primary; compare 15m and 6h) plus component-level windows",
            "security_vs_reliability": "Tag authentication/PAM/sshd/ftpd rhost bursts as security_pattern separately from kernel/service reliability faults.",
        },
        "notes": [
            "Syslog lines contain no year and no original severity field; making component optional achieves 100% parse success (capturing 18 syslogd 'last message repeated' / 'exiting on signal 15' control lines).",
            "Out-of-order timestamps (4h/5h backward jumps: 14,400s in EDT / 18,000s in EST) are caused by chrooted `named` logging in UTC while the host logs in US Eastern local time.",
            "10,404 lines (~40.7% of Linux.log) contain kernel 'Out of Memory: Killed process' storms on this 128 MB RAM host — proving raw keyword/severity rules without baseline comparison would flood alerts.",
            "High-cardinality PIDs (7,718 unique) must be masked before template mining.",
            "No CPU, memory, or latency telemetry exists in Linux.log (boot lines print static BIOS/RAM info only).",
        ],
        "assumptions": [
            "Start year inferred as 2005 (kernel built May 2004; matches Jun 9 2005 timestamp in companion Apache.log from same host/collection); Dec->Jan rollover increments year automatically.",
        ],
        "limitations": [
            "No ground-truth anomaly labels exist; evaluation must use proxy methods (Precision@K review rubric, synthetic injection tests, stability).",
        ],
    }
    return profile


def profile_openstack() -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_dir = RAW_ROOT / "openstack"
    log_files = [
        raw_dir / "openstack_normal1.log",
        raw_dir / "openstack_normal2.log",
        raw_dir / "openstack_abnormal.log",
    ]
    label_path = raw_dir / "anomaly_labels.txt"

    line_regex_str = (
        r"^(?P<logrecord>\S+) (?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}:\d{2}\.\d{3}) "
        r"(?P<pid>\d+) (?P<level>[A-Z]+) (?P<component>\S+)(?:\s+(?:\[(?P<req_ctx>[^\]]+)\]\s+)?(?P<content>.*))?$"
    )
    line_re = re.compile(line_regex_str)
    req_id_re = re.compile(r"\b(req-[0-9a-f-]{36})\b")
    inst_bracket_re = re.compile(r"\[instance:\s*([0-9a-f-]{36})\]")
    inst_any_re = re.compile(
        r"(?:\[instance:\s*|for instance |servers/|instance\s+)([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
    )
    http_metrics_re = re.compile(r"status:\s*(\d+)\s+len:\s*(\d+)\s+time:\s*(\d+\.\d+)")
    took_re = re.compile(r"\bTook (\d+\.\d+) seconds\b")

    # Parse anomaly_labels.txt
    uuid_re = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
    labelled_anomalous_instances: list[str] = []
    label_text = label_path.read_text(encoding="utf-8", errors="replace")
    labelled_anomalous_instances = uuid_re.findall(label_text)
    labelled_set = set(labelled_anomalous_instances)

    total_lines = 0
    parsed_lines = 0
    failed_lines = 0
    malformed: list[dict[str, Any]] = []

    levels: Counter[str] = Counter()
    components: Counter[str] = Counter()
    services: Counter[str] = Counter()

    req_ids: set[str] = set()
    lines_with_req = 0
    inst_bracket_ids: set[str] = set()
    lines_with_inst_bracket = 0
    inst_any_ids: set[str] = set()
    lines_with_inst_any = 0

    http_time_stat = make_num_stat("api_response_time_s", "seconds")
    http_len_stat = make_num_stat("api_response_len_bytes", "bytes")
    http_status_counts: Counter[str] = Counter()
    took_stat = make_num_stat("operation_duration_s", "seconds")

    masked_templates: set[str] = set()
    files_info: list[dict[str, Any]] = []
    per_file_stats: dict[str, Any] = {}
    instances_per_file: dict[str, set[str]] = {}

    global_min_ts: str | None = None
    global_max_ts: str | None = None

    for lf in log_files:
        f_total = 0
        f_parsed = 0
        f_failed = 0
        f_min_ts: str | None = None
        f_max_ts: str | None = None
        f_prev_ts: str | None = None
        f_ooo = 0
        f_max_back_s = 0.0
        f_insts: set[str] = set()
        f_levels: Counter[str] = Counter()
        f_min_buckets: Counter[str] = Counter()

        with lf.open("r", encoding="utf-8", errors="replace") as f:
            for line_no, raw in enumerate(f, 1):
                f_total += 1
                total_lines += 1
                line = raw.rstrip("\r\n")
                m = line_re.match(line)
                if not m:
                    f_failed += 1
                    failed_lines += 1
                    if len(malformed) < 20:
                        malformed.append({"file": lf.name, "line_no": line_no, "raw_line": line[:300]})
                    continue
                f_parsed += 1
                parsed_lines += 1

                ts_key = f"{m.group('date')} {m.group('time')}"
                if f_min_ts is None or ts_key < f_min_ts:
                    f_min_ts = ts_key
                if f_max_ts is None or ts_key > f_max_ts:
                    f_max_ts = ts_key
                if global_min_ts is None or ts_key < global_min_ts:
                    global_min_ts = ts_key
                if global_max_ts is None or ts_key > global_max_ts:
                    global_max_ts = ts_key

                if f_prev_ts is not None and ts_key < f_prev_ts:
                    f_ooo += 1
                    dt_prev = datetime.strptime(f_prev_ts, "%Y-%m-%d %H:%M:%S.%f")
                    dt_curr = datetime.strptime(ts_key, "%Y-%m-%d %H:%M:%S.%f")
                    diff = (dt_prev - dt_curr).total_seconds()
                    if diff > f_max_back_s:
                        f_max_back_s = diff
                f_prev_ts = ts_key
                f_min_buckets[ts_key[:16]] += 1

                logrec = m.group("logrecord")
                svc = logrec.split(".log")[0]
                services[svc] += 1

                lvl = m.group("level")
                levels[lvl] += 1
                f_levels[lvl] += 1
                components[m.group("component")] += 1

                req_ctx = m.group("req_ctx") or ""
                rm = req_id_re.search(req_ctx)
                if rm:
                    lines_with_req += 1
                    req_ids.add(rm.group(1))

                content = m.group("content") or ""
                ibm = inst_bracket_re.search(content)
                if ibm:
                    lines_with_inst_bracket += 1
                    inst_bracket_ids.add(ibm.group(1))
                iam = inst_any_re.search(content)
                if iam:
                    lines_with_inst_any += 1
                    iid = iam.group(1)
                    inst_any_ids.add(iid)
                    f_insts.add(iid)

                hm = http_metrics_re.search(content)
                if hm:
                    http_status_counts[hm.group(1)] += 1
                    update_num_stat(http_len_stat, float(hm.group(2)), f"len: {hm.group(2)}")
                    update_num_stat(http_time_stat, float(hm.group(3)), f"time: {hm.group(3)}")
                tm = took_re.search(content)
                if tm:
                    update_num_stat(took_stat, float(tm.group(1)), tm.group(0))

                masked_templates.add(mask_for_template_estimate(content))

        instances_per_file[lf.name] = f_insts
        files_info.append(
            {
                "name": lf.name,
                "relative_path": str(lf.relative_to(RAW_ROOT)),
                "role": "abnormal_log" if "abnormal" in lf.name else "normal_log",
                "size_bytes": lf.stat().st_size,
                "sha256": sha256_file(lf),
                "line_count": f_total,
            }
        )
        m_vals = sorted(f_min_buckets.values())
        per_file_stats[lf.name] = {
            "lines_total": f_total,
            "lines_parsed": f_parsed,
            "lines_failed": f_failed,
            "min_ts": f_min_ts,
            "max_ts": f_max_ts,
            "file_order_is_time_order": f_ooo == 0,
            "out_of_order_count": f_ooo,
            "max_backward_jump_s": round(f_max_back_s, 3),
            "levels": dict(f_levels.most_common()),
            "unique_instances_any": len(f_insts),
            "labelled_anomalous_instances_present": sorted(f_insts & labelled_set),
            "events_per_active_minute_median": m_vals[len(m_vals) // 2] if m_vals else 0,
        }

    files_info.append(
        {
            "name": label_path.name,
            "relative_path": str(label_path.relative_to(RAW_ROOT)),
            "role": "labels",
            "size_bytes": label_path.stat().st_size,
            "sha256": sha256_file(label_path),
            "line_count": len(label_text.splitlines()),
        }
    )

    all_in_order = all(v["file_order_is_time_order"] for v in per_file_stats.values())
    total_ooo = sum(v["out_of_order_count"] for v in per_file_stats.values())
    max_back = max(v["max_backward_jump_s"] for v in per_file_stats.values())

    abn_insts = instances_per_file["openstack_abnormal.log"]
    norm_insts = instances_per_file["openstack_normal1.log"] | instances_per_file["openstack_normal2.log"]

    profile = {
        "dataset_name": "openstack",
        "profiled_at_utc": datetime.utcnow().isoformat() + "Z",
        "profiling_duration_s": round(time.perf_counter() - t0, 2),
        "files": files_info,
        "line_format_regex": line_regex_str,
        "lines_total": total_lines,
        "lines_parsed": parsed_lines,
        "lines_failed": failed_lines,
        "parse_success_rate": round(parsed_lines / total_lines, 6) if total_lines else 0.0,
        "timestamp": {
            "format": "%Y-%m-%d %H:%M:%S.%f (ms)",
            "min": global_min_ts,
            "max": global_max_ts,
            "resolution": "1ms",
            "tz_known": False,
            "year_present": True,
            "file_order_is_time_order_within_each_file": all_in_order,
            "out_of_order_count_total": total_ooo,
            "max_backward_jump_s": max_back,
            "per_file": per_file_stats,
        },
        "levels": {
            "severity_source": "original",
            "value_counts": dict(levels.most_common()),
        },
        "services": dict(services.most_common()),
        "components": {
            "cardinality": len(components),
            "top_10": dict(components.most_common(10)),
        },
        "entities": [
            {
                "type": "instance_bracket_only",
                "regex": r"\[instance:\s*([0-9a-f-]{36})\]",
                "lines_with_entity": lines_with_inst_bracket,
                "coverage_fraction": round(lines_with_inst_bracket / parsed_lines, 6) if parsed_lines else 0.0,
                "cardinality": len(inst_bracket_ids),
            },
            {
                "type": "instance_all_mentions",
                "regex": r"(?:\[instance:\s*|for instance |servers/|instance\s+)([0-9a-f-]{36})",
                "lines_with_entity": lines_with_inst_any,
                "coverage_fraction": round(lines_with_inst_any / parsed_lines, 6) if parsed_lines else 0.0,
                "cardinality": len(inst_any_ids),
                "unique_in_normal_files": len(norm_insts),
                "unique_in_abnormal_file": len(abn_insts),
                "overlap_normal_and_abnormal": len(norm_insts & abn_insts),
            },
            {
                "type": "request_id",
                "regex": r"\b(req-[0-9a-f-]{36})\b",
                "lines_with_entity": lines_with_req,
                "coverage_fraction": round(lines_with_req / parsed_lines, 6) if parsed_lines else 0.0,
                "cardinality": len(req_ids),
            },
        ],
        "label_info": {
            "present": True,
            "granularity": "entity (instance UUID) + file-level separation",
            "label_confidence": "strong_for_4_injected_instances_weak_for_non_instance_lines",
            "source_file": str(label_path.relative_to(RAW_ROOT)),
            "labelled_anomalous_instances": labelled_anomalous_instances,
            "labelled_instances_found_in_abnormal_log": sorted(abn_insts & labelled_set),
            "labelled_instances_found_in_normal_logs": sorted(norm_insts & labelled_set),
            "instance_class_balance_all_files": {
                "Normal": len(inst_any_ids - labelled_set),
                "Anomaly": len(inst_any_ids & labelled_set),
            },
            "instance_class_balance_abnormal_file_only": {
                "Normal": len(abn_insts - labelled_set),
                "Anomaly": len(abn_insts & labelled_set),
            },
        },
        "template_estimate": {
            "method": "regex_masked_exact",
            "lines_sampled": parsed_lines,
            "estimated_unique_templates": len(masked_templates),
        },
        "missing_value_summary": {
            "timestamp_missing": failed_lines,
            "level_missing": failed_lines,
            "instance_id_missing": parsed_lines - lines_with_inst_any,
            "request_id_missing": parsed_lines - lines_with_req,
            "api_response_time_missing": parsed_lines - http_time_stat["count"],
        },
        "malformed_line_examples": malformed,
        "numeric_fields_found": [
            finalize_num_stat(http_time_stat, parsed_lines),
            finalize_num_stat(http_len_stat, parsed_lines),
            finalize_num_stat(took_stat, parsed_lines),
            {
                "name": "http_status_code",
                "unit": "code",
                "count": sum(http_status_counts.values()),
                "coverage_fraction": round(sum(http_status_counts.values()) / parsed_lines, 6) if parsed_lines else 0.0,
                "value_counts": dict(http_status_counts.most_common()),
            },
        ],
        "recommended_unit_and_window": {
            "primary_unit": "entity (instance session for all lines carrying an instance UUID — enables direct evaluation against the 4 labelled anomalous VM instances)",
            "secondary_unit": "time_window (5m per service/global for non-instance API/imagecache/resource_tracker lines and latency baselines)",
        },
        "notes": [
            "CONFIRMED: anomaly_labels.txt lists 4 specific VM instance UUIDs with injected anomalies observed in openstack_abnormal.log!",
            "CRITICAL: Making [req_ctx] and content optional achieves 100% parse success (capturing all 184 oslo_service.periodic_task ERROR traceback lines in normal1/normal2).",
            "CRITICAL: openstack_abnormal.log has ZERO ERROR/CRITICAL lines (only INFO and WARNING), whereas normal1/normal2 contain ERROR/CRITICAL tracebacks — proving severity-only detection fails on OpenStack and behavioral/lifecycle/duration detectors are essential.",
            "CRITICAL LEAKAGE CONFIRMED: openstack_abnormal.log spans 2017-05-14 whereas normal1/normal2 span 2017-05-16..17. Source filename, logrecord date suffix, and absolute date MUST be excluded from all features.",
            "Genuine numeric telemetry exists: HTTP API response time (time:), payload length (len:), HTTP status code, and compute operation durations (Took X seconds).",
        ],
        "assumptions": [
            "Instances in openstack_normal1.log and openstack_normal2.log, plus unlabelled instances in openstack_abnormal.log, are treated as normal for instance-level evaluation (while noting only 4 positive anomalous instances exist).",
        ],
        "limitations": [
            "Only 4 positive labelled anomalous VM instances exist — instance-level precision/recall/PR-AUC have very wide statistical uncertainty and must be reported alongside positive count (n=4) and manual top-K inspection.",
            "Non-instance lines (e.g., periodic GET /servers/detail and resource_tracker) have only file-level weak context.",
        ],
    }
    return profile


def main(selected: list[str] | None = None) -> None:
    runners = [
        ("apache", profile_apache),
        ("linux", profile_linux),
        ("openstack", profile_openstack),
        ("hdfs", profile_hdfs),
    ]
    for name, fn in runners:
        if selected and name not in selected:
            continue
        print(f"Profiling {name}...", flush=True)
        prof = fn()
        out_path = PROCESSED_ROOT / name / "dataset_profile.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(prof, indent=2), encoding="utf-8")
        print(
            f"  Done {name} in {prof['profiling_duration_s']}s | "
            f"lines={prof['lines_total']:,} | parse_rate={prof['parse_success_rate']:.6f} | "
            f"failed={prof['lines_failed']} -> {out_path}",
            flush=True,
        )


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
