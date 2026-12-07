"""EDA & Dashboard precomputation: log volume, error rate, top templates over time, service distribution, and early-warning burst candidates."""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from logpulse.common.io import PROCESSED_DIR, write_json
from logpulse.common.logging import get_logger

logger = get_logger("logpulse.eda_trends")

BUCKET_SECONDS = {
    "hdfs": 300,       # 5-minute dashboard overview buckets (38.7h span -> ~465 buckets)
    "openstack": 300,  # 5-minute buckets
    "apache": 3600,    # 1-hour buckets
    "linux": 3600,     # 1-hour buckets
}


def _iter_batches(ds_dir: Path, cols: list[str]):
    parts_dir = ds_dir / "structured_logs_parts"
    if parts_dir.exists():
        for p in sorted(parts_dir.glob("part_*.parquet")):
            yield pq.read_table(p, columns=cols)
    else:
        yield pq.read_table(ds_dir / "structured_logs.parquet", columns=cols)


def compute_dataset_eda(dataset_name: str, processed_root: Path = PROCESSED_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    ds_dir = processed_root / dataset_name
    bucket_s = BUCKET_SECONDS[dataset_name]

    # Top 5 templates from templates.parquet
    tmpl_tbl = pq.read_table(ds_dir / "templates.parquet", columns=["template_id", "template", "count_total"])
    tmpl_df = tmpl_tbl.to_pandas().sort_values("count_total", ascending=False)
    top5_ids = tmpl_df["template_id"].head(5).astype(int).tolist()
    top5_map = dict(zip(tmpl_df["template_id"].head(5).astype(int), tmpl_df["template"].head(5)))

    # Accumulate per time-bucket and per service
    buckets: dict[datetime, dict[str, Any]] = {}
    service_counts: Counter[str] = Counter()
    level_counts: Counter[str] = Counter()
    total_logs = 0

    cols = ["timestamp", "service_or_component", "level_norm", "template_id"]
    for tbl in _iter_batches(ds_dir, cols):
        df = tbl.to_pandas()
        total_logs += len(df)
        for k, v in df["service_or_component"].fillna("unknown").value_counts().items():
            service_counts[str(k)] += int(v)
        for k, v in df["level_norm"].astype(str).fillna("NONE").value_counts().items():
            level_counts["NONE" if k in ("None", "nan", "<NA>") else k] += int(v)

        valid = df.dropna(subset=["timestamp"]).copy()
        if valid.empty:
            continue
        freq = f"{bucket_s}s"
        valid["bucket"] = valid["timestamp"].dt.floor(freq)
        valid["is_err"] = valid["level_norm"].isin(["ERROR", "CRITICAL"]).astype(int)
        valid["is_warn"] = (valid["level_norm"] == "WARN").astype(int)

        agg = valid.groupby("bucket", observed=True).agg(
            n_logs=("template_id", "size"),
            n_error=("is_err", "sum"),
            n_warn=("is_warn", "sum"),
            n_unique_templates=("template_id", "nunique"),
        )
        # Top-5 template counts per bucket
        top_sub = valid[valid["template_id"].isin(top5_ids)]
        if not top_sub.empty:
            piv = top_sub.groupby(["bucket", "template_id"], observed=True).size().unstack(fill_value=0)
        else:
            piv = pd.DataFrame(index=agg.index)

        for b_ts, row in agg.iterrows():
            b_dt = b_ts.to_pydatetime()
            rec = buckets.get(b_dt)
            if rec is None:
                rec = {
                    "bucket_start": b_dt,
                    "n_logs": 0,
                    "n_error": 0,
                    "n_warn": 0,
                    "n_unique_templates": 0,
                    "top_templates": {tid: 0 for tid in top5_ids},
                }
                buckets[b_dt] = rec
            rec["n_logs"] += int(row["n_logs"])
            rec["n_error"] += int(row["n_error"])
            rec["n_warn"] += int(row["n_warn"])
            rec["n_unique_templates"] = max(rec["n_unique_templates"], int(row["n_unique_templates"]))
            if b_ts in piv.index:
                for tid in top5_ids:
                    if tid in piv.columns:
                        rec["top_templates"][tid] += int(piv.at[b_ts, tid])

    rows = []
    for b_dt in sorted(buckets):
        r = buckets[b_dt]
        n = r["n_logs"]
        out = {
            "bucket_start": b_dt,
            "n_logs": n,
            "n_error": r["n_error"],
            "n_warn": r["n_warn"],
            "error_rate": (r["n_error"] / n) if (n > 0 and dataset_name != "linux") else np.nan,
            "warn_rate": (r["n_warn"] / n) if (n > 0 and dataset_name != "linux") else np.nan,
            "n_unique_templates": r["n_unique_templates"],
        }
        for i, tid in enumerate(top5_ids, 1):
            out[f"top{i}_count"] = r["top_templates"][tid]
        rows.append(out)

    trends_df = pd.DataFrame(rows)
    trends_df.to_parquet(ds_dir / "metric_trends.parquet", index=False)

    # Identify top early-warning burst candidates (n_logs > median + 3*IQR or p99)
    n_arr = trends_df["n_logs"].to_numpy(dtype=float)
    med = float(np.median(n_arr)) if len(n_arr) else 0.0
    q75, q25 = (float(np.percentile(n_arr, 75)), float(np.percentile(n_arr, 25))) if len(n_arr) else (0.0, 0.0)
    iqr = max(q75 - q25, 1.0)
    p99 = float(np.percentile(n_arr, 99)) if len(n_arr) else 0.0
    burst_thresh = max(med + 3.0 * iqr, p99)
    bursts = trends_df[trends_df["n_logs"] >= burst_thresh].sort_values("n_logs", ascending=False).head(10)

    burst_candidates = [
        {
            "bucket_start": str(r["bucket_start"]),
            "n_logs": int(r["n_logs"]),
            "n_error": int(r["n_error"]),
            "n_warn": int(r["n_warn"]),
            "ratio_vs_median": round(float(r["n_logs"]) / max(med, 1.0), 2),
        }
        for _, r in bursts.iterrows()
    ]

    eda_summary = {
        "dataset_name": dataset_name,
        "duration_s": round(time.perf_counter() - t0, 2),
        "bucket_seconds": bucket_s,
        "n_buckets": len(trends_df),
        "total_logs": total_logs,
        "level_counts": dict(level_counts.most_common()),
        "service_distribution_top20": dict(service_counts.most_common(20)),
        "service_cardinality": len(service_counts),
        "top5_templates": [
            {"slot": f"top{i}_count", "template_id": tid, "template": top5_map[tid]}
            for i, tid in enumerate(top5_ids, 1)
        ],
        "volume_stats": {
            "median": round(med, 2),
            "q25": round(q25, 2),
            "q75": round(q75, 2),
            "p99": round(p99, 2),
            "max": int(n_arr.max()) if len(n_arr) else 0,
            "burst_threshold": round(burst_thresh, 2),
        },
        "early_warning_burst_candidates": burst_candidates,
    }
    write_json(eda_summary, ds_dir / "eda_summary.json")
    logger.info(
        "[%s] EDA trends: %d buckets (%ds), median=%.1f, p99=%.1f, max=%d, bursts=%d (%.2fs)",
        dataset_name,
        len(trends_df),
        bucket_s,
        med,
        p99,
        eda_summary["volume_stats"]["max"],
        len(burst_candidates),
        eda_summary["duration_s"],
    )
    return eda_summary


def main() -> None:
    for ds in ["apache", "linux", "openstack", "hdfs"]:
        compute_dataset_eda(ds)


if __name__ == "__main__":
    main()
