"""LogPulse Day 1 Log Analysis Agent.

Unified agent interface covering the full Day 1 lifecycle:
  1. Explore ingested datasets (formats, schemas, services, time range, data-quality notes)
  2. Discover key events (errors, warnings, restarts, slow requests, timeouts, resource/security)
     and compute baseline metrics (volume, error rate, response time/latency, duration, resource)
  3. Surface top anomalies, affected services/components, and verifiable log evidence
  4. Score new live raw log lines via frozen training-baseline inference bundles
  5. Export Day 1 Checkpoint insights (day1_insights.json + DAY1_INSIGHTS_REPORT.md) for Day 2 agents
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from logpulse.inference.bundle import score_raw_lines
from logpulse.rca import RCAEngine, export_rca_report

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASETS = ["hdfs", "openstack", "apache", "linux"]

# Pattern rules for cataloging key operational event families from mined templates
EVENT_CATEGORY_PATTERNS: dict[str, tuple[str, re.Pattern[str]]] = {
    "errors_and_exceptions": (
        "Errors & Exceptions",
        re.compile(
            r"exception|error|failed|failure|fatal|corrupt|invalid|can't|cannot|unable|exited abnormally",
            re.IGNORECASE,
        ),
    ),
    "restarts_and_lifecycle": (
        "Restarts & Lifecycle Events",
        re.compile(
            r"shutting down|sigterm|terminating|restart|init\(|started|stopped|paused|resumed|destroyed|deleting block|startup|shutdown",
            re.IGNORECASE,
        ),
    ),
    "slow_requests_and_latency": (
        "Slow Requests & Latency",
        re.compile(r"took\s+<NUM>\s+seconds|time:\s*<NUM>|slow|delay|latency", re.IGNORECASE),
    ),
    "timeouts_and_interruptions": (
        "Timeouts & Interruptions",
        re.compile(r"timeout|timed out|interrupted|broken pipe|connection reset|abort", re.IGNORECASE),
    ),
    "resource_and_memory": (
        "Resource & Memory Events",
        re.compile(r"out of memory|killed process|memory|disk|space|volumemap|resource|claim|quota", re.IGNORECASE),
    ),
    "security_and_auth": (
        "Security & Authentication",
        re.compile(r"authentication failure|user unknown|gethostbyname|forbidden|denied|unauthorized|root", re.IGNORECASE),
    ),
}

DATA_QUALITY_NOTES: dict[str, list[str]] = {
    "hdfs": [
        "100.0% parse success across 11,175,629 lines using chunked streaming parsing (56 parts).",
        "Raised Drain3 sim_th to 0.85 (500k learn window) to keep PacketResponder terminating separate from Interrupted. (0.0014% unseen on remaining 10.68M lines).",
        "HDFS contains 0 ERROR lines (only INFO and WARN), so detection relies on behavioral, template, replica, and exception patterns.",
    ],
    "openstack": [
        "100.0% parse success across 207,820 lines including multi-line traceback continuations.",
        "Abnormal file (2017-05-14) is trivially separable from normal files (2017-05-16/17) by date/filename; both are strictly banned as features to prevent leakage.",
        "Abnormal file has 0 ERROR lines; anomalies are slow-VM latency/lifecycle deviations detected without relying on severity.",
    ],
    "apache": [
        "100.0% coverage across 56,482 lines (92.07% strict header + 4,478 headerless 'script not found or unable to stat' lines preserved via timestamp inheritance).",
        "No ground-truth labels exist; evaluated with untuned equal rank-average, manual top-20 review, and explicitly labelled synthetic sanity checks.",
    ],
    "linux": [
        "100.0% parse success across 25,567 lines after handling optional component headers.",
        "Corrected chrooted named[PID] UTC offset (-4h EDT / -5h EST), eliminating 84 artificial backward timestamp jumps (>60s) down to 0.",
        "Syslog carries no native severity field (severity_source=none); error rates are intentionally omitted rather than invented.",
    ],
}

EARLY_SIGNAL_SUMMARY: dict[str, str] = {
    "hdfs": (
        "Replica-count deviations from the 3-replica baseline, WriteBlock IOException / PacketResponder Interrupted "
        "templates, abrupt block-length drops (e.g., 6 events vs 21.2 baseline), and unseen templates precede block failure."
    ),
    "openstack": (
        "VM spawn/build latency spikes above the 20.4s baseline (up to 51.6s), prolonged VM lifecycle durations (>44s median), "
        "and incomplete VM start-without-spawn sequences signal degraded hypervisor/compute behavior."
    ),
    "apache": (
        "Bursts of mod_jk child workerEnv error states, worker SIGTERM restart waves, and sudden 300x-680x hourly volume "
        "spikes above the median (e.g., Nov 2005 mod_jk storms and Jul 2005 404 floods) indicate service degradation."
    ),
    "linux": (
        "rpc.statd format-string exploit signatures (gethostbyname), SSH/PAM authentication brute-force bursts, and "
        "kernel Out-of-Memory (OOM) process kills (10,404 lines overall) are the primary risk indicators."
    ),
}


def _safe_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    except (TypeError, ValueError):
        return None


class LogAnalysisAgent:
    """Day 1 Log Analysis Agent operating strictly on isolated per-dataset artifacts."""

    def __init__(self, processed_dir: Path | None = None) -> None:
        self.processed_dir = Path(processed_dir) if processed_dir else PROCESSED_DIR

    def _ds_dir(self, dataset: str) -> Path:
        if dataset not in DATASETS:
            raise ValueError(f"Unsupported dataset '{dataset}'. Choose from {DATASETS}.")
        return self.processed_dir / dataset

    def explore(self, dataset: str) -> dict[str, Any]:
        """Step 1 & 2: Return verified dataset exploration & parsing profile."""
        d = self._ds_dir(dataset)
        prof = _safe_json(d / "dataset_profile.json")
        prep = _safe_json(d / "parse_report.json")
        eda = _safe_json(d / "eda_summary.json")
        summary = _safe_json(self.processed_dir / "day1_summary.json")["datasets"][dataset]

        return {
            "dataset": dataset,
            "total_logs": summary["total_logs"],
            "parse_success_rate": summary["parse_success_rate"],
            "strict_header_parse_rate": summary["strict_header_parse_rate"],
            "time_range": summary["time_range"],
            "template_count": summary["template_count"],
            "service_cardinality": eda["service_cardinality"],
            "top_services": list(eda["service_distribution_top20"].items())[:8],
            "level_counts": eda["level_counts"],
            "primary_unit": prof.get("unit_decision", {}).get("primary_unit")
            or ("entity" if dataset in ("hdfs", "openstack") else "time_window"),
            "data_quality_findings": DATA_QUALITY_NOTES[dataset],
            "top_templates": prep.get("top_20_templates", [])[:5],
        }

    def discover_key_events_and_metrics(self, dataset: str) -> dict[str, Any]:
        """Step 3: Catalog key operational events and compute baseline metrics."""
        d = self._ds_dir(dataset)
        eda = _safe_json(d / "eda_summary.json")
        summary = _safe_json(self.processed_dir / "day1_summary.json")["datasets"][dataset]
        tdf = pq.read_table(d / "templates.parquet").to_pandas()
        trends = pq.read_table(d / "metric_trends.parquet").to_pandas()

        # 1. Key Events Catalog
        key_events: dict[str, Any] = {
            "original_severity_errors": {
                "label": "Original Severity: ERROR / CRITICAL",
                "total_events": int(summary["error_count"]),
                "template_count": None,
                "note": (
                    "HDFS logs contain only INFO/WARN (0 ERROR lines)."
                    if dataset == "hdfs"
                    else ("Linux syslog has no native severity column." if dataset == "linux" else "From native log severity.")
                ),
                "top_examples": [],
            },
            "original_severity_warnings": {
                "label": "Original Severity: WARN",
                "total_events": int(summary["warn_count"]),
                "template_count": None,
                "note": "Linux syslog has no native severity column." if dataset == "linux" else "From native log severity.",
                "top_examples": [],
            },
        }

        for key, (label, pat) in EVENT_CATEGORY_PATTERNS.items():
            mask = tdf["template"].astype(str).apply(lambda s: bool(pat.search(s)))
            sub = tdf[mask].sort_values("count_total", ascending=False)
            examples = [
                {
                    "template_id": int(r["template_id"]),
                    "count": int(r["count_total"]),
                    "template": str(r["template"]),
                }
                for _, r in sub.head(3).iterrows()
            ]
            key_events[key] = {
                "label": label,
                "total_events": int(sub["count_total"].sum()) if not sub.empty else 0,
                "template_count": int(len(sub)),
                "top_examples": examples,
            }

        # 2. Baseline Metrics (volume, error/warn rate, response time / numeric value, unit duration)
        vs = eda["volume_stats"]
        baseline_metrics: dict[str, Any] = {
            "bucket_seconds": int(eda["bucket_seconds"]),
            "n_buckets": int(eda["n_buckets"]),
            "log_volume_per_bucket": {
                "median": _safe_float(vs["median"]),
                "q25": _safe_float(vs["q25"]),
                "q75": _safe_float(vs["q75"]),
                "p99": _safe_float(vs["p99"]),
                "max": _safe_float(vs["max"]),
                "burst_threshold": _safe_float(vs["burst_threshold"]),
            },
            "error_rate_per_bucket": {
                "available": dataset not in ("linux", "hdfs"),
                "mean": _safe_float(trends["error_rate"].mean()) if dataset not in ("linux", "hdfs") else None,
                "p95": _safe_float(trends["error_rate"].quantile(0.95)) if dataset not in ("linux", "hdfs") else None,
                "max": _safe_float(trends["error_rate"].max()) if dataset not in ("linux", "hdfs") else None,
                "note": (
                    "HDFS has 0 ERROR lines; track warn_rate instead."
                    if dataset == "hdfs"
                    else ("Linux syslog has no native severity column." if dataset == "linux" else "Fraction of ERROR lines per bucket.")
                ),
            },
            "warn_rate_per_bucket": {
                "available": dataset != "linux",
                "mean": _safe_float(trends["warn_rate"].mean()) if dataset != "linux" else None,
                "p95": _safe_float(trends["warn_rate"].quantile(0.95)) if dataset != "linux" else None,
                "max": _safe_float(trends["warn_rate"].max()) if dataset != "linux" else None,
            },
        }

        # Numeric metric (response time / latency / block size) & duration from event_windows if on disk
        ew_path = d / "event_windows.parquet"
        numeric_metric: dict[str, Any] = {"available": False, "metric_name": None, "unit": None}
        duration_metric: dict[str, Any] = {"available": False}
        if ew_path.exists():
            ew = pq.read_table(ew_path, columns=["unit_type", "value_mean", "value_max", "duration_s", "n_logs"]).to_pandas()
            if dataset == "openstack":
                ent = ew[ew["unit_type"] == "entity"]
                s_val = ent["value_max"].dropna()
                if not s_val.empty:
                    numeric_metric = {
                        "available": True,
                        "metric_name": "VM Spawn / Request Latency (value_max)",
                        "unit": "seconds",
                        "count": int(len(s_val)),
                        "mean": _safe_float(s_val.mean()),
                        "median": _safe_float(s_val.median()),
                        "p95": _safe_float(s_val.quantile(0.95)),
                        "p99": _safe_float(s_val.quantile(0.99)),
                        "max": _safe_float(s_val.max()),
                    }
                s_dur = ent["duration_s"].dropna()
                if not s_dur.empty:
                    duration_metric = {
                        "available": True,
                        "unit": "seconds",
                        "median": _safe_float(s_dur.median()),
                        "p95": _safe_float(s_dur.quantile(0.95)),
                        "max": _safe_float(s_dur.max()),
                    }
            elif dataset == "hdfs":
                s_val = ew["value_max"].dropna()
                if not s_val.empty:
                    numeric_metric = {
                        "available": True,
                        "metric_name": "HDFS Block Size (value_max)",
                        "unit": "bytes",
                        "count": int(len(s_val)),
                        "mean": _safe_float(s_val.mean()),
                        "median": _safe_float(s_val.median()),
                        "p95": _safe_float(s_val.quantile(0.95)),
                        "p99": _safe_float(s_val.quantile(0.99)),
                        "max": _safe_float(s_val.max()),
                    }
                s_dur = ew["duration_s"].dropna()
                if not s_dur.empty:
                    duration_metric = {
                        "available": True,
                        "unit": "seconds",
                        "median": _safe_float(s_dur.median()),
                        "p95": _safe_float(s_dur.quantile(0.95)),
                        "max": _safe_float(s_dur.max()),
                    }
            else:
                numeric_metric = {
                    "available": False,
                    "metric_name": None,
                    "unit": None,
                    "note": f"Raw {dataset.upper()} logs do not contain numeric response-time or CPU/memory telemetry columns.",
                }
                duration_metric = {
                    "available": True,
                    "unit": "seconds",
                    "median": 3600.0,
                    "p95": 3600.0,
                    "max": 3600.0,
                    "note": "Fixed 1-hour aggregation window.",
                }
        else:
            # Fallback to precomputed day1_insights.json when running from a lightweight clone
            ins_path = self.processed_dir / "day1_insights.json"
            if ins_path.exists():
                cached = _safe_json(ins_path).get("datasets", {}).get(dataset, {})
                bm = cached.get("baseline_metrics", {})
                numeric_metric = bm.get("response_time_or_numeric_metric", numeric_metric)
                duration_metric = bm.get("unit_duration_seconds", duration_metric)

        baseline_metrics["response_time_or_numeric_metric"] = numeric_metric
        baseline_metrics["unit_duration_seconds"] = duration_metric
        baseline_metrics["early_warning_bursts_count"] = len(eda.get("early_warning_burst_candidates", []))

        return {
            "dataset": dataset,
            "key_events": key_events,
            "baseline_metrics": baseline_metrics,
        }

    def get_top_anomalies_and_affected_services(self, dataset: str, top_k: int = 10) -> dict[str, Any]:
        """Step 4 & 5: List affected services/components and top anomalies with supporting evidence."""
        d = self._ds_dir(dataset)
        anom = pq.read_table(d / "anomaly_results.parquet").to_pandas()
        ev = pq.read_table(d / "evidence_records.parquet").to_pandas()

        total_flagged = int(len(anom))
        if total_flagged == 0:
            return {"dataset": dataset, "total_flagged": 0, "affected_services": [], "top_anomalies": []}

        # Affected Services / Components breakdown
        svc_series = anom["service_or_component"].fillna("unknown").astype(str)
        anom = anom.assign(_svc=svc_series)
        svc_rows = []
        for svc, grp in anom.groupby("_svc"):
            svc_rows.append(
                {
                    "service_or_component": svc,
                    "flagged_anomalies": int(len(grp)),
                    "share_pct": round(100.0 * len(grp) / total_flagged, 2),
                    "critical_count": int((grp["risk_level"].astype(str) == "critical").sum()),
                    "high_count": int((grp["risk_level"].astype(str) == "high").sum()),
                    "max_score": _safe_float(grp["anomaly_score"].max()),
                    "top_category": str(grp["anomaly_category"].mode().iloc[0]) if not grp.empty else "other",
                }
            )
        svc_rows.sort(key=lambda r: (-r["flagged_anomalies"], -(r["max_score"] or 0.0)))

        # Prefer test split first when available (HDFS/OpenStack), then highest score
        sort_df = anom.copy()
        sort_df["_is_test"] = (sort_df["split"].astype(str) == "test").astype(int)
        top_df = sort_df.sort_values(["_is_test", "anomaly_score", "rule_override"], ascending=[False, False, False]).head(top_k)

        ev_by_aid = {
            aid: grp.sort_values("rank").head(2)
            for aid, grp in ev[ev["anomaly_id"].isin(top_df["anomaly_id"])].groupby("anomaly_id")
        }

        top_anomalies = []
        for _, r in top_df.iterrows():
            aid = str(r["anomaly_id"])
            ev_grp = ev_by_aid.get(aid)
            snippets = []
            if ev_grp is not None:
                for _, er in ev_grp.iterrows():
                    snippets.append(
                        {
                            "log_id": str(er["log_id"]),
                            "template_id": int(er["template_id"]),
                            "detector": str(er["detector_name"]),
                            "message": str(er["message"])[:160],
                        }
                    )
            top_anomalies.append(
                {
                    "anomaly_id": aid,
                    "unit_id": str(r["unit_id"]),
                    "entity_id": None if pd.isna(r["entity_id"]) else str(r["entity_id"]),
                    "service_or_component": str(r["_svc"]),
                    "split": str(r["split"]),
                    "timestamp": None if pd.isna(r["timestamp"]) else str(r["timestamp"]),
                    "anomaly_score": _safe_float(r["anomaly_score"]),
                    "risk_level": str(r["risk_level"]),
                    "anomaly_category": str(r["anomaly_category"]),
                    "rule_override": bool(r["rule_override"]),
                    "explanation": str(r["explanation"]),
                    "evidence_snippets": snippets,
                }
            )

        return {
            "dataset": dataset,
            "total_flagged": total_flagged,
            "affected_services": svc_rows,
            "top_anomalies": top_anomalies,
        }

    def detect_live(self, dataset: str, raw_lines: list[str]) -> dict[str, Any]:
        """Run frozen read-only inference on new raw log lines."""
        return score_raw_lines(dataset, raw_lines)

    def investigate_rca(
        self,
        dataset: str = "hdfs",
        split: str | None = "test",
        block_ids: list[str] | None = None,
        limit: int | None = 50,
    ) -> dict[str, Any]:
        """Run Root Cause Analysis over processed artifacts for any supported dataset."""
        engine = RCAEngine(processed_root=self.processed_dir)
        return engine.analyze_processed(
            dataset_name=dataset,
            split=split,
            block_ids=block_ids,
            limit=limit,
        ).to_dict()

    def investigate_live_rca(
        self,
        dataset: str,
        raw_lines: list[str],
        target_block_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run anomaly detection + Root Cause Analysis on live raw log lines."""
        engine = RCAEngine(processed_root=self.processed_dir)
        return engine.analyze_raw_lines(
            raw_lines=raw_lines,
            dataset_name=dataset,
            target_block_ids=target_block_ids,
        ).to_dict()

    def export_rca_report(
        self,
        report: dict[str, Any],
        output_path: Path,
        fmt: str | None = None,
    ) -> Path:
        """Export an RCA + Prevention Measures report to Markdown, HTML, or JSON."""
        return export_rca_report(report, output_path=output_path, fmt=fmt)

    def build_insights_payload(self, top_k: int = 10) -> dict[str, Any]:
        """Aggregate Day 1 Checkpoint insights across all four isolated datasets."""
        summary = _safe_json(self.processed_dir / "day1_summary.json")
        payload: dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "agent": "LogPulse Day 1 LogAnalysisAgent (DAHAD)",
            "checkpoint_question": (
                "Show us how you explored the logs, what key patterns you found, "
                "and what early signals indicate risk."
            ),
            "day2_readiness": {
                "handoff_doc": "logpulse/DAY2_HANDOFF.md",
                "summary_artifact": "logpulse/data/processed/day1_summary.json",
                "insights_artifact": "logpulse/data/processed/day1_insights.json",
                "correlation_guardrail": (
                    "Day 2 correlation and prediction agents must operate strictly within one dataset "
                    "using anomaly_results.parquet and evidence_records.parquet."
                ),
            },
            "datasets": {},
        }

        for ds in DATASETS:
            exp = self.explore(ds)
            kev = self.discover_key_events_and_metrics(ds)
            top = self.get_top_anomalies_and_affected_services(ds, top_k=top_k)
            payload["datasets"][ds] = {
                "exploration": exp,
                "key_events": kev["key_events"],
                "baseline_metrics": kev["baseline_metrics"],
                "affected_services": top["affected_services"],
                "top_anomalies": top["top_anomalies"],
                "early_warning_signal_summary": EARLY_SIGNAL_SUMMARY[ds],
                "headline_evaluation": summary["datasets"][ds]["headline_evaluation"],
                "caveats": summary["datasets"][ds]["caveats"],
            }
        return payload

    def export_day1_artifacts(self, top_k: int = 10) -> tuple[Path, Path]:
        """Write data/processed/day1_insights.json and DAY1_INSIGHTS_REPORT.md."""
        payload = self.build_insights_payload(top_k=top_k)
        json_path = self.processed_dir / "day1_insights.json"
        json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

        md_path = PROJECT_ROOT / "DAY1_INSIGHTS_REPORT.md"
        md_path.write_text(self._render_markdown_report(payload), encoding="utf-8")
        return json_path, md_path

    def _render_markdown_report(self, payload: dict[str, Any]) -> str:
        lines: list[str] = [
            "# LogPulse — Day 1 Findings, Key Events & Checkpoint Report",
            "",
            f"> **Day 1 Checkpoint:** *\"{payload['checkpoint_question']}\"*",
            "",
            "---",
            "",
            "## 1. Executive Summary (Across 4 Isolated LogHub Datasets)",
            "",
            "| Dataset | Logs Parsed | Parse Rate | Templates | Flagged Anomalies | Top Affected Service | Primary Early-Warning Signal |",
            "| :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]

        for ds in DATASETS:
            d = payload["datasets"][ds]
            exp = d["exploration"]
            top_svc = d["affected_services"][0]["service_or_component"] if d["affected_services"] else "N/A"
            top_svc_cnt = d["affected_services"][0]["flagged_anomalies"] if d["affected_services"] else 0
            tot_flag = sum(s["flagged_anomalies"] for s in d["affected_services"])
            sig_short = {
                "hdfs": "Exception templates, replica deviation, unseen templates",
                "openstack": "VM spawn/lifecycle latency spikes (>20.4s baseline)",
                "apache": "mod_jk worker fault storms, SIGTERM restarts, 300x-680x bursts",
                "linux": "rpc.statd exploit, SSH auth brute-force, kernel OOM kills",
            }[ds]
            lines.append(
                f"| **{ds.upper()}** | {exp['total_logs']:,} | {100.0 * exp['parse_success_rate']:.1f}% | "
                f"{exp['template_count']} | {tot_flag:,} | `{top_svc}` ({top_svc_cnt:,}) | {sig_short} |"
            )

        lines += [
            "",
            "---",
            "",
            "## 2. How We Explored the Logs (Data-Quality Findings)",
            "",
        ]
        for ds in DATASETS:
            d = payload["datasets"][ds]
            exp = d["exploration"]
            lines.append(f"### {ds.upper()} (`{exp['time_range']['min']}` → `{exp['time_range']['max']}`)")
            for note in exp["data_quality_findings"]:
                lines.append(f"- {note}")
            lines.append("")

        lines += [
            "---",
            "",
            "## 3. Key Events & Baseline Metrics Discovered",
            "",
        ]
        for ds in DATASETS:
            d = payload["datasets"][ds]
            bm = d["baseline_metrics"]
            ke = d["key_events"]
            vol = bm["log_volume_per_bucket"]
            num = bm["response_time_or_numeric_metric"]
            lines.append(f"### {ds.upper()}")
            lines.append(
                f"- **Volume Baseline ({bm['bucket_seconds']}s buckets, n={bm['n_buckets']}):** "
                f"median `{vol['median']}`, p99 `{vol['p99']}`, max `{vol['max']}` (burst threshold `{vol['burst_threshold']}`)."
            )
            if bm["error_rate_per_bucket"]["available"]:
                er = bm["error_rate_per_bucket"]
                lines.append(f"- **Error Rate Baseline:** mean `{er['mean']}`, p95 `{er['p95']}`, max `{er['max']}`.")
            elif bm["warn_rate_per_bucket"]["available"]:
                wr = bm["warn_rate_per_bucket"]
                lines.append(f"- **Warning Rate Baseline:** mean `{wr['mean']}`, p95 `{wr['p95']}`, max `{wr['max']}` ({bm['error_rate_per_bucket']['note']}).")
            else:
                lines.append(f"- **Severity Rate:** {bm['error_rate_per_bucket']['note']}")

            if num.get("available"):
                lines.append(
                    f"- **{num['metric_name']}:** median `{num['median']:,.2f}` {num['unit']}, "
                    f"p95 `{num['p95']:,.2f}`, max `{num['max']:,.2f}` {num['unit']}."
                )
            else:
                lines.append(f"- **Response Time / Telemetry:** {num.get('note', 'Not present in raw logs.')}")

            lines += [
                "",
                "| Key Event Category | Event Count | Matching Templates | Example Pattern |",
                "| :--- | ---: | ---: | :--- |",
            ]
            for cat_key in [
                "original_severity_errors",
                "original_severity_warnings",
                "errors_and_exceptions",
                "restarts_and_lifecycle",
                "slow_requests_and_latency",
                "timeouts_and_interruptions",
                "resource_and_memory",
                "security_and_auth",
            ]:
                evc = ke[cat_key]
                if evc["total_events"] == 0 and cat_key not in ("original_severity_errors", "original_severity_warnings"):
                    continue
                tcnt = "-" if evc["template_count"] is None else str(evc["template_count"])
                ex = evc["top_examples"][0]["template"][:80] if evc["top_examples"] else evc.get("note", "-")
                lines.append(f"| {evc['label']} | {evc['total_events']:,} | {tcnt} | `{ex}` |")
            lines.append("")

        lines += [
            "---",
            "",
            "## 4. Top Anomalies, Affected Services & Early-Warning Signals",
            "",
        ]
        for ds in DATASETS:
            d = payload["datasets"][ds]
            lines.append(f"### {ds.upper()}")
            lines.append(f"**Early Risk Indicators:** {d['early_warning_signal_summary']}")
            lines.append("")
            lines.append("**Affected Services / Components (Flagged Anomalies):**")
            lines.append("")
            lines.append("| Service / Component | Flagged Anomalies | Share | Critical | High | Max Score | Dominant Category |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
            for s in d["affected_services"][:6]:
                lines.append(
                    f"| `{s['service_or_component']}` | {s['flagged_anomalies']:,} | {s['share_pct']:.1f}% | "
                    f"{s['critical_count']:,} | {s['high_count']:,} | {s['max_score']:.4f} | `{s['top_category']}` |"
                )
            lines.append("")
            lines.append("**Top 5 Highlighted Anomalies (with Evidence):**")
            lines.append("")
            for a in d["top_anomalies"][:5]:
                ev_txt = a["evidence_snippets"][0]["message"] if a["evidence_snippets"] else "See evidence_records.parquet"
                lines.append(
                    f"- **`{a['unit_id']}`** (`{a['service_or_component']}` | `{a['risk_level'].upper()}` | "
                    f"score `{a['anomaly_score']:.4f}` | `{a['anomaly_category']}`): {a['explanation']}  \n"
                    f"  *Evidence snippet:* `{ev_txt}`"
                )
            lines.append("")

        lines += [
            "---",
            "",
            "## 5. Readiness for Day 2 (Correlation & Prediction)",
            "",
            "- **Machine-Readable Interface:** Day 2 agents read strictly from `data/processed/<dataset>/anomaly_results.parquet`, `evidence_records.parquet`, `day1_summary.json`, and `day1_insights.json` (zero raw-log parsing needed).",
            "- **Contract & Guardrails:** See [`DAY2_HANDOFF.md`](DAY2_HANDOFF.md) for primary/foreign keys and strict single-dataset correlation rules.",
            "- **Interactive & CLI Verification:** Run `streamlit run app/dashboard.py` (8 pages including **Day 1 Checkpoint & Insights** and **Test Live Input**), `python run_agent.py --mode checkpoint`, or `python score_input.py --dataset hdfs --file samples/hdfs_demo.log`.",
            "",
        ]
        return "\n".join(lines)
