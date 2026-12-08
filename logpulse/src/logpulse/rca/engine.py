"""Main orchestrator for the LogPulse Root Cause Analysis (RCA) engine across all datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from logpulse.common.io import PROCESSED_DIR
from logpulse.inference.bundle import score_raw_lines
from logpulse.rca.correlator import correlate_blocks_into_incidents
from logpulse.rca.evidence_extractor import (
    extract_from_processed_dataset,
    extract_from_raw_score_result,
)
from logpulse.rca.investigator import UNKNOWN_ROOT_CAUSE, investigate_incident
from logpulse.rca.models import IncidentRCAResult, RCAReport
from logpulse.rca.prevention import aggregate_prevention_measures

SUPPORTED_DATASETS = ("hdfs", "openstack", "apache", "linux")


class RCAEngine:
    """End-to-end Root Cause Analysis engine for HDFS, OpenStack, Apache, and Linux."""

    def __init__(
        self,
        processed_root: Path = PROCESSED_DIR,
        time_window_seconds: float = 60.0,
        burst_window_seconds: float = 15.0,
        context_lines: int = 3,
        context_seconds: float = 5.0,
    ) -> None:
        self.processed_root = Path(processed_root)
        self.time_window_seconds = time_window_seconds
        self.burst_window_seconds = burst_window_seconds
        self.context_lines = context_lines
        self.context_seconds = context_seconds

    def analyze_raw_lines(
        self,
        raw_lines: list[str],
        dataset_name: str = "hdfs",
        bundle: dict[str, Any] | None = None,
        score_result: dict[str, Any] | None = None,
        target_block_ids: list[str] | None = None,
    ) -> RCAReport:
        """Run full RCA on raw log lines for any supported dataset."""
        if dataset_name not in SUPPORTED_DATASETS:
            raise ValueError(f"Unsupported dataset '{dataset_name}'. Choose from {SUPPORTED_DATASETS}.")

        res = score_result or score_raw_lines(
            dataset_name,
            raw_lines,
            bundle=bundle,
            processed_root=self.processed_root,
        )
        contexts = extract_from_raw_score_result(
            res,
            dataset_name=dataset_name,
            target_block_ids=target_block_ids,
            include_unflagged_targets=bool(target_block_ids),
            context_lines=self.context_lines,
            context_seconds=self.context_seconds,
        )
        return self._run_correlation_and_investigation(
            contexts=contexts,
            dataset_name=dataset_name,
            source_mode="raw_logs",
            extra_meta={
                "total_input_lines": len(res.get("parsed_lines", [])),
                "total_units_scored": len(res.get("units", [])),
            },
        )

    def analyze_processed(
        self,
        dataset_name: str = "hdfs",
        split: str | None = "test",
        block_ids: list[str] | None = None,
        limit: int | None = 200,
    ) -> RCAReport:
        """Run RCA on precomputed processed artifacts for any supported dataset."""
        if dataset_name not in SUPPORTED_DATASETS:
            raise ValueError(f"Unsupported dataset '{dataset_name}'. Choose from {SUPPORTED_DATASETS}.")

        contexts, source_mode = extract_from_processed_dataset(
            dataset_name=dataset_name,
            processed_root=self.processed_root,
            split=split,
            block_ids=block_ids,
            limit=limit,
            context_lines=self.context_lines,
            context_seconds=max(self.context_seconds, 10.0),
        )
        return self._run_correlation_and_investigation(
            contexts=contexts,
            dataset_name=dataset_name,
            source_mode=source_mode,
            extra_meta={"split": split, "limit": limit},
        )

    def _run_correlation_and_investigation(
        self,
        contexts: list[Any],
        dataset_name: str,
        source_mode: str,
        extra_meta: dict[str, Any],
    ) -> RCAReport:
        incidents = correlate_blocks_into_incidents(
            contexts,
            dataset_name=dataset_name,
            time_window_seconds=self.time_window_seconds,
            burst_window_seconds=self.burst_window_seconds,
        )
        results: list[IncidentRCAResult] = [
            investigate_incident(inc, dataset_name=dataset_name) for inc in incidents
        ]
        unknown_cnt = sum(1 for r in results if r.primary_root_cause == UNKNOWN_ROOT_CAUSE)

        cause_counts: dict[str, int] = {}
        conf_counts: dict[str, int] = {}
        for r in results:
            cause_counts[r.primary_category] = cause_counts.get(r.primary_category, 0) + 1
            conf_counts[r.confidence_level] = conf_counts.get(r.confidence_level, 0) + 1

        prevention_summary = aggregate_prevention_measures(results)

        return RCAReport(
            dataset_name=dataset_name,
            source_mode=source_mode,
            total_anomalous_blocks=len(contexts),
            total_incidents=len(results),
            unknown_or_insufficient_count=unknown_cnt,
            results=results,
            prevention_summary=prevention_summary,
            metadata={
                **extra_meta,
                "time_window_seconds": self.time_window_seconds,
                "burst_window_seconds": self.burst_window_seconds,
                "cause_category_counts": cause_counts,
                "confidence_level_counts": conf_counts,
            },
        )


def investigate_logs(
    dataset_name: str,
    raw_lines: list[str],
    processed_root: Path = PROCESSED_DIR,
    target_block_ids: list[str] | None = None,
) -> RCAReport:
    """Convenience wrapper to run RCA on raw log lines for any supported dataset."""
    return RCAEngine(processed_root=processed_root).analyze_raw_lines(
        raw_lines=raw_lines,
        dataset_name=dataset_name,
        target_block_ids=target_block_ids,
    )


def investigate_processed(
    dataset_name: str,
    processed_root: Path = PROCESSED_DIR,
    split: str | None = "test",
    block_ids: list[str] | None = None,
    limit: int | None = 200,
) -> RCAReport:
    """Convenience wrapper to run RCA on processed artifacts for any supported dataset."""
    return RCAEngine(processed_root=processed_root).analyze_processed(
        dataset_name=dataset_name,
        split=split,
        block_ids=block_ids,
        limit=limit,
    )


def investigate_hdfs_logs(
    raw_lines: list[str],
    processed_root: Path = PROCESSED_DIR,
    target_block_ids: list[str] | None = None,
) -> RCAReport:
    """Convenience wrapper to run HDFS RCA on raw log lines."""
    return investigate_logs("hdfs", raw_lines, processed_root=processed_root, target_block_ids=target_block_ids)


def investigate_hdfs_processed(
    processed_root: Path = PROCESSED_DIR,
    split: str | None = "test",
    block_ids: list[str] | None = None,
    limit: int | None = 200,
) -> RCAReport:
    """Convenience wrapper to run HDFS RCA on precomputed processed artifacts."""
    return investigate_processed("hdfs", processed_root=processed_root, split=split, block_ids=block_ids, limit=limit)
