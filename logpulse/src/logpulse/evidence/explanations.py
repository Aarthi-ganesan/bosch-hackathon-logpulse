"""Deterministic template-based anomaly explanations strictly grounded in evidence values."""

from __future__ import annotations

from typing import Any


def classify_anomaly_category(
    dataset_name: str,
    fired_detectors: list[str],
    top_detector: str,
    n_new_templates: int,
) -> str:
    fired_set = set(fired_detectors)
    if dataset_name == "linux" and "rule_linux_auth_security" in fired_set:
        return "security_pattern"
    if "pattern_unseen_template" in fired_set or n_new_templates > 0:
        if top_detector == "pattern_unseen_template":
            return "unseen_pattern"
    if any(d.startswith("rule_") for d in fired_detectors):
        if "rule_hdfs_exception_templates" in fired_set or "rule_apache_worker_fault" in fired_set or "rule_linux_kernel_fault_burst" in fired_set:
            return "repeated_failure"
        if "rule_openstack_lifecycle_or_error" in fired_set or "rule_hdfs_replica_deviation" in fired_set:
            return "abnormal_sequence"
    if "pattern_rare_transitions" in fired_set or top_detector == "pattern_rare_transitions":
        return "abnormal_sequence"
    if any("volume" in d or "error_count" in d or "error_burst" in d or "length" in d for d in fired_detectors):
        return "frequency_spike"
    if "pattern_rare_template_burst" in fired_set or top_detector == "pattern_rare_template_burst":
        return "unseen_pattern"
    if top_detector in ("ml_iforest_counts", "ml_pca_recon"):
        return "abnormal_sequence"
    if "latency" in top_detector or "duration" in top_detector or "value" in top_detector:
        return "frequency_spike"
    return "other"


def generate_explanation(
    dataset_name: str,
    unit_id: str,
    anomaly_score: float,
    risk_level: str,
    category: str,
    rule_override: bool,
    top_detector: str,
    top_observed: float | None,
    top_baseline: float | None,
    fired_detectors: list[str],
    n_logs: int,
    n_error: int,
    n_new_templates: int,
) -> str:
    """Build factual, template-generated explanation strictly from measured numbers (no invented causes)."""
    parts = [
        f"[{dataset_name.upper()} | {risk_level.upper()} | score={anomaly_score:.3f}]",
        f"Unit {unit_id} flagged as {category} (n_logs={n_logs}, n_error={n_error}, n_new_templates={n_new_templates}).",
    ]
    if top_observed is not None and top_baseline is not None:
        parts.append(
            f"Lead signal: {top_detector} observed={top_observed:.3f} vs training baseline={top_baseline:.3f}."
        )
    else:
        parts.append(f"Lead signal: {top_detector}.")
    if fired_detectors:
        parts.append(f"Fired detectors ({len(fired_detectors)}): {', '.join(fired_detectors)}.")
    if rule_override:
        parts.append("Critical domain rule override applied.")
    return " ".join(parts)
