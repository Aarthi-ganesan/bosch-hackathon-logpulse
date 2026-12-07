"""Rule detector family: explicit, documented, baseline-justified domain rules.

Every rule records its observed-log justification, baseline-derived threshold,
expected false-alarm behavior, and whether it acts as a critical rule override.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from logpulse.common.io import config_hash


def _template_col_indices(
    tmpl_df: pd.DataFrame,
    tid_to_col: dict[int, int],
    patterns: list[str],
) -> list[int]:
    rx = re.compile("|".join(patterns), re.I)
    cols: list[int] = []
    for _, r in tmpl_df.iterrows():
        tid = int(r["template_id"])
        if tid in tid_to_col and rx.search(str(r["template"])):
            cols.append(tid_to_col[tid])
    return sorted(set(cols))


def _sum_cols(X: csr_matrix, cols: list[int]) -> np.ndarray:
    if not cols:
        return np.zeros(X.shape[0], dtype=np.float64)
    return np.asarray(X[:, cols].sum(axis=1)).ravel().astype(np.float64)


def run_rule_detectors(
    dataset_name: str,
    ew_df: pd.DataFrame,
    X_counts: csr_matrix,
    tmpl_df: pd.DataFrame,
    tid_to_col: dict[int, int],
    baseline_mask: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (detector_results, documented_rule_specs)."""
    phash = config_hash({"dataset": dataset_name, "family": "rule", "v": "1.0"})
    results: list[dict[str, Any]] = []
    docs: list[dict[str, Any]] = []
    n_rows = len(ew_df)

    if dataset_name == "hdfs":
        # Rule 1: Documented HDFS critical exception/failure templates (excluding routine serving disconnects)
        exc_cols = _template_col_indices(
            tmpl_df,
            tid_to_col,
            [
                r"writeBlock .* received exception",
                r"Unexpected error trying to delete block",
                r"Receiving empty packet for block",
                r"PacketResponder .* Interrupted",
                r"PacketResponder .* Exception",
                r"PendingReplicationMonitor timed out",
                r"does not belong to any file",
                r"Exception writing block",
                r"Exception in receiveBlock",
                r"Failed to transfer",
            ],
        )
        exc_cnt = _sum_cols(X_counts, exc_cols)
        results.append(
            {
                "detector_name": "rule_hdfs_exception_templates",
                "detector_family": "rule",
                "raw_score": exc_cnt,
                "observed_value": exc_cnt,
                "baseline_value": np.zeros(n_rows, dtype=np.float64),
                "threshold_fixed": 1.0,
                "is_critical_override": True,
                "model_version": "rule_v1",
                "params_hash": phash,
            }
        )
        docs.append(
            {
                "rule_name": "rule_hdfs_exception_templates",
                "dataset": "hdfs",
                "justification": "Observed HDFS_v1 exception templates (writeBlock IOException, Unexpected error trying to delete block, Receiving empty packet, PacketResponder Interrupted/Exception, PendingReplicationMonitor timeout, orphan addStoredBlock). Excludes routine 'Got exception while serving' (356k lines, frequent on normal blocks).",
                "threshold_derivation": "count >= 1 (0 in >99% of normal baseline blocks).",
                "is_critical_override": True,
                "expected_false_alarm_behaviour": "Very low FPR (<0.5%); isolated transient write/delete exceptions can occasionally recover on normal blocks.",
            }
        )

        # Rule 2: Abnormal block replication count (addStoredBlock != 3 or Receiving block != 3)
        add_cols = _template_col_indices(tmpl_df, tid_to_col, [r"addStoredBlock: blockMap updated"])
        add_cnt = _sum_cols(X_counts, add_cols)
        # Normal HDFS replication factor is 3 (verified from median on training baseline)
        base_rep = float(np.median(add_cnt[baseline_mask])) if baseline_mask.any() else 3.0
        rep_dev = np.abs(add_cnt - base_rep)
        results.append(
            {
                "detector_name": "rule_hdfs_replica_deviation",
                "detector_family": "rule",
                "raw_score": rep_dev,
                "observed_value": add_cnt,
                "baseline_value": np.full(n_rows, base_rep, dtype=np.float64),
                "threshold_fixed": 1.0,
                "is_critical_override": False,
                "model_version": "rule_v1",
                "params_hash": phash,
            }
        )
        docs.append(
            {
                "rule_name": "rule_hdfs_replica_deviation",
                "dataset": "hdfs",
                "justification": f"HDFS block replication baseline median is {base_rep:.0f} addStoredBlock updates per block; under-replication (<3) or over-replication (>3) indicates write failure or re-replication.",
                "threshold_derivation": f"|addStoredBlock_count - {base_rep:.0f}| >= 1 (derived from training baseline median).",
                "is_critical_override": False,
                "expected_false_alarm_behaviour": "Moderate recall booster; some normal blocks undergo benign re-replication, so NOT a critical override.",
            }
        )

    elif dataset_name == "openstack":
        unit_types = ew_df["unit_type"].astype(str).to_numpy()
        ent_mask = unit_types == "entity"
        base_ent = baseline_mask & ent_mask

        # Rule 1: Extreme operation latency or instance lifetime exceeding training p99.5
        vmax = np.nan_to_num(ew_df["value_max"].to_numpy(dtype=np.float64), nan=0.0)
        dur = np.nan_to_num(ew_df["duration_s"].to_numpy(dtype=np.float64), nan=0.0)
        p995_val = float(np.percentile(vmax[base_ent], 99.5)) if base_ent.any() else 30.0
        p995_dur = float(np.percentile(dur[base_ent], 99.5)) if base_ent.any() else 60.0
        ratio_v = vmax / max(p995_val, 1e-6)
        ratio_d = dur / max(p995_dur, 1e-6)
        lat_score = np.where(ent_mask, np.maximum(ratio_v, ratio_d), vmax / max(float(np.percentile(vmax[baseline_mask & ~ent_mask], 99.5)) if (baseline_mask & ~ent_mask).any() else 1.0, 1e-6))
        results.append(
            {
                "detector_name": "rule_openstack_extreme_latency",
                "detector_family": "rule",
                "raw_score": lat_score,
                "observed_value": np.where(ent_mask, np.maximum(vmax, dur), vmax),
                "baseline_value": np.where(ent_mask, p995_val, 0.25),
                "threshold_fixed": 1.0,
                "is_critical_override": False,
                "model_version": "rule_v1",
                "params_hash": phash,
            }
        )
        docs.append(
            {
                "rule_name": "rule_openstack_extreme_latency",
                "dataset": "openstack",
                "justification": "OpenStack abnormal.log has 0 ERROR/CRITICAL lines; injected VM anomalies manifest as slow spawn/build or abnormal instance lifecycle durations.",
                "threshold_derivation": f"ratio > 1.0 against training baseline p99.5 (value_max p99.5={p995_val:.2f}s, duration p99.5={p995_dur:.2f}s).",
                "is_critical_override": False,
                "expected_false_alarm_behaviour": "~0.5% baseline trigger rate on normal instances.",
            }
        )

        # Rule 2: Incomplete VM lifecycle (spawned/started without destroy OR error/critical lines)
        start_cols = _template_col_indices(tmpl_df, tid_to_col, [r"Creating image", r"VM Started"])
        spawn_cols = _template_col_indices(tmpl_df, tid_to_col, [r"Instance spawned successfully"])
        n_start = _sum_cols(X_counts, start_cols)
        n_spawn = _sum_cols(X_counts, spawn_cols)
        n_err = ew_df["n_error"].to_numpy(dtype=np.float64)
        incomplete = np.where(ent_mask & (n_start > 0) & (n_spawn == 0), 1.0, 0.0)
        rule2_score = incomplete + np.minimum(n_err, 5.0)
        results.append(
            {
                "detector_name": "rule_openstack_lifecycle_or_error",
                "detector_family": "rule",
                "raw_score": rule2_score,
                "observed_value": rule2_score,
                "baseline_value": np.zeros(n_rows, dtype=np.float64),
                "threshold_fixed": 1.0,
                "is_critical_override": True,
                "model_version": "rule_v1",
                "params_hash": phash,
            }
        )
        docs.append(
            {
                "rule_name": "rule_openstack_lifecycle_or_error",
                "dataset": "openstack",
                "justification": "Flags VM instances that begin creation/start without reaching 'Instance spawned successfully' or units with ERROR/CRITICAL tracebacks.",
                "threshold_derivation": "incomplete_spawn == 1 or n_error >= 1 (0 in >99% of training baseline units).",
                "is_critical_override": True,
                "expected_false_alarm_behaviour": "Low FPR; boundary instances truncated at file start/end may trigger incomplete_spawn.",
            }
        )

    elif dataset_name == "apache":
        # Rule 1: Error count burst exceeding training p99
        n_err = ew_df["n_error"].to_numpy(dtype=np.float64)
        err_p99 = max(float(np.percentile(n_err[baseline_mask], 99)), 10.0)
        results.append(
            {
                "detector_name": "rule_apache_error_burst",
                "detector_family": "rule",
                "raw_score": n_err / err_p99,
                "observed_value": n_err,
                "baseline_value": np.full(n_rows, err_p99, dtype=np.float64),
                "threshold_fixed": 1.0,
                "is_critical_override": False,
                "model_version": "rule_v1",
                "params_hash": phash,
            }
        )
        docs.append(
            {
                "rule_name": "rule_apache_error_burst",
                "dataset": "apache",
                "justification": "Routine [error] lines make up 73.2% of Apache.log, so individual errors are normal; sustained hourly error bursts above training p99 indicate scanning, misconfiguration, or service degradation.",
                "threshold_derivation": f"n_error >= train_p99 ({err_p99:.1f} errors/hour).",
                "is_critical_override": False,
                "expected_false_alarm_behaviour": "~1% of normal hours exceed p99.",
            }
        )

        # Rule 2: mod_jk worker error state / SIGTERM crash storm exceeding training p99
        wk_cols = _template_col_indices(
            tmpl_df,
            tid_to_col,
            [r"workerEnv in error state", r"still did not exit, sending a SIGTERM", r"Factory error creating"],
        )
        wk_cnt = _sum_cols(X_counts, wk_cols)
        wk_p99 = max(float(np.percentile(wk_cnt[baseline_mask], 99)), 5.0)
        results.append(
            {
                "detector_name": "rule_apache_worker_fault",
                "detector_family": "rule",
                "raw_score": wk_cnt / wk_p99,
                "observed_value": wk_cnt,
                "baseline_value": np.full(n_rows, wk_p99, dtype=np.float64),
                "threshold_fixed": 1.5,
                "is_critical_override": True,
                "model_version": "rule_v1",
                "params_hash": phash,
            }
        )
        docs.append(
            {
                "rule_name": "rule_apache_worker_fault",
                "dataset": "apache",
                "justification": "Counts hourly mod_jk workerEnv error states, forced SIGTERM worker kills, and Factory creation failures observed in Apache.log.",
                "threshold_derivation": f"count >= 1.5 * train_p99 ({1.5 * wk_p99:.1f}/hour).",
                "is_critical_override": True,
                "expected_false_alarm_behaviour": "<0.5% FPR on normal baseline; fires on genuine worker-pool meltdowns.",
            }
        )

    elif dataset_name == "linux":
        # Rule 1: Authentication brute-force / exploit payload (security_pattern)
        auth_cols = _template_col_indices(
            tmpl_df,
            tid_to_col,
            [r"authentication failure", r"check pass; user unknown", r"Authentication failed from"],
        )
        exploit_cols = _template_col_indices(tmpl_df, tid_to_col, [r"gethostbyname error for <PAYLOAD>"])
        auth_cnt = _sum_cols(X_counts, auth_cols)
        exp_cnt = _sum_cols(X_counts, exploit_cols)
        auth_p99 = max(float(np.percentile(auth_cnt[baseline_mask], 99)), 10.0)
        sec_score = (auth_cnt / auth_p99) + 2.0 * (exp_cnt > 0).astype(np.float64)
        results.append(
            {
                "detector_name": "rule_linux_auth_security",
                "detector_family": "rule",
                "raw_score": sec_score,
                "observed_value": auth_cnt + exp_cnt,
                "baseline_value": np.full(n_rows, auth_p99, dtype=np.float64),
                "threshold_fixed": 1.0,
                "is_critical_override": True,
                "model_version": "rule_v1",
                "params_hash": phash,
            }
        )
        docs.append(
            {
                "rule_name": "rule_linux_auth_security",
                "dataset": "linux",
                "justification": "Flags hourly PAM/SSH/Kerberos authentication failure spikes above training p99 OR observed format-string exploit payloads ('gethostbyname error for <PAYLOAD>'). Tagged separately as security_pattern.",
                "threshold_derivation": f"auth_failures >= train_p99 ({auth_p99:.1f}/hour) OR exploit_payload >= 1.",
                "is_critical_override": True,
                "expected_false_alarm_behaviour": "~1% baseline trigger rate for auth bursts; 0% FP on exploit payload.",
            }
        )

        # Rule 2: Kernel reliability fault burst (OOM storm / Call Trace / page allocation failure)
        kern_cols = _template_col_indices(
            tmpl_df,
            tid_to_col,
            [r"Out of Memory: Killed process", r"Call Trace:", r"page allocation failure"],
        )
        kern_cnt = _sum_cols(X_counts, kern_cols)
        kern_p99 = max(float(np.percentile(kern_cnt[baseline_mask], 99)), 10.0)
        results.append(
            {
                "detector_name": "rule_linux_kernel_fault_burst",
                "detector_family": "rule",
                "raw_score": kern_cnt / kern_p99,
                "observed_value": kern_cnt,
                "baseline_value": np.full(n_rows, kern_p99, dtype=np.float64),
                "threshold_fixed": 1.0,
                "is_critical_override": False,
                "model_version": "rule_v1",
                "params_hash": phash,
            }
        )
        docs.append(
            {
                "rule_name": "rule_linux_kernel_fault_burst",
                "dataset": "linux",
                "justification": "Linux.log has 10,404 OOM lines (40.7%), so single OOMs cannot be alerted naively; flags sustained kernel OOM / Call Trace / page-allocation storms exceeding training p99.",
                "threshold_derivation": f"kernel_fault_count >= train_p99 ({kern_p99:.1f}/hour).",
                "is_critical_override": False,
                "expected_false_alarm_behaviour": "~1% baseline trigger rate; isolates severe kernel memory-exhaustion episodes.",
            }
        )

    return results, docs
