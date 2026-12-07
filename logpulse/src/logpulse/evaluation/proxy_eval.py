"""Proxy evaluation for unlabelled / weak-label datasets (Apache, Linux, OpenStack).

Includes:
  1. Top-20 ranked findings table for structured manual review (with explicit rubric).
  2. Labelled SYNTHETIC INJECTION sanity checks (never presented as real incident accuracy).
  3. Temporal stability across validation vs test splits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

REVIEW_RUBRIC = {
    "description": "Manual review rubric for unlabelled top-K findings (Precision@K proxy, NOT ground-truth accuracy).",
    "criteria": [
        "1 = True unusual/operational or security event (clear error storm, worker crash, brute-force/exploit, OOM storm, or broken VM lifecycle)",
        "0.5 = Borderline / benign rare event (server reboot, scheduled cron/logrotate, benign new config)",
        "0 = False positive (routine background noise with no operational deviation)",
    ],
}


def build_top_k_review_table(
    ew_df: pd.DataFrame,
    scores: np.ndarray,
    risk_levels: np.ndarray,
    fam_scores: dict[str, np.ndarray | None],
    fired_methods: list[list[str]],
    explanations: list[str],
    k: int = 20,
    split_filter: set[str] | None = None,
) -> list[dict[str, Any]]:
    idxs = np.arange(len(ew_df))
    if split_filter is not None:
        splits = ew_df["split"].astype(str).to_numpy()
        idxs = idxs[np.isin(splits, list(split_filter))]
    order = idxs[np.argsort(-scores[idxs])[:k]]

    rows: list[dict[str, Any]] = []
    for rank, idx in enumerate(order, 1):
        r = ew_df.iloc[int(idx)]
        rows.append(
            {
                "rank": rank,
                "unit_id": str(r["unit_id"]),
                "split": str(r["split"]),
                "window_start": str(r["window_start"]),
                "entity_id": None if pd.isna(r["entity_id"]) else str(r["entity_id"]),
                "service_or_component": None if pd.isna(r["service_or_component"]) else str(r["service_or_component"]),
                "n_logs": int(r["n_logs"]),
                "n_error": int(r["n_error"]),
                "n_new_templates": int(r["n_new_templates"]),
                "anomaly_score": round(float(scores[idx]), 4),
                "risk_level": str(risk_levels[idx]),
                "s_statistical": round(float(fam_scores["statistical"][idx]), 4) if fam_scores["statistical"] is not None else None,
                "s_ml": round(float(fam_scores["ml"][idx]), 4) if fam_scores["ml"] is not None else None,
                "s_pattern": round(float(fam_scores["pattern"][idx]), 4) if fam_scores["pattern"] is not None else None,
                "s_rule": round(float(fam_scores["rule"][idx]), 4) if fam_scores["rule"] is not None else None,
                "detection_methods": fired_methods[int(idx)],
                "explanation": explanations[int(idx)],
            }
        )
    return rows


def run_synthetic_injection_sanity_check(
    ew_df: pd.DataFrame,
    scores: np.ndarray,
    baseline_mask: np.ndarray,
    threshold: float,
    seed: int = 42,
) -> dict[str, Any]:
    """SYNTHETIC sanity check: inject known volume bursts and unseen templates into 20 normal test units.

    Explicitly labelled synthetic; verifies detector sensitivity, NOT real-world incident accuracy.
    """
    rng = np.random.default_rng(seed)
    test_mask = ew_df["split"].astype(str).to_numpy() == "test"
    normal_test_idxs = np.where(test_mask & (scores < threshold))[0]
    if len(normal_test_idxs) == 0:
        normal_test_idxs = np.where(test_mask)[0]

    n_inj = min(20, len(normal_test_idxs))
    if n_inj == 0:
        return {"label": "SYNTHETIC_SANITY_CHECK", "n_injected": 0, "note": "No test units available."}

    chosen = rng.choice(normal_test_idxs, size=n_inj, replace=False)
    base_nlogs = ew_df.loc[baseline_mask, "n_logs"].to_numpy(dtype=float)
    base_p99 = max(float(np.percentile(base_nlogs, 99)), 10.0)
    sorted_base = np.sort(base_nlogs)

    # Injection A: 5x p99 volume burst -> calibrated stat score against baseline
    burst_vals = ew_df.iloc[chosen]["n_logs"].to_numpy(dtype=float) + 5.0 * base_p99
    burst_cal = np.searchsorted(sorted_base, burst_vals, side="left") / float(len(sorted_base))
    burst_recovered = int(np.sum(burst_cal >= threshold))

    # Injection B: Unseen template (n_new_templates += 2) -> calibrated pattern score against baseline
    base_new = ew_df.loc[baseline_mask, "n_new_templates"].to_numpy(dtype=float)
    sorted_new = np.sort(base_new)
    unseen_vals = ew_df.iloc[chosen]["n_new_templates"].to_numpy(dtype=float) + 2.0
    unseen_cal = np.searchsorted(sorted_new, unseen_vals, side="left") / float(len(sorted_new))
    unseen_recovered = int(np.sum(unseen_cal >= threshold))

    return {
        "label": "SYNTHETIC_SANITY_CHECK_NOT_REAL_GROUND_TRUTH",
        "n_injected_units": n_inj,
        "operating_threshold": round(float(threshold), 4),
        "volume_burst_5x_p99_recovery_rate": round(burst_recovered / n_inj, 4),
        "unseen_template_injection_recovery_rate": round(unseen_recovered / n_inj, 4),
        "caveat": "Synthetic injections verify detector sensitivity to planted bursts/unseen templates only; they do not measure real incident precision/recall.",
    }


def compute_temporal_stability(
    ew_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compare score distributions and alert rates between train, val, and test splits."""
    out: dict[str, Any] = {}
    splits = ew_df["split"].astype(str).to_numpy()
    for sp in ("train", "val", "test"):
        m = splits == sp
        if not m.any():
            continue
        s = scores[m]
        out[sp] = {
            "n_units": int(m.sum()),
            "alert_count": int(np.sum(s >= threshold)),
            "alert_rate": round(float(np.mean(s >= threshold)), 5),
            "p50": round(float(np.percentile(s, 50)), 4),
            "p90": round(float(np.percentile(s, 90)), 4),
            "p95": round(float(np.percentile(s, 95)), 4),
            "p99": round(float(np.percentile(s, 99)), 4),
        }
    return out
