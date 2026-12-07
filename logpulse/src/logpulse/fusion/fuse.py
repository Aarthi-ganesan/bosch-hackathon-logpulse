"""Per-dataset Layer 3 calibrated score fusion with deterministic critical rule override.

Rules (Section 4.3):
  - S_domain = sum_f w_f * S_f (renormalized over available families, never zero-filled).
  - final_score = max(S_domain, S_rule_critical) where S_rule_critical = 1.0 if a critical override rule fired.
  - Labelled (HDFS): tune weights w1..w4 and operating threshold tau on VALIDATION split only; never on test.
  - Unlabelled / weak-label (Apache, Linux, OpenStack): untuned equal rank-average across available families.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

FAMILIES = ("statistical", "ml", "pattern", "rule")


def aggregate_family_scores(
    calibrated_by_detector: list[dict[str, Any]],
    n_units: int,
) -> tuple[dict[str, np.ndarray | None], np.ndarray, np.ndarray]:
    """Compute per-family calibrated scores, critical-override mask, and fired-detector lists."""
    fam_arrays: dict[str, list[np.ndarray]] = {f: [] for f in FAMILIES}
    crit_override = np.zeros(n_units, dtype=bool)

    for det in calibrated_by_detector:
        fam = det["detector_family"]
        cal = det["calibrated_score"].astype(np.float64)
        fam_arrays[fam].append(cal)
        if det.get("is_critical_override") and det["fired"].any():
            crit_override |= det["fired"]

    fam_scores: dict[str, np.ndarray | None] = {}
    for f in FAMILIES:
        arrs = fam_arrays[f]
        if not arrs:
            fam_scores[f] = None
        elif f == "rule":
            # Max across rules so a critical rule is not diluted by a quiet rule
            fam_scores[f] = np.max(np.vstack(arrs), axis=0).astype(np.float32)
        else:
            fam_scores[f] = np.mean(np.vstack(arrs), axis=0).astype(np.float32)

    crit_score = np.where(crit_override, 1.0, 0.0).astype(np.float32)
    return fam_scores, crit_override, crit_score


def combine_with_weights(
    fam_scores: dict[str, np.ndarray | None],
    weights: dict[str, float],
    crit_override: np.ndarray,
    n_units: int,
) -> np.ndarray:
    """Weighted average renormalized over available non-null families, plus critical rule override."""
    num = np.zeros(n_units, dtype=np.float64)
    den = np.zeros(n_units, dtype=np.float64)
    for f in FAMILIES:
        s = fam_scores.get(f)
        w = float(weights.get(f, 0.0))
        if s is None or w <= 0.0:
            continue
        valid = np.isfinite(s)
        num = np.where(valid, num + w * s, num)
        den = np.where(valid, den + w, den)
    s_domain = np.where(den > 0, num / den, 0.0)
    final = np.where(crit_override, np.maximum(s_domain, 0.995), s_domain)
    return np.clip(final, 0.0, 1.0).astype(np.float32)


def tune_hdfs_weights_on_validation(
    fam_scores: dict[str, np.ndarray | None],
    crit_override: np.ndarray,
    val_mask: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, float], float, float]:
    """Grid-search simplex weights w1..w4 and threshold tau strictly on HDFS VALIDATION split."""
    avail = [f for f in FAMILIES if fam_scores.get(f) is not None]
    # Coarse-to-fine simplex grid over 4 families (step 0.1 -> ~286 combos, vectorized fast on 115k val rows!)
    step = 0.2
    grid_vals = [round(i * step, 2) for i in range(int(round(1.0 / step)) + 1)]
    candidates: list[dict[str, float]] = []
    for w_s in grid_vals:
        for w_m in grid_vals:
            for w_p in grid_vals:
                w_r = round(1.0 - w_s - w_m - w_p, 2)
                if w_r < -1e-9:
                    continue
                w_r = max(0.0, w_r)
                w = {"statistical": w_s, "ml": w_m, "pattern": w_p, "rule": w_r}
                if sum(w[f] for f in avail) > 0:
                    candidates.append(w)

    # Pre-slice validation arrays once
    val_fam = {f: (s[val_mask] if s is not None else None) for f, s in fam_scores.items()}
    val_crit = crit_override[val_mask]
    n_val = int(val_mask.sum())

    best_f1 = -1.0
    best_w = {f: 1.0 / len(avail) for f in avail}
    best_tau = 0.95

    thresholds = np.linspace(0.50, 0.99, 50)
    for w in candidates:
        scores_v = combine_with_weights(val_fam, w, val_crit, n_val)
        # Fast vectorized F1 scan across thresholds
        for tau in thresholds:
            preds = scores_v >= tau
            tp = int(np.sum(preds & (y_val == 1)))
            fp = int(np.sum(preds & (y_val == 0)))
            fn = int(np.sum((~preds) & (y_val == 1)))
            denom = 2 * tp + fp + fn
            f1 = (2.0 * tp / denom) if denom > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_w = w
                best_tau = float(tau)

    # Fine threshold refinement around best_tau
    scores_best = combine_with_weights(val_fam, best_w, val_crit, n_val)
    fine_taus = np.linspace(max(0.05, best_tau - 0.04), min(0.999, best_tau + 0.04), 81)
    for tau in fine_taus:
        preds = scores_best >= tau
        f1 = float(f1_score(y_val, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)

    return best_w, best_tau, best_f1


def assign_risk_levels(
    scores: np.ndarray,
    crit_override: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Map calibrated scores to low/medium/high/critical using operating threshold & documented quantiles."""
    # high starts at operating threshold; critical starts at max(threshold + 0.05, 0.98) or rule override
    high_cut = float(threshold)
    med_cut = float(max(0.50, high_cut - 0.12))
    crit_cut = float(min(0.995, max(high_cut + 0.04, 0.985)))

    risk = np.full(len(scores), "low", dtype=object)
    risk[scores >= med_cut] = "medium"
    risk[scores >= high_cut] = "high"
    risk[(scores >= crit_cut) | crit_override] = "critical"

    cutoffs = {
        "medium": round(med_cut, 4),
        "high": round(high_cut, 4),
        "critical": round(crit_cut, 4),
    }
    return risk, cutoffs
