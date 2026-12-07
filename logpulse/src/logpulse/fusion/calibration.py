"""Per-detector score calibration strictly fitted on training baseline scores."""

from __future__ import annotations

import numpy as np


def calibrate_empirical_cdf(
    raw_scores: np.ndarray,
    baseline_mask: np.ndarray,
    unit_types: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Map raw anomaly scores to [0, 1] using empirical CDF of training baseline scores.

    Stratifies by unit_type when multiple unit types exist (e.g. OpenStack entity vs window).
    Returns (calibrated_scores_float32, baseline_p98_raw_threshold).
    """
    n = len(raw_scores)
    cal = np.zeros(n, dtype=np.float32)

    if unit_types is None or len(np.unique(unit_types)) == 1:
        base = raw_scores[baseline_mask]
        base = base[np.isfinite(base)]
        if len(base) == 0:
            return cal, 0.0
        sorted_base = np.sort(base)
        ranks = np.searchsorted(sorted_base, raw_scores, side="left")
        cal = np.clip(ranks / float(len(sorted_base)), 0.0, 1.0).astype(np.float32)
        p98 = float(np.percentile(sorted_base, 98))
        return cal, p98

    p98_list: list[float] = []
    for ut in np.unique(unit_types):
        m_ut = unit_types == ut
        m_b = m_ut & baseline_mask
        base = raw_scores[m_b]
        base = base[np.isfinite(base)]
        if len(base) == 0:
            continue
        sorted_base = np.sort(base)
        ranks = np.searchsorted(sorted_base, raw_scores[m_ut], side="left")
        cal[m_ut] = np.clip(ranks / float(len(sorted_base)), 0.0, 1.0).astype(np.float32)
        p98_list.append(float(np.percentile(sorted_base, 98)))

    return cal, (float(np.median(p98_list)) if p98_list else 0.0)
