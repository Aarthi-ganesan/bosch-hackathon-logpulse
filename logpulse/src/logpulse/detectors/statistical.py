"""Statistical detector family: rolling z-score, IQR deviation, error/warn rate z-score, latency z-score, and template-frequency JSD.

All baseline parameters are fitted strictly on training units (baseline_mask == True).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial.distance import jensenshannon

from logpulse.common.io import config_hash


def _safe_zscore(vals: np.ndarray, base_vals: np.ndarray) -> tuple[np.ndarray, float, float]:
    valid = base_vals[np.isfinite(base_vals)]
    if len(valid) == 0:
        return np.zeros(len(vals), dtype=np.float64), 0.0, 1.0
    mu = float(np.mean(valid))
    sd = float(np.std(valid))
    if sd < 1e-9:
        sd = max(float(np.median(np.abs(valid - np.median(valid)))) * 1.4826, 1e-6)
    z = np.where(np.isfinite(vals), np.abs((vals - mu) / sd), 0.0)
    return z.astype(np.float64), mu, sd


def _safe_iqr_score(vals: np.ndarray, base_vals: np.ndarray) -> tuple[np.ndarray, float, float]:
    valid = base_vals[np.isfinite(base_vals)]
    if len(valid) == 0:
        return np.zeros(len(vals), dtype=np.float64), 0.0, 1.0
    q25, med, q75 = np.percentile(valid, [25, 50, 75])
    iqr = max(float(q75 - q25), 1e-6)
    # Two-sided IQR excess outside [q25, q75]
    excess_hi = np.maximum(vals - q75, 0.0)
    excess_lo = np.maximum(q25 - vals, 0.0)
    score = np.where(np.isfinite(vals), np.maximum(excess_hi, excess_lo) / iqr, 0.0)
    return score.astype(np.float64), float(med), iqr


def _rolling_zscore_window(vals: np.ndarray, base_vals: np.ndarray, win: int = 24) -> tuple[np.ndarray, float]:
    s = pd.Series(vals, dtype=float)
    roll_mean = s.shift(1).rolling(win, min_periods=3).mean()
    roll_std = s.shift(1).rolling(win, min_periods=3).std()
    g_mu = float(np.nanmean(base_vals)) if len(base_vals) else 0.0
    g_sd = max(float(np.nanstd(base_vals)), 1.0) if len(base_vals) else 1.0
    mu = roll_mean.fillna(g_mu).to_numpy()
    sd = np.maximum(roll_std.fillna(g_sd).to_numpy(), max(g_sd * 0.25, 1.0))
    z = np.maximum((vals - mu) / sd, 0.0)
    return z.astype(np.float64), g_mu


def _template_jsd_scores(
    X_counts: csr_matrix,
    baseline_mask: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Jensen-Shannon divergence between each unit's template distribution and training baseline."""
    X_base = X_counts[baseline_mask]
    base_vec = np.asarray(X_base.sum(axis=0)).ravel().astype(np.float64)
    total_base = base_vec.sum()
    if total_base <= 0:
        return np.zeros(X_counts.shape[0], dtype=np.float64), 0.0
    p_base = base_vec / total_base
    # Smooth slightly to avoid log(0)
    eps = 1e-12
    p_base = (p_base + eps) / (1.0 + eps * len(p_base))

    # Vectorized JSD computation for CSR rows (fast even on 575k HDFS blocks!)
    row_sums = np.asarray(X_counts.sum(axis=1)).ravel().astype(np.float64)
    n_rows = X_counts.shape[0]
    jsd = np.zeros(n_rows, dtype=np.float64)

    # Precompute log2(p_base) and sum(p_base * log2(2*p_base / p_base)) = 1 for missing entries
    # For row u with distribution q:
    # M = 0.5*(q + p_base).
    # JSD(q||p) = 0.5*sum(q*log2(q/M)) + 0.5*sum(p*log2(p/M))
    # For indices where q_j == 0: contribution is 0.5 * p_j * log2(p_j / (0.5*p_j)) = 0.5 * p_j * 1 = 0.5 * p_j!
    # So JSD = 0.5 + 0.5 * sum_{j in nz(q)} [ q_j*log2(q_j/m_j) + p_j*log2(p_j/m_j) - p_j ] !
    # That is O(nnz(X)) instead of O(n_rows * n_templates) — blazing fast on 575k rows!
    indptr = X_counts.indptr
    indices = X_counts.indices
    data = X_counts.data
    log2 = np.log2

    for i in range(n_rows):
        rs = row_sums[i]
        if rs <= 0:
            continue
        start, end = indptr[i], indptr[i + 1]
        cols = indices[start:end]
        q = data[start:end] / rs
        p = p_base[cols]
        m = 0.5 * (q + p)
        term = q * log2(q / m) + p * log2(p / m) - p
        val = 0.5 + 0.5 * float(np.sum(term))
        jsd[i] = float(np.sqrt(max(val, 0.0)))

    base_med = float(np.median(jsd[baseline_mask])) if baseline_mask.any() else 0.0
    return jsd, base_med


def run_statistical_detectors(
    dataset_name: str,
    ew_df: pd.DataFrame,
    X_counts: csr_matrix,
    baseline_mask: np.ndarray,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run statistical detectors per dataset; returns list of detector score specs."""
    phash = config_hash({"dataset": dataset_name, "family": "statistical", "v": "1.0"})
    results: list[dict[str, Any]] = []

    n_logs = ew_df["n_logs"].to_numpy(dtype=np.float64)
    unit_types = ew_df["unit_type"].astype(str).to_numpy()
    is_pure_window = bool(np.all(unit_types == "window"))

    if is_pure_window:
        # Apache & Linux: rolling z-score + IQR on volume + error rate (if present) + template JSD
        win = 24
        rz, g_mu = _rolling_zscore_window(n_logs, n_logs[baseline_mask], win=win)
        results.append(
            {
                "detector_name": "stat_rolling_zscore_volume",
                "detector_family": "statistical",
                "raw_score": rz,
                "observed_value": n_logs,
                "baseline_value": np.full(len(n_logs), g_mu, dtype=np.float64),
                "model_version": "stat_v1",
                "params_hash": phash,
            }
        )
        iqr_s, med_v, _ = _safe_iqr_score(n_logs, n_logs[baseline_mask])
        results.append(
            {
                "detector_name": "stat_iqr_volume",
                "detector_family": "statistical",
                "raw_score": iqr_s,
                "observed_value": n_logs,
                "baseline_value": np.full(len(n_logs), med_v, dtype=np.float64),
                "model_version": "stat_v1",
                "params_hash": phash,
            }
        )
        if dataset_name == "apache":
            n_err = ew_df["n_error"].to_numpy(dtype=np.float64)
            ez, emu, _ = _safe_zscore(n_err, n_err[baseline_mask])
            ez = np.where(n_err >= emu, ez, 0.0)
            results.append(
                {
                    "detector_name": "stat_zscore_error_count",
                    "detector_family": "statistical",
                    "raw_score": ez,
                    "observed_value": n_err,
                    "baseline_value": np.full(len(n_err), emu, dtype=np.float64),
                    "model_version": "stat_v1",
                    "params_hash": phash,
                }
            )
    else:
        # Entity-centric (HDFS, OpenStack): compute stats stratified by unit_type so entity vs window don't mix!
        z_vol = np.zeros(len(ew_df), dtype=np.float64)
        base_vol = np.zeros(len(ew_df), dtype=np.float64)
        iqr_dur = np.zeros(len(ew_df), dtype=np.float64)
        base_dur = np.zeros(len(ew_df), dtype=np.float64)
        dur = ew_df["duration_s"].to_numpy(dtype=np.float64)

        for ut in np.unique(unit_types):
            m_ut = unit_types == ut
            m_b = m_ut & baseline_mask
            if not m_b.any():
                continue
            zv, mv, _ = _safe_zscore(n_logs[m_ut], n_logs[m_b])
            z_vol[m_ut] = zv
            base_vol[m_ut] = mv
            id_s, md, _ = _safe_iqr_score(dur[m_ut], dur[m_b])
            iqr_dur[m_ut] = id_s
            base_dur[m_ut] = md

        results.append(
            {
                "detector_name": "stat_zscore_unit_length",
                "detector_family": "statistical",
                "raw_score": z_vol,
                "observed_value": n_logs,
                "baseline_value": base_vol,
                "model_version": "stat_v1",
                "params_hash": phash,
            }
        )
        results.append(
            {
                "detector_name": "stat_iqr_duration",
                "detector_family": "statistical",
                "raw_score": iqr_dur,
                "observed_value": dur,
                "baseline_value": base_dur,
                "model_version": "stat_v1",
                "params_hash": phash,
            }
        )

        # Real numeric telemetry z-score (HDFS block_size_bytes, OpenStack operation_duration_s / api_response_time_s)
        vmax = ew_df["value_max"].to_numpy(dtype=np.float64)
        if np.isfinite(vmax[baseline_mask]).any():
            z_val = np.zeros(len(ew_df), dtype=np.float64)
            base_v = np.zeros(len(ew_df), dtype=np.float64)
            for ut in np.unique(unit_types):
                m_ut = unit_types == ut
                m_b = m_ut & baseline_mask
                if np.isfinite(vmax[m_b]).any():
                    zv, mv, _ = _safe_zscore(vmax[m_ut], vmax[m_b])
                    # For OpenStack latency, high latency is anomalous; for HDFS size, either extreme
                    if dataset_name == "openstack":
                        zv = np.where(np.isfinite(vmax[m_ut]) & (vmax[m_ut] > mv), zv, 0.0)
                    z_val[m_ut] = zv
                    base_v[m_ut] = mv
            results.append(
                {
                    "detector_name": "stat_zscore_value_max",
                    "detector_family": "statistical",
                    "raw_score": z_val,
                    "observed_value": vmax,
                    "baseline_value": base_v,
                    "model_version": "stat_v1",
                    "params_hash": phash,
                }
            )

    # Template distribution shift (JSD) stratified by unit_type
    jsd_all = np.zeros(len(ew_df), dtype=np.float64)
    jsd_base = np.zeros(len(ew_df), dtype=np.float64)
    for ut in np.unique(unit_types):
        m_ut = unit_types == ut
        m_b_sub = baseline_mask[m_ut]
        if not m_b_sub.any():
            continue
        jsd_u, bmed = _template_jsd_scores(X_counts[m_ut], m_b_sub)
        jsd_all[m_ut] = jsd_u
        jsd_base[m_ut] = bmed

    results.append(
        {
            "detector_name": "stat_template_jsd",
            "detector_family": "statistical",
            "raw_score": jsd_all,
            "observed_value": jsd_all,
            "baseline_value": jsd_base,
            "model_version": "stat_v1",
            "params_hash": phash,
        }
    )
    return results
