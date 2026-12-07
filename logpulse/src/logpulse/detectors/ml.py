"""ML detector family: Isolation Forest + PCA reconstruction error on template-count vectors.

Fitted strictly on training baseline units (normal training blocks for HDFS per Section 6).
Never sets an arbitrary contamination cutoff; outputs continuous raw anomaly scores for calibration.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from logpulse.common.io import config_hash


def _build_ml_features(
    dataset_name: str,
    ew_df: pd.DataFrame,
    X_counts: csr_matrix,
) -> np.ndarray:
    X_log = np.log1p(X_counts.toarray().astype(np.float64))
    if dataset_name == "openstack":
        # Include real numeric latency & duration features alongside template counts
        dur = np.nan_to_num(ew_df["duration_s"].to_numpy(dtype=np.float64), nan=0.0)
        vmean = np.nan_to_num(ew_df["value_mean"].to_numpy(dtype=np.float64), nan=0.0)
        vmax = np.nan_to_num(ew_df["value_max"].to_numpy(dtype=np.float64), nan=0.0)
        nlogs = ew_df["n_logs"].to_numpy(dtype=np.float64)
        extra = np.column_stack([np.log1p(np.maximum(dur, 0.0)), vmean, vmax, np.log1p(nlogs)])
        return np.hstack([X_log, extra])
    return X_log


def run_ml_detectors(
    dataset_name: str,
    ew_df: pd.DataFrame,
    X_counts: csr_matrix,
    fit_mask: np.ndarray,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Fit Isolation Forest (and PCA reconstruction error for HDFS/OpenStack) strictly on fit_mask."""
    seed = int(cfg.get("project", {}).get("random_seed", 42))
    phash = config_hash({"dataset": dataset_name, "family": "ml", "seed": seed, "v": "1.0"})

    X_all = _build_ml_features(dataset_name, ew_df, X_counts)
    unit_types = ew_df["unit_type"].astype(str).to_numpy()
    n_rows = len(ew_df)

    iforest_scores = np.zeros(n_rows, dtype=np.float64)
    iforest_base = np.zeros(n_rows, dtype=np.float64)

    pca_scores = np.zeros(n_rows, dtype=np.float64)
    pca_base = np.zeros(n_rows, dtype=np.float64)
    run_pca = dataset_name in ("hdfs", "openstack")

    for ut in np.unique(unit_types):
        m_ut = unit_types == ut
        m_fit = m_ut & fit_mask
        n_fit = int(m_fit.sum())
        if n_fit < 10:
            continue

        scaler = StandardScaler()
        X_fit_scaled = scaler.fit_transform(X_all[m_fit])
        X_ut_scaled = scaler.transform(X_all[m_ut])

        max_samples = min(2048 if dataset_name == "hdfs" else 512, n_fit)
        iso = IsolationForest(
            n_estimators=150,
            max_samples=max_samples,
            contamination="auto",
            random_state=seed,
            n_jobs=-1,
        )
        iso.fit(X_fit_scaled)
        # Higher = more anomalous
        raw_if = -iso.decision_function(X_ut_scaled)
        iforest_scores[m_ut] = raw_if
        iforest_base[m_ut] = float(np.median(raw_if[fit_mask[m_ut]]))

        if run_pca and X_fit_scaled.shape[1] >= 3:
            # Classic HDFS/OpenStack PCA reconstruction error baseline (Xu et al. 2009)
            n_comp = min(0.95, 1.0)
            pca = PCA(n_components=n_comp, svd_solver="full", random_state=seed)
            Z = pca.fit_transform(X_fit_scaled)
            # Ensure we leave at least 1 residual component so reconstruction error is non-trivial
            if pca.n_components_ >= X_fit_scaled.shape[1]:
                pca = PCA(n_components=max(1, X_fit_scaled.shape[1] - 2), random_state=seed)
                pca.fit(X_fit_scaled)
            X_proj = pca.inverse_transform(pca.transform(X_ut_scaled))
            err = np.linalg.norm(X_ut_scaled - X_proj, axis=1)
            pca_scores[m_ut] = err
            pca_base[m_ut] = float(np.median(err[fit_mask[m_ut]]))

    results = [
        {
            "detector_name": "ml_iforest_counts",
            "detector_family": "ml",
            "raw_score": iforest_scores,
            "observed_value": iforest_scores,
            "baseline_value": iforest_base,
            "model_version": "iforest_v1",
            "params_hash": phash,
        }
    ]
    if run_pca:
        results.append(
            {
                "detector_name": "ml_pca_recon",
                "detector_family": "ml",
                "raw_score": pca_scores,
                "observed_value": pca_scores,
                "baseline_value": pca_base,
                "model_version": "pca_v1",
                "params_hash": phash,
            }
        )
    return results
