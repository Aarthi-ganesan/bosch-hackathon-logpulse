"""Pattern detector family: unseen templates (template_id == -1 / n_new_templates) + rare template transitions.

Transition bigrams and rare-template document frequencies are learned strictly on training baseline units.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from logpulse.common.io import PROCESSED_DIR, config_hash

START_TOKEN = -100
END_TOKEN = -200


def _iter_entity_streams(ds_dir: Path):
    parts_dir = ds_dir / "structured_logs_parts"
    cols = ["entity_ids_all", "template_id"]
    if parts_dir.exists():
        for p in sorted(parts_dir.glob("part_*.parquet")):
            yield pq.read_table(p, columns=cols)
    else:
        yield pq.read_table(ds_dir / "structured_logs.parquet", columns=cols)


def _compute_entity_bigram_rarity(
    dataset_name: str,
    ds_dir: Path,
    ew_df: pd.DataFrame,
    fit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Learn exact ordered template-bigram probabilities on training entities and score max surprise."""
    unit_ids = ew_df["unit_id"].to_numpy()
    uid_to_idx = {uid: i for i, uid in enumerate(unit_ids)}
    fit_uid_set = set(unit_ids[fit_mask])

    # Pass 1: track per-entity last template and learn bigram counts on fit entities ONLY
    bigram_counts: Counter[tuple[int, int]] = Counter()
    prev_counts: Counter[int] = Counter()
    last_tid_fit: dict[str, int] = {}

    # Also build compact per-entity bigram sets or stream in 2 fast passes to stay low-RAM on 11.2M HDFS rows!
    for tbl in _iter_entity_streams(ds_dir):
        c_eids = tbl.column("entity_ids_all").to_pylist()
        c_tid = tbl.column("template_id").to_pylist()
        for eids, tid in zip(c_eids, c_tid):
            if not eids:
                continue
            for eid in eids:
                uid = f"{dataset_name}:entity:{eid}"
                if uid not in fit_uid_set:
                    continue
                prev = last_tid_fit.get(uid, START_TOKEN)
                bigram_counts[(prev, tid)] += 1
                prev_counts[prev] += 1
                last_tid_fit[uid] = tid

    for uid, last_t in last_tid_fit.items():
        bigram_counts[(last_t, END_TOKEN)] += 1
        prev_counts[last_t] += 1

    # Convert to -log2 P(b | a) with Laplace smoothing; unseen bigram gets high surprise
    n_fit_entities = max(len(last_tid_fit), 1)
    unseen_penalty = math.log2(n_fit_entities + 10.0) + 4.0
    bigram_nll: dict[tuple[int, int], float] = {}
    for (a, b), cnt in bigram_counts.items():
        denom = prev_counts[a]
        bigram_nll[(a, b)] = -math.log2(cnt / denom)

    # Pass 2: score EVERY entity unit by max transition surprise + unseen-bigram count
    max_nll = np.zeros(len(ew_df), dtype=np.float64)
    unseen_bg_cnt = np.zeros(len(ew_df), dtype=np.float64)
    last_tid_all: dict[str, int] = {}

    for tbl in _iter_entity_streams(ds_dir):
        c_eids = tbl.column("entity_ids_all").to_pylist()
        c_tid = tbl.column("template_id").to_pylist()
        for eids, tid in zip(c_eids, c_tid):
            if not eids:
                continue
            for eid in eids:
                uid = f"{dataset_name}:entity:{eid}"
                idx = uid_to_idx.get(uid)
                if idx is None:
                    continue
                prev = last_tid_all.get(uid, START_TOKEN)
                nll = bigram_nll.get((prev, tid))
                if nll is None:
                    nll = unseen_penalty
                    unseen_bg_cnt[idx] += 1.0
                if nll > max_nll[idx]:
                    max_nll[idx] = nll
                last_tid_all[uid] = tid

    for uid, last_t in last_tid_all.items():
        idx = uid_to_idx[uid]
        nll = bigram_nll.get((last_t, END_TOKEN))
        if nll is None:
            nll = unseen_penalty
            unseen_bg_cnt[idx] += 1.0
        if nll > max_nll[idx]:
            max_nll[idx] = nll

    # Combined transition surprise score: max_nll + 2.0 * log1p(unseen_bg_cnt)
    scores = max_nll + 2.0 * np.log1p(unseen_bg_cnt)
    base_med = float(np.median(scores[fit_mask])) if fit_mask.any() else 0.0
    return scores, np.full(len(ew_df), base_med, dtype=np.float64)


def _compute_window_rare_template_burst(
    X_counts: csr_matrix,
    fit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Score time windows by IDF-weighted rare template burst + consecutive-window template-shift."""
    X_fit = X_counts[fit_mask]
    n_fit = max(X_fit.shape[0], 1)
    # Document frequency of each template in training windows
    df = np.asarray((X_fit > 0).sum(axis=0)).ravel().astype(np.float64)
    idf = np.log2((n_fit + 1.0) / (df + 0.5))

    # Per-window rare-template burst score = max(idf_j * log1p(count_ij)) over templates present in window
    n_rows = X_counts.shape[0]
    scores = np.zeros(n_rows, dtype=np.float64)
    indptr = X_counts.indptr
    indices = X_counts.indices
    data = X_counts.data
    for i in range(n_rows):
        s, e = indptr[i], indptr[i + 1]
        if s == e:
            continue
        vals = idf[indices[s:e]] * np.log1p(data[s:e])
        scores[i] = float(np.max(vals))

    base_med = float(np.median(scores[fit_mask])) if fit_mask.any() else 0.0
    return scores, np.full(n_rows, base_med, dtype=np.float64)


def run_pattern_detectors(
    dataset_name: str,
    ew_df: pd.DataFrame,
    X_counts: csr_matrix,
    fit_mask: np.ndarray,
    cfg: dict[str, Any],
    processed_root: Path = PROCESSED_DIR,
) -> list[dict[str, Any]]:
    phash = config_hash({"dataset": dataset_name, "family": "pattern", "v": "1.0"})
    ds_dir = processed_root / dataset_name

    # 1. Unseen template detector (n_new_templates counted strictly against training templates + tid==-1)
    n_new = ew_df["n_new_templates"].to_numpy(dtype=np.float64)
    results: list[dict[str, Any]] = [
        {
            "detector_name": "pattern_unseen_template",
            "detector_family": "pattern",
            "raw_score": n_new,
            "observed_value": n_new,
            "baseline_value": np.zeros(len(n_new), dtype=np.float64),
            "model_version": "pattern_v1",
            "params_hash": phash,
        }
    ]

    # 2. Rare template transition / burst detector
    unit_types = ew_df["unit_type"].astype(str).to_numpy()
    if dataset_name in ("hdfs", "openstack"):
        ent_mask = unit_types == "entity"
        fit_ent = fit_mask & ent_mask
        bg_scores, bg_base = _compute_entity_bigram_rarity(dataset_name, ds_dir, ew_df, fit_ent)
        # For OpenStack non-entity windows, fill using window rare-template burst
        win_mask = unit_types == "window"
        if win_mask.any() and (fit_mask & win_mask).any():
            w_scores, w_base = _compute_window_rare_template_burst(X_counts[win_mask], fit_mask[win_mask])
            bg_scores[win_mask] = w_scores
            bg_base[win_mask] = w_base
        results.append(
            {
                "detector_name": "pattern_rare_transitions",
                "detector_family": "pattern",
                "raw_score": bg_scores,
                "observed_value": bg_scores,
                "baseline_value": bg_base,
                "model_version": "pattern_v1",
                "params_hash": phash,
            }
        )
    else:
        rt_scores, rt_base = _compute_window_rare_template_burst(X_counts, fit_mask)
        results.append(
            {
                "detector_name": "pattern_rare_template_burst",
                "detector_family": "pattern",
                "raw_score": rt_scores,
                "observed_value": rt_scores,
                "baseline_value": rt_base,
                "model_version": "pattern_v1",
                "params_hash": phash,
            }
        )

    return results
