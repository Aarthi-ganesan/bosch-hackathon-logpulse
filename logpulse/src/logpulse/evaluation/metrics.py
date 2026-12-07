"""Labelled evaluation metrics with 95% bootstrap confidence intervals (Section 6)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score


def compute_binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    preds = (s >= threshold).astype(np.int8)

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    tp = int(np.sum((preds == 1) & (y == 1)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))
    tn = int(np.sum((preds == 0) & (y == 0)))

    prec = float(precision_score(y, preds, zero_division=0))
    rec = float(recall_score(y, preds, zero_division=0))
    f1 = float(f1_score(y, preds, zero_division=0))
    fpr = float(fp / max(fp + tn, 1))
    pr_auc = float(average_precision_score(y, s)) if n_pos > 0 else 0.0

    out: dict[str, Any] = {
        "n_total": len(y),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pr_auc": round(pr_auc, 4),
        "fpr": round(fpr, 5),
    }

    # Bootstrap 95% CIs when counts allow (n_pos >= 10)
    if n_pos >= 10 and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        n = len(y)
        # Fast stratified/paired bootstrap; subsample indices cleanly
        f1s, precs, recs, praucs = [], [], [], []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if yb.sum() == 0:
                continue
            pb = preds[idx]
            sb = s[idx]
            tpb = int(np.sum((pb == 1) & (yb == 1)))
            fpb = int(np.sum((pb == 1) & (yb == 0)))
            fnb = int(np.sum((pb == 0) & (yb == 1)))
            pr_b = tpb / max(tpb + fpb, 1)
            rc_b = tpb / max(tpb + fnb, 1)
            f1_b = (2 * tpb) / max(2 * tpb + fpb + fnb, 1)
            precs.append(pr_b)
            recs.append(rc_b)
            f1s.append(f1_b)
            if len(praucs) < 100:
                praucs.append(float(average_precision_score(yb, sb)))

        def _ci(arr: list[float]) -> list[float]:
            if not arr:
                return [0.0, 0.0]
            lo, hi = np.percentile(arr, [2.5, 97.5])
            return [round(float(lo), 4), round(float(hi), 4)]

        out["ci_95"] = {
            "precision": _ci(precs),
            "recall": _ci(recs),
            "f1": _ci(f1s),
            "pr_auc": _ci(praucs),
            "n_bootstrap": n_bootstrap,
        }
    else:
        out["ci_95"] = None
        out["ci_note"] = f"Bootstrap CI omitted due to small positive count (n_positive={n_pos}); report counts honestly."

    return out


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    best_f1 = -1.0
    best_t = 0.95
    for t in np.linspace(0.50, 0.995, 100):
        preds = scores >= t
        tp = int(np.sum(preds & (y_true == 1)))
        fp = int(np.sum(preds & (y_true == 0)))
        fn = int(np.sum((~preds) & (y_true == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t
