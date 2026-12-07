"""Frozen per-dataset inference bundle builder and live raw-log scorer.

Strictly read-only at inference time: never mutates Drain3 clusters, baselines, or Day 1 Parquet files.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from logpulse.adapters.registry import get_adapter
from logpulse.common.io import PROCESSED_DIR, RAW_DIR, load_config
from logpulse.common.logging import get_logger
from logpulse.detectors.pattern import END_TOKEN, START_TOKEN, _iter_entity_streams
from logpulse.evidence.explanations import classify_anomaly_category, generate_explanation
from logpulse.fusion.fuse import FAMILIES
from logpulse.parsing.template_miner import DatasetTemplateMiner
from logpulse.units.build_units import _UnitAcc, _floor_timestamp, _parse_window_seconds

logger = get_logger("logpulse.inference")


def _fit_frozen_drain3(dataset_name: str, cfg: dict[str, Any]) -> DatasetTemplateMiner:
    """Re-learn the exact training-only Drain3 miner so inference uses match() with zero learning."""
    adapter = get_adapter(dataset_name, cfg)
    miner = DatasetTemplateMiner(dataset_name, cfg)
    ls = cfg["parsing"].get("learn_split") or {}
    mode = ls.get("mode", "all")

    if mode == "first_n_lines":
        limit = int(ls.get("learn_max_lines", 500_000))
        for idx, (sf, ln, raw) in enumerate(adapter.read_raw(sample_2k=False), 1):
            if idx > limit:
                break
            row = adapter.parse_line(sf, ln, raw)
            if row["parse_status"] in ("ok", "continuation"):
                miner.miner.add_log_message(row["message"])
    elif mode == "file_based":
        match_only = {Path(p).name for p in ls.get("match_only_files", [])}
        holdout_rel = ls.get("holdout_file")
        holdout_name = Path(holdout_rel).name if holdout_rel else None
        cutoff = None
        if holdout_rel:
            hp = RAW_DIR / holdout_rel
            with hp.open("rb") as f:
                n_lines = sum(1 for _ in f)
            cutoff = int(n_lines * (1.0 - float(ls.get("holdout_tail_fraction", 0.20))))
        for sf, ln, raw in adapter.read_raw(sample_2k=False):
            if sf in match_only:
                continue
            if holdout_name and sf == holdout_name and cutoff is not None and ln > cutoff:
                continue
            row = adapter.parse_line(sf, ln, raw)
            if row["parse_status"] in ("ok", "continuation"):
                miner.miner.add_log_message(row["message"])
    else:
        for sf, ln, raw in adapter.read_raw(sample_2k=False):
            row = adapter.parse_line(sf, ln, raw)
            if row["parse_status"] in ("ok", "continuation"):
                miner.miner.add_log_message(row["message"])
    return miner


def _build_bigram_model(
    dataset_name: str,
    ds_dir: Path,
    ew_df: pd.DataFrame,
    fit_mask: np.ndarray,
) -> dict[str, Any]:
    unit_ids = ew_df["unit_id"].astype(str).to_numpy()
    fit_uid_set = set(unit_ids[fit_mask])
    bigram_counts: Counter[tuple[int, int]] = Counter()
    prev_counts: Counter[int] = Counter()
    last_tid: dict[str, int] = {}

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
                prev = last_tid.get(uid, START_TOKEN)
                bigram_counts[(prev, int(tid))] += 1
                prev_counts[prev] += 1
                last_tid[uid] = int(tid)

    for uid, lt in last_tid.items():
        bigram_counts[(lt, END_TOKEN)] += 1
        prev_counts[lt] += 1

    unseen_penalty = math.log2(max(len(last_tid), 1) + 10.0) + 4.0
    bigram_nll = {pair: -math.log2(cnt / prev_counts[pair[0]]) for pair, cnt in bigram_counts.items()}
    return {"bigram_nll": bigram_nll, "unseen_penalty": unseen_penalty}


def _compile_rule_col_map(tmpl_df: pd.DataFrame, tid_to_col: dict[int, int], dataset_name: str) -> dict[str, list[int]]:
    def _find(pats: list[str]) -> list[int]:
        rx = re.compile("|".join(pats), re.I)
        out = []
        for _, r in tmpl_df.iterrows():
            tid = int(r["template_id"])
            if tid in tid_to_col and rx.search(str(r["template"])):
                out.append(tid_to_col[tid])
        return sorted(set(out))

    if dataset_name == "hdfs":
        return {
            "exc": _find([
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
            ]),
            "add": _find([r"addStoredBlock: blockMap updated"]),
        }
    if dataset_name == "openstack":
        return {
            "start": _find([r"Creating image", r"VM Started"]),
            "spawn": _find([r"Instance spawned successfully"]),
        }
    if dataset_name == "apache":
        return {
            "worker": _find([
                r"workerEnv in error state",
                r"still did not exit, sending a SIGTERM",
                r"Factory error creating",
            ])
        }
    if dataset_name == "linux":
        return {
            "auth": _find([r"authentication failure", r"check pass; user unknown", r"Authentication failed from"]),
            "exploit": _find([r"gethostbyname error for <PAYLOAD>"]),
            "kernel": _find([r"Out of Memory: Killed process", r"Call Trace:", r"page allocation failure"]),
        }
    return {}


def build_inference_bundle(dataset_name: str, processed_root: Path = PROCESSED_DIR) -> Path:
    t0 = time.perf_counter()
    cfg = load_config(dataset_name)
    ds_dir = processed_root / dataset_name
    seed = int(cfg.get("project", {}).get("random_seed", 42))

    ew_df = pq.read_table(ds_dir / "event_windows.parquet").to_pandas()
    utc_df = pq.read_table(ds_dir / "unit_template_counts.parquet").to_pandas()
    tmpl_df = pq.read_table(ds_dir / "templates.parquet").to_pandas()
    lbl_df = pq.read_table(ds_dir / "labels.parquet").to_pandas()
    det_df = pq.read_table(
        ds_dir / "detector_scores.parquet",
        columns=["unit_id", "detector_name", "detector_family", "raw_score", "threshold_used"],
    ).to_pandas()
    ev_rep = json.loads((ds_dir / "evaluation_report.json").read_text(encoding="utf-8"))

    baseline_mask = ew_df["is_baseline"].to_numpy(dtype=bool)
    unit_types = ew_df["unit_type"].astype(str).to_numpy()

    if dataset_name == "hdfs" and len(lbl_df) > 0:
        ent_lbls = lbl_df[lbl_df["label_level"].astype(str) == "entity"]
        gt_map = dict(zip(ent_lbls["unit_key"].astype(str), ent_lbls["label"].astype(int)))
        y_all = np.array([gt_map.get(str(e), -1) for e in ew_df["entity_id"]], dtype=np.int8)
        fit_mask = baseline_mask & (y_all == 0)
    else:
        fit_mask = baseline_mask

    # 1. Frozen Drain3 miner (learned on training data only)
    miner = _fit_frozen_drain3(dataset_name, cfg)
    drain_tmap = miner.final_template_map()

    # 2. Sparse template-count matrix on training units
    uid_to_row = {uid: i for i, uid in enumerate(ew_df["unit_id"].astype(str).tolist())}
    train_uids = set(ew_df.loc[baseline_mask, "unit_id"].astype(str).tolist())
    train_templates = {int(t) for t in utc_df.loc[utc_df["unit_id"].isin(train_uids), "template_id"].unique() if int(t) >= 0}
    sorted_tids = sorted(train_templates)
    tid_to_col = {tid: c for c, tid in enumerate(sorted_tids)}
    unseen_col = len(sorted_tids)
    n_cols = unseen_col + 1

    rows = utc_df["unit_id"].map(uid_to_row).to_numpy(dtype=np.int32)
    cols = np.array([tid_to_col.get(int(t), unseen_col) for t in utc_df["template_id"].to_numpy(dtype=np.int32)], dtype=np.int32)
    data = utc_df["count"].to_numpy(dtype=np.float64)
    X_counts = csr_matrix((data, (rows, cols)), shape=(len(ew_df), n_cols), dtype=np.float64)

    # 3. Statistical baselines per unit_type
    stat_baselines: dict[str, dict[str, Any]] = {}
    for ut in np.unique(unit_types):
        m = (unit_types == ut) & fit_mask
        if not m.any():
            continue
        sub = ew_df.loc[m]
        n_arr = sub["n_logs"].to_numpy(dtype=np.float64)
        dur_arr = sub["duration_s"].to_numpy(dtype=np.float64)
        dur_valid = dur_arr[np.isfinite(dur_arr)]
        val_arr = sub["value_max"].to_numpy(dtype=np.float64)
        val_valid = val_arr[np.isfinite(val_arr)]
        err_arr = sub["n_error"].to_numpy(dtype=np.float64)

        q25_n, med_n, q75_n = np.percentile(n_arr, [25, 50, 75])
        q25_d, med_d, q75_d = np.percentile(dur_valid, [25, 50, 75]) if len(dur_valid) else (0.0, 0.0, 0.0)

        base_vec = np.asarray(X_counts[m].sum(axis=0)).ravel().astype(np.float64)
        p_base = base_vec / max(base_vec.sum(), 1.0)
        p_base = (p_base + 1e-12) / (1.0 + 1e-12 * len(p_base))

        df_vec = np.asarray((X_counts[m] > 0).sum(axis=0)).ravel().astype(np.float64)
        idf_vec = np.log2((int(m.sum()) + 1.0) / (df_vec + 0.5))

        stat_baselines[str(ut)] = {
            "n_logs_mean": float(np.mean(n_arr)),
            "n_logs_std": max(float(np.std(n_arr)), 1e-6),
            "n_logs_q25": float(q25_n),
            "n_logs_med": float(med_n),
            "n_logs_q75": float(q75_n),
            "n_logs_iqr": max(float(q75_n - q25_n), 1e-6),
            "n_err_mean": float(np.mean(err_arr)),
            "n_err_std": max(float(np.std(err_arr)), 1e-6),
            "n_err_p99": max(float(np.percentile(err_arr, 99)), 10.0),
            "dur_q25": float(q25_d),
            "dur_med": float(med_d),
            "dur_q75": float(q75_d),
            "dur_iqr": max(float(q75_d - q25_d), 1e-6),
            "dur_p995": float(np.percentile(dur_valid, 99.5)) if len(dur_valid) else 60.0,
            "val_mean": float(np.mean(val_valid)) if len(val_valid) else 0.0,
            "val_std": max(float(np.std(val_valid)), 1e-6) if len(val_valid) else 1.0,
            "val_p995": float(np.percentile(val_valid, 99.5)) if len(val_valid) else 30.0,
            "has_val": bool(len(val_valid) > 0),
            "p_base": p_base,
            "idf": idf_vec,
        }

    # 4. ML models per unit_type (StandardScaler + IsolationForest + optional PCA)
    X_log = np.log1p(X_counts.toarray().astype(np.float64))
    if dataset_name == "openstack":
        dur = np.nan_to_num(ew_df["duration_s"].to_numpy(dtype=np.float64), nan=0.0)
        vmean = np.nan_to_num(ew_df["value_mean"].to_numpy(dtype=np.float64), nan=0.0)
        vmax = np.nan_to_num(ew_df["value_max"].to_numpy(dtype=np.float64), nan=0.0)
        nlogs = ew_df["n_logs"].to_numpy(dtype=np.float64)
        X_ml = np.hstack([X_log, np.column_stack([np.log1p(np.maximum(dur, 0.0)), vmean, vmax, np.log1p(nlogs)])])
    else:
        X_ml = X_log

    ml_models: dict[str, dict[str, Any]] = {}
    run_pca = dataset_name in ("hdfs", "openstack")
    for ut in np.unique(unit_types):
        m = (unit_types == ut) & fit_mask
        if int(m.sum()) < 10:
            continue
        scaler = StandardScaler()
        X_fit = scaler.fit_transform(X_ml[m])
        iso = IsolationForest(
            n_estimators=150,
            max_samples=min(2048 if dataset_name == "hdfs" else 512, int(m.sum())),
            contamination="auto",
            random_state=seed,
            n_jobs=-1,
        )
        iso.fit(X_fit)
        if_med = float(np.median(-iso.decision_function(X_fit)))
        pca = None
        pca_med = 0.0
        if run_pca and X_fit.shape[1] >= 3:
            pca = PCA(n_components=0.95, svd_solver="full", random_state=seed)
            pca.fit(X_fit)
            if pca.n_components_ >= X_fit.shape[1]:
                pca = PCA(n_components=max(1, X_fit.shape[1] - 2), random_state=seed)
                pca.fit(X_fit)
            X_proj = pca.inverse_transform(pca.transform(X_fit))
            pca_med = float(np.median(np.linalg.norm(X_fit - X_proj, axis=1)))
        ml_models[str(ut)] = {"scaler": scaler, "iforest": iso, "if_med": if_med, "pca": pca, "pca_med": pca_med}

    # 5. Pattern transition model (for entity datasets)
    bigram_model = None
    if dataset_name in ("hdfs", "openstack"):
        bigram_model = _build_bigram_model(dataset_name, ds_dir, ew_df, fit_mask & (unit_types == "entity"))

    # 6. Rule column maps & baseline thresholds
    rule_cols = _compile_rule_col_map(tmpl_df, tid_to_col, dataset_name)
    rule_params: dict[str, float] = {}
    if dataset_name == "hdfs" and rule_cols.get("add"):
        add_c = np.asarray(X_counts[fit_mask][:, rule_cols["add"]].sum(axis=1)).ravel()
        rule_params["base_rep"] = float(np.median(add_c)) if len(add_c) else 3.0
    elif dataset_name == "apache" and rule_cols.get("worker"):
        wk_c = np.asarray(X_counts[fit_mask][:, rule_cols["worker"]].sum(axis=1)).ravel()
        rule_params["worker_p99"] = max(float(np.percentile(wk_c, 99)), 5.0)
    elif dataset_name == "linux":
        auth_c = np.asarray(X_counts[fit_mask][:, rule_cols["auth"]].sum(axis=1)).ravel() if rule_cols.get("auth") else np.zeros(1)
        kern_c = np.asarray(X_counts[fit_mask][:, rule_cols["kernel"]].sum(axis=1)).ravel() if rule_cols.get("kernel") else np.zeros(1)
        rule_params["auth_p99"] = max(float(np.percentile(auth_c, 99)), 10.0)
        rule_params["kernel_p99"] = max(float(np.percentile(kern_c, 99)), 10.0)

    # 7. Exact empirical CDF calibration arrays (subsampled/sorted from training baseline detector_scores)
    uid_to_ut = dict(zip(ew_df["unit_id"].astype(str), unit_types))
    fit_uid_set = set(ew_df.loc[fit_mask, "unit_id"].astype(str))
    cal_cdfs: dict[tuple[str, str], np.ndarray] = {}
    det_meta: dict[str, dict[str, Any]] = {}
    for dname, grp in det_df.groupby("detector_name"):
        det_meta[str(dname)] = {
            "family": str(grp["detector_family"].iloc[0]),
            "threshold_used": float(grp["threshold_used"].iloc[0]),
        }
        sub_fit = grp[grp["unit_id"].isin(fit_uid_set)]
        sub_ut = sub_fit["unit_id"].map(uid_to_ut).to_numpy()
        raw_vals = sub_fit["raw_score"].to_numpy(dtype=np.float64)
        for ut in np.unique(sub_ut):
            arr = np.sort(raw_vals[sub_ut == ut])
            # Compress large HDFS CDF (>50k) cleanly via 20,000 exact quantile knots (max error < 0.00005)
            if len(arr) > 20_000:
                idx = np.linspace(0, len(arr) - 1, 20_000).astype(int)
                arr = arr[idx]
            cal_cdfs[(str(dname), str(ut))] = arr

    bundle = {
        "dataset_name": dataset_name,
        "config": cfg,
        "drain3_miner": miner.miner,
        "drain3_template_map": drain_tmap,
        "train_templates": train_templates,
        "tid_to_col": tid_to_col,
        "unseen_col": unseen_col,
        "n_cols": n_cols,
        "stat_baselines": stat_baselines,
        "ml_models": ml_models,
        "bigram_model": bigram_model,
        "rule_cols": rule_cols,
        "rule_params": rule_params,
        "cal_cdfs": cal_cdfs,
        "det_meta": det_meta,
        "fusion_weights": ev_rep["fusion_weights"],
        "fusion_mode": ev_rep["fusion_mode"],
        "operating_threshold": float(ev_rep["operating_threshold"]),
        "risk_cutoffs": ev_rep["risk_cutoffs"],
    }
    out_path = ds_dir / "inference_bundle.joblib"
    joblib.dump(bundle, out_path, compress=3)
    logger.info(
        "[%s] Saved frozen inference bundle -> %s (%.2f MB, %.2fs)",
        dataset_name,
        out_path,
        out_path.stat().st_size / 1e6,
        time.perf_counter() - t0,
    )
    return out_path


def _cal_lookup(bundle: dict[str, Any], det_name: str, ut: str, raw: float) -> float:
    arr = bundle["cal_cdfs"].get((det_name, ut))
    if arr is None or len(arr) == 0:
        return 0.0
    rank = int(np.searchsorted(arr, raw, side="left"))
    return float(np.clip(rank / float(len(arr)), 0.0, 1.0))


def _jsd_single(vec: np.ndarray, p_base: np.ndarray) -> float:
    s = float(vec.sum())
    if s <= 0:
        return 0.0
    q = vec / s
    nz = q > 0
    qv = q[nz]
    pv = p_base[nz]
    mv = 0.5 * (qv + pv)
    val = 0.5 + 0.5 * float(np.sum(qv * np.log2(qv / mv) + pv * np.log2(pv / mv) - pv))
    return float(np.sqrt(max(val, 0.0)))


def score_raw_lines(
    dataset_name: str,
    raw_lines: list[str],
    bundle: dict[str, Any] | None = None,
    processed_root: Path = PROCESSED_DIR,
) -> dict[str, Any]:
    """Parse and score arbitrary raw log lines using a frozen read-only inference bundle."""
    if bundle is None:
        bundle = joblib.load(processed_root / dataset_name / "inference_bundle.joblib")

    cfg = bundle["config"]
    adapter = get_adapter(dataset_name, cfg)
    drain = bundle["drain3_miner"]
    tmap = bundle["drain3_template_map"]
    train_templates: set[int] = bundle["train_templates"]
    tid_to_col: dict[int, int] = bundle["tid_to_col"]
    unseen_col: int = bundle["unseen_col"]
    n_cols: int = bundle["n_cols"]

    units_cfg = cfg["units"]
    primary_type = units_cfg["primary_unit_type"]
    fallback_type = units_cfg.get("fallback_unit_type")
    win_spec = units_cfg.get("window_size") or units_cfg.get("fallback_window_size") or "1h"
    win_s = _parse_window_seconds(win_spec)
    win_delta = timedelta(seconds=win_s)

    parsed_rows: list[dict[str, Any]] = []
    acc_map: dict[str, _UnitAcc] = {}
    entity_seqs: dict[str, list[int]] = {}

    for line_no, raw in enumerate(raw_lines, 1):
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        row = adapter.parse_line("live_input.log", line_no, line)
        if row["parse_status"] in ("ok", "continuation"):
            c = drain.match(row["message"])
            if c is None:
                row["template_id"] = -1
                row["template"] = "<UNSEEN TEMPLATE>"
            else:
                tid = int(c.cluster_id)
                row["template_id"] = tid
                row["template"] = tmap.get(tid, c.get_template())
        else:
            row["template_id"] = -1
            row["template"] = "<PARSE FAILED>"

        parsed_rows.append(row)

        # Assign to unit
        eids = row["entity_ids_all"]
        ts = row["timestamp"]
        if primary_type == "entity" and eids:
            for eid in eids:
                uid = f"{dataset_name}:entity:{eid}"
                if uid not in acc_map:
                    acc_map[uid] = _UnitAcc(uid, "entity", eid, None, None)
                    entity_seqs[uid] = []
                acc_map[uid].add(row["log_id"], ts, row["service_or_component"], row["level_norm"], row["template_id"], row["value"])
                entity_seqs[uid].append(int(row["template_id"]))
        elif primary_type == "entity" and fallback_type == "time_window":
            ws = _floor_timestamp(ts, win_s) if ts is not None else datetime(1970, 1, 1)
            uid = f"{dataset_name}:window:{ws.isoformat()}"
            if uid not in acc_map:
                acc_map[uid] = _UnitAcc(uid, "window", None, ws, ws + win_delta)
            acc_map[uid].add(row["log_id"], ts, row["service_or_component"], row["level_norm"], row["template_id"], row["value"])
        else:
            ws = _floor_timestamp(ts, win_s) if ts is not None else datetime(1970, 1, 1)
            uid = f"{dataset_name}:window:{ws.isoformat()}"
            if uid not in acc_map:
                acc_map[uid] = _UnitAcc(uid, "window", None, ws, ws + win_delta)
            acc_map[uid].add(row["log_id"], ts, row["service_or_component"], row["level_norm"], row["template_id"], row["value"])

    unit_results: list[dict[str, Any]] = []
    weights = bundle["fusion_weights"]
    op_th = bundle["operating_threshold"]
    rcuts = bundle["risk_cutoffs"]

    for uid, u in acc_map.items():
        ut = u.unit_type
        sb = bundle["stat_baselines"].get(ut) or next(iter(bundle["stat_baselines"].values()))
        vec = np.zeros(n_cols, dtype=np.float64)
        for tid, cnt in u.tmpl_counts.items():
            vec[tid_to_col.get(tid, unseen_col)] += cnt

        n_logs = float(u.n_logs)
        n_err = float(u.n_error)
        dur = (
            float((u.max_ts - u.min_ts).total_seconds())
            if (ut == "entity" and u.min_ts and u.max_ts)
            else float(win_s)
        )
        vmean = (u.val_sum / u.val_cnt) if u.val_cnt > 0 else np.nan
        vmax = u.val_max if u.val_max is not None else np.nan
        n_new = sum(1 for tid in u.tmpl_counts if tid < 0 or tid not in train_templates)

        dets: list[dict[str, Any]] = []

        def _add(name: str, fam: str, raw: float, obs: float | None, base: float | None, fixed_th: float | None = None, crit: bool = False) -> None:
            cal = _cal_lookup(bundle, name, ut, raw)
            if fixed_th is not None:
                fired = bool(raw >= fixed_th)
                if crit and fired:
                    cal = max(cal, 0.995)
            else:
                fired = bool(cal >= 0.98)
            dets.append({
                "detector_name": name,
                "detector_family": fam,
                "raw_score": round(float(raw), 4),
                "calibrated_score": round(float(cal), 4),
                "fired": fired,
                "is_critical_override": crit,
                "observed_value": None if (obs is None or not np.isfinite(obs)) else round(float(obs), 4),
                "baseline_value": None if (base is None or not np.isfinite(base)) else round(float(base), 4),
            })

        # 1. Statistical
        if dataset_name in ("apache", "linux"):
            rz = max((n_logs - sb["n_logs_mean"]) / sb["n_logs_std"], 0.0)
            _add("stat_rolling_zscore_volume", "statistical", rz, n_logs, sb["n_logs_mean"])
            iqr_v = max(max(n_logs - sb["n_logs_q75"], 0.0), max(sb["n_logs_q25"] - n_logs, 0.0)) / sb["n_logs_iqr"]
            _add("stat_iqr_volume", "statistical", iqr_v, n_logs, sb["n_logs_med"])
            if dataset_name == "apache":
                ez = max((n_err - sb["n_err_mean"]) / sb["n_err_std"], 0.0)
                _add("stat_zscore_error_count", "statistical", ez, n_err, sb["n_err_mean"])
        else:
            zv = abs((n_logs - sb["n_logs_mean"]) / sb["n_logs_std"])
            _add("stat_zscore_unit_length", "statistical", zv, n_logs, sb["n_logs_mean"])
            iqr_d = max(max(dur - sb["dur_q75"], 0.0), max(sb["dur_q25"] - dur, 0.0)) / sb["dur_iqr"]
            _add("stat_iqr_duration", "statistical", iqr_d, dur, sb["dur_med"])
            if sb["has_val"]:
                if np.isfinite(vmax):
                    zval = abs((vmax - sb["val_mean"]) / sb["val_std"])
                    if dataset_name == "openstack" and vmax <= sb["val_mean"]:
                        zval = 0.0
                else:
                    zval = 0.0
                _add("stat_zscore_value_max", "statistical", zval, vmax, sb["val_mean"])

        jsd = _jsd_single(vec, sb["p_base"])
        _add("stat_template_jsd", "statistical", jsd, jsd, 0.0)

        # 2. ML
        ml_m = bundle["ml_models"].get(ut)
        if ml_m is not None:
            x_log = np.log1p(vec).reshape(1, -1)
            if dataset_name == "openstack":
                extra = np.array([[math.log1p(max(dur, 0.0)), 0.0 if np.isnan(vmean) else vmean, 0.0 if np.isnan(vmax) else vmax, math.log1p(n_logs)]])
                x_feat = np.hstack([x_log, extra])
            else:
                x_feat = x_log
            x_sc = ml_m["scaler"].transform(x_feat)
            if_raw = float(-ml_m["iforest"].decision_function(x_sc)[0])
            _add("ml_iforest_counts", "ml", if_raw, if_raw, ml_m["if_med"])
            if ml_m["pca"] is not None:
                x_proj = ml_m["pca"].inverse_transform(ml_m["pca"].transform(x_sc))
                pca_raw = float(np.linalg.norm(x_sc - x_proj))
                _add("ml_pca_recon", "ml", pca_raw, pca_raw, ml_m["pca_med"])

        # 3. Pattern
        _add("pattern_unseen_template", "pattern", float(n_new), float(n_new), 0.0)
        if dataset_name in ("hdfs", "openstack") and ut == "entity" and bundle["bigram_model"] is not None:
            bm = bundle["bigram_model"]
            bg_nll = bm["bigram_nll"]
            pen = bm["unseen_penalty"]
            seq = entity_seqs.get(uid, [])
            prev = START_TOKEN
            max_nll = 0.0
            unseen_bg = 0
            for t in seq:
                v = bg_nll.get((prev, t))
                if v is None:
                    v = pen
                    unseen_bg += 1
                if v > max_nll:
                    max_nll = v
                prev = t
            if seq:
                v = bg_nll.get((prev, END_TOKEN))
                if v is None:
                    v = pen
                    unseen_bg += 1
                if v > max_nll:
                    max_nll = v
            bg_raw = max_nll + 2.0 * math.log1p(unseen_bg)
            _add("pattern_rare_transitions", "pattern", bg_raw, bg_raw, 0.0)
        else:
            nz = vec > 0
            rt_raw = float(np.max(sb["idf"][nz] * np.log1p(vec[nz]))) if nz.any() else 0.0
            dname = "pattern_rare_transitions" if dataset_name in ("hdfs", "openstack") else "pattern_rare_template_burst"
            _add(dname, "pattern", rt_raw, rt_raw, 0.0)

        # 4. Rules
        rc = bundle["rule_cols"]
        rp = bundle["rule_params"]
        if dataset_name == "hdfs":
            exc = float(vec[rc.get("exc", [])].sum()) if rc.get("exc") else 0.0
            _add("rule_hdfs_exception_templates", "rule", exc, exc, 0.0, fixed_th=1.0, crit=True)
            add_c = float(vec[rc.get("add", [])].sum()) if rc.get("add") else 0.0
            base_r = rp.get("base_rep", 3.0)
            _add("rule_hdfs_replica_deviation", "rule", abs(add_c - base_r), add_c, base_r, fixed_th=1.0, crit=False)
        elif dataset_name == "openstack":
            vmax0 = 0.0 if np.isnan(vmax) else vmax
            if ut == "entity":
                lat = max(vmax0 / max(sb["val_p995"], 1e-6), dur / max(sb["dur_p995"], 1e-6))
                _add("rule_openstack_extreme_latency", "rule", lat, max(vmax0, dur), sb["val_p995"], fixed_th=1.0, crit=False)
            else:
                lat = vmax0 / max(sb["val_p995"], 1e-6)
                _add("rule_openstack_extreme_latency", "rule", lat, vmax0, sb["val_p995"], fixed_th=1.0, crit=False)
            n_st = float(vec[rc.get("start", [])].sum()) if rc.get("start") else 0.0
            n_sp = float(vec[rc.get("spawn", [])].sum()) if rc.get("spawn") else 0.0
            inc = 1.0 if (ut == "entity" and n_st > 0 and n_sp == 0) else 0.0
            r2 = inc + min(n_err, 5.0)
            _add("rule_openstack_lifecycle_or_error", "rule", r2, r2, 0.0, fixed_th=1.0, crit=True)
        elif dataset_name == "apache":
            ep99 = sb["n_err_p99"]
            _add("rule_apache_error_burst", "rule", n_err / ep99, n_err, ep99, fixed_th=1.0, crit=False)
            wk = float(vec[rc.get("worker", [])].sum()) if rc.get("worker") else 0.0
            wp99 = rp.get("worker_p99", 5.0)
            _add("rule_apache_worker_fault", "rule", wk / wp99, wk, wp99, fixed_th=1.5, crit=True)
        elif dataset_name == "linux":
            auth = float(vec[rc.get("auth", [])].sum()) if rc.get("auth") else 0.0
            exp = float(vec[rc.get("exploit", [])].sum()) if rc.get("exploit") else 0.0
            ap99 = rp.get("auth_p99", 10.0)
            sec = (auth / ap99) + (2.0 if exp > 0 else 0.0)
            _add("rule_linux_auth_security", "rule", sec, auth + exp, ap99, fixed_th=1.0, crit=True)
            kern = float(vec[rc.get("kernel", [])].sum()) if rc.get("kernel") else 0.0
            kp99 = rp.get("kernel_p99", 10.0)
            _add("rule_linux_kernel_fault_burst", "rule", kern / kp99, kern, kp99, fixed_th=1.0, crit=False)

        # Fuse families
        fam_scores: dict[str, float | None] = {}
        crit_override = any(d["is_critical_override"] and d["fired"] for d in dets)
        for f in FAMILIES:
            vals = [d["calibrated_score"] for d in dets if d["detector_family"] == f]
            if not vals:
                fam_scores[f] = None
            elif f == "rule":
                fam_scores[f] = max(vals)
            else:
                fam_scores[f] = float(np.mean(vals))

        num = 0.0
        den = 0.0
        for f in FAMILIES:
            s = fam_scores[f]
            w = float(weights.get(f, 0.0))
            if s is not None and w > 0:
                num += w * s
                den += w
        s_domain = (num / den) if den > 0 else 0.0
        final_score = max(s_domain, 0.995) if crit_override else s_domain
        final_score = float(np.clip(final_score, 0.0, 1.0))

        if crit_override or final_score >= rcuts["critical"]:
            risk = "critical"
        elif final_score >= rcuts["high"]:
            risk = "high"
        elif final_score >= rcuts["medium"]:
            risk = "medium"
        else:
            risk = "low"

        fired = [d["detector_name"] for d in dets if d["fired"]]
        lead = max(dets, key=lambda d: d["calibrated_score"])
        cat = classify_anomaly_category(dataset_name, fired, lead["detector_name"], n_new)
        expl = generate_explanation(
            dataset_name=dataset_name,
            unit_id=uid,
            anomaly_score=final_score,
            risk_level=risk,
            category=cat,
            rule_override=crit_override,
            top_detector=lead["detector_name"],
            top_observed=lead["observed_value"],
            top_baseline=lead["baseline_value"],
            fired_detectors=fired,
            n_logs=u.n_logs,
            n_error=u.n_error,
            n_new_templates=n_new,
        )

        unit_results.append({
            "unit_id": uid,
            "unit_type": ut,
            "entity_id": u.entity_id,
            "n_logs": u.n_logs,
            "n_error": u.n_error,
            "n_new_templates": n_new,
            "anomaly_score": round(final_score, 4),
            "operating_threshold": round(op_th, 4),
            "flagged": bool(final_score >= op_th or crit_override),
            "risk_level": risk,
            "anomaly_category": cat,
            "rule_override": crit_override,
            "family_scores": {k: (None if v is None else round(v, 4)) for k, v in fam_scores.items()},
            "fired_detectors": fired,
            "explanation": expl,
            "detectors": dets,
        })

    unit_results.sort(key=lambda x: -x["anomaly_score"])
    return {
        "dataset_name": dataset_name,
        "fusion_mode": bundle["fusion_mode"],
        "operating_threshold": op_th,
        "parsed_lines": parsed_rows,
        "units": unit_results,
    }


def build_all_bundles() -> None:
    for ds in ["apache", "linux", "openstack", "hdfs"]:
        build_inference_bundle(ds)


if __name__ == "__main__":
    build_all_bundles()
