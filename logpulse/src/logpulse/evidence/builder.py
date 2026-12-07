"""Single-pass streaming evidence builder linking every anomaly to real log_id rows in structured_logs."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from logpulse.common.io import PROCESSED_DIR
from logpulse.common.schemas import ANOMALY_RESULTS_SCHEMA, EVIDENCE_RECORDS_SCHEMA, validate_table
from logpulse.evidence.explanations import classify_anomaly_category, generate_explanation

RE_PRIORITY_KW = re.compile(
    r"(exception|error|failed|failure|interrupted|timed out|oom|out of memory|call trace|sigterm|denied|payload|does not belong)",
    re.I,
)


def _floor_ts_iso(ts: datetime, window_s: int) -> str:
    epoch_s = int((ts - datetime(1970, 1, 1)).total_seconds())
    floored = (epoch_s // window_s) * window_s
    return (datetime(1970, 1, 1) + timedelta(seconds=floored)).isoformat()


def _iter_structured_for_evidence(ds_dir: Path):
    cols = ["log_id", "timestamp", "level_norm", "entity_ids_all", "message", "template_id", "value"]
    parts_dir = ds_dir / "structured_logs_parts"
    if parts_dir.exists():
        for p in sorted(parts_dir.glob("part_*.parquet")):
            yield pq.read_table(p, columns=cols)
    else:
        yield pq.read_table(ds_dir / "structured_logs.parquet", columns=cols)


def _line_priority(tid: int, level_norm: str | None, msg: str, val: float | None, train_templates: set[int]) -> tuple[int, float]:
    """Higher tuple = stronger supporting evidence line."""
    prio = 1
    if tid < 0 or tid not in train_templates:
        prio = 5
    elif level_norm in ("CRITICAL", "ERROR"):
        prio = 4
    elif RE_PRIORITY_KW.search(msg):
        prio = 3
    elif level_norm == "WARN":
        prio = 2
    val_score = float(val) if val is not None else 0.0
    return prio, val_score


def _evidence_reason(tid: int, level_norm: str | None, msg: str, val: float | None, train_templates: set[int], top_detector: str) -> str:
    if tid < 0:
        return f"Unseen template (template_id=-1) selected by {top_detector}"
    if tid not in train_templates:
        return f"Template {tid} not observed in training baseline ({top_detector})"
    if level_norm in ("CRITICAL", "ERROR"):
        return f"{level_norm} log line (template {tid}) supporting {top_detector}"
    if RE_PRIORITY_KW.search(msg):
        return f"Fault/security keyword match in template {tid} ({top_detector})"
    if val is not None and val > 0:
        return f"High numeric metric value={val:.3f} in template {tid} ({top_detector})"
    return f"Representative event (template {tid}) in unit flagged by {top_detector}"


def build_anomalies_and_evidence(
    dataset_name: str,
    ew_df: pd.DataFrame,
    final_scores: np.ndarray,
    risk_levels: np.ndarray,
    fam_scores: dict[str, np.ndarray | None],
    crit_override: np.ndarray,
    calibrated_detectors: list[dict[str, Any]],
    threshold: float,
    fusion_version: str,
    train_templates: set[int],
    window_seconds: int | None,
    ground_truth_map: dict[str, int] | None = None,
    max_evidence_per_anomaly: int = 3,
    processed_root: Path = PROCESSED_DIR,
) -> tuple[pa.Table, pa.Table, list[str], list[list[str]]]:
    """Build schema-valid anomaly_results.parquet and evidence_records.parquet for all flagged units.

    Every flagged anomaly is guaranteed >= 1 real log_id from structured_logs (0 orphans).
    """
    n_units = len(ew_df)
    ds_dir = processed_root / dataset_name

    # Precompute fired detectors & lead detector per unit
    fired_lists: list[list[str]] = [[] for _ in range(n_units)]
    lead_det_idx = np.zeros(n_units, dtype=np.int32)
    lead_det_cal = np.full(n_units, -1.0, dtype=np.float64)

    for d_idx, det in enumerate(calibrated_detectors):
        dname = det["detector_name"]
        cal = det["calibrated_score"]
        fired = det["fired"]
        better = cal > lead_det_cal
        lead_det_cal = np.where(better, cal, lead_det_cal)
        lead_det_idx = np.where(better, d_idx, lead_det_idx)
        for u_idx in np.where(fired)[0]:
            fired_lists[int(u_idx)].append(dname)

    # Flagged mask: anomaly_score >= threshold OR critical rule override
    flagged_mask = (final_scores >= threshold) | crit_override
    flagged_indices = np.where(flagged_mask)[0]

    # Precompute explanations & categories for all units (used by top-K proxy review as well)
    all_explanations: list[str] = [""] * n_units
    flagged_meta: dict[str, dict[str, Any]] = {}

    # Compute explanations for flagged + top 30 units (fast even on 575k HDFS blocks!)
    top30 = set(np.argsort(-final_scores)[:30].tolist())
    explain_set = set(flagged_indices.tolist()) | top30

    for idx in explain_set:
        r = ew_df.iloc[idx]
        uid = str(r["unit_id"])
        d_i = int(lead_det_idx[idx])
        lead_det = calibrated_detectors[d_i]
        dname = lead_det["detector_name"]
        obs = lead_det["observed_value"][idx]
        base = lead_det["baseline_value"][idx]
        obs_f = float(obs) if (obs is not None and np.isfinite(obs)) else None
        base_f = float(base) if (base is not None and np.isfinite(base)) else None
        cat = classify_anomaly_category(dataset_name, fired_lists[idx], dname, int(r["n_new_templates"]))
        expl = generate_explanation(
            dataset_name=dataset_name,
            unit_id=uid,
            anomaly_score=float(final_scores[idx]),
            risk_level=str(risk_levels[idx]),
            category=cat,
            rule_override=bool(crit_override[idx]),
            top_detector=dname,
            top_observed=obs_f,
            top_baseline=base_f,
            fired_detectors=fired_lists[idx],
            n_logs=int(r["n_logs"]),
            n_error=int(r["n_error"]),
            n_new_templates=int(r["n_new_templates"]),
        )
        all_explanations[idx] = expl
        if flagged_mask[idx]:
            flagged_meta[uid] = {
                "idx": idx,
                "anomaly_id": f"{dataset_name}:{uid}:{fusion_version}",
                "category": cat,
                "explanation": expl,
                "top_detector": dname,
                "obs": obs_f,
                "base": base_f,
                "dev": (obs_f - base_f) if (obs_f is not None and base_f is not None) else None,
            }

    # Single streaming pass over structured_logs to collect top-K real supporting log lines per flagged unit!
    flagged_uids = set(flagged_meta.keys())
    # Keep up to max_evidence_per_anomaly best (prio_tuple, log_id, ts, msg, tid) per flagged uid
    ev_heap: dict[str, list[tuple[tuple[int, float], str, datetime | None, str, int]]] = {}

    if flagged_uids:
        is_entity_primary = dataset_name in ("hdfs", "openstack")
        for tbl in _iter_structured_for_evidence(ds_dir):
            c_lid = tbl.column("log_id").to_pylist()
            c_ts = tbl.column("timestamp").to_pylist()
            c_lvl = tbl.column("level_norm").to_pylist()
            c_eids = tbl.column("entity_ids_all").to_pylist()
            c_msg = tbl.column("message").to_pylist()
            c_tid = tbl.column("template_id").to_pylist()
            c_val = tbl.column("value").to_pylist()

            for lid, ts, lvl, eids, msg, tid, val in zip(c_lid, c_ts, c_lvl, c_eids, c_msg, c_tid, c_val):
                matched_uids: list[str] = []
                if is_entity_primary and eids:
                    for eid in eids:
                        u = f"{dataset_name}:entity:{eid}"
                        if u in flagged_uids:
                            matched_uids.append(u)
                elif window_seconds is not None and ts is not None:
                    u = f"{dataset_name}:window:{_floor_ts_iso(ts, window_seconds)}"
                    if u in flagged_uids:
                        matched_uids.append(u)

                if not matched_uids:
                    continue

                prio = _line_priority(int(tid), lvl, msg, val, train_templates)
                for u in matched_uids:
                    cur = ev_heap.get(u)
                    if cur is None:
                        ev_heap[u] = [(prio, lid, ts, msg, int(tid))]
                    elif len(cur) < max_evidence_per_anomaly:
                        cur.append((prio, lid, ts, msg, int(tid)))
                        cur.sort(key=lambda x: x[0], reverse=True)
                    elif prio > cur[-1][0]:
                        cur[-1] = (prio, lid, ts, msg, int(tid))
                        cur.sort(key=lambda x: x[0], reverse=True)

    # Assemble anomaly_results and evidence_records columnar buffers
    a_aid, a_ds, a_uid, a_eid, a_svc = [], [], [], [], []
    a_ts, a_ws, a_we, a_cat, a_score, a_risk = [], [], [], [], [], []
    a_sstat, a_sml, a_spat, a_srule = [], [], [], []
    a_methods, a_rovr, a_expl, a_evids, a_gt, a_split, a_fver = [], [], [], [], [], [], []

    e_evid, e_aid, e_lid, e_rank, e_ts, e_msg, e_tid = [], [], [], [], [], [], []
    e_obs, e_base, e_dev, e_det, e_reason = [], [], [], [], []

    # Sort flagged anomalies by score descending
    sorted_flagged = sorted(flagged_indices.tolist(), key=lambda i: -float(final_scores[i]))
    for idx in sorted_flagged:
        r = ew_df.iloc[idx]
        uid = str(r["unit_id"])
        meta = flagged_meta[uid]
        aid = meta["anomaly_id"]

        lines = ev_heap.get(uid, [])
        if not lines:
            # Guarantee every anomaly has >= 1 valid log_id using unit's first_log_id
            lines = [((0, 0.0), str(r["first_log_id"]), r["window_start"].to_pydatetime() if pd.notna(r["window_start"]) else None, "Unit boundary event", -1)]

        ev_ids_for_anom: list[str] = []
        for rank_i, (_, lid, ts_ev, msg_ev, tid_ev) in enumerate(lines, 1):
            evid = f"{aid}:{rank_i}"
            ev_ids_for_anom.append(evid)
            e_evid.append(evid)
            e_aid.append(aid)
            e_lid.append(lid)
            e_rank.append(rank_i)
            e_ts.append(ts_ev)
            e_msg.append(msg_ev[:500])
            e_tid.append(tid_ev)
            e_obs.append(meta["obs"])
            e_base.append(meta["base"])
            e_dev.append(meta["dev"])
            e_det.append(meta["top_detector"])
            e_reason.append(
                _evidence_reason(tid_ev, None, msg_ev, meta["obs"], train_templates, meta["top_detector"])
            )

        w_start = r["window_start"].to_pydatetime() if pd.notna(r["window_start"]) else None
        w_end = r["window_end"].to_pydatetime() if pd.notna(r["window_end"]) else None
        eid = None if pd.isna(r["entity_id"]) else str(r["entity_id"])
        svc = None if pd.isna(r["service_or_component"]) else str(r["service_or_component"])
        gt = ground_truth_map.get(eid) if (ground_truth_map is not None and eid is not None) else None

        a_aid.append(aid)
        a_ds.append(dataset_name)
        a_uid.append(uid)
        a_eid.append(eid)
        a_svc.append(svc)
        a_ts.append(w_start)
        a_ws.append(w_start)
        a_we.append(w_end)
        a_cat.append(meta["category"])
        a_score.append(float(final_scores[idx]))
        a_risk.append(str(risk_levels[idx]))
        a_sstat.append(float(fam_scores["statistical"][idx]) if fam_scores["statistical"] is not None else None)
        a_sml.append(float(fam_scores["ml"][idx]) if fam_scores["ml"] is not None else None)
        a_spat.append(float(fam_scores["pattern"][idx]) if fam_scores["pattern"] is not None else None)
        a_srule.append(float(fam_scores["rule"][idx]) if fam_scores["rule"] is not None else None)
        a_methods.append(fired_lists[idx])
        a_rovr.append(bool(crit_override[idx]))
        a_expl.append(meta["explanation"])
        a_evids.append(ev_ids_for_anom)
        a_gt.append(gt)
        a_split.append(str(r["split"]))
        a_fver.append(fusion_version)

    def _cat(vals: list[str], field: pa.Field) -> pa.Array:
        if not vals:
            return pa.array([], type=field.type)
        return pa.array(vals, type=pa.string()).dictionary_encode().cast(field.type)

    anom_table = pa.Table.from_arrays(
        [
            pa.array(a_aid, type=pa.string()),
            _cat(a_ds, ANOMALY_RESULTS_SCHEMA.field("dataset_name")),
            pa.array(a_uid, type=pa.string()),
            pa.array(a_eid, type=pa.string()),
            pa.array(a_svc, type=pa.string()),
            pa.array(a_ts, type=pa.timestamp("ms")),
            pa.array(a_ws, type=pa.timestamp("ms")),
            pa.array(a_we, type=pa.timestamp("ms")),
            _cat(a_cat, ANOMALY_RESULTS_SCHEMA.field("anomaly_category")),
            pa.array(a_score, type=pa.float32()),
            _cat(a_risk, ANOMALY_RESULTS_SCHEMA.field("risk_level")),
            pa.array(a_sstat, type=pa.float32()),
            pa.array(a_sml, type=pa.float32()),
            pa.array(a_spat, type=pa.float32()),
            pa.array(a_srule, type=pa.float32()),
            pa.array(a_methods, type=pa.list_(pa.string())),
            pa.array(a_rovr, type=pa.bool_()),
            pa.array(a_expl, type=pa.string()),
            pa.array(a_evids, type=pa.list_(pa.string())),
            pa.array(a_gt, type=pa.int8()),
            _cat(a_split, ANOMALY_RESULTS_SCHEMA.field("split")),
            pa.array(a_fver, type=pa.string()),
        ],
        schema=ANOMALY_RESULTS_SCHEMA,
    )
    validate_table(anom_table, ANOMALY_RESULTS_SCHEMA, name=f"{dataset_name}.anomaly_results")

    ev_table = pa.Table.from_arrays(
        [
            pa.array(e_evid, type=pa.string()),
            pa.array(e_aid, type=pa.string()),
            pa.array(e_lid, type=pa.string()),
            pa.array(e_rank, type=pa.int16()),
            pa.array(e_ts, type=pa.timestamp("ms")),
            pa.array(e_msg, type=pa.string()),
            pa.array(e_tid, type=pa.int32()),
            pa.array(e_obs, type=pa.float64()),
            pa.array(e_base, type=pa.float64()),
            pa.array(e_dev, type=pa.float64()),
            pa.array(e_det, type=pa.string()),
            pa.array(e_reason, type=pa.string()),
        ],
        schema=EVIDENCE_RECORDS_SCHEMA,
    )
    validate_table(ev_table, EVIDENCE_RECORDS_SCHEMA, name=f"{dataset_name}.evidence_records")
    return anom_table, ev_table, all_explanations, fired_lists
