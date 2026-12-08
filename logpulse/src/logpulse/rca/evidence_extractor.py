"""Part A: Multi-dataset evidence extraction for LogPulse RCA.

Supports all four LogHub domains (HDFS, OpenStack, Apache, Linux) from either:
- Live/raw parsed log streams (`score_raw_lines` output), or
- Precomputed processed Parquet artifacts (optionally enriched with `structured_logs`).

Preserves original log messages verbatim and extracts timestamps, severity,
component, entity/unit identifiers, event templates, and surrounding events.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from logpulse.common.io import PROCESSED_DIR
from logpulse.rca.models import BlockContext, EvidenceItem, SurroundingEvent

RE_BLK = re.compile(r"blk_-?\d+")
RE_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
RE_IP_PORT = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d{1,3}){3}:\d+)")
RE_IP = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d{1,3}){3})(?!\d)")
RE_JAVA_EXC = re.compile(r"([a-zA-Z_][\w$]*(?:\.[a-zA-Z_][\w$]*)*(?:Exception|Error))\b")
RE_LOG_ID_LINE = re.compile(r":(\d+)$")
RE_LATENCY_VAL = re.compile(r"(?:Took\s+(\d+(?:\.\d+)?)\s+seconds|time:\s*(\d+(?:\.\d+)?))", re.I)


def _to_dt(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            return None
        return val.to_pydatetime()
    if isinstance(val, datetime):
        return val
    try:
        ts = pd.to_datetime(val)
        return None if pd.isna(ts) else ts.to_pydatetime()
    except Exception:
        return None


def _parse_line_no(log_id: str, fallback: int | None = None) -> int | None:
    if fallback is not None:
        return int(fallback)
    m = RE_LOG_ID_LINE.search(str(log_id))
    return int(m.group(1)) if m else None


def extract_endpoints(text: str) -> list[str]:
    """Extract unique IP:port or IP endpoints from a log message."""
    eps = RE_IP_PORT.findall(text)
    if eps:
        return list(dict.fromkeys(eps))
    ips = RE_IP.findall(text)
    return list(dict.fromkeys(ips))


def extract_exceptions(text: str) -> list[str]:
    """Extract exception/error tokens from a log message."""
    return list(dict.fromkeys(RE_JAVA_EXC.findall(text)))


def infer_component(dataset_name: str, message: str, fallback_component: str | None = None) -> str | None:
    """Infer component/service when structured component column is absent."""
    msg = message.strip()
    if dataset_name == "hdfs":
        if msg.startswith("BLOCK* NameSystem.") or msg.startswith("BLOCK* ask "):
            return "dfs.FSNamesystem"
        if "PacketResponder" in msg:
            return "dfs.DataNode$PacketResponder"
        if "Unexpected error trying to delete block" in msg or msg.startswith("Deleting block "):
            return "dfs.FSDataset"
        if "Verification succeeded for" in msg:
            return "dfs.DataBlockScanner"
        if any(
            k in msg
            for k in (
                "Receiving block ", "Received block ", "writeBlock ",
                "Exception writing block", "Exception in receiveBlock",
                "Failed to transfer", "Starting thread to transfer block",
                "Transmitted block ", "Served block ", "Got exception while serving",
                "Receiving empty packet", "Changing block file offset", "Checksum mismatch",
            )
        ):
            return "dfs.DataNode$DataXceiver"
        return fallback_component

    if dataset_name == "openstack":
        low = msg.lower()
        if "computemanager" in low or "took " in low or "terminating instance" in low or "timeout" in low:
            return fallback_component or "nova.compute.manager"
        if "creating image" in low or "instance spawned" in low or "instance destroyed" in low or "libvirt" in low or "vm started" in low:
            return fallback_component or "nova.virt.libvirt.driver"
        if '"get ' in low or '"post ' in low or '"delete ' in low:
            return fallback_component or "nova.osapi_compute.wsgi.server"
        if "claim successful" in low:
            return fallback_component or "nova.compute.claims"
        return fallback_component or "nova.compute"

    if dataset_name == "apache":
        low = msg.lower()
        if "mod_jk" in low or "jk2_init" in low or "workerenv" in low or "createbean2" in low or "config.update" in low:
            return "mod_jk"
        if "sigterm" in low or "child process" in low:
            return "httpd-worker"
        return fallback_component or "httpd"

    if dataset_name == "linux":
        low = msg.lower()
        if "gethostbyname" in low:
            return "rpc.statd"
        if "authentication failure" in low or "check pass; user unknown" in low or "session opened" in low or "session closed" in low:
            return fallback_component or "sshd(pam_unix)"
        if "out of memory" in low or "page allocation failure" in low or "call trace" in low or "hardware" in low or "parity" in low:
            return "kernel"
        if "connection from" in low or "authentication failed from" in low:
            return fallback_component or "ftpd"
        return fallback_component or "syslog"

    return fallback_component


def infer_severity_from_template(
    dataset_name: str,
    level_dist_raw: str | None,
    message: str,
) -> str | None:
    """Resolve severity from Drain3 template level_distribution or message cues."""
    if level_dist_raw:
        try:
            dist = json.loads(level_dist_raw) if isinstance(level_dist_raw, str) else dict(level_dist_raw)
            if isinstance(dist, dict) and dist:
                top_lvl = max(dist.items(), key=lambda kv: int(kv[1]))[0]
                if top_lvl != "NONE":
                    return top_lvl
        except Exception:
            pass

    low = message.lower()
    if dataset_name == "linux":
        # Linux syslog has no native severity column; report NONE unless explicit critical keyword
        if any(k in low for k in ("fatal", "parity corruption", "out of memory", "call trace")):
            return "CRITICAL"
        if any(k in low for k in ("error", "failed", "failure", "exited abnormally")):
            return "WARN"
        return "INFO"

    if any(k in low for k in ("fatal", "critical", "socket pool completely exhausted", "traceback")):
        return "ERROR" if dataset_name in ("openstack", "apache") else "CRITICAL"
    if any(k in low for k in ("error", "exception", "failed", "timeout", "unable to stat", "forbidden", "does not exist")):
        return "ERROR" if dataset_name in ("openstack", "apache") else "WARN"
    if any(k in low for k in ("unexpected error", "sigterm", "warn", "checksum mismatch")):
        return "WARN"
    return "INFO"


def classify_event_stage(dataset_name: str, message: str, template: str = "") -> str:
    """Classify a log message into an ordered lifecycle/fault stage for the dataset."""
    combined = f"{message} {template}".lower()

    if dataset_name == "hdfs":
        if "allocateblock" in combined:
            return "ALLOCATE"
        if "receiving block" in combined:
            return "RECEIVE_START"
        if "receiving empty packet" in combined:
            return "EMPTY_PACKET"
        if "writeblock" in combined and "exception" in combined:
            return "WRITE_EXCEPTION"
        if "exception in receiveblock" in combined:
            return "RECEIVE_EXCEPTION"
        if "exception writing block" in combined or "checksum mismatch" in combined:
            return "MIRROR_WRITE_ERROR"
        if "packetresponder" in combined and ("interrupted" in combined or "exception" in combined):
            return "RESPONDER_FAILURE"
        if "packetresponder" in combined and "terminating" in combined:
            return "RESPONDER_TERMINATING"
        if "received block" in combined:
            return "RECEIVED_BLOCK"
        if "does not belong to any file" in combined:
            return "ORPHAN_STORED_BLOCK"
        if "redundant addstoredblock" in combined:
            return "REDUNDANT_STORED_BLOCK"
        if "addstoredblock: blockmap updated" in combined:
            return "STORED_BLOCK"
        if "ask " in combined and "to replicate" in combined:
            return "REPLICATE_REQUEST"
        if "starting thread to transfer block" in combined:
            return "TRANSFER_START"
        if "failed to transfer" in combined:
            return "TRANSFER_FAILURE"
        if "transmitted block" in combined:
            return "TRANSFER_COMPLETE"
        if "pendingreplicationmonitor timed out" in combined:
            return "REPLICATION_TIMEOUT"
        if "blockinfo not found in volumemap" in combined:
            return "DELETE_VOLUMEMAP_ERROR"
        if "unexpected error trying to delete block" in combined:
            return "DELETE_ERROR"
        if "added to invalidset" in combined:
            return "DELETE_SCHEDULED"
        if "deleting block" in combined:
            return "DELETE_FILE"
        if "got exception while serving" in combined:
            return "SERVE_EXCEPTION"
        if "served block" in combined:
            return "SERVED_BLOCK"
        if "verification succeeded" in combined:
            return "VERIFY_OK"
        return "OTHER"

    if dataset_name == "openstack":
        if "claim successful" in combined:
            return "VM_CLAIM"
        if "creating image" in combined:
            return "VM_CREATING_IMAGE"
        if "vm started" in combined:
            return "VM_STARTED"
        if "instance spawned successfully" in combined:
            return "VM_SPAWNED"
        if "took " in combined and "spawn" in combined:
            m = RE_LATENCY_VAL.search(combined)
            val = float(m.group(1) or m.group(2)) if m else 0.0
            return "SLOW_SPAWN" if val >= 30.0 else "SPAWN_TIMING"
        if "took " in combined and "build" in combined:
            m = RE_LATENCY_VAL.search(combined)
            val = float(m.group(1) or m.group(2)) if m else 0.0
            return "SLOW_BUILD" if val >= 35.0 else "BUILD_TIMING"
        if "timeout" in combined or "timed out" in combined:
            return "HYPERVISOR_TIMEOUT"
        if "traceback" in combined or "error during" in combined or "failure" in combined:
            return "COMPUTE_ERROR"
        if "status: 5" in combined or "status: 4" in combined:
            return "HTTP_API_ERROR"
        if "terminating instance" in combined:
            return "VM_TERMINATING"
        if "instance destroyed" in combined:
            return "VM_DESTROYED"
        return "OTHER"

    if dataset_name == "apache":
        if "workerenv in error state" in combined or "can't find child" in combined:
            return "WORKER_ERROR_STATE"
        if "factory error creating" in combined or "can't create" in combined:
            return "WORKER_FACTORY_ERROR"
        if "sigterm" in combined:
            return "WORKER_SIGTERM"
        if "shutting down" in combined:
            return "WORKER_SHUTDOWN"
        if "socket pool" in combined or "exhausted" in combined or "upstream" in combined:
            return "UPSTREAM_EXHAUSTION"
        if "directory index forbidden" in combined or "file does not exist" in combined or "unable to stat" in combined:
            return "CLIENT_ACCESS_OR_404"
        return "OTHER"

    if dataset_name == "linux":
        if "gethostbyname error" in combined:
            return "EXPLOIT_PAYLOAD"
        if "authentication failure" in combined or "user unknown" in combined or "authentication failed" in combined:
            return "AUTH_FAILURE"
        if "out of memory: killed process" in combined or "page allocation failure" in combined:
            return "KERNEL_OOM"
        if "call trace" in combined:
            return "KERNEL_TRACE"
        if "hardware" in combined or "parity corruption" in combined or "fatal" in combined:
            return "HARDWARE_FAULT"
        if "exited abnormally" in combined or "shutdown failed" in combined or "startup failed" in combined:
            return "SERVICE_ABNORMAL_EXIT"
        if "connection from" in combined:
            return "REMOTE_CONNECTION"
        return "OTHER"

    return "OTHER"


FAULT_STAGE_SET = frozenset({
    # HDFS
    "EMPTY_PACKET", "WRITE_EXCEPTION", "RECEIVE_EXCEPTION", "MIRROR_WRITE_ERROR",
    "RESPONDER_FAILURE", "ORPHAN_STORED_BLOCK", "REDUNDANT_STORED_BLOCK",
    "TRANSFER_FAILURE", "REPLICATION_TIMEOUT", "DELETE_VOLUMEMAP_ERROR", "DELETE_ERROR",
    # OpenStack
    "SLOW_SPAWN", "SLOW_BUILD", "HYPERVISOR_TIMEOUT", "COMPUTE_ERROR", "HTTP_API_ERROR",
    # Apache
    "WORKER_ERROR_STATE", "WORKER_FACTORY_ERROR", "WORKER_SIGTERM", "UPSTREAM_EXHAUSTION",
    # Linux
    "EXPLOIT_PAYLOAD", "AUTH_FAILURE", "KERNEL_OOM", "KERNEL_TRACE", "HARDWARE_FAULT", "SERVICE_ABNORMAL_EXIT",
})


def _is_fault_like_event(dataset_name: str, item: EvidenceItem) -> bool:
    if item.template_id == -1:
        return True
    if item.event_stage in FAULT_STAGE_SET:
        return True
    lvl = (item.severity or "").upper()
    if dataset_name == "hdfs" and lvl in ("WARN", "ERROR", "CRITICAL", "FATAL"):
        return "got exception while serving" not in item.original_message.lower()
    if dataset_name == "openstack" and lvl in ("ERROR", "CRITICAL", "FATAL"):
        return True
    if dataset_name == "apache" and item.event_stage != "CLIENT_ACCESS_OR_404" and lvl in ("CRITICAL", "FATAL"):
        return True
    return False


def _build_evidence_item_from_parsed(
    dataset_name: str,
    row: dict[str, Any],
    unit_entity_key: str,
    anomaly_id: str | None = None,
) -> EvidenceItem:
    raw_line = str(row.get("raw_line") or row.get("message") or "")
    msg = str(row.get("message") or raw_line)
    tmpl = str(row.get("template") or "<UNSEEN TEMPLATE>")
    tid = int(row.get("template_id", -1))
    comp = row.get("service_or_component") or infer_component(dataset_name, msg)
    sev = row.get("level_norm") or row.get("level_raw") or infer_severity_from_template(dataset_name, None, msg)
    eids = [str(x) for x in (row.get("entity_ids_all") or [])]
    if not eids and row.get("entity_id"):
        eids = [str(row["entity_id"])]
    if not eids and unit_entity_key:
        eids = [unit_entity_key]
    ts = _to_dt(row.get("timestamp"))
    item = EvidenceItem(
        log_id=str(row.get("log_id") or f"{dataset_name}:live:{row.get('line_no', 0)}"),
        block_id=unit_entity_key,
        timestamp=ts,
        ts_raw=row.get("ts_raw"),
        severity=str(sev) if sev else None,
        component=str(comp) if comp else None,
        template_id=tid,
        event_template=tmpl,
        original_message=msg,
        raw_line=raw_line,
        line_no=_parse_line_no(str(row.get("log_id", "")), row.get("line_no")),
        source_file=row.get("source_file"),
        block_ids_all=eids,
        datanode_endpoints=extract_endpoints(msg),
        exceptions=extract_exceptions(msg),
        event_stage=classify_event_stage(dataset_name, msg, tmpl),
        anomaly_id=anomaly_id,
    )
    item.is_anomalous_event = _is_fault_like_event(dataset_name, item)
    return item


def _collect_surrounding_from_stream(
    dataset_name: str,
    anchor_items: list[EvidenceItem],
    unit_key: str,
    all_rows: list[dict[str, Any]],
    context_lines: int = 3,
    context_seconds: float = 5.0,
    max_surrounding: int = 12,
) -> list[SurroundingEvent]:
    """Retrieve surrounding non-unit log events near anomalous/anchor events in raw stream."""
    if not anchor_items or not all_rows:
        return []

    unit_log_ids = {it.log_id for it in anchor_items}
    fault_anchors = [it for it in anchor_items if it.is_anomalous_event] or anchor_items

    by_line: dict[int, dict[str, Any]] = {}
    for r in all_rows:
        ln = r.get("line_no")
        if ln is not None:
            by_line[int(ln)] = r

    candidates: dict[str, SurroundingEvent] = {}

    for anchor in fault_anchors:
        a_ln = anchor.line_no
        a_ts = anchor.timestamp

        if a_ln is not None and context_lines > 0:
            for ln in range(max(1, a_ln - context_lines), a_ln + context_lines + 1):
                r = by_line.get(ln)
                if r is None:
                    continue
                lid = str(r.get("log_id") or f"{dataset_name}:live:{ln}")
                if lid in unit_log_ids or lid in candidates:
                    continue
                r_ts = _to_dt(r.get("timestamp"))
                off_s = (r_ts - a_ts).total_seconds() if (r_ts is not None and a_ts is not None) else None
                off_l = ln - a_ln
                rel = "before" if off_l < 0 else ("after" if off_l > 0 else "concurrent")
                raw_line = str(r.get("raw_line") or r.get("message") or "")
                msg = str(r.get("message") or raw_line)
                candidates[lid] = SurroundingEvent(
                    log_id=lid,
                    timestamp=r_ts,
                    severity=r.get("level_norm") or r.get("level_raw"),
                    component=r.get("service_or_component") or infer_component(dataset_name, msg),
                    block_id=r.get("entity_id"),
                    template_id=int(r.get("template_id", -1)),
                    event_template=str(r.get("template") or "<UNSEEN TEMPLATE>"),
                    original_message=msg,
                    raw_line=raw_line,
                    relation=rel,
                    offset_seconds=round(off_s, 3) if off_s is not None else None,
                    offset_lines=off_l,
                    anchor_block_id=unit_key,
                    source="log_stream",
                )

        if a_ts is not None and context_seconds > 0:
            for r in all_rows:
                lid = str(r.get("log_id") or f"{dataset_name}:live:{r.get('line_no', 0)}")
                if lid in unit_log_ids or lid in candidates:
                    continue
                r_ts = _to_dt(r.get("timestamp"))
                if r_ts is None:
                    continue
                off_s = (r_ts - a_ts).total_seconds()
                if abs(off_s) <= context_seconds:
                    ln = r.get("line_no")
                    off_l = (int(ln) - a_ln) if (ln is not None and a_ln is not None) else None
                    rel = "before" if off_s < 0 else ("after" if off_s > 0 else "concurrent")
                    raw_line = str(r.get("raw_line") or r.get("message") or "")
                    msg = str(r.get("message") or raw_line)
                    candidates[lid] = SurroundingEvent(
                        log_id=lid,
                        timestamp=r_ts,
                        severity=r.get("level_norm") or r.get("level_raw"),
                        component=r.get("service_or_component") or infer_component(dataset_name, msg),
                        block_id=r.get("entity_id"),
                        template_id=int(r.get("template_id", -1)),
                        event_template=str(r.get("template") or "<UNSEEN TEMPLATE>"),
                        original_message=msg,
                        raw_line=raw_line,
                        relation=rel,
                        offset_seconds=round(off_s, 3),
                        offset_lines=off_l,
                        anchor_block_id=unit_key,
                        source="log_stream",
                    )

    ordered = sorted(
        candidates.values(),
        key=lambda s: (
            abs(s.offset_seconds) if s.offset_seconds is not None else 9999.0,
            abs(s.offset_lines) if s.offset_lines is not None else 9999,
            s.log_id,
        ),
    )
    return ordered[:max_surrounding]


def _rows_for_unit(
    dataset_name: str,
    unit: dict[str, Any],
    parsed_rows: list[dict[str, Any]],
    rows_by_entity: dict[str, list[dict[str, Any]]],
    window_seconds: int,
) -> list[dict[str, Any]]:
    ut = unit.get("unit_type")
    eid = unit.get("entity_id")
    if ut == "entity" and eid:
        return rows_by_entity.get(str(eid), [])

    uid = str(unit.get("unit_id", ""))
    win_str = uid.split(":window:", 1)[1] if ":window:" in uid else ""
    if not win_str:
        return parsed_rows
    win_start = _to_dt(win_str)
    if win_start is None:
        return parsed_rows
    win_end = win_start + timedelta(seconds=window_seconds)
    matched = [
        r for r in parsed_rows
        if (_to_dt(r.get("timestamp")) is not None and win_start <= _to_dt(r.get("timestamp")) < win_end)  # type: ignore[operator]
    ]
    return matched if matched else parsed_rows


def _unit_display_key(unit: dict[str, Any]) -> str:
    if unit.get("entity_id"):
        return str(unit["entity_id"])
    uid = str(unit.get("unit_id", ""))
    parts = uid.split(":", 2)
    return parts[2] if len(parts) == 3 else uid


def extract_from_raw_score_result(
    score_result: dict[str, Any],
    dataset_name: str = "hdfs",
    target_block_ids: list[str] | None = None,
    include_unflagged_targets: bool = True,
    context_lines: int = 3,
    context_seconds: float = 5.0,
) -> list[BlockContext]:
    """Extract rich evidence and surrounding events from `score_raw_lines` output for any dataset."""
    parsed_rows: list[dict[str, Any]] = score_result.get("parsed_lines", [])
    units: list[dict[str, Any]] = score_result.get("units", [])
    target_set = set(target_block_ids) if target_block_ids else None
    window_seconds = 300 if dataset_name == "openstack" else 3600

    rows_by_ent: dict[str, list[dict[str, Any]]] = {}
    for row in parsed_rows:
        eids = row.get("entity_ids_all") or ([] if not row.get("entity_id") else [row["entity_id"]])
        for eid in eids:
            rows_by_ent.setdefault(str(eid), []).append(row)

    contexts: list[BlockContext] = []
    seen_keys: set[str] = set()

    for u in units:
        uid = str(u["unit_id"])
        ukey = _unit_display_key(u)
        if target_set is not None and ukey not in target_set and uid not in target_set:
            continue
        if not u.get("flagged") and not (target_set is not None and include_unflagged_targets):
            continue

        unit_rows = _rows_for_unit(dataset_name, u, parsed_rows, rows_by_ent, window_seconds)
        items = [_build_evidence_item_from_parsed(dataset_name, r, ukey) for r in unit_rows]
        items.sort(key=lambda it: (it.timestamp or datetime.min, it.line_no or 0, it.log_id))

        surrounding = _collect_surrounding_from_stream(
            dataset_name,
            items,
            ukey,
            parsed_rows,
            context_lines=context_lines,
            context_seconds=context_seconds,
        )

        ts_vals = [it.timestamp for it in items if it.timestamp is not None]
        comps = list(dict.fromkeys([it.component for it in items if it.component]))
        eps = list(dict.fromkeys([ep for it in items for ep in it.datanode_endpoints]))

        det_metrics = {
            d["detector_name"]: {
                "raw_score": d.get("raw_score"),
                "calibrated_score": d.get("calibrated_score"),
                "observed_value": d.get("observed_value"),
                "baseline_value": d.get("baseline_value"),
                "fired": d.get("fired"),
            }
            for d in u.get("detectors", [])
        }

        contexts.append(
            BlockContext(
                block_id=ukey,
                unit_id=uid,
                anomaly_id=None,
                anomaly_score=float(u.get("anomaly_score", 0.0)),
                risk_level=str(u.get("risk_level", "low")),
                anomaly_category=str(u.get("anomaly_category", "other")),
                rule_override=bool(u.get("rule_override", False)),
                fired_detectors=list(u.get("fired_detectors", [])),
                split="live",
                first_ts=min(ts_vals) if ts_vals else None,
                last_ts=max(ts_vals) if ts_vals else None,
                components=comps,
                datanode_endpoints=eps,
                events=items,
                surrounding_events=surrounding,
                surrounding_status="full_log_stream" if parsed_rows else "unavailable",
                detector_metrics=det_metrics,
            )
        )
        seen_keys.add(ukey)

    if target_set is not None and include_unflagged_targets:
        for tgt in sorted(target_set - seen_keys):
            t_rows = rows_by_ent.get(tgt, [])
            if not t_rows:
                continue
            items = [_build_evidence_item_from_parsed(dataset_name, r, tgt) for r in t_rows]
            items.sort(key=lambda it: (it.timestamp or datetime.min, it.line_no or 0, it.log_id))
            surrounding = _collect_surrounding_from_stream(
                dataset_name,
                items,
                tgt,
                parsed_rows,
                context_lines=context_lines,
                context_seconds=context_seconds,
            )
            ts_vals = [it.timestamp for it in items if it.timestamp is not None]
            contexts.append(
                BlockContext(
                    block_id=tgt,
                    unit_id=f"{dataset_name}:entity:{tgt}",
                    anomaly_id=None,
                    anomaly_score=0.0,
                    risk_level="low",
                    anomaly_category="other",
                    rule_override=False,
                    fired_detectors=[],
                    split="live",
                    first_ts=min(ts_vals) if ts_vals else None,
                    last_ts=max(ts_vals) if ts_vals else None,
                    components=list(dict.fromkeys([it.component for it in items if it.component])),
                    datanode_endpoints=list(dict.fromkeys([ep for it in items for ep in it.datanode_endpoints])),
                    events=items,
                    surrounding_events=surrounding,
                    surrounding_status="full_log_stream",
                    detector_metrics={},
                )
            )

    return contexts


def _structured_logs_paths(ds_dir: Path) -> list[Path]:
    parts_dir = ds_dir / "structured_logs_parts"
    if parts_dir.exists():
        return sorted(parts_dir.glob("part_*.parquet"))
    single = ds_dir / "structured_logs.parquet"
    return [single] if single.exists() else []


def _enrich_from_structured_logs(
    ds_dir: Path,
    target_entities: set[str],
    context_lines: int = 3,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """If local structured_logs exists on disk, fetch full entity rows + surrounding line context."""
    paths = _structured_logs_paths(ds_dir)
    if not paths or not target_entities:
        return {}, {}

    cols = [
        "log_id", "source_file", "line_no", "raw_line", "ts_raw", "timestamp",
        "service_or_component", "level_norm", "entity_id", "entity_ids_all",
        "message", "template_id", "template",
    ]
    rows_by_ent: dict[str, list[dict[str, Any]]] = {}
    anchor_lines_by_file: dict[str, set[int]] = {}

    for p in paths:
        tbl = pq.read_table(p, columns=cols)
        c_eids = tbl.column("entity_ids_all").to_pylist()
        hit_indices = [i for i, eids in enumerate(c_eids) if eids and any(e in target_entities for e in eids)]
        if not hit_indices:
            continue
        for r in tbl.take(hit_indices).to_pylist():
            sf = str(r.get("source_file") or "")
            ln = r.get("line_no")
            for e in r.get("entity_ids_all") or []:
                if e in target_entities:
                    rows_by_ent.setdefault(e, []).append(r)
                    if ln is not None and context_lines > 0:
                        s = anchor_lines_by_file.setdefault(sf, set())
                        for k in range(max(1, int(ln) - context_lines), int(ln) + context_lines + 1):
                            s.add(k)

    surrounding_pool: dict[str, list[dict[str, Any]]] = {}
    if anchor_lines_by_file:
        for p in paths:
            tbl = pq.read_table(p, columns=cols)
            c_sf = tbl.column("source_file").to_pylist()
            c_ln = tbl.column("line_no").to_pylist()
            hit_idx = [
                i for i, (sf, ln) in enumerate(zip(c_sf, c_ln))
                if ln is not None and sf in anchor_lines_by_file and int(ln) in anchor_lines_by_file[sf]
            ]
            if not hit_idx:
                continue
            for r in tbl.take(hit_idx).to_pylist():
                surrounding_pool.setdefault(str(r.get("source_file") or ""), []).append(r)

    return rows_by_ent, surrounding_pool


def extract_from_processed_dataset(
    dataset_name: str,
    processed_root: Path = PROCESSED_DIR,
    split: str | None = "test",
    block_ids: list[str] | None = None,
    limit: int | None = 200,
    context_lines: int = 3,
    context_seconds: float = 10.0,
) -> tuple[list[BlockContext], str]:
    """Extract evidence for anomalous units from processed Parquet artifacts for any dataset."""
    ds_dir = processed_root / dataset_name
    anom_df = pq.read_table(ds_dir / "anomaly_results.parquet").to_pandas()
    ev_df = pq.read_table(ds_dir / "evidence_records.parquet").to_pandas()
    tmpl_df = pq.read_table(ds_dir / "templates.parquet").to_pandas()

    tmpl_text = {int(r["template_id"]): str(r["template"]) for _, r in tmpl_df.iterrows()}
    tmpl_levels = {int(r["template_id"]): str(r["level_distribution"]) for _, r in tmpl_df.iterrows()}

    filt = anom_df
    if block_ids:
        bset = {str(b) for b in block_ids}
        uid_tail = filt["unit_id"].astype(str).apply(lambda u: u.split(":", 2)[-1])
        filt = filt[filt["entity_id"].astype(str).isin(bset) | filt["unit_id"].astype(str).isin(bset) | uid_tail.isin(bset)]
    elif split and split.lower() != "all":
        split_filt = filt[filt["split"].astype(str) == split]
        # Apache/Linux may have fewer test rows or all splits relevant; fall back to all only if requested split empty? Keep exact split filter!
        filt = split_filt

    filt = filt.sort_values(["anomaly_score", "rule_override"], ascending=[False, False])
    if limit is not None and limit > 0 and not block_ids:
        filt = filt.head(limit)

    if filt.empty:
        return [], "processed_artifacts"

    target_aids = set(filt["anomaly_id"].astype(str).tolist())
    target_entities = {str(e) for e in filt["entity_id"].dropna().tolist()}

    has_structured = bool(_structured_logs_paths(ds_dir))
    structured_rows: dict[str, list[dict[str, Any]]] = {}
    surrounding_pool: dict[str, list[dict[str, Any]]] = {}
    if has_structured and target_entities and len(target_entities) <= 500:
        structured_rows, surrounding_pool = _enrich_from_structured_logs(
            ds_dir, target_entities, context_lines=context_lines
        )

    ev_sub = ev_df[ev_df["anomaly_id"].isin(target_aids)]
    ev_by_aid: dict[str, list[dict[str, Any]]] = {}
    for rec in ev_sub.to_dict("records"):
        ev_by_aid.setdefault(str(rec["anomaly_id"]), []).append(rec)

    neighbor_records: list[tuple[datetime, str, dict[str, Any]]] = []
    if not structured_rows:
        aid_to_key = {
            str(r["anomaly_id"]): (str(r["entity_id"]) if pd.notna(r["entity_id"]) else str(r["unit_id"]).split(":", 2)[-1])
            for _, r in anom_df.iterrows()
        }
        for rec in ev_df.to_dict("records"):
            ts = _to_dt(rec.get("timestamp"))
            if ts is not None:
                uk = aid_to_key.get(str(rec["anomaly_id"]), "")
                if uk:
                    neighbor_records.append((ts, uk, rec))
        neighbor_records.sort(key=lambda x: x[0])

    contexts: list[BlockContext] = []
    for _, row in filt.iterrows():
        aid = str(row["anomaly_id"])
        uid = str(row["unit_id"])
        ukey = str(row["entity_id"]) if pd.notna(row["entity_id"]) else uid.split(":", 2)[-1]
        fallback_comp = None if pd.isna(row["service_or_component"]) else str(row["service_or_component"])
        methods = [str(m) for m in (row["detection_methods"].tolist() if hasattr(row["detection_methods"], "tolist") else row["detection_methods"])]

        items: list[EvidenceItem] = []
        surrounding: list[SurroundingEvent] = []
        surr_status = "unavailable"
        lead_det_obs: dict[str, dict[str, Any]] = {}

        if ukey in structured_rows:
            for sr in structured_rows[ukey]:
                items.append(_build_evidence_item_from_parsed(dataset_name, sr, ukey, anomaly_id=aid))
            sf = items[0].source_file if items else ""
            pool = surrounding_pool.get(str(sf or ""), [])
            surrounding = _collect_surrounding_from_stream(
                dataset_name, items, ukey, pool, context_lines=context_lines, context_seconds=context_seconds
            )
            surr_status = "full_log_stream"
        else:
            for er in ev_by_aid.get(aid, []):
                tid = int(er["template_id"]) if pd.notna(er["template_id"]) else -1
                msg = str(er["message"])
                tmpl = tmpl_text.get(tid, "<UNSEEN TEMPLATE>")
                sev = infer_severity_from_template(dataset_name, tmpl_levels.get(tid), msg)
                comp = infer_component(dataset_name, msg, fallback_component=fallback_comp)
                lid = str(er["log_id"])
                ts = _to_dt(er.get("timestamp"))
                dname = str(er.get("detector_name") or "")
                if dname:
                    lead_det_obs[dname] = {
                        "observed_value": None if pd.isna(er.get("observed_value")) else float(er["observed_value"]),
                        "baseline_value": None if pd.isna(er.get("baseline_value")) else float(er["baseline_value"]),
                        "deviation": None if pd.isna(er.get("deviation")) else float(er["deviation"]),
                    }
                item = EvidenceItem(
                    log_id=lid,
                    block_id=ukey,
                    timestamp=ts,
                    ts_raw=None,
                    severity=sev,
                    component=comp,
                    template_id=tid,
                    event_template=tmpl,
                    original_message=msg,
                    raw_line=msg,
                    line_no=_parse_line_no(lid),
                    source_file=lid.split(":")[1] if ":" in lid else None,
                    block_ids_all=RE_BLK.findall(msg) or RE_UUID.findall(msg) or [ukey],
                    datanode_endpoints=extract_endpoints(msg),
                    exceptions=extract_exceptions(msg),
                    event_stage=classify_event_stage(dataset_name, msg, tmpl),
                    anomaly_id=aid,
                    detector_name=dname,
                    detector_reason=str(er.get("reason") or ""),
                )
                item.is_anomalous_event = _is_fault_like_event(dataset_name, item)
                items.append(item)

            if items and neighbor_records and context_seconds > 0:
                import bisect

                anchor = next((it for it in items if it.is_anomalous_event), items[0])
                if anchor.timestamp is not None:
                    win_ctx = max(context_seconds, 3600.0 if dataset_name in ("apache", "linux") else 300.0 if dataset_name == "openstack" else context_seconds)
                    ts_keys = [x[0] for x in neighbor_records]
                    lo = bisect.bisect_left(ts_keys, anchor.timestamp - timedelta(seconds=win_ctx))
                    hi = bisect.bisect_right(ts_keys, anchor.timestamp + timedelta(seconds=win_ctx))
                    seen_lids = {it.log_id for it in items}
                    for n_ts, n_ukey, n_rec in neighbor_records[lo:hi]:
                        if n_ukey == ukey:
                            continue
                        n_lid = str(n_rec["log_id"])
                        if n_lid in seen_lids:
                            continue
                        seen_lids.add(n_lid)
                        n_tid = int(n_rec["template_id"]) if pd.notna(n_rec["template_id"]) else -1
                        n_msg = str(n_rec["message"])
                        off_s = (n_ts - anchor.timestamp).total_seconds()
                        rel = "before" if off_s < 0 else ("after" if off_s > 0 else "concurrent")
                        surrounding.append(
                            SurroundingEvent(
                                log_id=n_lid,
                                timestamp=n_ts,
                                severity=infer_severity_from_template(dataset_name, tmpl_levels.get(n_tid), n_msg),
                                component=infer_component(dataset_name, n_msg),
                                block_id=n_ukey,
                                template_id=n_tid,
                                event_template=tmpl_text.get(n_tid, "<UNSEEN TEMPLATE>"),
                                original_message=n_msg,
                                raw_line=n_msg,
                                relation=rel,
                                offset_seconds=round(off_s, 3),
                                offset_lines=None,
                                anchor_block_id=ukey,
                                source="processed_evidence_neighbors",
                            )
                        )
                        if len(surrounding) >= 8:
                            break
                    surr_status = "partial_from_processed_artifacts"

        items.sort(key=lambda it: (it.timestamp or datetime.min, it.line_no or 0, it.log_id))
        ts_vals = [it.timestamp for it in items if it.timestamp is not None]
        if not ts_vals:
            w0 = _to_dt(row.get("time_window_start"))
            w1 = _to_dt(row.get("time_window_end"))
            ts_vals = [t for t in (w0, w1) if t is not None]

        comps = list(dict.fromkeys([it.component for it in items if it.component]))
        if not comps and fallback_comp:
            comps = [fallback_comp]
        eps = list(dict.fromkeys([ep for it in items for ep in it.datanode_endpoints]))

        contexts.append(
            BlockContext(
                block_id=ukey,
                unit_id=uid,
                anomaly_id=aid,
                anomaly_score=float(row["anomaly_score"]),
                risk_level=str(row["risk_level"]),
                anomaly_category=str(row["anomaly_category"]),
                rule_override=bool(row["rule_override"]),
                fired_detectors=methods,
                split=str(row["split"]),
                first_ts=min(ts_vals) if ts_vals else None,
                last_ts=max(ts_vals) if ts_vals else None,
                components=comps,
                datanode_endpoints=eps,
                events=items,
                surrounding_events=surrounding,
                surrounding_status=surr_status,
                detector_metrics={
                    "s_statistical": None if pd.isna(row["s_statistical"]) else float(row["s_statistical"]),
                    "s_ml": None if pd.isna(row["s_ml"]) else float(row["s_ml"]),
                    "s_pattern": None if pd.isna(row["s_pattern"]) else float(row["s_pattern"]),
                    "s_rule": None if pd.isna(row["s_rule"]) else float(row["s_rule"]),
                    "lead_detector": lead_det_obs,
                },
            )
        )

    mode = "processed_with_structured_logs" if structured_rows else "processed_artifacts"
    return contexts, mode


def extract_from_processed_hdfs(
    processed_root: Path = PROCESSED_DIR,
    split: str | None = "test",
    block_ids: list[str] | None = None,
    limit: int | None = 200,
    context_lines: int = 3,
    context_seconds: float = 10.0,
) -> tuple[list[BlockContext], str]:
    """Backward-compatible wrapper for HDFS processed evidence extraction."""
    return extract_from_processed_dataset(
        dataset_name="hdfs",
        processed_root=processed_root,
        split=split,
        block_ids=block_ids,
        limit=limit,
        context_lines=context_lines,
        context_seconds=context_seconds,
    )
