"""Part D: HDFS investigation rules for Root Cause Analysis.

Implements explicit, verifiable domain rules for:
1. BlockInfo not found in volumeMap.
2. Unexpected block deletion errors.
3. Block transfer failures.
4. Replication failures.
5. DataNode communication errors.
6. Storage I/O errors.

Excludes routine client serving disconnects ('Got exception while serving')
which occur hundreds of thousands of times on normal HDFS blocks.
"""

from __future__ import annotations

import re

from logpulse.rca.models import CorrelatedIncident, EvidenceItem, RuleMatch

RE_ROUTINE_SERVE = re.compile(r"Got exception while serving\b", re.I)

RE_BLOCKINFO_NOT_FOUND = re.compile(r"BlockInfo not found in volumeMap", re.I)

RE_UNEXPECTED_DELETION = re.compile(
    r"(Unexpected error trying to delete block|"
    r"(?:error|exception|failed|unable)\s+(?:trying\s+to\s+|while\s+)?delet(?:e|ing)\s+block|"
    r"does not belong to any file)",
    re.I,
)

RE_BLOCK_TRANSFER_FAILURE = re.compile(
    r"(Failed to transfer\b|"
    r"Exception writing block\b.*?\bto mirror|"
    r"Checksum mismatch\b.*?\bmirror write|"
    r"Error transferring block)",
    re.I,
)

RE_REPLICATION_EXPLICIT = re.compile(
    r"(PendingReplicationMonitor timed out|"
    r"does not belong to any file|"
    r"Redundant addStoredBlock request received)",
    re.I,
)

RE_DATANODE_COMM_ERROR = re.compile(
    r"(Connection reset by peer|"
    r"SocketTimeoutException|"
    r"InterruptedIOException|"
    r"SocketChannel|"
    r"Broken pipe|"
    r"Connection refused|"
    r"ConnectException|"
    r"NoRouteToHostException|"
    r"PacketResponder\s+.*?\b(?:Interrupted|Exception)\b)",
    re.I,
)

RE_STORAGE_IO_ERROR = re.compile(
    r"(DiskErrorException|"
    r"No space left on device|"
    r"Read-only file system|"
    r"Input/output error|"
    r"ChecksumException|"
    r"Checksum mismatch|"
    r"is valid, and cannot be written to|"
    r"Could not read from stream|"
    r"java\.io\.EOFException|"
    r"Receiving empty packet for block)",
    re.I,
)


def _collect_matches(
    events: list[EvidenceItem],
    pattern: re.Pattern[str],
    skip_routine_serve: bool = True,
) -> list[EvidenceItem]:
    hits: list[EvidenceItem] = []
    for ev in events:
        text = ev.original_message
        if skip_routine_serve and RE_ROUTINE_SERVE.search(text):
            continue
        if pattern.search(text) or pattern.search(ev.event_template):
            hits.append(ev)
    return hits


def _dedup_events(hits: list[EvidenceItem]) -> list[EvidenceItem]:
    seen: set[tuple[str, str]] = set()
    out: list[EvidenceItem] = []
    for h in hits:
        k = (h.log_id, h.block_id)
        if k not in seen:
            seen.add(k)
            out.append(h)
    return out


def _make_match(
    rule_id: str,
    rule_name: str,
    category: str,
    severity_weight: float,
    hits: list[EvidenceItem],
    rationale: str,
) -> RuleMatch:
    return RuleMatch(
        rule_id=rule_id,
        rule_name=rule_name,
        category=category,
        severity_weight=severity_weight,
        matched=bool(hits),
        matched_log_ids=[h.log_id for h in hits],
        matched_messages=[h.original_message for h in hits],
        matched_components=list(dict.fromkeys([h.component for h in hits if h.component])),
        matched_datanodes=list(dict.fromkeys([ep for h in hits for ep in h.datanode_endpoints])),
        rationale=rationale if hits else "",
    )


def evaluate_hdfs_rules(incident: CorrelatedIncident) -> list[RuleMatch]:
    """Evaluate all HDFS investigation rules on a CorrelatedIncident."""
    events = incident.evidence_items

    # 1. BlockInfo not found in volumeMap
    hits_vol = _collect_matches(events, RE_BLOCKINFO_NOT_FOUND)
    m_vol = _make_match(
        rule_id="HDFS_BLOCKINFO_NOT_FOUND",
        rule_name="BlockInfo not found in volumeMap",
        category="block_deletion_volumemap_error",
        severity_weight=0.88,
        hits=hits_vol,
        rationale=(
            f"Matched {len(hits_vol)} log event(s) reporting 'BlockInfo not found in volumeMap' "
            f"in FSDataset, indicating the DataNode volumeMap lacked metadata for a block targeted for deletion."
        ),
    )

    # 2. Unexpected block deletion errors
    hits_del = _collect_matches(events, RE_UNEXPECTED_DELETION)
    m_del = _make_match(
        rule_id="HDFS_UNEXPECTED_BLOCK_DELETION",
        rule_name="Unexpected block deletion error",
        category="unexpected_block_deletion",
        severity_weight=0.82,
        hits=hits_del,
        rationale=(
            f"Matched {len(hits_del)} block deletion/orphan-invalidation error event(s) "
            f"(unexpected error trying to delete block or orphan addStoredBlock on deleted/unowned block)."
        ),
    )

    # 3. Block transfer failures (explicit transfer/mirror errors OR transfer start without completion + error)
    hits_xfer = _collect_matches(events, RE_BLOCK_TRANSFER_FAILURE)
    if not hits_xfer:
        has_xfer_start = [e for e in events if e.event_stage == "TRANSFER_START"]
        has_xfer_done = any(e.event_stage == "TRANSFER_COMPLETE" for e in events)
        has_io_comm = [
            e for e in events
            if not RE_ROUTINE_SERVE.search(e.original_message)
            and (RE_DATANODE_COMM_ERROR.search(e.original_message) or RE_STORAGE_IO_ERROR.search(e.original_message))
        ]
        if has_xfer_start and not has_xfer_done and has_io_comm:
            hits_xfer = has_xfer_start + has_io_comm
    m_xfer = _make_match(
        rule_id="HDFS_BLOCK_TRANSFER_FAILURE",
        rule_name="Block transfer failure",
        category="block_transfer_failure",
        severity_weight=0.86,
        hits=hits_xfer,
        rationale=(
            f"Matched {len(hits_xfer)} block transfer/mirror write failure event(s) "
            f"(e.g., Failed to transfer, mirror write exception, or checksum abort during mirror write)."
        ),
    )

    # 4. Replication failures (explicit replication errors OR replicate-ask failure OR under-replication with faults)
    hits_rep = _collect_matches(events, RE_REPLICATION_EXPLICIT)
    rep_rationale_extra = ""
    if not hits_rep:
        ask_rep = [e for e in events if e.event_stage == "REPLICATE_REQUEST"]
        if ask_rep and (hits_xfer or not any(e.event_stage in ("TRANSFER_COMPLETE", "STORED_BLOCK") for e in events)):
            hits_rep = ask_rep + hits_xfer
            rep_rationale_extra = "NameNode ask-to-replicate did not complete cleanly."
    if not hits_rep:
        # Check per-block under-replication when write/allocate occurred alongside a fault or replica deviation detector
        for ctx in incident.block_contexts:
            stages = [e.event_stage for e in ctx.events]
            n_stored = sum(1 for s in stages if s == "STORED_BLOCK")
            has_write_init = any(s in ("ALLOCATE", "RECEIVE_START") for s in stages)
            has_fault = any(e.is_anomalous_event for e in ctx.events)
            rep_det_fired = "rule_hdfs_replica_deviation" in ctx.fired_detectors
            if (has_write_init and n_stored < 3 and has_fault) or (rep_det_fired and has_fault):
                hits_rep.extend([e for e in ctx.events if e.event_stage in ("ALLOCATE", "RECEIVE_START", "STORED_BLOCK") or e.is_anomalous_event][:3])
                rep_rationale_extra = (
                    f"Block {ctx.block_id} recorded {n_stored}/3 expected addStoredBlock commits alongside fault events."
                )
                break
    m_rep = _make_match(
        rule_id="HDFS_REPLICATION_FAILURE",
        rule_name="Replication failure",
        category="replication_failure",
        severity_weight=0.78 if not rep_rationale_extra else 0.72,
        hits=_dedup_events(hits_rep),
        rationale=(
            f"Matched {len(_dedup_events(hits_rep))} replication failure indicator(s). "
            + (rep_rationale_extra or "Explicit PendingReplicationMonitor timeout or invalid/redundant addStoredBlock.")
        ),
    )

    # 5. DataNode communication errors
    hits_comm = _collect_matches(events, RE_DATANODE_COMM_ERROR)
    m_comm = _make_match(
        rule_id="HDFS_DATANODE_COMM_ERROR",
        rule_name="DataNode communication error",
        category="datanode_communication_error",
        severity_weight=0.84,
        hits=hits_comm,
        rationale=(
            f"Matched {len(hits_comm)} DataNode socket/pipeline communication error(s) "
            f"(e.g., Connection reset by peer, SocketTimeoutException, Broken pipe, PacketResponder Interrupted/Exception)."
        ),
    )

    # 6. Storage / stream I/O errors
    hits_io = _collect_matches(events, RE_STORAGE_IO_ERROR)
    m_io = _make_match(
        rule_id="HDFS_STORAGE_IO_ERROR",
        rule_name="Storage / stream I/O error",
        category="storage_io_error",
        severity_weight=0.85,
        hits=hits_io,
        rationale=(
            f"Matched {len(hits_io)} storage/stream I/O error event(s) "
            f"(e.g., IOException: Could not read from stream, EOFException, Checksum mismatch, disk/block write error)."
        ),
    )

    return [m_vol, m_del, m_xfer, m_rep, m_comm, m_io]
