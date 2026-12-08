"""Part C: Multi-dataset root cause investigation, ranking, confidence, and fallback.

Investigates incidents for HDFS, OpenStack, Apache, and Linux strictly from
extracted evidence, matched domain rules, and chronological sequences.
Returns 'Unknown / Insufficient Evidence' when a cause cannot be established.
"""

from __future__ import annotations

import math
import re

from logpulse.rca.domain_rules import evaluate_domain_rules
from logpulse.rca.models import (
    CorrelatedIncident,
    IncidentRCAResult,
    RootCauseCandidate,
    RuleMatch,
)
from logpulse.rca.prevention import recommend_prevention_measures

UNKNOWN_ROOT_CAUSE = "Unknown / Insufficient Evidence"

RE_UNSEEN_FAULT_KW = re.compile(
    r"(exception|error|failed|failure|fatal|corrupt|mismatch|interrupted|timed out|refused|abort|denied|invalid|exhausted|sigterm|killed)",
    re.I,
)


def _confidence_label(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    if score >= 0.25:
        return "low"
    return "insufficient"


def _identify_suspicious_patterns(
    dataset_name: str,
    incident: CorrelatedIncident,
    rule_matches: list[RuleMatch],
) -> list[str]:
    patterns: list[str] = []
    for rm in rule_matches:
        if rm.matched:
            patterns.append(f"[Rule: {rm.rule_name}] {rm.rationale}")

    stages = [step.stage for step in incident.ordered_timeline]
    if dataset_name == "hdfs":
        has_write_err = any(s in ("WRITE_EXCEPTION", "RECEIVE_EXCEPTION", "MIRROR_WRITE_ERROR", "EMPTY_PACKET") for s in stages)
        has_resp_err = "RESPONDER_FAILURE" in stages
        has_del_err = any(s in ("DELETE_VOLUMEMAP_ERROR", "DELETE_ERROR") for s in stages)
        if has_write_err and has_del_err:
            patterns.append("[Sequence] Write/receive pipeline failure occurred before/alongside block deletion volumeMap error.")
        if has_write_err and has_resp_err:
            patterns.append("[Sequence] DataNode write/receive exception triggered PacketResponder pipeline interruption.")
    elif dataset_name == "openstack":
        if any(s in ("SLOW_SPAWN", "SLOW_BUILD") for s in stages) and any(s in ("HYPERVISOR_TIMEOUT", "COMPUTE_ERROR") for s in stages):
            patterns.append("[Sequence] Prolonged VM spawn/build latency escalated into hypervisor timeout or compute error.")
    elif dataset_name == "apache":
        if "WORKER_ERROR_STATE" in stages and "WORKER_SIGTERM" in stages:
            patterns.append("[Sequence] mod_jk workerEnv error states escalated into forced SIGTERM worker kills.")
    elif dataset_name == "linux":
        if "EXPLOIT_PAYLOAD" in stages:
            patterns.append("[Security] Remote format-string exploit payload observed in syslog.")
        if "AUTH_FAILURE" in stages:
            patterns.append("[Security] Repeated authentication failures / unknown user probes observed.")

    unseen_faults = [
        e for e in incident.evidence_items
        if e.template_id == -1 and RE_UNSEEN_FAULT_KW.search(e.original_message)
    ]
    if unseen_faults:
        patterns.append(f"[Unseen Template] {len(unseen_faults)} unseen fault log line(s) not present in training baseline.")

    if incident.component_interactions:
        patterns.append(f"[Components] Cross-component propagation across {len(incident.components)} component(s).")

    if not patterns and incident.fired_detectors:
        patterns.append(
            f"[Statistical/ML Signal Only] Anomaly detectors fired ({', '.join(incident.fired_detectors)}) "
            f"without explicit fault/exception templates."
        )

    return patterns


def _rule_score(rm: RuleMatch, incident: CorrelatedIncident, bonus: float = 0.0) -> float:
    n_hits = len(rm.matched_log_ids)
    count_bonus = min(0.08, 0.04 * math.log1p(n_hits))
    comp_bonus = 0.05 if len(incident.components) >= 2 else 0.0
    det_bonus = 0.04 if any(c.rule_override for c in incident.block_contexts) else 0.0
    return min(0.98, max(0.25, round(rm.severity_weight + count_bonus + comp_bonus + det_bonus + bonus, 4)))


def _first_idx(stages: list[str], targets: set[str]) -> int | None:
    for i, s in enumerate(stages):
        if s in targets:
            return i
    return None


def _build_hdfs_candidates(
    incident: CorrelatedIncident,
    by_id: dict[str, RuleMatch],
    stages: list[str],
) -> list[RootCauseCandidate]:
    candidates: list[RootCauseCandidate] = []
    m_vol = by_id["HDFS_BLOCKINFO_NOT_FOUND"]
    m_del = by_id["HDFS_UNEXPECTED_BLOCK_DELETION"]
    m_xfer = by_id["HDFS_BLOCK_TRANSFER_FAILURE"]
    m_rep = by_id["HDFS_REPLICATION_FAILURE"]
    m_comm = by_id["HDFS_DATANODE_COMM_ERROR"]
    m_io = by_id["HDFS_STORAGE_IO_ERROR"]

    if (m_vol.matched or m_del.matched) and (m_io.matched or m_comm.matched or m_xfer.matched):
        del_match = m_vol if m_vol.matched else m_del
        upstream = [m for m in (m_io, m_xfer, m_comm) if m.matched]
        upstream_ids = list(dict.fromkeys([lid for m in upstream for lid in m.matched_log_ids] + del_match.matched_log_ids))
        upstream_msgs = list(dict.fromkeys([msg for m in upstream for msg in m.matched_messages] + del_match.matched_messages))

        idx_write = _first_idx(stages, {"WRITE_EXCEPTION", "RECEIVE_EXCEPTION", "MIRROR_WRITE_ERROR", "RESPONDER_FAILURE", "TRANSFER_FAILURE"})
        idx_del = _first_idx(stages, {"DELETE_VOLUMEMAP_ERROR", "DELETE_ERROR"})
        causal_order_confirmed = idx_write is not None and idx_del is not None and idx_write < idx_del
        bonus = (0.08 if causal_order_confirmed else 0.03) + (0.04 if len(upstream) >= 2 else 0.0)
        score = min(0.98, round(max(m.severity_weight for m in upstream) + bonus + 0.04, 4))
        order_note = (
            "Chronological order confirms the write/pipeline failure preceded the deletion error."
            if causal_order_confirmed
            else "Write/pipeline errors and block deletion volumeMap error co-occurred on the same block."
        )
        candidates.append(
            RootCauseCandidate(
                rank=0,
                candidate_id="write_pipeline_abort_stale_delete",
                title="Write Pipeline Failure Causing Aborted Block & Stale Deletion (BlockInfo not found in volumeMap)",
                category="write_pipeline_abort",
                evidence_score=score,
                confidence_level=_confidence_label(score),
                confidence_score=score,
                explanation=(
                    f"Block(s) {', '.join(incident.block_ids)} experienced upstream write/transfer/communication errors "
                    f"({', '.join(m.rule_name for m in upstream)}), leaving the block uncommitted in DataNode FSDataset volumeMap, "
                    f"which then triggered '{del_match.rule_name}'. {order_note} Timeline: {incident.sequence_summary}."
                ),
                matched_rules=[m.rule_id for m in upstream] + [del_match.rule_id],
                supporting_log_ids=upstream_ids,
                supporting_messages=upstream_msgs[:5],
                affected_components=list(dict.fromkeys([c for m in upstream + [del_match] for c in m.matched_components])),
                affected_datanodes=incident.shared_datanodes,
            )
        )

    if m_vol.matched or m_del.matched:
        primary_del = m_vol if m_vol.matched else m_del
        both = m_vol.matched and m_del.matched
        standalone_penalty = -0.10 if (m_io.matched or m_comm.matched or m_xfer.matched) else 0.0
        score = max(0.35, _rule_score(primary_del, incident, bonus=(0.04 if both else 0.0) + standalone_penalty))
        candidates.append(
            RootCauseCandidate(
                rank=0,
                candidate_id="block_deletion_volumemap_error",
                title=(
                    "BlockInfo Missing in FSDataset volumeMap During Block Deletion"
                    if m_vol.matched
                    else "Unexpected Block Deletion / Orphan Metadata Error"
                ),
                category="block_deletion_volumemap_error",
                evidence_score=score,
                confidence_level=_confidence_label(score),
                confidence_score=score,
                explanation=(
                    f"{primary_del.rationale} Observed on block(s) {', '.join(incident.block_ids)} "
                    f"across {', '.join(primary_del.matched_components or incident.components)}."
                ),
                matched_rules=[r.rule_id for r in (m_vol, m_del) if r.matched],
                supporting_log_ids=list(dict.fromkeys(m_vol.matched_log_ids + m_del.matched_log_ids)),
                supporting_messages=list(dict.fromkeys(m_vol.matched_messages + m_del.matched_messages))[:5],
                affected_components=primary_del.matched_components or incident.components,
                affected_datanodes=primary_del.matched_datanodes or incident.shared_datanodes,
            )
        )

    if m_xfer.matched:
        score = _rule_score(m_xfer, incident, bonus=(0.05 if (m_comm.matched or m_io.matched) else 0.0))
        candidates.append(
            RootCauseCandidate(
                rank=0,
                candidate_id="block_transfer_failure",
                title="HDFS Block Transfer / Mirror Pipeline Failure",
                category="block_transfer_failure",
                evidence_score=score,
                confidence_level=_confidence_label(score),
                confidence_score=score,
                explanation=(
                    f"{m_xfer.rationale} Affected block(s): {', '.join(incident.block_ids)}. "
                    f"Event sequence: {incident.sequence_summary}."
                ),
                matched_rules=[m_xfer.rule_id],
                supporting_log_ids=m_xfer.matched_log_ids,
                supporting_messages=m_xfer.matched_messages[:5],
                affected_components=m_xfer.matched_components or incident.components,
                affected_datanodes=m_xfer.matched_datanodes or incident.shared_datanodes,
            )
        )

    if m_io.matched:
        explicit_disk = any(
            kw in msg.lower()
            for msg in m_io.matched_messages
            for kw in ("checksum", "diskerrorexception", "no space left", "read-only", "cannot be written to", "empty packet")
        )
        score = _rule_score(m_io, incident, bonus=(0.05 if explicit_disk else -0.02))
        candidates.append(
            RootCauseCandidate(
                rank=0,
                candidate_id="storage_io_error",
                title="DataNode Storage / Stream / Checksum I/O Error",
                category="storage_io_error",
                evidence_score=score,
                confidence_level=_confidence_label(score),
                confidence_score=score,
                explanation=(
                    f"{m_io.rationale} "
                    + (
                        "Direct checksum, empty-packet, or storage state violation observed."
                        if explicit_disk
                        else "Stream read/EOF exception observed during DataNode block write/receive."
                    )
                ),
                matched_rules=[m_io.rule_id],
                supporting_log_ids=m_io.matched_log_ids,
                supporting_messages=m_io.matched_messages[:5],
                affected_components=m_io.matched_components or incident.components,
                affected_datanodes=m_io.matched_datanodes or incident.shared_datanodes,
            )
        )

    if m_comm.matched:
        score = _rule_score(m_comm, incident)
        candidates.append(
            RootCauseCandidate(
                rank=0,
                candidate_id="datanode_communication_error",
                title="DataNode Socket / Pipeline Communication Error",
                category="datanode_communication_error",
                evidence_score=score,
                confidence_level=_confidence_label(score),
                confidence_score=score,
                explanation=f"{m_comm.rationale} DataNode endpoints: {', '.join(incident.shared_datanodes) or 'unspecified'}.",
                matched_rules=[m_comm.rule_id],
                supporting_log_ids=m_comm.matched_log_ids,
                supporting_messages=m_comm.matched_messages[:5],
                affected_components=m_comm.matched_components or incident.components,
                affected_datanodes=m_comm.matched_datanodes or incident.shared_datanodes,
            )
        )

    if m_rep.matched:
        downstream_penalty = -0.08 if (m_io.matched or m_comm.matched or m_xfer.matched) else 0.0
        score = max(0.35, _rule_score(m_rep, incident, bonus=downstream_penalty))
        candidates.append(
            RootCauseCandidate(
                rank=0,
                candidate_id="replication_failure",
                title="HDFS Block Replication Failure / Replica Count Deviation",
                category="replication_failure",
                evidence_score=score,
                confidence_level=_confidence_label(score),
                confidence_score=score,
                explanation=f"{m_rep.rationale} Affected block(s): {', '.join(incident.block_ids)}.",
                matched_rules=[m_rep.rule_id],
                supporting_log_ids=m_rep.matched_log_ids,
                supporting_messages=m_rep.matched_messages[:5],
                affected_components=m_rep.matched_components or incident.components,
                affected_datanodes=m_rep.matched_datanodes or incident.shared_datanodes,
            )
        )

    return candidates


def _build_openstack_candidates(
    incident: CorrelatedIncident,
    by_id: dict[str, RuleMatch],
) -> list[RootCauseCandidate]:
    candidates: list[RootCauseCandidate] = []
    m_lat = by_id["OPENSTACK_EXTREME_LATENCY"]
    m_inc = by_id["OPENSTACK_INCOMPLETE_LIFECYCLE"]
    m_err = by_id["OPENSTACK_COMPUTE_ERROR_TIMEOUT"]
    m_http = by_id["OPENSTACK_HTTP_API_ERROR"]

    if m_lat.matched and (m_err.matched or m_inc.matched):
        combo = [m for m in (m_lat, m_err, m_inc) if m.matched]
        score = min(0.98, round(max(m.severity_weight for m in combo) + 0.07, 4))
        candidates.append(
            RootCauseCandidate(
                rank=0,
                candidate_id="openstack_slow_hypervisor_failure",
                title="Hypervisor / Libvirt Slow Provisioning Leading to VM Build Failure or Incomplete Lifecycle",
                category="openstack_vm_latency_and_failure",
                evidence_score=score,
                confidence_level=_confidence_label(score),
                confidence_score=score,
                explanation=(
                    f"Unit(s) {', '.join(incident.block_ids)} exhibited extreme spawn/build latency alongside "
                    f"compute/hypervisor errors or incomplete VM spawn ({', '.join(m.rule_name for m in combo)}). "
                    f"Timeline: {incident.sequence_summary}."
                ),
                matched_rules=[m.rule_id for m in combo],
                supporting_log_ids=list(dict.fromkeys([lid for m in combo for lid in m.matched_log_ids])),
                supporting_messages=list(dict.fromkeys([msg for m in combo for msg in m.matched_messages]))[:5],
                affected_components=incident.components,
                affected_datanodes=incident.shared_datanodes,
            )
        )

    for m, cid, title, cat in [
        (m_err, "openstack_compute_error", "OpenStack ComputeManager / Hypervisor Error or Timeout", "openstack_compute_error"),
        (m_lat, "openstack_vm_latency", "Abnormal VM Spawn / Build Latency Above Baseline", "openstack_vm_latency"),
        (m_inc, "openstack_incomplete_lifecycle", "Incomplete VM Provisioning Lifecycle (Spawn Never Completed)", "openstack_incomplete_lifecycle"),
        (m_http, "openstack_api_error", "OpenStack Nova WSGI API 4xx/5xx Errors", "openstack_api_error"),
    ]:
        if m.matched:
            score = _rule_score(m, incident)
            candidates.append(
                RootCauseCandidate(
                    rank=0,
                    candidate_id=cid,
                    title=title,
                    category=cat,
                    evidence_score=score,
                    confidence_level=_confidence_label(score),
                    confidence_score=score,
                    explanation=f"{m.rationale} Unit(s): {', '.join(incident.block_ids)}.",
                    matched_rules=[m.rule_id],
                    supporting_log_ids=m.matched_log_ids,
                    supporting_messages=m.matched_messages[:5],
                    affected_components=m.matched_components or incident.components,
                    affected_datanodes=m.matched_datanodes or incident.shared_datanodes,
                )
            )
    return candidates


def _build_apache_candidates(
    incident: CorrelatedIncident,
    by_id: dict[str, RuleMatch],
) -> list[RootCauseCandidate]:
    candidates: list[RootCauseCandidate] = []
    m_jk = by_id["APACHE_MODJK_WORKER_ERROR"]
    m_sig = by_id["APACHE_WORKER_SIGTERM_STORM"]
    m_up = by_id["APACHE_UPSTREAM_EXHAUSTION"]
    m_cli = by_id["APACHE_CLIENT_ERROR_BURST"]

    if m_jk.matched and (m_sig.matched or m_up.matched):
        combo = [m for m in (m_jk, m_sig, m_up) if m.matched]
        score = min(0.98, round(max(m.severity_weight for m in combo) + 0.08, 4))
        candidates.append(
            RootCauseCandidate(
                rank=0,
                candidate_id="apache_modjk_pool_meltdown",
                title="Apache mod_jk Worker-Pool Exhaustion & Forced SIGTERM Crash Storm",
                category="apache_worker_meltdown",
                evidence_score=score,
                confidence_level=_confidence_label(score),
                confidence_score=score,
                explanation=(
                    f"Window(s) {', '.join(incident.block_ids)} show mod_jk workerEnv error states escalating into "
                    f"forced child SIGTERM kills / upstream socket exhaustion ({', '.join(m.rule_name for m in combo)})."
                ),
                matched_rules=[m.rule_id for m in combo],
                supporting_log_ids=list(dict.fromkeys([lid for m in combo for lid in m.matched_log_ids])),
                supporting_messages=list(dict.fromkeys([msg for m in combo for msg in m.matched_messages]))[:5],
                affected_components=incident.components,
                affected_datanodes=incident.shared_datanodes,
            )
        )

    for m, cid, title, cat in [
        (m_up, "apache_upstream_exhaustion", "Apache Upstream Socket Pool Exhaustion", "apache_upstream_exhaustion"),
        (m_jk, "apache_worker_fault", "Apache mod_jk Child Worker / Factory Error", "apache_worker_fault"),
        (m_sig, "apache_worker_sigterm", "Apache Child Worker Forced SIGTERM / Shutdown Wave", "apache_worker_sigterm"),
        (m_cli, "apache_client_flood", "Apache 404 / Forbidden / Missing-Script Traffic Flood", "apache_client_flood"),
    ]:
        if m.matched:
            score = _rule_score(m, incident)
            candidates.append(
                RootCauseCandidate(
                    rank=0,
                    candidate_id=cid,
                    title=title,
                    category=cat,
                    evidence_score=score,
                    confidence_level=_confidence_label(score),
                    confidence_score=score,
                    explanation=f"{m.rationale} Window(s): {', '.join(incident.block_ids)}.",
                    matched_rules=[m.rule_id],
                    supporting_log_ids=m.matched_log_ids,
                    supporting_messages=m.matched_messages[:5],
                    affected_components=m.matched_components or incident.components,
                    affected_datanodes=m.matched_datanodes or incident.shared_datanodes,
                )
            )
    return candidates


def _build_linux_candidates(
    incident: CorrelatedIncident,
    by_id: dict[str, RuleMatch],
) -> list[RootCauseCandidate]:
    candidates: list[RootCauseCandidate] = []
    m_exp = by_id["LINUX_RPC_STATD_EXPLOIT"]
    m_auth = by_id["LINUX_AUTH_BRUTEFORCE"]
    m_oom = by_id["LINUX_KERNEL_OOM_STORM"]
    m_hw = by_id["LINUX_HARDWARE_OR_SERVICE_FAULT"]

    for m, cid, title, cat in [
        (m_exp, "linux_exploit_payload", "rpc.statd Format-String Exploit Attempt (gethostbyname Payload)", "linux_exploit_payload"),
        (m_hw, "linux_hardware_or_service_fault", "Linux Kernel Hardware Fault or Abnormal Daemon Exit", "linux_hardware_or_service_fault"),
        (m_auth, "linux_auth_bruteforce", "SSH / PAM / FTP Authentication Brute-Force Burst", "linux_auth_bruteforce"),
        (m_oom, "linux_kernel_oom", "Linux Kernel Out-of-Memory (OOM) / Page-Allocation Exhaustion Storm", "linux_kernel_oom"),
    ]:
        if m.matched:
            score = _rule_score(m, incident)
            candidates.append(
                RootCauseCandidate(
                    rank=0,
                    candidate_id=cid,
                    title=title,
                    category=cat,
                    evidence_score=score,
                    confidence_level=_confidence_label(score),
                    confidence_score=score,
                    explanation=f"{m.rationale} Window(s): {', '.join(incident.block_ids)}.",
                    matched_rules=[m.rule_id],
                    supporting_log_ids=m.matched_log_ids,
                    supporting_messages=m.matched_messages[:5],
                    affected_components=m.matched_components or incident.components,
                    affected_datanodes=m.matched_datanodes or incident.shared_datanodes,
                )
            )
    return candidates


def investigate_incident(incident: CorrelatedIncident, dataset_name: str = "hdfs") -> IncidentRCAResult:
    """Investigate a CorrelatedIncident for any supported dataset."""
    rule_matches = evaluate_domain_rules(dataset_name, incident)
    by_id = {rm.rule_id: rm for rm in rule_matches}
    matched_rules = [rm for rm in rule_matches if rm.matched]
    suspicious_patterns = _identify_suspicious_patterns(dataset_name, incident, rule_matches)
    stages = [step.stage for step in incident.ordered_timeline]

    if dataset_name == "hdfs":
        candidates = _build_hdfs_candidates(incident, by_id, stages)
    elif dataset_name == "openstack":
        candidates = _build_openstack_candidates(incident, by_id)
    elif dataset_name == "apache":
        candidates = _build_apache_candidates(incident, by_id)
    elif dataset_name == "linux":
        candidates = _build_linux_candidates(incident, by_id)
    else:
        raise ValueError(f"Unsupported dataset '{dataset_name}'.")

    # Fallback for unseen fault template across any dataset when no predefined rule matched
    if not candidates:
        unseen_faults = [
            e for e in incident.evidence_items
            if e.template_id == -1 and RE_UNSEEN_FAULT_KW.search(e.original_message)
        ]
        if unseen_faults:
            score = min(0.68, round(0.50 + 0.05 * math.log1p(len(unseen_faults)), 4))
            candidates.append(
                RootCauseCandidate(
                    rank=0,
                    candidate_id="unseen_fault_pattern",
                    title=f"Unseen {dataset_name.upper()} Fault / Exception Signature",
                    category="unseen_fault_pattern",
                    evidence_score=score,
                    confidence_level=_confidence_label(score),
                    confidence_score=score,
                    explanation=(
                        f"No predefined {dataset_name.upper()} rule matched, but {len(unseen_faults)} unseen log template(s) "
                        f"(template_id=-1) contain explicit fault/error indicators on unit(s) {', '.join(incident.block_ids)}."
                    ),
                    matched_rules=["PATTERN_UNSEEN_FAULT"],
                    supporting_log_ids=[e.log_id for e in unseen_faults],
                    supporting_messages=[e.original_message for e in unseen_faults[:5]],
                    affected_components=list(dict.fromkeys([e.component for e in unseen_faults if e.component])) or incident.components,
                    affected_datanodes=incident.shared_datanodes,
                )
            )

    # Strict fallback: Unknown / Insufficient Evidence when cause cannot be established
    if not candidates:
        det_str = ", ".join(incident.fired_detectors) if incident.fired_detectors else "none"
        insufficient_score = 0.15 if incident.fired_detectors else 0.05
        checked_names = ", ".join(rm.rule_name for rm in rule_matches)
        candidates.append(
            RootCauseCandidate(
                rank=1,
                candidate_id="unknown_insufficient_evidence",
                title=UNKNOWN_ROOT_CAUSE,
                category="unknown_insufficient_evidence",
                evidence_score=insufficient_score,
                confidence_level="insufficient",
                confidence_score=insufficient_score,
                explanation=(
                    f"Cannot establish a concrete root cause for {dataset_name.upper()} unit(s) {', '.join(incident.block_ids)}: "
                    f"none of the {dataset_name.upper()} investigation rules ({checked_names}) matched the {len(incident.evidence_items)} "
                    f"available log event(s). Fired anomaly detectors ({det_str}) indicate only structural/statistical deviation "
                    f"without diagnostic fault messages."
                ),
                matched_rules=[],
                supporting_log_ids=[e.log_id for e in incident.evidence_items[:3]],
                supporting_messages=[e.original_message for e in incident.evidence_items[:3]],
                affected_components=incident.components,
                affected_datanodes=incident.shared_datanodes,
            )
        )
        temp_result = IncidentRCAResult(
            incident=incident,
            suspicious_patterns=suspicious_patterns,
            rule_matches=rule_matches,
            candidates=candidates,
            primary_root_cause=UNKNOWN_ROOT_CAUSE,
            primary_category="unknown_insufficient_evidence",
            confidence_level="insufficient",
            confidence_score=insufficient_score,
            investigation_summary=candidates[0].explanation,
        )
        temp_result.prevention_measures = recommend_prevention_measures(temp_result, dataset_name=dataset_name)
        return temp_result

    candidates.sort(key=lambda c: (-c.evidence_score, -len(c.supporting_log_ids), c.candidate_id))
    for rank_i, cand in enumerate(candidates, 1):
        cand.rank = rank_i

    top = candidates[0]
    primary_cause = UNKNOWN_ROOT_CAUSE if top.confidence_level == "insufficient" else top.title

    summary = (
        f"[{incident.incident_id}] Primary Root Cause: {primary_cause} "
        f"(confidence={top.confidence_level.upper()}, score={top.confidence_score:.2f}). "
        f"Units={len(incident.block_ids)}, Events={len(incident.evidence_items)}, "
        f"Matched Rules={len(matched_rules)}. {top.explanation}"
    )

    result = IncidentRCAResult(
        incident=incident,
        suspicious_patterns=suspicious_patterns,
        rule_matches=rule_matches,
        candidates=candidates,
        primary_root_cause=primary_cause,
        primary_category=top.category,
        confidence_level=top.confidence_level,
        confidence_score=top.confidence_score,
        investigation_summary=summary,
    )
    result.prevention_measures = recommend_prevention_measures(result, dataset_name=dataset_name)
    return result
