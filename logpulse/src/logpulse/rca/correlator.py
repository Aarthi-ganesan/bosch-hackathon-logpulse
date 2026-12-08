"""Part B: Multi-dataset event correlation and incident grouping.

Correlates events using common entity/unit IDs, temporal proximity, related
domain components, and chronological event order; groups related anomalous
events into incidents while strictly avoiding merging unrelated incidents.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

from logpulse.rca.evidence_extractor import FAULT_STAGE_SET
from logpulse.rca.models import (
    BlockContext,
    CorrelatedIncident,
    EventOrderStep,
    EvidenceItem,
    SurroundingEvent,
)

# Known architectural component interactions per dataset
RELATED_COMPONENTS_BY_DATASET: dict[str, dict[tuple[str, str], str]] = {
    "hdfs": {
        ("dfs.FSNamesystem", "dfs.DataNode$DataXceiver"): "NameNode block allocation/replication -> DataNode transfer/write",
        ("dfs.DataNode$DataXceiver", "dfs.DataNode$PacketResponder"): "DataNode write stream <-> PacketResponder pipeline ack",
        ("dfs.DataNode$DataXceiver", "dfs.FSDataset"): "DataNode block I/O <-> FSDataset local volume storage",
        ("dfs.DataNode$PacketResponder", "dfs.FSDataset"): "PacketResponder pipeline abort <-> FSDataset volumeMap state",
        ("dfs.FSNamesystem", "dfs.FSDataset"): "NameNode invalidSet deletion <-> FSDataset local block removal",
        ("dfs.DataNode$DataXceiver", "dfs.DataBlockScanner"): "DataNode stored block <-> DataBlockScanner checksum scan",
    },
    "openstack": {
        ("nova.compute.claims", "nova.virt.libvirt.driver"): "Nova resource claim -> libvirt image/VM creation",
        ("nova.virt.libvirt.driver", "nova.compute.manager"): "libvirt hypervisor spawn/destroy -> Nova compute manager",
        ("nova.osapi_compute.wsgi.server", "nova.compute.manager"): "Nova API request -> compute manager lifecycle execution",
        ("oslo_service.periodic_task", "nova.compute.manager"): "Periodic task scheduler <-> Nova compute manager",
    },
    "apache": {
        ("mod_jk", "httpd-worker"): "mod_jk connector error state <-> Apache worker SIGTERM/shutdown",
        ("mod_jk", "httpd"): "mod_jk worker pool <-> httpd frontend request handling",
        ("httpd-worker", "httpd"): "Apache child worker process <-> httpd request serving",
    },
    "linux": {
        ("rpc.statd", "kernel"): "User-space rpc.statd service <-> kernel syscall/memory subsystem",
        ("sshd(pam_unix)", "ftpd"): "Concurrent remote authentication targets (SSH & FTP)",
        ("sshd(pam_unix)", "kernel"): "Authentication subsystem <-> kernel process/resource management",
    },
}

RISK_ORDER = {"critical": 4, "high": 3, "medium": 2, "low": 1}

STAGE_FAMILIES: dict[str, set[str]] = {
    # HDFS
    "write_transfer_comm": {
        "EMPTY_PACKET", "WRITE_EXCEPTION", "RECEIVE_EXCEPTION",
        "MIRROR_WRITE_ERROR", "RESPONDER_FAILURE", "TRANSFER_FAILURE",
    },
    "deletion_volumemap": {"DELETE_VOLUMEMAP_ERROR", "DELETE_ERROR", "ORPHAN_STORED_BLOCK"},
    "replication": {"REPLICATION_TIMEOUT", "REDUNDANT_STORED_BLOCK", "ORPHAN_STORED_BLOCK", "TRANSFER_FAILURE"},
    # OpenStack
    "vm_latency_timeout": {"SLOW_SPAWN", "SLOW_BUILD", "HYPERVISOR_TIMEOUT"},
    "vm_compute_failure": {"COMPUTE_ERROR", "HYPERVISOR_TIMEOUT", "HTTP_API_ERROR"},
    # Apache
    "apache_worker_meltdown": {"WORKER_ERROR_STATE", "WORKER_FACTORY_ERROR", "WORKER_SIGTERM", "UPSTREAM_EXHAUSTION"},
    "apache_client_flood": {"CLIENT_ACCESS_OR_404"},
    # Linux
    "linux_security": {"EXPLOIT_PAYLOAD", "AUTH_FAILURE"},
    "linux_kernel_fault": {"KERNEL_OOM", "KERNEL_TRACE", "HARDWARE_FAULT", "SERVICE_ABNORMAL_EXIT"},
}


def _ip_hosts(endpoints: Iterable[str]) -> set[str]:
    return {ep.split(":")[0] for ep in endpoints if ep}


def _unit_fault_span(ctx: BlockContext) -> tuple[datetime | None, datetime | None]:
    fault_ts = [e.timestamp for e in ctx.events if e.is_anomalous_event and e.timestamp is not None]
    if fault_ts:
        return min(fault_ts), max(fault_ts)
    return ctx.first_ts, ctx.last_ts


def _time_gap_seconds(
    span_a: tuple[datetime | None, datetime | None],
    span_b: tuple[datetime | None, datetime | None],
) -> float | None:
    a0, a1 = span_a
    b0, b1 = span_b
    if a0 is None or b0 is None:
        return None
    a_end = a1 or a0
    b_end = b1 or b0
    if a_end < b0:
        return (b0 - a_end).total_seconds()
    if b_end < a0:
        return (a0 - b_end).total_seconds()
    return 0.0


def identify_component_interactions(components: list[str], dataset_name: str = "hdfs") -> list[str]:
    """Identify architectural relationships among components present in an incident."""
    comp_set = set(components)
    mapping = RELATED_COMPONENTS_BY_DATASET.get(dataset_name, {})
    interactions: list[str] = []
    for (c1, c2), desc in mapping.items():
        # Match exact or suffix/prefix (e.g., nova-compute:nova.compute.manager contains nova.compute.manager)
        has1 = any(c == c1 or c.endswith(f":{c1}") for c in comp_set)
        has2 = any(c == c2 or c.endswith(f":{c2}") for c in comp_set)
        if has1 and has2:
            interactions.append(f"{c1} <-> {c2}: {desc}")
    return interactions


def _fault_signature(ctx: BlockContext) -> tuple[set[str], set[str], set[str]]:
    stages = {e.event_stage for e in ctx.events if e.event_stage in FAULT_STAGE_SET}
    hosts = _ip_hosts(e_ep for e in ctx.events if e.is_anomalous_event for e_ep in e.datanode_endpoints)
    if not hosts:
        hosts = _ip_hosts(ctx.datanode_endpoints)
    comps = {e.component for e in ctx.events if e.is_anomalous_event and e.component}
    if not comps:
        comps = set(ctx.components)
    return stages, hosts, comps


def _are_units_related(
    a: BlockContext,
    b: BlockContext,
    dataset_name: str,
    time_window_seconds: float,
    burst_window_seconds: float,
) -> tuple[bool, str | None]:
    """Decide whether two anomalous units belong to the same incident without over-grouping."""
    # 1. Direct entity cross-reference (multi-block or multi-instance reference)
    a_refs = {blk for e in a.events for blk in e.block_ids_all}
    b_refs = {blk for e in b.events for blk in e.block_ids_all}
    if a.block_id != b.block_id and (b.block_id in a_refs or a.block_id in b_refs):
        return True, f"Direct entity cross-reference between {a.block_id} and {b.block_id}"

    # 2. Temporal proximity check (use larger window for hourly window datasets if adjacent hours share exact storm)
    eff_window = time_window_seconds
    if dataset_name in ("apache", "linux") and a.unit_id.startswith(f"{dataset_name}:window:") and b.unit_id.startswith(f"{dataset_name}:window:"):
        eff_window = max(time_window_seconds, 3600.0)
    elif dataset_name == "openstack":
        eff_window = max(time_window_seconds, 300.0)

    gap = _time_gap_seconds(_unit_fault_span(a), _unit_fault_span(b))
    if gap is None or gap > eff_window:
        return False, None

    stages_a, hosts_a, comps_a = _fault_signature(a)
    stages_b, hosts_b, comps_b = _fault_signature(b)

    shared_stages = sorted(stages_a & stages_b)
    shared_comps = sorted(comps_a & comps_b)
    shared_families = [
        fam for fam, fset in STAGE_FAMILIES.items()
        if (stages_a & fset) and (stages_b & fset)
    ]

    # Disjoint non-empty hosts/IPs in HDFS/Linux -> separate infrastructure/attacker sources, do NOT merge
    if dataset_name in ("hdfs", "linux") and hosts_a and hosts_b and hosts_a.isdisjoint(hosts_b):
        return False, None

    shared_hosts = sorted(hosts_a & hosts_b)

    if dataset_name == "hdfs":
        if shared_hosts and (shared_stages or shared_families):
            return (
                True,
                f"Shared DataNode host(s) {', '.join(shared_hosts)} within {gap:.1f}s "
                f"(fault family: {', '.join(shared_families or shared_stages)}; "
                f"components: {', '.join(shared_comps or sorted(comps_a | comps_b))})",
            )
        if not hosts_a and not hosts_b and gap <= burst_window_seconds and shared_stages and shared_comps:
            return (
                True,
                f"Same fault pattern ({', '.join(shared_stages)}) on {', '.join(shared_comps)} within {gap:.1f}s",
            )
        return False, None

    # OpenStack / Apache / Linux: require overlapping fault family AND overlapping component (or shared host/IP)
    if (shared_stages or shared_families) and (shared_comps or shared_hosts):
        return (
            True,
            f"Overlapping {', '.join(shared_families or shared_stages)} incident within {gap:.1f}s "
            f"(components: {', '.join(shared_comps or sorted(comps_a | comps_b))})",
        )

    return False, None


def analyze_event_order(events: list[EvidenceItem]) -> tuple[list[EventOrderStep], str]:
    """Sort events chronologically and summarize stage progression."""
    ordered = sorted(
        events,
        key=lambda it: (it.timestamp or datetime.min, it.line_no or 0, it.log_id),
    )
    steps: list[EventOrderStep] = []
    compact_stages: list[str] = []
    for idx, ev in enumerate(ordered, 1):
        msg_short = ev.original_message if len(ev.original_message) <= 110 else ev.original_message[:107] + "..."
        steps.append(
            EventOrderStep(
                seq_index=idx,
                timestamp=ev.timestamp,
                line_no=ev.line_no,
                block_id=ev.block_id,
                component=ev.component,
                severity=ev.severity,
                stage=ev.event_stage,
                template_id=ev.template_id,
                summary=msg_short,
                log_id=ev.log_id,
            )
        )
        if not compact_stages or compact_stages[-1] != ev.event_stage:
            compact_stages.append(ev.event_stage)

    seq_summary = " -> ".join(compact_stages) if compact_stages else "NO_EVENTS"
    return steps, seq_summary


def correlate_blocks_into_incidents(
    contexts: list[BlockContext],
    dataset_name: str = "hdfs",
    time_window_seconds: float = 60.0,
    burst_window_seconds: float = 15.0,
) -> list[CorrelatedIncident]:
    """Group related anomalous units into CorrelatedIncidents without merging unrelated ones."""
    if not contexts:
        return []

    def _sort_key(c: BlockContext) -> tuple[datetime, str]:
        f0, _ = _unit_fault_span(c)
        return (f0 or datetime.max, c.block_id)

    sorted_ctx = sorted(contexts, key=_sort_key)
    clusters: list[dict[str, object]] = []
    eff_limit = (
        max(time_window_seconds, 3600.0)
        if dataset_name in ("apache", "linux")
        else (max(time_window_seconds, 300.0) if dataset_name == "openstack" else time_window_seconds)
    )

    for ctx in sorted_ctx:
        ctx_span = _unit_fault_span(ctx)
        placed = False

        for cl in reversed(clusters):
            cl_span = cl["span"]  # type: ignore[assignment]
            gap = _time_gap_seconds(cl_span, ctx_span)  # type: ignore[arg-type]
            if gap is not None and gap > eff_limit:
                if ctx_span[0] is not None and cl_span[1] is not None and (ctx_span[0] - cl_span[1]).total_seconds() > eff_limit:  # type: ignore[index]
                    break

            members: list[BlockContext] = cl["members"]  # type: ignore[assignment]
            matched_reason: str | None = None
            for m in members:
                ok, reason = _are_units_related(m, ctx, dataset_name, time_window_seconds, burst_window_seconds)
                if ok:
                    matched_reason = reason
                    break

            if matched_reason is not None:
                members.append(ctx)
                reasons: list[str] = cl["reasons"]  # type: ignore[assignment]
                if matched_reason not in reasons:
                    reasons.append(matched_reason)
                c0, c1 = cl_span  # type: ignore[misc]
                n0, n1 = ctx_span
                new0 = min(t for t in (c0, n0) if t is not None) if (c0 or n0) else None
                new1 = max(t for t in (c1, n1) if t is not None) if (c1 or n1) else None
                cl["span"] = (new0, new1)
                placed = True
                break

        if not placed:
            clusters.append(
                {
                    "members": [ctx],
                    "span": ctx_span,
                    "reasons": [f"Common unit/entity correlation ({ctx.block_id})"],
                }
            )

    prefix = f"INC-{dataset_name.upper()}"
    incidents: list[CorrelatedIncident] = []
    for idx, cl in enumerate(clusters, 1):
        members: list[BlockContext] = cl["members"]  # type: ignore[assignment]
        reasons: list[str] = cl["reasons"]  # type: ignore[assignment]

        seen_ev: set[tuple[str, str]] = set()
        all_events: list[EvidenceItem] = []
        for m in members:
            for e in m.events:
                k = (e.log_id, e.block_id)
                if k not in seen_ev:
                    seen_ev.add(k)
                    all_events.append(e)

        inc_log_ids = {e.log_id for e in all_events}
        seen_surr: set[str] = set()
        all_surr: list[SurroundingEvent] = []
        for m in members:
            for s in m.surrounding_events:
                if s.log_id not in inc_log_ids and s.log_id not in seen_surr:
                    seen_surr.add(s.log_id)
                    all_surr.append(s)

        ordered_timeline, seq_summary = analyze_event_order(all_events)
        ts_all = [e.timestamp for e in all_events if e.timestamp is not None]
        start_ts = min(ts_all) if ts_all else None
        end_ts = max(ts_all) if ts_all else None
        dur_s = round((end_ts - start_ts).total_seconds(), 3) if (start_ts and end_ts) else None

        comps = list(dict.fromkeys([c for m in members for c in m.components]))
        interactions = identify_component_interactions(comps, dataset_name=dataset_name)

        host_counts: dict[str, int] = {}
        for m in members:
            for h in _ip_hosts(m.datanode_endpoints):
                host_counts[h] = host_counts.get(h, 0) + 1
        shared_dns = sorted(h for h, cnt in host_counts.items() if cnt >= (2 if len(members) > 1 else 1))
        if not shared_dns:
            shared_dns = sorted(host_counts.keys())

        max_score = max(m.anomaly_score for m in members)
        top_risk = max(members, key=lambda m: RISK_ORDER.get(m.risk_level.lower(), 0)).risk_level
        fired_all = list(dict.fromkeys([d for m in members for d in m.fired_detectors]))
        unit_keys = [m.block_id for m in members]
        anom_ids = [m.anomaly_id for m in members if m.anomaly_id]

        if interactions:
            reasons.append(f"Related {dataset_name.upper()} components: {len(interactions)} interaction pair(s)")

        incidents.append(
            CorrelatedIncident(
                incident_id=f"{prefix}-{idx:04d}",
                block_ids=unit_keys,
                anomaly_ids=anom_ids,
                start_ts=start_ts,
                end_ts=end_ts,
                duration_seconds=dur_s,
                max_anomaly_score=max_score,
                risk_level=top_risk,
                components=comps,
                component_interactions=interactions,
                shared_datanodes=shared_dns,
                correlation_reasons=reasons,
                ordered_timeline=ordered_timeline,
                sequence_summary=seq_summary,
                evidence_items=all_events,
                surrounding_events=all_surr,
                fired_detectors=fired_all,
                block_contexts=members,
            )
        )

    incidents.sort(key=lambda inc: (-inc.max_anomaly_score, inc.start_ts or datetime.max, inc.incident_id))
    return incidents
