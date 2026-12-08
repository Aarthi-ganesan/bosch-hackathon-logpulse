"""Strictly RCA-finding-grounded prevention & mitigation recommender for all datasets.

Every prevention measure is generated exclusively from the matched rules,
confirmed root cause findings, affected components, endpoints/IPs, and observed
log values of the RCA result — never static ungrounded boilerplate.
"""

from __future__ import annotations

from typing import Any

from logpulse.rca.models import (
    IncidentRCAResult,
    PreventionMeasure,
    RuleMatch,
)

PRIORITY_ORDER = {"immediate": 0, "short_term": 1, "long_term": 2}

# Measure templates keyed by rule_id / category; every action/verification is
# dynamically grounded in the specific RCA findings of the incident.
_RULE_PREVENTION_SPECS: dict[str, dict[str, str]] = {
    # --- HDFS ---
    "HDFS_PIPELINE_ABORT_COMPOUND": {
        "measure_id": "PREV_HDFS_PIPELINE_RETRY_TIMEOUT",
        "title": "Harden DataNode Write Pipeline Retries & Socket Timeouts",
        "priority": "immediate",
        "category": "configuration",
        "action_core": (
            "Increase DFS client/DataNode socket timeouts (`dfs.client.socket-timeout`, "
            "`dfs.datanode.socket.write.timeout`) and enable `dfs.client.block.write.replace-datanode-on-failure.enable=true` "
            "to recover from upstream write/pipeline interruptions before block cleanup triggers."
        ),
        "verify_core": "Confirm `addStoredBlock` reaches target replication (3) without write/pipeline aborts.",
    },
    "HDFS_BLOCKINFO_NOT_FOUND": {
        "measure_id": "PREV_HDFS_VOLUMEMAP_RECONCILE",
        "title": "Reconcile FSDataset VolumeMap & Stale Block Deletion Queues",
        "priority": "short_term",
        "category": "operational_runbook",
        "action_core": (
            "Audit NameNode `invalidSet` deletion queues against DataNode directory scanner reports so aborted/missing "
            "blocks are reconciled before deletion commands trigger `BlockInfo not found in volumeMap`."
        ),
        "verify_core": "Run `hdfs fsck /` and confirm `BlockInfo not found in volumeMap` warnings subside.",
    },
    "HDFS_UNEXPECTED_BLOCK_DELETION": {
        "measure_id": "PREV_HDFS_VOLUMEMAP_RECONCILE",
        "title": "Reconcile FSDataset VolumeMap & Stale Block Deletion Queues",
        "priority": "short_term",
        "category": "operational_runbook",
        "action_core": (
            "Reconcile NameNode `invalidSet` deletion metadata with DataNode block reports to prevent unexpected "
            "deletion errors and orphan `addStoredBlock` mismatches."
        ),
        "verify_core": "Verify zero orphan `addStoredBlock` or unexpected deletion warnings in DataNode/NameNode logs.",
    },
    "HDFS_STORAGE_IO_ERROR": {
        "measure_id": "PREV_HDFS_DISK_AND_CHECKSUM_HEALTH",
        "title": "Inspect DataNode Storage Volumes & Checksum Integrity",
        "priority": "immediate",
        "category": "capacity_and_storage",
        "action_core": (
            "Run disk health, filesystem capacity (`df -h`), and I/O checks on the affected DataNode volume(s), "
            "and keep `dfs.datanode.scan.period.hours` and `dfs.datanode.failed.volumes.tolerated` configured."
        ),
        "verify_core": "Check `dfsadmin -report` and kernel `iostat`/`dmesg` to confirm healthy writable volumes.",
    },
    "HDFS_DATANODE_COMM_ERROR": {
        "measure_id": "PREV_HDFS_DATANODE_NETWORK_STABILITY",
        "title": "Stabilize DataNode Socket Links & Xceiver Thread Limits",
        "priority": "immediate",
        "category": "network_reliability",
        "action_core": (
            "Inspect TCP retransmits/socket drops between the affected DataNode endpoints and ensure "
            "`dfs.datanode.max.transfer.threads` and OS `ulimit -n` exceed peak concurrent pipeline demand."
        ),
        "verify_core": "Confirm DataNode socket timeouts, connection resets, and PacketResponder interruptions stop.",
    },
    "HDFS_BLOCK_TRANSFER_FAILURE": {
        "measure_id": "PREV_HDFS_MIRROR_TRANSFER_GUARD",
        "title": "Guard Inter-DataNode Block Transfer & Mirror Pipelines",
        "priority": "short_term",
        "category": "network_reliability",
        "action_core": (
            "Verify mirror DataNode reachability on port 50010 and throttle concurrent re-replication bandwidth "
            "(`dfs.datanode.balance.bandwidthPerSec`) to prevent mirror write and block transfer failures."
        ),
        "verify_core": "Verify `Starting thread to transfer block` pairs with `Transmitted block` completions.",
    },
    "HDFS_REPLICATION_FAILURE": {
        "measure_id": "PREV_HDFS_REPLICATION_MONITORING",
        "title": "Monitor Under-Replicated Blocks & PendingReplicationMonitor",
        "priority": "short_term",
        "category": "monitoring",
        "action_core": (
            "Alert on `UnderReplicatedBlocks` / `PendingReplicationBlocks` and ensure >=3 healthy DataNodes across "
            "racks while tuning `dfs.namenode.replication.pending.timeout-sec`."
        ),
        "verify_core": "Run `hdfs dfsadmin -report` and `hdfs fsck / -blocks` to confirm 0 under-replicated blocks.",
    },
    # --- OpenStack ---
    "OPENSTACK_EXTREME_LATENCY": {
        "measure_id": "PREV_OS_HYPERVISOR_LATENCY_TUNING",
        "title": "Relieve Hypervisor / Image-Cache Bottlenecks Causing Slow VM Spawns",
        "priority": "immediate",
        "category": "capacity_and_performance",
        "action_core": (
            "Pre-warm Glance base images on compute hosts, inspect concurrent `nova-compute` build slots "
            "(`max_concurrent_builds`), and check host disk/CPU I/O wait during image creation and VM spawn."
        ),
        "verify_core": "Confirm VM spawn/build duration returns below training baseline (~20s median, <30s p99.5).",
    },
    "OPENSTACK_INCOMPLETE_LIFECYCLE": {
        "measure_id": "PREV_OS_LIFECYCLE_WATCHDOG",
        "title": "Add VM Provisioning Watchdog & Cleanup for Stalled Instances",
        "priority": "short_term",
        "category": "operational_runbook",
        "action_core": (
            "Configure `nova-compute` `instance_build_timeout` / stuck-task recovery and audit `libvirt` driver "
            "state for instances that initiate image creation without completing spawn."
        ),
        "verify_core": "Verify every `Creating image` / `VM Started` instance reaches `Instance spawned successfully`.",
    },
    "OPENSTACK_COMPUTE_ERROR_TIMEOUT": {
        "measure_id": "PREV_OS_COMPUTE_SERVICE_RECOVERY",
        "title": "Resolve ComputeManager / Libvirt Driver Errors & Periodic Task Failures",
        "priority": "immediate",
        "category": "reliability",
        "action_core": (
            "Inspect `nova-compute` / `libvirtd` / `oslo_service` tracebacks on the affected hypervisor, verify "
            "storage-attach and RabbitMQ RPC responsiveness, and restart unhealthy compute worker threads if stuck."
        ),
        "verify_core": "Confirm zero `ERROR` tracebacks or hypervisor timeout events in `nova-compute` logs.",
    },
    "OPENSTACK_HTTP_API_ERROR": {
        "measure_id": "PREV_OS_API_HEALTH",
        "title": "Audit Nova WSGI API 4xx/5xx Failures & Upstream Dependencies",
        "priority": "short_term",
        "category": "monitoring",
        "action_core": (
            "Inspect failing `nova.osapi_compute.wsgi.server` HTTP routes, Keystone token validation latency, "
            "and API rate/quota limits."
        ),
        "verify_core": "Confirm Nova API 5xx/4xx error rates return to normal baseline.",
    },
    # --- Apache ---
    "APACHE_MODJK_WORKER_ERROR": {
        "measure_id": "PREV_APACHE_MODJK_WORKER_TUNING",
        "title": "Fix mod_jk Worker Pool Health Checks & Backend Recovery",
        "priority": "immediate",
        "category": "configuration",
        "action_core": (
            "Check backend Tomcat/AJP health (`workers.properties`: `ping_mode`, `connect_timeout`, `reply_timeout`, "
            "`recover_time`) and verify `jk2` / `workerEnv` bean configuration to stop worker error-state cascades."
        ),
        "verify_core": "Confirm `mod_jk child workerEnv in error state` and `Factory error` entries drop to zero.",
    },
    "APACHE_WORKER_SIGTERM_STORM": {
        "measure_id": "PREV_APACHE_WORKER_GRACEFUL_SHUTDOWN",
        "title": "Tune Apache MPM Worker Shutdown Timeouts & Process Limits",
        "priority": "immediate",
        "category": "configuration",
        "action_core": (
            "Adjust MPM `MaxRequestWorkers`, `GracefulShutdownTimeout`, and `KeepAliveTimeout` so child workers "
            "drain in-flight requests cleanly instead of hanging until forced `SIGTERM`."
        ),
        "verify_core": "Verify zero `still did not exit, sending a SIGTERM` bursts during traffic spikes or reloads.",
    },
    "APACHE_UPSTREAM_EXHAUSTION": {
        "measure_id": "PREV_APACHE_UPSTREAM_POOL_CAPACITY",
        "title": "Expand Upstream Socket Pool & Add Backpressure / Circuit Breaking",
        "priority": "immediate",
        "category": "capacity_and_performance",
        "action_core": (
            "Increase upstream socket/connection pool limits (`connection_pool_size`) aligned with backend thread "
            "capacity and enable request queueing / rate limiting before socket pools exhaust."
        ),
        "verify_core": "Confirm upstream socket pool utilization remains below 80% under peak concurrency.",
    },
    "APACHE_CLIENT_ERROR_BURST": {
        "measure_id": "PREV_APACHE_SCANNER_RATE_LIMIT",
        "title": "Rate-Limit Automated 404 / Forbidden / Missing-Script Scanners",
        "priority": "short_term",
        "category": "security_and_traffic",
        "action_core": (
            "Enable `mod_evasive` / WAF rate limiting for source IPs triggering sustained `File does not exist`, "
            "`Directory index forbidden`, or `unable to stat` bursts, and verify broken application static links."
        ),
        "verify_core": "Confirm hourly HTTP error volume stabilizes within normal training baseline.",
    },
    # --- Linux ---
    "LINUX_RPC_STATD_EXPLOIT": {
        "measure_id": "PREV_LINUX_PATCH_AND_ISOLATE_RPC_STATD",
        "title": "Patch / Disable Exposed `rpc.statd` & Block Format-String Exploit Source",
        "priority": "immediate",
        "category": "security_incident_response",
        "action_core": (
            "Immediately isolate or patch `nfs-utils`/`rpc.statd` against format-string vulnerabilities, restrict "
            "RPC portmapper (`111` / `statd`) via host firewall (`iptables`/`nftables`), and audit host integrity for compromise."
        ),
        "verify_core": "Verify `rpc.statd` is unreachable from untrusted networks and zero `gethostbyname` payload logs recur.",
    },
    "LINUX_AUTH_BRUTEFORCE": {
        "measure_id": "PREV_LINUX_AUTH_HARDENING_FAIL2BAN",
        "title": "Enforce SSH/PAM Rate-Limiting (fail2ban), Key-Only Auth & IP Blocking",
        "priority": "immediate",
        "category": "security_hardening",
        "action_core": (
            "Block offending source IP(s) via firewall/fail2ban, disable SSH password root login (`PermitRootLogin no`, "
            "`PasswordAuthentication no`), and enforce PAM account lockout (`pam_faillock`)."
        ),
        "verify_core": "Confirm `authentication failure` and `user unknown` probe rates drop to baseline.",
    },
    "LINUX_KERNEL_OOM_STORM": {
        "measure_id": "PREV_LINUX_MEMORY_CGROUPS_AND_SWAP",
        "title": "Apply Cgroup Memory Limits & Investigate Memory-Leaking Processes",
        "priority": "immediate",
        "category": "capacity_and_storage",
        "action_core": (
            "Enforce per-service `systemd`/cgroup `MemoryMax` quotas, inspect memory leaks on the killed process(es), "
            "tune `vm.overcommit_memory` / swap headroom, and verify `Call Trace` root allocations."
        ),
        "verify_core": "Confirm zero `Out of Memory: Killed process` or `page allocation failure` bursts.",
    },
    "LINUX_HARDWARE_OR_SERVICE_FAULT": {
        "measure_id": "PREV_LINUX_HARDWARE_AND_DAEMON_DIAGNOSTICS",
        "title": "Run Hardware ECC/Bus Diagnostics & Configure Service Restart Policies",
        "priority": "immediate",
        "category": "hardware_and_reliability",
        "action_core": (
            "Run `mcelog`/`edac-util` and hardware bus/memory diagnostics for parity/fatal hardware errors, and "
            "inspect failing daemon logs (`ALERT exited abnormally` / failed startup) with `systemd` restart alerting."
        ),
        "verify_core": "Confirm zero hardware parity/ECC errors and clean daemon health checks.",
    },
}


def _evidence_snippet(rm: RuleMatch) -> str:
    if not rm.matched_messages:
        return ""
    sample = rm.matched_messages[0]
    if len(sample) > 120:
        sample = sample[:117] + "..."
    return f"Observed in `{rm.matched_log_ids[0]}`: \"{sample}\"."


def recommend_prevention_measures(
    result: IncidentRCAResult,
    dataset_name: str = "hdfs",
) -> list[PreventionMeasure]:
    """Generate prevention measures derived strictly from the incident's RCA findings."""
    incident = result.incident
    matched_rules = [rm for rm in result.rule_matches if rm.matched]
    matched_ids = {rm.rule_id for rm in matched_rules}
    cand_cats = {c.category for c in result.candidates}

    selected: list[PreventionMeasure] = []
    seen_ids: set[str] = set()

    def _add_from_spec(
        spec_key: str,
        linked_causes: list[str],
        linked_rules: list[str],
        finding_detail: str,
    ) -> None:
        spec = _RULE_PREVENTION_SPECS[spec_key]
        mid = spec["measure_id"]
        if mid in seen_ids:
            return
        seen_ids.add(mid)
        comps = ", ".join(incident.components) if incident.components else dataset_name.upper()
        action = f"{spec['action_core']} [RCA Finding: {finding_detail}]"
        selected.append(
            PreventionMeasure(
                measure_id=mid,
                title=spec["title"],
                priority=spec["priority"],
                category=spec["category"],
                target_component=comps,
                action=action,
                verification=spec["verify_core"],
                linked_root_causes=list(dict.fromkeys(linked_causes)),
                linked_rules=list(dict.fromkeys(linked_rules)),
                affected_blocks_count=len(incident.block_ids),
                affected_incidents_count=1,
            )
        )

    # 1. Unknown / Insufficient Evidence -> only recommend capturing diagnostic context for these units
    if result.primary_category == "unknown_insufficient_evidence":
        selected.append(
            PreventionMeasure(
                measure_id=f"PREV_{dataset_name.upper()}_DIAGNOSTIC_LOGGING",
                title=f"Capture Full {dataset_name.upper()} Diagnostic Logs for Unexplained Anomalies",
                priority="short_term",
                category="data_collection",
                target_component=", ".join(incident.components) if incident.components else dataset_name.upper(),
                action=(
                    f"RCA found insufficient fault evidence for unit(s) {', '.join(incident.block_ids[:4])} "
                    f"(only {len(incident.evidence_items)} routine/non-fault log line(s) available; detectors: "
                    f"{', '.join(incident.fired_detectors) or 'none'}). Retain full `structured_logs` / raw log "
                    f"windows and enable WARN/ERROR diagnostic logging before applying infrastructure changes."
                ),
                verification=f"Re-run {dataset_name.upper()} RCA with full log retention and confirm root-cause attribution improves.",
                linked_root_causes=["unknown_insufficient_evidence"],
                linked_rules=[],
                affected_blocks_count=len(incident.block_ids),
                affected_incidents_count=1,
            )
        )
        return selected

    # 2. Compound HDFS write-abort -> stale delete finding
    if dataset_name == "hdfs" and "write_pipeline_abort" in cand_cats:
        up_rules = sorted(matched_ids & {"HDFS_STORAGE_IO_ERROR", "HDFS_DATANODE_COMM_ERROR", "HDFS_BLOCK_TRANSFER_FAILURE"})
        dn_txt = f" on DataNode(s) {', '.join(incident.shared_datanodes)}" if incident.shared_datanodes else ""
        _add_from_spec(
            "HDFS_PIPELINE_ABORT_COMPOUND",
            linked_causes=["write_pipeline_abort"],
            linked_rules=up_rules,
            finding_detail=f"Block(s) {', '.join(incident.block_ids[:3])}{dn_txt} had sequence `{incident.sequence_summary}`.",
        )

    # 3. Direct rule-driven prevention (strictly 1-to-1 with actually matched RCA rules!)
    for rm in matched_rules:
        if rm.rule_id not in _RULE_PREVENTION_SPECS:
            continue
        ep_note = f" Endpoints/IPs: {', '.join(rm.matched_datanodes)}." if rm.matched_datanodes else ""
        detail = f"Rule `{rm.rule_id}` matched {len(rm.matched_log_ids)} event(s) on {', '.join(incident.block_ids[:3])}.{ep_note} {_evidence_snippet(rm)}"
        _add_from_spec(
            rm.rule_id,
            linked_causes=[rm.category, result.primary_category],
            linked_rules=[rm.rule_id],
            finding_detail=detail.strip(),
        )

    # 4. Unseen fault template finding (only when unseen_fault_pattern candidate exists)
    if "unseen_fault_pattern" in cand_cats and not matched_rules:
        unseen_cand = next(c for c in result.candidates if c.category == "unseen_fault_pattern")
        sample = unseen_cand.supporting_messages[0][:120] if unseen_cand.supporting_messages else ""
        selected.append(
            PreventionMeasure(
                measure_id=f"PREV_{dataset_name.upper()}_UNSEEN_FAULT_RULE",
                title=f"Investigate & Codify Novel {dataset_name.upper()} Fault Signature",
                priority="long_term",
                category="monitoring",
                target_component=", ".join(unseen_cand.affected_components) or dataset_name.upper(),
                action=(
                    f"Add a validated {dataset_name.upper()} RCA rule and runbook once triaged. "
                    f"[RCA Finding: Unseen template fault on {', '.join(incident.block_ids[:3])}: \"{sample}\".]"
                ),
                verification="Confirm new fault pattern is covered by an explicit domain rule and unit test.",
                linked_root_causes=["unseen_fault_pattern"],
                linked_rules=["PATTERN_UNSEEN_FAULT"],
                affected_blocks_count=len(incident.block_ids),
                affected_incidents_count=1,
            )
        )

    selected.sort(key=lambda m: (PRIORITY_ORDER.get(m.priority, 99), m.measure_id))
    return selected


def aggregate_prevention_measures(results: list[IncidentRCAResult]) -> list[PreventionMeasure]:
    """Consolidate and deduplicate RCA-derived prevention measures across all incidents."""
    agg: dict[str, dict[str, Any]] = {}
    for res in results:
        for m in res.prevention_measures:
            cur = agg.get(m.measure_id)
            if cur is None:
                agg[m.measure_id] = {
                    "measure_id": m.measure_id,
                    "title": m.title,
                    "priority": m.priority,
                    "category": m.category,
                    "components": set(res.incident.components) or {m.target_component},
                    "base_action": m.action.split(" [RCA Finding:")[0],
                    "verification": m.verification,
                    "linked_root_causes": list(m.linked_root_causes),
                    "linked_rules": list(m.linked_rules),
                    "affected_units": set(res.incident.block_ids),
                    "affected_incidents": 1,
                    "endpoints": set(res.incident.shared_datanodes),
                    "incident_ids": [res.incident.incident_id],
                }
            else:
                cur["affected_incidents"] += 1
                cur["affected_units"].update(res.incident.block_ids)
                cur["components"].update(res.incident.components)
                cur["endpoints"].update(res.incident.shared_datanodes)
                if len(cur["incident_ids"]) < 5:
                    cur["incident_ids"].append(res.incident.incident_id)
                for rc in m.linked_root_causes:
                    if rc not in cur["linked_root_causes"]:
                        cur["linked_root_causes"].append(rc)
                for rl in m.linked_rules:
                    if rl not in cur["linked_rules"]:
                        cur["linked_rules"].append(rl)

    summary: list[PreventionMeasure] = []
    for mid, d in agg.items():
        eps = sorted(d["endpoints"])
        inc_list = ", ".join(d["incident_ids"]) + ("..." if d["affected_incidents"] > len(d["incident_ids"]) else "")
        rules_str = ", ".join(d["linked_rules"]) if d["linked_rules"] else "insufficient-evidence fallback"
        ep_str = f" Observed IP/Endpoints: {', '.join(eps[:6])}{'...' if len(eps) > 6 else ''}." if eps else ""
        action = (
            f"{d['base_action']} [RCA Finding: Triggered by {rules_str} across {d['affected_incidents']} "
            f"incident(s) ({inc_list}).{ep_str}]"
        )
        summary.append(
            PreventionMeasure(
                measure_id=mid,
                title=d["title"],
                priority=d["priority"],
                category=d["category"],
                target_component=", ".join(sorted(d["components"])[:4]),
                action=action,
                verification=d["verification"],
                linked_root_causes=d["linked_root_causes"],
                linked_rules=d["linked_rules"],
                affected_blocks_count=len(d["affected_units"]),
                affected_incidents_count=d["affected_incidents"],
            )
        )

    summary.sort(
        key=lambda m: (
            PRIORITY_ORDER.get(m.priority, 99),
            -m.affected_incidents_count,
            -m.affected_blocks_count,
            m.measure_id,
        )
    )
    return summary
