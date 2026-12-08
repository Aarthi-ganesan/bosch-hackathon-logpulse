"""Domain investigation rules for all LogPulse datasets (HDFS, OpenStack, Apache, Linux)."""

from __future__ import annotations

import re

from logpulse.rca.hdfs_rules import _dedup_events, _make_match, evaluate_hdfs_rules
from logpulse.rca.models import CorrelatedIncident, EvidenceItem, RuleMatch

# OpenStack patterns
RE_OS_TOOK = re.compile(r"Took\s+(\d+(?:\.\d+)?)\s+seconds\s+to\s+(?:spawn|build)", re.I)
RE_OS_TIMEOUT_ERR = re.compile(
    r"(timeout|timed out|traceback|error during|failure|exception|cannot|unable)",
    re.I,
)
RE_OS_HTTP_ERR = re.compile(r"status:\s*(4\d\d|5\d\d)\b", re.I)

# Apache patterns
RE_AP_MODJK = re.compile(
    r"(mod_jk child workerEnv in error state|jk2_init\(\)\s*Can't find child|"
    r"Factory error creating|config\.update\(\):\s*Can't create)",
    re.I,
)
RE_AP_SIGTERM = re.compile(r"(still did not exit,\s*sending a SIGTERM|mod_jk2 Shutting down)", re.I)
RE_AP_UPSTREAM = re.compile(r"(socket pool.*exhausted|upstream.*(?:failed|exhausted|timeout)|internal server error)", re.I)
RE_AP_CLIENT_ERR = re.compile(
    r"(Directory index forbidden by rule|File does not exist|script not found or unable to stat)",
    re.I,
)

# Linux patterns
RE_LX_EXPLOIT = re.compile(r"gethostbyname error for\b", re.I)
RE_LX_AUTH = re.compile(
    r"(authentication failure|check pass;\s*user unknown|Authentication failed from)",
    re.I,
)
RE_LX_CONN = re.compile(r"\bconnection from\b", re.I)
RE_LX_OOM = re.compile(r"(Out of Memory:\s*Killed process|page allocation failure|Call Trace:)", re.I)
RE_LX_HW_SVC = re.compile(
    r"(hardware.*(?:error|corruption)|parity corruption|ALERT exited abnormally|"
    r"(?:startup|shutdown)\s+failed|fatal)",
    re.I,
)


def _match_regex(events: list[EvidenceItem], rx: re.Pattern[str]) -> list[EvidenceItem]:
    return [e for e in events if rx.search(e.original_message) or rx.search(e.event_template)]


def evaluate_openstack_rules(incident: CorrelatedIncident) -> list[RuleMatch]:
    events = incident.evidence_items
    fired_set = set(incident.fired_detectors)

    # 1. Extreme VM spawn/build latency or prolonged lifecycle duration
    lat_hits: list[EvidenceItem] = []
    max_lat = 0.0
    for e in events:
        m = RE_OS_TOOK.search(e.original_message)
        if m:
            v = float(m.group(1))
            if v >= 30.0 or "rule_openstack_extreme_latency" in fired_set or "stat_iqr_duration" in fired_set:
                lat_hits.append(e)
                max_lat = max(max_lat, v)
        elif e.event_stage in ("SLOW_SPAWN", "SLOW_BUILD"):
            lat_hits.append(e)
    lat_hits = _dedup_events(lat_hits)
    m_lat = _make_match(
        rule_id="OPENSTACK_EXTREME_LATENCY",
        rule_name="OpenStack extreme VM spawn/build latency",
        category="openstack_vm_latency",
        severity_weight=0.84,
        hits=lat_hits,
        rationale=(
            f"Matched {len(lat_hits)} VM timing event(s)"
            + (f" (max observed={max_lat:.2f}s)" if max_lat > 0 else "")
            + " exceeding normal hypervisor spawn/build baseline."
        ),
    )

    # 2. Incomplete VM lifecycle (started/creating image without reaching spawned)
    inc_hits: list[EvidenceItem] = []
    for ctx in incident.block_contexts:
        if ":entity:" not in ctx.unit_id:
            continue
        stages = {e.event_stage for e in ctx.events}
        has_start = bool(stages & {"VM_CREATING_IMAGE", "VM_STARTED", "VM_CLAIM"})
        has_spawned = "VM_SPAWNED" in stages
        if has_start and not has_spawned and (
            "rule_openstack_lifecycle_or_error" in ctx.fired_detectors
            or any(e.is_anomalous_event for e in ctx.events)
        ):
            inc_hits.extend([e for e in ctx.events if e.event_stage in ("VM_CREATING_IMAGE", "VM_STARTED", "VM_CLAIM") or e.is_anomalous_event][:3])
    inc_hits = _dedup_events(inc_hits)
    m_inc = _make_match(
        rule_id="OPENSTACK_INCOMPLETE_LIFECYCLE",
        rule_name="Incomplete VM spawn/build lifecycle",
        category="openstack_incomplete_lifecycle",
        severity_weight=0.82,
        hits=inc_hits,
        rationale=(
            f"VM instance initiated image creation/start without reaching 'Instance spawned successfully' "
            f"across {len(inc_hits)} evidence event(s)."
        ),
    )

    # 3. ComputeManager / hypervisor / libvirt error, traceback, or timeout
    err_hits = [
        e for e in events
        if (e.severity or "").upper() in ("ERROR", "CRITICAL", "FATAL")
        or e.event_stage in ("HYPERVISOR_TIMEOUT", "COMPUTE_ERROR")
        or RE_OS_TIMEOUT_ERR.search(e.original_message)
    ]
    err_hits = _dedup_events(err_hits)
    m_err = _make_match(
        rule_id="OPENSTACK_COMPUTE_ERROR_TIMEOUT",
        rule_name="OpenStack compute/hypervisor error or timeout",
        category="openstack_compute_error",
        severity_weight=0.87,
        hits=err_hits,
        rationale=(
            f"Matched {len(err_hits)} compute/hypervisor error, traceback, or timeout event(s)."
        ),
    )

    # 4. Nova WSGI HTTP 4xx/5xx error responses
    http_hits = _match_regex(events, RE_OS_HTTP_ERR)
    m_http = _make_match(
        rule_id="OPENSTACK_HTTP_API_ERROR",
        rule_name="OpenStack API HTTP 4xx/5xx error",
        category="openstack_api_error",
        severity_weight=0.72,
        hits=http_hits,
        rationale=f"Matched {len(http_hits)} Nova API HTTP 4xx/5xx error response(s).",
    )

    return [m_lat, m_inc, m_err, m_http]


def evaluate_apache_rules(incident: CorrelatedIncident) -> list[RuleMatch]:
    events = incident.evidence_items
    fired_set = set(incident.fired_detectors)

    # 1. mod_jk workerEnv / jk2_init / Factory error
    jk_hits = _match_regex(events, RE_AP_MODJK)
    m_jk = _make_match(
        rule_id="APACHE_MODJK_WORKER_ERROR",
        rule_name="Apache mod_jk worker error state",
        category="apache_worker_fault",
        severity_weight=0.88,
        hits=jk_hits,
        rationale=f"Matched {len(jk_hits)} mod_jk workerEnv/jk2_init/Factory error event(s).",
    )

    # 2. Forced SIGTERM worker termination / mod_jk2 shutdown
    sig_hits = _match_regex(events, RE_AP_SIGTERM)
    m_sig = _make_match(
        rule_id="APACHE_WORKER_SIGTERM_STORM",
        rule_name="Apache child worker SIGTERM / shutdown storm",
        category="apache_worker_sigterm",
        severity_weight=0.85,
        hits=sig_hits,
        rationale=f"Matched {len(sig_hits)} forced child worker SIGTERM / shutdown event(s).",
    )

    # 3. Upstream socket pool exhaustion / critical internal failure
    up_hits = _match_regex(events, RE_AP_UPSTREAM)
    m_up = _make_match(
        rule_id="APACHE_UPSTREAM_EXHAUSTION",
        rule_name="Apache upstream socket pool exhaustion",
        category="apache_upstream_exhaustion",
        severity_weight=0.89,
        hits=up_hits,
        rationale=f"Matched {len(up_hits)} upstream socket pool exhaustion / internal error event(s).",
    )

    # 4. Client 404 / forbidden / missing-script flood (only when burst/volume detectors fired or >=3 events in unit)
    cli_candidates = _match_regex(events, RE_AP_CLIENT_ERR)
    burst_fired = bool(fired_set & {"rule_apache_error_burst", "stat_rolling_zscore_volume", "stat_iqr_volume", "stat_zscore_error_count"})
    cli_hits = cli_candidates if (cli_candidates and (burst_fired or len(cli_candidates) >= 3)) else []
    m_cli = _make_match(
        rule_id="APACHE_CLIENT_ERROR_BURST",
        rule_name="Apache 404 / forbidden / missing-script flood",
        category="apache_client_flood",
        severity_weight=0.72,
        hits=cli_hits,
        rationale=(
            f"Matched {len(cli_hits)} client error/missing-resource event(s) accompanied by burst/volume detector signal."
        ),
    )

    return [m_jk, m_sig, m_up, m_cli]


def evaluate_linux_rules(incident: CorrelatedIncident) -> list[RuleMatch]:
    events = incident.evidence_items
    fired_set = set(incident.fired_detectors)

    # 1. rpc.statd format-string exploit signature
    exp_hits = _match_regex(events, RE_LX_EXPLOIT)
    m_exp = _make_match(
        rule_id="LINUX_RPC_STATD_EXPLOIT",
        rule_name="Linux rpc.statd format-string exploit payload",
        category="linux_exploit_payload",
        severity_weight=0.95,
        hits=exp_hits,
        rationale=f"Matched {len(exp_hits)} rpc.statd gethostbyname format-string exploit payload(s).",
    )

    # 2. PAM / SSH / FTP authentication brute-force burst
    auth_hits = _match_regex(events, RE_LX_AUTH)
    if not auth_hits and "rule_linux_auth_security" in fired_set:
        auth_hits = _match_regex(events, RE_LX_CONN)
    m_auth = _make_match(
        rule_id="LINUX_AUTH_BRUTEFORCE",
        rule_name="Linux SSH/PAM/FTP authentication failure burst",
        category="linux_auth_bruteforce",
        severity_weight=0.86,
        hits=auth_hits,
        rationale=f"Matched {len(auth_hits)} authentication failure / unknown-user probe event(s).",
    )

    # 3. Kernel OOM / page allocation failure / Call Trace storm
    oom_candidates = _match_regex(events, RE_LX_OOM)
    kern_fired = "rule_linux_kernel_fault_burst" in fired_set
    oom_hits = oom_candidates if (oom_candidates and (kern_fired or len(oom_candidates) >= 2 or any("call trace" in e.original_message.lower() for e in oom_candidates))) else []
    m_oom = _make_match(
        rule_id="LINUX_KERNEL_OOM_STORM",
        rule_name="Linux kernel OOM / memory exhaustion fault",
        category="linux_kernel_oom",
        severity_weight=0.84,
        hits=oom_hits,
        rationale=f"Matched {len(oom_hits)} kernel OOM kill / page allocation / Call Trace event(s).",
    )

    # 4. Hardware parity corruption or abnormal service exit
    hw_hits = _match_regex(events, RE_LX_HW_SVC)
    m_hw = _make_match(
        rule_id="LINUX_HARDWARE_OR_SERVICE_FAULT",
        rule_name="Linux hardware fault or abnormal service exit",
        category="linux_hardware_or_service_fault",
        severity_weight=0.88,
        hits=hw_hits,
        rationale=f"Matched {len(hw_hits)} hardware corruption / abnormal daemon exit event(s).",
    )

    return [m_exp, m_auth, m_oom, m_hw]


def evaluate_domain_rules(dataset_name: str, incident: CorrelatedIncident) -> list[RuleMatch]:
    """Dispatch investigation rules strictly for the target dataset."""
    if dataset_name == "hdfs":
        return evaluate_hdfs_rules(incident)
    if dataset_name == "openstack":
        return evaluate_openstack_rules(incident)
    if dataset_name == "apache":
        return evaluate_apache_rules(incident)
    if dataset_name == "linux":
        return evaluate_linux_rules(incident)
    raise ValueError(f"Unsupported dataset '{dataset_name}'.")
