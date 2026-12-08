"""Structured data models for LogPulse Root Cause Analysis (RCA)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


def _iso(ts: datetime | None) -> str | None:
    return ts.isoformat() if isinstance(ts, datetime) else (str(ts) if ts is not None else None)


@dataclass(slots=True)
class EvidenceItem:
    """Single preserved log event associated with an anomalous block."""

    log_id: str
    block_id: str
    timestamp: datetime | None
    ts_raw: str | None
    severity: str | None
    component: str | None
    template_id: int
    event_template: str
    original_message: str
    raw_line: str
    line_no: int | None = None
    source_file: str | None = None
    block_ids_all: list[str] = field(default_factory=list)
    datanode_endpoints: list[str] = field(default_factory=list)
    exceptions: list[str] = field(default_factory=list)
    event_stage: str = "OTHER"
    anomaly_id: str | None = None
    detector_name: str | None = None
    detector_reason: str | None = None
    is_anomalous_event: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = _iso(self.timestamp)
        return d


@dataclass(slots=True)
class SurroundingEvent:
    """Contextual log event occurring near an anomalous block's events."""

    log_id: str
    timestamp: datetime | None
    severity: str | None
    component: str | None
    block_id: str | None
    template_id: int
    event_template: str
    original_message: str
    raw_line: str
    relation: str  # "before" | "after" | "concurrent"
    offset_seconds: float | None = None
    offset_lines: int | None = None
    anchor_block_id: str | None = None
    source: str = "log_stream"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = _iso(self.timestamp)
        return d


@dataclass(slots=True)
class BlockContext:
    """All extracted evidence and detector metadata for a single anomalous block."""

    block_id: str
    unit_id: str
    anomaly_id: str | None
    anomaly_score: float
    risk_level: str
    anomaly_category: str
    rule_override: bool
    fired_detectors: list[str]
    split: str
    first_ts: datetime | None
    last_ts: datetime | None
    components: list[str]
    datanode_endpoints: list[str]
    events: list[EvidenceItem]
    surrounding_events: list[SurroundingEvent] = field(default_factory=list)
    surrounding_status: str = "unavailable"
    detector_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "unit_id": self.unit_id,
            "anomaly_id": self.anomaly_id,
            "anomaly_score": round(self.anomaly_score, 4),
            "risk_level": self.risk_level,
            "anomaly_category": self.anomaly_category,
            "rule_override": self.rule_override,
            "fired_detectors": list(self.fired_detectors),
            "split": self.split,
            "first_ts": _iso(self.first_ts),
            "last_ts": _iso(self.last_ts),
            "components": list(self.components),
            "datanode_endpoints": list(self.datanode_endpoints),
            "events": [e.to_dict() for e in self.events],
            "surrounding_events": [s.to_dict() for s in self.surrounding_events],
            "surrounding_status": self.surrounding_status,
            "detector_metrics": dict(self.detector_metrics),
        }


@dataclass(slots=True)
class EventOrderStep:
    """Chronological event step recorded during sequence analysis."""

    seq_index: int
    timestamp: datetime | None
    line_no: int | None
    block_id: str
    component: str | None
    severity: str | None
    stage: str
    template_id: int
    summary: str
    log_id: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = _iso(self.timestamp)
        return d


@dataclass(slots=True)
class CorrelatedIncident:
    """Group of related anomalous block events correlated into one incident."""

    incident_id: str
    block_ids: list[str]
    anomaly_ids: list[str]
    start_ts: datetime | None
    end_ts: datetime | None
    duration_seconds: float | None
    max_anomaly_score: float
    risk_level: str
    components: list[str]
    component_interactions: list[str]
    shared_datanodes: list[str]
    correlation_reasons: list[str]
    ordered_timeline: list[EventOrderStep]
    sequence_summary: str
    evidence_items: list[EvidenceItem]
    surrounding_events: list[SurroundingEvent]
    fired_detectors: list[str]
    block_contexts: list[BlockContext] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "block_ids": list(self.block_ids),
            "anomaly_ids": list(self.anomaly_ids),
            "start_ts": _iso(self.start_ts),
            "end_ts": _iso(self.end_ts),
            "duration_seconds": self.duration_seconds,
            "max_anomaly_score": round(self.max_anomaly_score, 4),
            "risk_level": self.risk_level,
            "components": list(self.components),
            "component_interactions": list(self.component_interactions),
            "shared_datanodes": list(self.shared_datanodes),
            "correlation_reasons": list(self.correlation_reasons),
            "ordered_timeline": [t.to_dict() for t in self.ordered_timeline],
            "sequence_summary": self.sequence_summary,
            "evidence_items": [e.to_dict() for e in self.evidence_items],
            "surrounding_events": [s.to_dict() for s in self.surrounding_events],
            "fired_detectors": list(self.fired_detectors),
        }


@dataclass(slots=True)
class RuleMatch:
    """Result of evaluating a single HDFS investigation rule against an incident."""

    rule_id: str
    rule_name: str
    category: str
    severity_weight: float
    matched: bool
    matched_log_ids: list[str] = field(default_factory=list)
    matched_messages: list[str] = field(default_factory=list)
    matched_components: list[str] = field(default_factory=list)
    matched_datanodes: list[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RootCauseCandidate:
    """Ranked root cause hypothesis with supporting evidence and confidence."""

    rank: int
    candidate_id: str
    title: str
    category: str
    evidence_score: float
    confidence_level: str  # "high" | "medium" | "low" | "insufficient"
    confidence_score: float
    explanation: str
    matched_rules: list[str]
    supporting_log_ids: list[str]
    supporting_messages: list[str]
    affected_components: list[str]
    affected_datanodes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "evidence_score": round(self.evidence_score, 4),
            "confidence_score": round(self.confidence_score, 4),
        }


@dataclass(slots=True)
class PreventionMeasure:
    """Actionable prevention or remediation measure tied to RCA findings."""

    measure_id: str
    title: str
    priority: str  # "immediate" | "short_term" | "long_term"
    category: str
    target_component: str
    action: str
    verification: str
    linked_root_causes: list[str] = field(default_factory=list)
    linked_rules: list[str] = field(default_factory=list)
    affected_blocks_count: int = 0
    affected_incidents_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class IncidentRCAResult:
    """Complete RCA investigation output for a single correlated incident."""

    incident: CorrelatedIncident
    suspicious_patterns: list[str]
    rule_matches: list[RuleMatch]
    candidates: list[RootCauseCandidate]
    primary_root_cause: str
    primary_category: str
    confidence_level: str
    confidence_score: float
    investigation_summary: str
    prevention_measures: list[PreventionMeasure] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident.incident_id,
            "primary_root_cause": self.primary_root_cause,
            "primary_category": self.primary_category,
            "confidence_level": self.confidence_level,
            "confidence_score": round(self.confidence_score, 4),
            "investigation_summary": self.investigation_summary,
            "suspicious_patterns": list(self.suspicious_patterns),
            "rule_matches": [r.to_dict() for r in self.rule_matches if r.matched],
            "candidates": [c.to_dict() for c in self.candidates],
            "prevention_measures": [p.to_dict() for p in self.prevention_measures],
            "incident": self.incident.to_dict(),
        }


@dataclass(slots=True)
class RCAReport:
    """Top-level RCA report across all analyzed anomalous blocks/incidents."""

    dataset_name: str
    source_mode: str  # "raw_logs" | "processed_artifacts" | "processed_with_structured_logs"
    total_anomalous_blocks: int
    total_incidents: int
    unknown_or_insufficient_count: int
    results: list[IncidentRCAResult]
    prevention_summary: list[PreventionMeasure] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "source_mode": self.source_mode,
            "total_anomalous_blocks": self.total_anomalous_blocks,
            "total_incidents": self.total_incidents,
            "unknown_or_insufficient_count": self.unknown_or_insufficient_count,
            "metadata": dict(self.metadata),
            "prevention_summary": [p.to_dict() for p in self.prevention_summary],
            "incidents": [r.to_dict() for r in self.results],
        }
