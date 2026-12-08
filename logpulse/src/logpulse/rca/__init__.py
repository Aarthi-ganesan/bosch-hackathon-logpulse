"""Root Cause Analysis (RCA) package for LogPulse (HDFS-focused, extensible)."""

from logpulse.rca.engine import (
    RCAEngine,
    investigate_hdfs_logs,
    investigate_hdfs_processed,
    investigate_logs,
    investigate_processed,
)
from logpulse.rca.llm_investigator import (
    LLMInvestigation,
    OllamaClient,
    investigate_incident_with_llm,
    investigate_report_with_llm,
)
from logpulse.rca.models import (
    CorrelatedIncident,
    EvidenceItem,
    IncidentRCAResult,
    PreventionMeasure,
    RCAReport,
    RootCauseCandidate,
    RuleMatch,
    SurroundingEvent,
)
from logpulse.rca.report_exporter import (
    export_rca_report,
    render_rca_html,
    render_rca_json,
    render_rca_markdown,
)

__all__ = [
    "CorrelatedIncident",
    "EvidenceItem",
    "IncidentRCAResult",
    "LLMInvestigation",
    "OllamaClient",
    "PreventionMeasure",
    "RCAEngine",
    "RCAReport",
    "RootCauseCandidate",
    "RuleMatch",
    "SurroundingEvent",
    "export_rca_report",
    "investigate_hdfs_logs",
    "investigate_hdfs_processed",
    "investigate_incident_with_llm",
    "investigate_logs",
    "investigate_processed",
    "investigate_report_with_llm",
    "render_rca_html",
    "render_rca_json",
    "render_rca_markdown",
]
