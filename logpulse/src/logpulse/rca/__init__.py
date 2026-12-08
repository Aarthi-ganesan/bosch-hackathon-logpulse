"""Root Cause Analysis (RCA) package for LogPulse (HDFS-focused, extensible)."""

from logpulse.rca.engine import (
    RCAEngine,
    investigate_hdfs_logs,
    investigate_hdfs_processed,
    investigate_logs,
    investigate_processed,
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
    "PreventionMeasure",
    "RCAEngine",
    "RCAReport",
    "RootCauseCandidate",
    "RuleMatch",
    "SurroundingEvent",
    "export_rca_report",
    "investigate_hdfs_logs",
    "investigate_hdfs_processed",
    "investigate_logs",
    "investigate_processed",
    "render_rca_html",
    "render_rca_json",
    "render_rca_markdown",
]
