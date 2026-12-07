"""Tests for LogAnalysisAgent and Day 1 checkpoint/insights artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from logpulse.agent import LogAnalysisAgent

DATASETS = ["hdfs", "openstack", "apache", "linux"]


def test_day1_insights_artifacts_exist_and_complete() -> None:
    json_path = PROJECT_ROOT / "data" / "processed" / "day1_insights.json"
    md_path = PROJECT_ROOT / "DAY1_INSIGHTS_REPORT.md"
    assert json_path.exists(), "day1_insights.json missing"
    assert md_path.exists(), "DAY1_INSIGHTS_REPORT.md missing"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    for ds in DATASETS:
        assert ds in data["datasets"]
        entry = data["datasets"][ds]
        assert entry["exploration"]["total_logs"] > 0
        assert entry["exploration"]["parse_success_rate"] == 1.0
        assert "errors_and_exceptions" in entry["key_events"]
        assert "restarts_and_lifecycle" in entry["key_events"]
        assert "timeouts_and_interruptions" in entry["key_events"]
        assert len(entry["affected_services"]) >= 1
        assert len(entry["top_anomalies"]) >= 1
        for anom in entry["top_anomalies"]:
            assert len(anom["evidence_snippets"]) >= 1

    md_text = md_path.read_text(encoding="utf-8")
    assert "Day 1 Checkpoint" in md_text
    assert "HDFS" in md_text and "OPENSTACK" in md_text and "APACHE" in md_text and "LINUX" in md_text


def test_log_analysis_agent_methods() -> None:
    agent = LogAnalysisAgent()
    for ds in DATASETS:
        exp = agent.explore(ds)
        assert exp["dataset"] == ds
        assert exp["parse_success_rate"] == 1.0

        kev = agent.discover_key_events_and_metrics(ds)
        assert "log_volume_per_bucket" in kev["baseline_metrics"]

        top = agent.get_top_anomalies_and_affected_services(ds, top_k=3)
        assert top["total_flagged"] > 0
        assert len(top["top_anomalies"]) <= 3

    # Live scoring through agent
    sample = (PROJECT_ROOT / "samples" / "hdfs_demo.log").read_text(encoding="utf-8").splitlines()
    live = agent.detect_live("hdfs", sample)
    assert any(u["flagged"] for u in live["units"])
