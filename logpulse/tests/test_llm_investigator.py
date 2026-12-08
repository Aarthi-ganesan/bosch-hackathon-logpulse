"""Tests for the local-LLM (Ollama) investigation layer, using fake clients (no Ollama needed)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pytest

from logpulse.rca import RCAEngine
from logpulse.rca.llm_investigator import (
    SYSTEM_PROMPT,
    OllamaClient,
    build_incident_payload,
    build_user_message,
    find_unverified_identifiers,
    investigate_incident_with_llm,
    investigate_report_with_llm,
)

SECTIONS = [
    "### Incident Summary",
    "### Detection Information",
    "### Event Timeline",
    "### Evidence Analysis",
    "### Likely Root Cause",
    "### Alternative Root Causes",
    "### Impact Assessment",
    "### Immediate Corrective Actions",
    "### Preventive Recommendations",
    "### Confidence Assessment",
    "### Investigation Status",
]


class FakeClient:
    model = "fake-model"

    def __init__(self, reply: str = "", available: bool = True) -> None:
        self.reply = reply
        self.available = available
        self.calls: list[tuple[str, str]] = []

    def is_available(self) -> tuple[bool, str]:
        return (True, "ok") if self.available else (False, "Ollama is not reachable (test).")

    def chat(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


@pytest.fixture(scope="module")
def hdfs_report() -> dict:
    lines = (PROJECT_ROOT / "samples" / "hdfs_demo.log").read_text(encoding="utf-8").splitlines()
    return RCAEngine().analyze_raw_lines(lines, dataset_name="hdfs").to_dict()


def test_system_prompt_describes_real_detectors_not_lstm() -> None:
    assert "LSTM" not in SYSTEM_PROMPT
    assert "hybrid detector ensemble" in " ".join(SYSTEM_PROMPT.split())
    for sec in SECTIONS:
        assert sec in SYSTEM_PROMPT


def test_payload_contains_only_real_evidence(hdfs_report: dict) -> None:
    inc_res = hdfs_report["incidents"][0]
    payload = build_incident_payload(inc_res, "hdfs", detection_threshold=0.683)
    assert payload["detection"]["detection_threshold"] == 0.683
    assert payload["detection"]["affected_unit_ids"] == inc_res["incident"]["block_ids"]
    log_ids = {e["log_id"] for e in inc_res["incident"]["evidence_items"]}
    assert {e["log_id"] for e in payload["evidence_logs"]} <= log_ids
    msg = build_user_message(payload)
    assert len(msg) < 15000  # kept small for CPU-only local models


def test_llm_report_is_used_when_model_answers(hdfs_report: dict) -> None:
    inc_res = hdfs_report["incidents"][0]
    block = inc_res["incident"]["block_ids"][0]
    reply = "\n".join(SECTIONS) + f"\nAffected: {block}"
    client = FakeClient(reply=reply)
    res = investigate_incident_with_llm(inc_res, "hdfs", client=client, detection_threshold=0.683)
    assert res.source == "ollama:fake-model"
    assert res.unverified_identifiers == []
    assert "Grounding warning" not in res.report_markdown
    assert client.calls and client.calls[0][0] == SYSTEM_PROMPT


def test_grounding_check_flags_invented_identifiers(hdfs_report: dict) -> None:
    inc_res = hdfs_report["incidents"][0]
    client = FakeClient(reply="Root cause on blk_123456789 at 192.168.99.99")
    res = investigate_incident_with_llm(inc_res, "hdfs", client=client)
    assert set(res.unverified_identifiers) == {"blk_123456789", "192.168.99.99"}
    assert "Grounding warning" in res.report_markdown

    payload = build_incident_payload(inc_res, "hdfs")
    real_block = inc_res["incident"]["block_ids"][0]
    assert find_unverified_identifiers(f"see {real_block}", payload) == []


def test_fallback_report_when_ollama_unavailable(hdfs_report: dict) -> None:
    inc_res = hdfs_report["incidents"][0]
    client = FakeClient(available=False)
    res = investigate_incident_with_llm(inc_res, "hdfs", client=client)
    assert res.source == "rule_based_fallback"
    assert "not reachable" in (res.fallback_reason or "")
    assert not client.calls
    for sec in SECTIONS:
        assert sec in res.report_markdown
    assert inc_res["primary_root_cause"].split(" (")[0] in res.report_markdown


def test_fallback_when_model_returns_empty(hdfs_report: dict) -> None:
    res = investigate_incident_with_llm(hdfs_report["incidents"][0], "hdfs", client=FakeClient(reply=""))
    assert res.source == "rule_based_fallback"
    assert res.fallback_reason == "The model returned an empty response."


def test_report_level_runs_top_k(hdfs_report: dict) -> None:
    results = investigate_report_with_llm(hdfs_report, client=FakeClient(available=False), top_k=1)
    assert len(results) == min(1, len(hdfs_report["incidents"]))


def test_unreachable_ollama_host_is_reported_not_raised() -> None:
    ok, msg = OllamaClient(host="http://127.0.0.1:9").is_available()
    assert ok is False
    assert "not reachable" in msg
