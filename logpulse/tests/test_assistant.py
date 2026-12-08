"""Tests for the standalone LogPulse AI Assistant (fake LLM client, no Ollama needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pytest

from logpulse.assistant import (
    ASSISTANT_SYSTEM_PROMPT,
    MAX_HISTORY_MESSAGES,
    build_assistant_context,
    build_messages,
    grounding_warning,
    stream_answer,
    suggested_questions,
)
from logpulse.rca import RCAEngine


class FakeStreamClient:
    model = "fake"

    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces
        self.messages: list[dict[str, str]] = []

    def iter_chat(self, messages: list[dict[str, str]]):
        self.messages = messages
        yield from self.pieces


@pytest.fixture(scope="module")
def processed_report() -> dict:
    return RCAEngine().analyze_processed(dataset_name="hdfs", split="test", limit=30).to_dict()


@pytest.fixture(scope="module")
def live_report() -> dict:
    lines = (PROJECT_ROOT / "samples" / "hdfs_demo.log").read_text(encoding="utf-8").splitlines()
    return RCAEngine().analyze_raw_lines(lines, dataset_name="hdfs").to_dict()


def test_suggested_questions_include_dataset_specific_one() -> None:
    for ds in ("hdfs", "openstack", "apache", "linux"):
        qs = suggested_questions(ds)
        assert len(qs) == 7 and len(set(qs)) == 7
    assert any("brute-force" in q for q in suggested_questions("linux"))


def test_context_is_compact_and_grounded(processed_report: dict, live_report: dict) -> None:
    ctx = build_assistant_context(processed_report, detection_threshold=0.683, user_logs_report=live_report)
    assert ctx["dataset"] == "hdfs"
    assert len(ctx["top_incidents"]) <= 8
    assert ctx["user_supplied_logs"]["incidents_found"] == live_report["total_incidents"]
    real_ids = {r["incident_id"] for r in processed_report["incidents"]}
    assert {i["incident_id"] for i in ctx["top_incidents"]} <= real_ids
    assert len(json.dumps(ctx, default=str)) < 16000  # small enough for CPU-only local models


def test_messages_carry_context_history_and_question(live_report: dict) -> None:
    ctx = build_assistant_context(live_report)
    history = []
    for i in range(10):
        history.append({"role": "user", "content": f"q{i}"})
        history.append({"role": "assistant", "content": f"a{i}", "warning": None})
    msgs = build_messages(ctx, history, "What happened?")
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith(ASSISTANT_SYSTEM_PROMPT)
    assert live_report["incidents"][0]["incident_id"] in msgs[0]["content"]
    assert msgs[-1] == {"role": "user", "content": "What happened?"}
    assert len(msgs) == 1 + MAX_HISTORY_MESSAGES + 1
    assert all(set(m) == {"role", "content"} for m in msgs)


def test_stream_answer_yields_model_pieces(live_report: dict) -> None:
    ctx = build_assistant_context(live_report)
    client = FakeStreamClient(["The ", "root ", "cause..."])
    assert "".join(stream_answer(ctx, [], "Why?", client=client)) == "The root cause..."
    assert client.messages[-1]["content"] == "Why?"


def test_grounding_warning(live_report: dict) -> None:
    ctx = build_assistant_context(live_report)
    real_block = live_report["incidents"][0]["incident"]["block_ids"][0]
    assert grounding_warning(f"Block {real_block} failed.", ctx) is None
    warn = grounding_warning("Block blk_42 on 10.9.9.9 failed.", ctx)
    assert warn and "blk_42" in warn and "10.9.9.9" in warn
