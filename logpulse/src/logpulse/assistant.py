"""LogPulse AI Assistant: a local-LLM (Ollama) chat grounded in LogPulse findings.

A standalone question-and-answer feature. For the selected dataset it builds a
compact context from the RCA engine's findings (and, optionally, from log lines
the user pastes), then lets a local Ollama model answer suggested or free-form
questions using only that context.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

from logpulse.rca.llm_investigator import ChatClient, OllamaClient, find_unverified_identifiers

MAX_CONTEXT_INCIDENTS = 8
MAX_EVIDENCE_PER_INCIDENT = 3
MAX_HISTORY_MESSAGES = 6

ASSISTANT_SYSTEM_PROMPT = """\
You are LogPulse AI Assistant, an expert in distributed-system monitoring, log anomaly
interpretation, incident correlation, Root Cause Analysis (RCA), and corrective and
preventive recommendations for HDFS, OpenStack, Apache, and Linux logs.

LogPulse detects anomalies with a hybrid detector ensemble (statistical, machine-learning,
pattern-mining, and rule detectors fused into one calibrated anomaly score). A deterministic
RCA engine then correlated anomalies into incidents, matched explicit investigation rules,
ranked root-cause candidates, and assigned evidence-based confidence. Its findings are
supplied below as JSON CONTEXT.

Rules:
- Answer ONLY from the CONTEXT. If the answer is not in it, say so plainly and say what
  data would be needed. Never invent log lines, timestamps, block IDs, hosts, IPs, counts,
  services, or failures.
- Cite incident IDs and log_ids when you refer to evidence.
- Separate observed facts (from logs) from your inferences.
- An anomaly score is not proof of a cause; never claim more confidence than the CONTEXT's
  confidence level supports.
- Never recommend destructive actions (deleting data, formatting disks, decommissioning
  nodes) without warning that human approval is required.
- Be concise and clear: short paragraphs or bullet points, technical terms explained
  briefly. Aim for under 300 words unless the user asks for more detail.
"""

GENERAL_QUESTIONS = [
    "Summarize the most critical incidents in this dataset.",
    "What is the most likely root cause of the top incident, and what evidence supports it?",
    "Which components or services are affected most often?",
    "What immediate actions should an engineer take right now?",
    "How can we prevent these incidents from happening again?",
    "How confident is the analysis, and what evidence is missing?",
]

DATASET_QUESTIONS = {
    "hdfs": "Are there signs of DataNode storage, network, or replication problems?",
    "openstack": "Are VM spawns slow or failing, and why?",
    "apache": "Are the Apache worker errors caused by mod_jk or by client requests?",
    "linux": "Is there evidence of a security attack such as brute-force logins or an exploit?",
}


def suggested_questions(dataset_name: str) -> list[str]:
    extra = DATASET_QUESTIONS.get(dataset_name)
    return GENERAL_QUESTIONS[:5] + ([extra] if extra else []) + GENERAL_QUESTIONS[5:]


def _clip(text: Any, n: int) -> str:
    s = "" if text is None else str(text)
    return s if len(s) <= n else s[: n - 3] + "..."


def summarize_incident(inc_res: dict[str, Any]) -> dict[str, Any]:
    """Compact, real-fields-only summary of one IncidentRCAResult.to_dict()."""
    inc = inc_res["incident"]
    units = inc.get("block_ids", [])
    return {
        "incident_id": inc_res["incident_id"],
        "units": units[:3] + ([f"... +{len(units) - 3} more"] if len(units) > 3 else []),
        "start": inc.get("start_ts"),
        "end": inc.get("end_ts"),
        "risk_level": inc.get("risk_level"),
        "anomaly_score": inc.get("max_anomaly_score"),
        "primary_root_cause": inc_res.get("primary_root_cause"),
        "confidence": inc_res.get("confidence_level"),
        "components": inc.get("components", [])[:4],
        "endpoints": inc.get("shared_datanodes", [])[:4],
        "sequence": _clip(inc.get("sequence_summary"), 160),
        "matched_rules": [r.get("rule_id") for r in inc_res.get("rule_matches", [])],
        "other_candidates": [c.get("title") for c in inc_res.get("candidates", [])[1:3]],
        "key_evidence": [
            {"log_id": e.get("log_id"), "message": _clip(e.get("raw_line") or e.get("original_message"), 160)}
            for e in (
                [e for e in inc.get("evidence_items", []) if e.get("is_anomalous_event")]
                or inc.get("evidence_items", [])
            )[:MAX_EVIDENCE_PER_INCIDENT]
        ],
        "recommended_actions": [
            f"[{p.get('priority')}] {p.get('title')}" for p in inc_res.get("prevention_measures", [])[:3]
        ],
    }


def build_assistant_context(
    report_dict: dict[str, Any],
    detection_threshold: float | None = None,
    user_logs_report: dict[str, Any] | None = None,
    max_incidents: int = MAX_CONTEXT_INCIDENTS,
) -> dict[str, Any]:
    """Grounding context for the chat: dataset-level RCA summary + top incidents."""
    meta = report_dict.get("metadata", {})
    ctx: dict[str, Any] = {
        "dataset": report_dict.get("dataset_name"),
        "source": report_dict.get("source_mode"),
        "detection_threshold": detection_threshold,
        "anomalous_units_analyzed": report_dict.get("total_anomalous_blocks"),
        "incidents_found": report_dict.get("total_incidents"),
        "incidents_unknown_or_insufficient": report_dict.get("unknown_or_insufficient_count"),
        "root_cause_category_counts": meta.get("cause_category_counts", {}),
        "confidence_level_counts": meta.get("confidence_level_counts", {}),
        "top_incidents": [summarize_incident(r) for r in report_dict.get("incidents", [])[:max_incidents]],
        "consolidated_prevention_plan": [
            f"[{p.get('priority')}] {p.get('title')}: {_clip(p.get('action'), 160)}"
            for p in report_dict.get("prevention_summary", [])[:5]
        ],
    }
    if user_logs_report is not None:
        ctx["user_supplied_logs"] = {
            "incidents_found": user_logs_report.get("total_incidents"),
            "incidents": [summarize_incident(r) for r in user_logs_report.get("incidents", [])[:4]],
        }
    return ctx


def build_messages(
    context: dict[str, Any],
    history: list[dict[str, str]],
    question: str,
) -> list[dict[str, str]]:
    """System prompt + context, the recent chat history, then the new question."""
    system = (
        ASSISTANT_SYSTEM_PROMPT
        + "\nCONTEXT:\n```json\n"
        + json.dumps(context, separators=(",", ":"), default=str)
        + "\n```"
    )
    recent = [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if m.get("role") in ("user", "assistant")
    ][-MAX_HISTORY_MESSAGES:]
    return [{"role": "system", "content": system}, *recent, {"role": "user", "content": question}]


def stream_answer(
    context: dict[str, Any],
    history: list[dict[str, str]],
    question: str,
    client: ChatClient | None = None,
) -> Iterator[str]:
    """Stream the assistant's answer piece by piece from a local Ollama model."""
    client = client or OllamaClient()
    yield from client.iter_chat(build_messages(context, history, question))


def grounding_warning(answer: str, context: dict[str, Any]) -> str | None:
    """Warning text if the answer cites block IDs / IPs that are not in the context."""
    unverified = find_unverified_identifiers(answer, context)
    if not unverified:
        return None
    return (
        "These identifiers do not appear in the LogPulse findings and may be invented: "
        + ", ".join(unverified)
    )
