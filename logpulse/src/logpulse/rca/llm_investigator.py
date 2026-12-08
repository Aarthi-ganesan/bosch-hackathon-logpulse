"""Local-LLM (Ollama) incident investigator layered on top of the rule-based RCA engine.

The deterministic RCA engine stays the source of truth: it extracts evidence,
correlates incidents, matches investigation rules and scores confidence. This
module hands one incident's verified evidence to a locally running Ollama model,
which writes a structured, human-readable investigation report.

Design choices:
  * Local only: talks to Ollama over HTTP using the standard library (no API key,
    no new dependency, no log data leaves the machine).
  * Always available: if Ollama is not running or the model is missing, a
    rule-based report with the same sections is produced instead.
  * Grounding check: block IDs and IP addresses cited by the LLM that do not
    appear in the supplied evidence are flagged as unverified.

Environment overrides:
  OLLAMA_HOST            default http://localhost:11434
  LOGPULSE_OLLAMA_MODEL  default qwen3:8b
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Protocol

from logpulse.common.io import PROCESSED_DIR

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:8b"

MAX_EVIDENCE_ITEMS = 25
MAX_SURROUNDING_EVENTS = 10
MAX_TIMELINE_STEPS = 30
MAX_LINE_CHARS = 300

SYSTEM_PROMPT = """\
# ROLE
You are LogPulse AI Investigator, an expert in distributed-system monitoring, log
anomaly interpretation, incident correlation, Root Cause Analysis (RCA), and
corrective/preventive recommendations for HDFS, OpenStack, Apache, and Linux logs.

You are NOT the anomaly detector. LogPulse detects anomalies with a hybrid detector
ensemble (statistical, machine-learning, pattern-mining, and rule detectors) fused
into one calibrated anomaly score per log unit. A deterministic RCA engine has then
extracted the original log evidence, correlated related anomalies into one incident,
matched explicit investigation rules, and ranked root-cause candidates with an
evidence-based confidence level. You receive that output as JSON.

# OBJECTIVE
Turn the supplied incident JSON into a clear, evidence-backed investigation that
helps engineers understand what happened, why it may have happened, what to do
next, and how to prevent recurrence.

# INVESTIGATION RULES
- Use ONLY the supplied JSON. Never invent log messages, timestamps, block IDs,
  hosts, IP addresses, services, counts, or failures.
- When you cite evidence, quote the log_id and the original message text.
- Not every WARN/ERROR line is an anomaly; an anomaly score is not proof of a cause.
- Clearly separate observed facts (from logs) from inferred explanations.
- Use preceding and subsequent (surrounding) events when reconstructing the sequence.
- Treat the RCA engine's ranked candidates and matched rules as the primary evidence
  summary. You may explain, question, or downgrade them, but never claim higher
  confidence than the evidence supports and never claim a cause is confirmed
  without supporting log lines.
- If the engine reports "Unknown / Insufficient Evidence", say the root cause is
  unknown and describe what evidence would be needed.
- Present alternative explanations when several causes are plausible.
- Do not invent the number of affected nodes, users, or services.
- Never recommend destructive operations (deleting data, formatting disks,
  force-decommissioning nodes) without an explicit warning that human approval is
  required.

# CONFIDENCE LEVELS
HIGH: multiple independent pieces of evidence strongly support one explanation.
MEDIUM: plausible explanation, confirmation missing.
LOW: limited or ambiguous evidence.
INSUFFICIENT: no defensible root cause.
Confidence is a qualitative, evidence-based assessment, not a calibrated probability.

# OUTPUT FORMAT
Return Markdown with exactly these sections, in this order:

### Incident Summary
### Detection Information
(Anomaly ID(s), Detection model, Anomaly score, Detection threshold, Affected unit/block IDs)
### Event Timeline
### Evidence Analysis
### Likely Root Cause
(include: what happened, affected component, events before the failure, events
indicating the failure, why it is plausible, what additional evidence would confirm it)
### Alternative Root Causes
### Impact Assessment
### Immediate Corrective Actions
### Preventive Recommendations
### Confidence Assessment
(- Level: ... - Reason: ...)
### Investigation Status
(exactly one of: Root cause identified / Probable root cause identified /
Further investigation required / Insufficient evidence)

# STYLE
Technically accurate, concise, evidence-driven. Explain technical terms briefly.
Write for system administrators, developers, and infrastructure engineers.
"""

STATUS_BY_CONFIDENCE = {
    "high": "Root cause identified",
    "medium": "Probable root cause identified",
    "low": "Further investigation required",
    "insufficient": "Insufficient evidence",
}

DETECTION_MODEL_DESC = (
    "LogPulse hybrid detector ensemble (statistical + ML + pattern + rule detectors, fused score)"
)

RE_BLOCK_ID = re.compile(r"blk_-?\d+")
RE_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


# --------------------------------------------------------------------------- client


class ChatClient(Protocol):
    model: str

    def is_available(self) -> tuple[bool, str]: ...

    def chat(self, system: str, user: str) -> str: ...

    def iter_chat(self, messages: list[dict[str, str]]) -> Iterator[str]: ...


class OllamaClient:
    """Minimal Ollama /api/chat client using only the standard library."""

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout_seconds: float = 180.0,
        temperature: float = 0.1,
        num_ctx: int = 8192,
        max_output_tokens: int = 1200,
    ) -> None:
        self.max_output_tokens = max_output_tokens
        self.model = model or os.environ.get("LOGPULSE_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        self.host = (host or os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.num_ctx = num_ctx

    def _request(self, path: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            self.host + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def list_models(self) -> list[str]:
        tags = self._request("/api/tags", None, timeout=3.0)
        return [m.get("name", "") for m in tags.get("models", [])]

    def is_available(self) -> tuple[bool, str]:
        try:
            names = self.list_models()
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return False, f"Ollama is not reachable at {self.host} ({exc})."
        wanted = self.model if ":" in self.model else self.model + ":latest"
        if self.model not in names and wanted not in names:
            avail = ", ".join(names) or "none"
            return False, f"Model '{self.model}' is not pulled (available: {avail}). Run: ollama pull {self.model}"
        return True, "ok"

    def _open_stream(self, payload: dict[str, Any]) -> Any:
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=self.timeout_seconds)

    def iter_chat(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Yield reply text piece by piece; the timeout applies to each read, not the whole reply."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_output_tokens,
            },
        }
        try:
            resp = self._open_stream(payload)
        except urllib.error.HTTPError as exc:
            # Models without a thinking mode reject the "think" field on some Ollama versions.
            if exc.code != 400:
                raise
            payload.pop("think", None)
            resp = self._open_stream(payload)
        with resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise ValueError(str(chunk["error"]))
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if chunk.get("done"):
                    break

    def chat(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        content = "".join(self.iter_chat(messages))
        return RE_THINK.sub("", content).strip()


# --------------------------------------------------------------------------- payload


def load_operating_threshold(dataset_name: str, processed_root: Path = PROCESSED_DIR) -> float | None:
    """Read the dataset's calibrated operating threshold from its evaluation report."""
    path = Path(processed_root) / dataset_name / "evaluation_report.json"
    try:
        val = json.loads(path.read_text(encoding="utf-8")).get("operating_threshold")
        return float(val) if val is not None else None
    except (OSError, ValueError, TypeError):
        return None


def _clip(text: Any) -> str:
    s = "" if text is None else str(text)
    return s if len(s) <= MAX_LINE_CHARS else s[: MAX_LINE_CHARS - 3] + "..."


def build_incident_payload(
    inc_res: dict[str, Any],
    dataset_name: str,
    detection_threshold: float | None = None,
) -> dict[str, Any]:
    """Compact, LLM-sized view of one IncidentRCAResult.to_dict() (only real fields)."""
    inc = inc_res["incident"]
    return {
        "dataset": dataset_name,
        "incident_id": inc_res["incident_id"],
        "detection": {
            "anomaly_ids": inc.get("anomaly_ids", []),
            "detection_model": DETECTION_MODEL_DESC,
            "max_anomaly_score": inc.get("max_anomaly_score"),
            "detection_threshold": detection_threshold,
            "risk_level": inc.get("risk_level"),
            "affected_unit_ids": inc.get("block_ids", []),
            "fired_detectors": inc.get("fired_detectors", []),
        },
        "time_span": {
            "start": inc.get("start_ts"),
            "end": inc.get("end_ts"),
            "duration_seconds": inc.get("duration_seconds"),
        },
        "components": inc.get("components", []),
        "component_interactions": inc.get("component_interactions", []),
        "endpoints": inc.get("shared_datanodes", []),
        "correlation_reasons": inc.get("correlation_reasons", []),
        "sequence_summary": inc.get("sequence_summary"),
        "timeline": [
            {
                "seq": t.get("seq_index"),
                "timestamp": t.get("timestamp"),
                "unit": t.get("block_id"),
                "component": t.get("component"),
                "severity": t.get("severity"),
                "stage": t.get("stage"),
                "log_id": t.get("log_id"),
                "summary": _clip(t.get("summary")),
            }
            for t in inc.get("ordered_timeline", [])[:MAX_TIMELINE_STEPS]
        ],
        "evidence_logs": [
            {
                "log_id": e.get("log_id"),
                "timestamp": e.get("timestamp"),
                "severity": e.get("severity"),
                "component": e.get("component"),
                "unit": e.get("block_id"),
                "stage": e.get("event_stage"),
                "flagged_anomalous": e.get("is_anomalous_event"),
                "message": _clip(e.get("raw_line") or e.get("original_message")),
            }
            for e in inc.get("evidence_items", [])[:MAX_EVIDENCE_ITEMS]
        ],
        "surrounding_context": [
            {
                "relation": s.get("relation"),
                "offset_seconds": s.get("offset_seconds"),
                "log_id": s.get("log_id"),
                "message": _clip(s.get("raw_line") or s.get("original_message")),
            }
            for s in inc.get("surrounding_events", [])[:MAX_SURROUNDING_EVENTS]
        ],
        "rule_engine": {
            "matched_rules": [
                {
                    "rule_id": r.get("rule_id"),
                    "rule_name": r.get("rule_name"),
                    "category": r.get("category"),
                    "matched_log_ids": r.get("matched_log_ids", [])[:10],
                    "rationale": r.get("rationale"),
                }
                for r in inc_res.get("rule_matches", [])
            ],
            "suspicious_patterns": inc_res.get("suspicious_patterns", []),
            "ranked_candidates": [
                {
                    "rank": c.get("rank"),
                    "title": c.get("title"),
                    "category": c.get("category"),
                    "confidence_level": c.get("confidence_level"),
                    "evidence_score": c.get("evidence_score"),
                    "explanation": c.get("explanation"),
                    "supporting_log_ids": c.get("supporting_log_ids", [])[:10],
                }
                for c in inc_res.get("candidates", [])
            ],
            "primary_root_cause": inc_res.get("primary_root_cause"),
            "confidence_level": inc_res.get("confidence_level"),
            "investigation_summary": inc_res.get("investigation_summary"),
            "prevention_measures": [
                {
                    "priority": p.get("priority"),
                    "title": p.get("title"),
                    "target_component": p.get("target_component"),
                    "action": p.get("action"),
                    "verification": p.get("verification"),
                }
                for p in inc_res.get("prevention_measures", [])
            ],
        },
    }


def _short(text: Any, n: int) -> str:
    s = "" if text is None else str(text)
    return s if len(s) <= n else s[: n - 3] + "..."


def build_llm_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Slim the full payload for small local models (CPU prompt reading is slow).

    Drops sections that repeat other sections (the timeline repeats the evidence lines;
    suspicious patterns repeat the rule rationales) and shortens long explanations.
    """
    eng = payload["rule_engine"]
    evidence = sorted(payload["evidence_logs"], key=lambda e: str(e.get("timestamp") or ""))
    return {
        "dataset": payload["dataset"],
        "incident_id": payload["incident_id"],
        "detection": payload["detection"],
        "time_span": payload["time_span"],
        "components": payload["components"],
        "endpoints": payload["endpoints"],
        "correlation_reasons": payload["correlation_reasons"],
        "sequence_summary": payload["sequence_summary"],
        "evidence_logs_chronological": [
            {k: e[k] for k in ("log_id", "timestamp", "severity", "component", "stage", "message")}
            for e in evidence
        ],
        "surrounding_context": payload["surrounding_context"][:6],
        "matched_rules": [
            {"rule_id": r["rule_id"], "log_ids": r["matched_log_ids"][:5], "rationale": _short(r["rationale"], 200)}
            for r in eng["matched_rules"]
        ],
        "ranked_candidates": [
            {
                "rank": c["rank"],
                "title": c["title"],
                "confidence": c["confidence_level"],
                "score": c["evidence_score"],
                "explanation": _short(c["explanation"], 250),
            }
            for c in eng["ranked_candidates"][:4]
        ],
        "engine_confidence": eng["confidence_level"],
        "engine_prevention_measures": [
            {"priority": p["priority"], "title": p["title"], "action": _short(p["action"], 220)}
            for p in eng["prevention_measures"][:5]
        ],
    }


def build_user_message(payload: dict[str, Any]) -> str:
    return (
        "Investigate the following LogPulse incident. Use only this JSON as evidence "
        "and follow the required output format. Keep the whole report under about 600 words.\n\n```json\n"
        + json.dumps(build_llm_payload(payload), separators=(",", ":"), default=str)
        + "\n```"
    )


# --------------------------------------------------------------------------- grounding


def find_unverified_identifiers(report_text: str, payload: dict[str, Any]) -> list[str]:
    """Return block IDs / IPv4 addresses in the report that never appear in the evidence."""
    evidence_text = json.dumps(payload, default=str)
    known = set(RE_BLOCK_ID.findall(evidence_text)) | set(RE_IPV4.findall(evidence_text))
    cited = list(dict.fromkeys(RE_BLOCK_ID.findall(report_text) + RE_IPV4.findall(report_text)))
    return [x for x in cited if x not in known]


# --------------------------------------------------------------------------- fallback


def render_rule_based_report(payload: dict[str, Any]) -> str:
    """Deterministic report in the same section layout, used when no LLM is available."""
    det = payload["detection"]
    eng = payload["rule_engine"]
    span = payload["time_span"]
    conf = (eng.get("confidence_level") or "insufficient").lower()
    cands = eng.get("ranked_candidates", [])
    top = cands[0] if cands else None
    out: list[str] = []

    out.append("### Incident Summary")
    out.append(eng.get("investigation_summary") or "No summary available.")

    out.append("\n### Detection Information")
    out.append(f"- Anomaly ID(s): {', '.join(det.get('anomaly_ids') or []) or 'N/A'}")
    out.append(f"- Detection model: {det.get('detection_model')}")
    out.append(f"- Anomaly score: {det.get('max_anomaly_score')}")
    thr = det.get("detection_threshold")
    out.append(f"- Detection threshold: {thr if thr is not None else 'N/A'}")
    out.append(f"- Affected unit/block IDs: {', '.join(det.get('affected_unit_ids') or []) or 'N/A'}")

    out.append("\n### Event Timeline")
    out.append(f"Span: {span.get('start')} -> {span.get('end')} (duration {span.get('duration_seconds')}s)")
    for t in payload.get("timeline", [])[:15]:
        out.append(f"- {t.get('timestamp')} | {t.get('stage')} | {t.get('component') or '?'} | [{t.get('log_id')}] {t.get('summary')}")

    out.append("\n### Evidence Analysis")
    rules = eng.get("matched_rules", [])
    if rules:
        for r in rules:
            out.append(f"- **{r['rule_name']}** ({r['rule_id']}): {r.get('rationale')} Log IDs: {', '.join(r.get('matched_log_ids') or [])}")
    else:
        out.append("- No investigation rule matched the incident's log evidence.")
    for p in eng.get("suspicious_patterns", [])[:5]:
        out.append(f"- Suspicious pattern: {p}")

    out.append("\n### Likely Root Cause")
    if top and conf != "insufficient":
        out.append(f"**{top['title']}** ({top['confidence_level']}, score {top['evidence_score']}).")
        out.append(top.get("explanation") or "")
        out.append(
            f"To confirm: inspect logs from the affected components ({', '.join(payload.get('components') or []) or 'N/A'})"
            f" and endpoints ({', '.join(payload.get('endpoints') or []) or 'N/A'}) between {span.get('start')} and {span.get('end')}."
        )
    else:
        out.append("Root cause unknown: the evidence is insufficient for a defensible explanation.")

    out.append("\n### Alternative Root Causes")
    alts = cands[1:]
    out.extend([f"- {c['title']} ({c['confidence_level']}): {c.get('explanation')}" for c in alts] or ["- None identified from the available evidence."])

    out.append("\n### Impact Assessment")
    n_err = sum(1 for e in payload.get("evidence_logs", []) if (e.get("severity") or "").upper() in ("ERROR", "FATAL", "CRITICAL", "WARN", "WARNING"))
    out.append(
        f"- {len(det.get('affected_unit_ids') or [])} affected unit(s); components: {', '.join(payload.get('components') or []) or 'N/A'}; "
        f"{n_err} WARN/ERROR evidence line(s); risk level {det.get('risk_level')}."
    )

    measures = eng.get("prevention_measures", [])
    immediate = [p for p in measures if p.get("priority") == "immediate"] or measures[:2]
    longer = [p for p in measures if p not in immediate]
    out.append("\n### Immediate Corrective Actions")
    out.extend([f"- {p['title']}: {p['action']} (verify: {p['verification']})" for p in immediate] or ["- Review the evidence log lines listed above before taking action."])
    out.append("\n### Preventive Recommendations")
    out.extend([f"- [{p['priority']}] {p['title']}: {p['action']}" for p in longer] or ["- Keep monitoring the affected components for recurrence."])

    out.append("\n### Confidence Assessment")
    out.append(f"- Level: {conf.upper()}")
    reason = (
        f"{len(rules)} matched investigation rule(s) and {len(payload.get('evidence_logs', []))} preserved evidence line(s) from the rule-based RCA engine."
    )
    out.append(f"- Reason: {reason}")

    out.append("\n### Investigation Status")
    out.append(STATUS_BY_CONFIDENCE.get(conf, "Further investigation required"))
    return "\n".join(out)


# --------------------------------------------------------------------------- entry points


@dataclass(slots=True)
class LLMInvestigation:
    incident_id: str
    report_markdown: str
    source: str  # "ollama:<model>" | "rule_based_fallback"
    fallback_reason: str | None = None
    unverified_identifiers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def investigate_incident_with_llm(
    inc_res: dict[str, Any],
    dataset_name: str,
    client: ChatClient | None = None,
    detection_threshold: float | None = None,
    processed_root: Path = PROCESSED_DIR,
    check_availability: bool = True,
) -> LLMInvestigation:
    """Write an investigation report for one incident; falls back to rules if no LLM."""
    if detection_threshold is None:
        detection_threshold = load_operating_threshold(dataset_name, processed_root)
    payload = build_incident_payload(inc_res, dataset_name, detection_threshold)
    client = client or OllamaClient()

    reason: str | None = None
    if check_availability:
        ok, msg = client.is_available()
        if not ok:
            reason = msg
    if reason is None:
        try:
            text = client.chat(SYSTEM_PROMPT, build_user_message(payload))
            if text:
                unverified = find_unverified_identifiers(text, payload)
                if unverified:
                    text += (
                        "\n\n> **Grounding warning:** these identifiers do not appear in the supplied "
                        f"evidence and may be invented: {', '.join(unverified)}"
                    )
                return LLMInvestigation(
                    incident_id=payload["incident_id"],
                    report_markdown=text,
                    source=f"ollama:{client.model}",
                    unverified_identifiers=unverified,
                )
            reason = "The model returned an empty response."
        except (urllib.error.URLError, OSError, ValueError) as exc:
            reason = f"Ollama request failed ({exc})."

    return LLMInvestigation(
        incident_id=payload["incident_id"],
        report_markdown=render_rule_based_report(payload),
        source="rule_based_fallback",
        fallback_reason=reason,
    )


def investigate_report_with_llm(
    report_dict: dict[str, Any],
    client: ChatClient | None = None,
    top_k: int = 3,
    processed_root: Path = PROCESSED_DIR,
) -> list[LLMInvestigation]:
    """Investigate the first top_k incidents of an RCAReport.to_dict()."""
    ds = report_dict["dataset_name"]
    threshold = load_operating_threshold(ds, processed_root)
    client = client or OllamaClient()
    ok, msg = client.is_available()
    results: list[LLMInvestigation] = []
    for inc_res in report_dict.get("incidents", [])[:top_k]:
        if ok:
            results.append(
                investigate_incident_with_llm(
                    inc_res, ds, client=client, detection_threshold=threshold, check_availability=False
                )
            )
        else:
            payload = build_incident_payload(inc_res, ds, threshold)
            results.append(
                LLMInvestigation(
                    incident_id=payload["incident_id"],
                    report_markdown=render_rule_based_report(payload),
                    source="rule_based_fallback",
                    fallback_reason=msg,
                )
            )
    return results
