"""Export RCA + Prevention Measures reports in Markdown, HTML, and JSON formats."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from logpulse.rca.models import RCAReport


def _as_report_dict(report: RCAReport | dict[str, Any]) -> dict[str, Any]:
    return report.to_dict() if isinstance(report, RCAReport) else dict(report)


def render_rca_markdown(report: RCAReport | dict[str, Any], max_incidents: int | None = None) -> str:
    """Render a complete RCA + Prevention Measures report in Markdown."""
    d = _as_report_dict(report)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    incidents = d.get("incidents", [])
    if max_incidents is not None and max_incidents > 0:
        incidents = incidents[:max_incidents]
    prev_summary = d.get("prevention_summary", [])

    lines: list[str] = [
        f"# LogPulse Root Cause Analysis & Prevention Report ({d['dataset_name'].upper()})",
        "",
        f"- **Generated (UTC):** `{now_utc}`",
        f"- **Source Mode:** `{d['source_mode']}`",
        f"- **Anomalous Units / Entities Analyzed:** `{d['total_anomalous_blocks']}`",
        f"- **Correlated Incidents:** `{d['total_incidents']}`",
        f"- **Unknown / Insufficient Evidence:** `{d['unknown_or_insufficient_count']}`",
        "",
        "---",
        "",
        "## 1. Consolidated Prevention & Mitigation Plan",
        "",
    ]

    if not prev_summary:
        lines.append("No prevention measures required (no anomalous incidents detected).")
    else:
        lines.extend([
            "| Priority | Measure | Target Component | Incidents | Blocks | Category |",
            "| :--- | :--- | :--- | ---: | ---: | :--- |",
        ])
        for pm in prev_summary:
            lines.append(
                f"| **{pm['priority'].upper()}** | {pm['title']} (`{pm['measure_id']}`) | "
                f"`{pm['target_component']}` | {pm['affected_incidents_count']} | "
                f"{pm['affected_blocks_count']} | `{pm['category']}` |"
            )
        lines.append("")
        for i, pm in enumerate(prev_summary, 1):
            lines.extend([
                f"### 1.{i} [{pm['priority'].upper()}] {pm['title']}",
                f"- **Target Component:** `{pm['target_component']}`",
                f"- **Action:** {pm['action']}",
                f"- **Verification:** {pm['verification']}",
                "",
            ])

    lines.extend([
        "---",
        "",
        "## 2. Incident Root Cause Investigations",
        "",
    ])

    if not incidents:
        lines.append("No anomalous incidents found for the selected inputs.")
        return "\n".join(lines)

    for idx, inc_res in enumerate(incidents, 1):
        inc = inc_res["incident"]
        lines.extend([
            f"### 2.{idx} {inc_res['incident_id']} — {inc_res['primary_root_cause']}",
            "",
            f"- **Confidence:** `{inc_res['confidence_level'].upper()}` (`{inc_res['confidence_score']:.2f}`) | **Risk:** `{inc['risk_level'].upper()}`",
            f"- **Unit / Entity ID(s):** `{', '.join(inc['block_ids'])}`",
            f"- **Time Span:** `{inc['start_ts']}` → `{inc['end_ts']}` (duration: `{inc['duration_seconds']}s`)",
            f"- **Components / Services:** `{', '.join(inc['components']) or 'N/A'}`",
            f"- **Endpoints / IPs:** `{', '.join(inc['shared_datanodes']) or 'N/A'}`",
            f"- **Event Sequence:** `{inc['sequence_summary']}`",
            f"- **Correlation:** {'; '.join(inc['correlation_reasons'])}",
            "",
            f"> {inc_res['investigation_summary']}",
            "",
        ])

        if inc_res.get("rule_matches"):
            lines.append("**Matched Domain Investigation Rules:**")
            for rm in inc_res["rule_matches"]:
                lines.append(f"- `{rm['rule_id']}` (**{rm['rule_name']}**): {rm['rationale']}")
            lines.append("")

        lines.extend([
            "**Ranked Root Cause Candidates:**",
            "",
            "| Rank | Candidate | Confidence | Score | Explanation |",
            "| ---: | :--- | :--- | ---: | :--- |",
        ])
        for c in inc_res.get("candidates", []):
            expl = str(c["explanation"]).replace("|", "\\|")
            lines.append(
                f"| #{c['rank']} | {c['title']} | {c['confidence_level'].upper()} | {c['evidence_score']:.2f} | {expl} |"
            )
        lines.append("")

        inc_prev = inc_res.get("prevention_measures", [])
        if inc_prev:
            lines.append("**Recommended Prevention Measures (Incident-Specific):**")
            for pm in inc_prev:
                lines.append(f"- **[{pm['priority'].upper()}] {pm['title']}:** {pm['action']} *(Verify: {pm['verification']})*")
            lines.append("")

        lines.append("**Preserved Original Log Evidence:**")
        lines.append("")
        lines.append("```text")
        for ev in inc.get("evidence_items", []):
            tid_s = "UNSEEN" if ev["template_id"] == -1 else f"T{ev['template_id']}"
            lines.append(
                f"[{ev['log_id']}] {ev['timestamp']} | {ev['severity'] or '?'} | "
                f"{ev['component'] or '?'} | [{tid_s}] {ev['raw_line']}"
            )
        lines.append("```")
        lines.append("")

        surr = inc.get("surrounding_events", [])
        if surr:
            lines.append("**Surrounding Log Events:**")
            lines.append("")
            lines.append("```text")
            for se in surr:
                off = f"{se['offset_seconds']:+.1f}s" if se["offset_seconds"] is not None else "nearby"
                lines.append(f"({se['relation']}, {off}) [{se['log_id']}] {se['raw_line']}")
            lines.append("```")
            lines.append("")

    return "\n".join(lines)


def render_rca_html(report: RCAReport | dict[str, Any], max_incidents: int | None = None) -> str:
    """Render a self-contained, printable HTML RCA + Prevention Measures report."""
    d = _as_report_dict(report)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    incidents = d.get("incidents", [])
    if max_incidents is not None and max_incidents > 0:
        incidents = incidents[:max_incidents]
    prev_summary = d.get("prevention_summary", [])
    esc = html.escape

    def _badge(val: str) -> str:
        low = val.lower()
        cls = "badge-muted"
        if low in ("immediate", "high", "critical"):
            cls = "badge-red"
        elif low in ("short_term", "medium"):
            cls = "badge-amber"
        elif low in ("long_term", "low"):
            cls = "badge-blue"
        return f'<span class="badge {cls}">{esc(val.upper())}</span>'

    prev_rows_html = []
    for pm in prev_summary:
        prev_rows_html.append(
            "<tr>"
            f"<td>{_badge(pm['priority'])}</td>"
            f"<td><strong>{esc(pm['title'])}</strong><br><code>{esc(pm['measure_id'])}</code></td>"
            f"<td><code>{esc(pm['target_component'])}</code></td>"
            f"<td>{pm['affected_incidents_count']} inc / {pm['affected_blocks_count']} blk</td>"
            f"<td>{esc(pm['action'])}<br><em>Verify: {esc(pm['verification'])}</em></td>"
            "</tr>"
        )

    inc_blocks_html = []
    for inc_res in incidents:
        inc = inc_res["incident"]
        cand_rows = "".join(
            "<tr>"
            f"<td>#{c['rank']}</td>"
            f"<td>{esc(c['title'])}</td>"
            f"<td>{_badge(c['confidence_level'])}</td>"
            f"<td>{c['evidence_score']:.2f}</td>"
            f"<td>{esc(c['explanation'])}</td>"
            "</tr>"
            for c in inc_res.get("candidates", [])
        )
        rules_html = "".join(
            f"<li><code>{esc(rm['rule_id'])}</code> — <strong>{esc(rm['rule_name'])}</strong>: {esc(rm['rationale'])}</li>"
            for rm in inc_res.get("rule_matches", [])
        )
        prev_inc_html = "".join(
            f"<li>{_badge(pm['priority'])} <strong>{esc(pm['title'])}:</strong> {esc(pm['action'])}</li>"
            for pm in inc_res.get("prevention_measures", [])
        )
        ev_lines = "\n".join(
            f"[{ev['log_id']}] {ev['timestamp']} | {ev['severity'] or '?'} | "
            f"{ev['component'] or '?'} | [{'UNSEEN' if ev['template_id'] == -1 else 'T' + str(ev['template_id'])}] {ev['raw_line']}"
            for ev in inc.get("evidence_items", [])
        )
        surr_lines = "\n".join(
            "({rel}, {off}) [{lid}] {raw}".format(
                rel=se["relation"],
                off=f"{se['offset_seconds']:+.1f}s" if se["offset_seconds"] is not None else "nearby",
                lid=se["log_id"],
                raw=se["raw_line"],
            )
            for se in inc.get("surrounding_events", [])
        )
        surr_section = (
            f"<h4>Surrounding Log Events</h4><pre>{esc(surr_lines)}</pre>"
            if surr_lines
            else ""
        )
        rules_section = f"<h4>Matched Domain Rules</h4><ul>{rules_html}</ul>" if rules_html else ""
        prev_section = f"<h4>Prevention Measures</h4><ul>{prev_inc_html}</ul>" if prev_inc_html else ""

        inc_blocks_html.append(
            f"""
            <div class="card">
              <div class="card-header">
                <h3>{esc(inc_res['incident_id'])} &mdash; {esc(inc_res['primary_root_cause'])}</h3>
                <div>{_badge(inc['risk_level'])} {_badge(inc_res['confidence_level'])}</div>
              </div>
              <p class="summary-box">{esc(inc_res['investigation_summary'])}</p>
              <div class="meta-grid">
                <div><strong>Units / Entities:</strong> <code>{esc(', '.join(inc['block_ids']))}</code></div>
                <div><strong>Time Span:</strong> <code>{esc(str(inc['start_ts']))}</code> &rarr; <code>{esc(str(inc['end_ts']))}</code> ({inc['duration_seconds']}s)</div>
                <div><strong>Components:</strong> <code>{esc(', '.join(inc['components']) or 'N/A')}</code></div>
                <div><strong>Endpoints / IPs:</strong> <code>{esc(', '.join(inc['shared_datanodes']) or 'N/A')}</code></div>
                <div><strong>Event Sequence:</strong> <code>{esc(inc['sequence_summary'])}</code></div>
              </div>
              {rules_section}
              <h4>Ranked Root Cause Candidates</h4>
              <table>
                <thead><tr><th>Rank</th><th>Candidate</th><th>Confidence</th><th>Score</th><th>Explanation</th></tr></thead>
                <tbody>{cand_rows}</tbody>
              </table>
              {prev_section}
              <h4>Preserved Original Log Evidence</h4>
              <pre>{esc(ev_lines)}</pre>
              {surr_section}
            </div>
            """
        )

    prev_table = (
        f"""
        <table>
          <thead><tr><th>Priority</th><th>Prevention Measure</th><th>Target Component</th><th>Scope</th><th>Action &amp; Verification</th></tr></thead>
          <tbody>{''.join(prev_rows_html)}</tbody>
        </table>
        """
        if prev_rows_html
        else "<p>No prevention measures required.</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>LogPulse RCA &amp; Prevention Report ({esc(d['dataset_name'].upper())})</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px; color: #1e293b; background: #f8fafc; }}
    h1 {{ margin-bottom: 4px; color: #0f172a; }}
    .subtitle {{ color: #475569; margin-bottom: 20px; font-size: 14px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }}
    .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }}
    .kpi .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
    .kpi .value {{ font-size: 22px; font-weight: 700; color: #0f172a; margin-top: 4px; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 18px; }}
    .card-header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; margin-bottom: 12px; }}
    .card-header h3 {{ margin: 0; font-size: 17px; }}
    .summary-box {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px 12px; border-radius: 4px; }}
    .meta-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px 16px; font-size: 13px; margin: 10px 0 14px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 10px 0 16px; font-size: 13px; background: #fff; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    pre {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; line-height: 1.45; }}
    code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
    .badge-red {{ background: #fee2e2; color: #991b1b; }}
    .badge-amber {{ background: #fef3c7; color: #92400e; }}
    .badge-blue {{ background: #dbeafe; color: #1e40af; }}
    .badge-muted {{ background: #e2e8f0; color: #334155; }}
    @media print {{ body {{ background: #fff; margin: 12px; }} .card {{ break-inside: avoid; }} }}
  </style>
</head>
<body>
  <h1>LogPulse Root Cause Analysis &amp; Prevention Report</h1>
  <div class="subtitle">Dataset: <strong>{esc(d['dataset_name'].upper())}</strong> | Source Mode: <code>{esc(d['source_mode'])}</code> | Generated: {esc(now_utc)}</div>
  <div class="kpi-grid">
    <div class="kpi"><div class="label">Anomalous Units</div><div class="value">{d['total_anomalous_blocks']}</div></div>
    <div class="kpi"><div class="label">Correlated Incidents</div><div class="value">{d['total_incidents']}</div></div>
    <div class="kpi"><div class="label">Unknown / Insufficient</div><div class="value">{d['unknown_or_insufficient_count']}</div></div>
    <div class="kpi"><div class="label">Prevention Measures</div><div class="value">{len(prev_summary)}</div></div>
  </div>
  <h2>Consolidated Prevention &amp; Mitigation Plan</h2>
  {prev_table}
  <h2>Incident Root Cause Investigations</h2>
  {''.join(inc_blocks_html) if inc_blocks_html else '<p>No anomalous incidents detected.</p>'}
</body>
</html>
"""


def render_rca_json(report: RCAReport | dict[str, Any]) -> str:
    """Serialize RCA + Prevention Measures report as formatted JSON."""
    return json.dumps(_as_report_dict(report), indent=2, default=str)


def export_rca_report(
    report: RCAReport | dict[str, Any],
    output_path: Path,
    fmt: str | None = None,
    max_incidents: int | None = None,
) -> Path:
    """Write an RCA + Prevention Measures report to disk in md, html, or json format."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    chosen = (fmt or out.suffix.lstrip(".") or "md").lower()
    if chosen in ("md", "markdown"):
        content = render_rca_markdown(report, max_incidents=max_incidents)
    elif chosen in ("html", "htm"):
        content = render_rca_html(report, max_incidents=max_incidents)
    elif chosen == "json":
        content = render_rca_json(report)
    else:
        raise ValueError(f"Unsupported report format '{chosen}'. Choose from md, html, json.")
    out.write_text(content, encoding="utf-8")
    return out
