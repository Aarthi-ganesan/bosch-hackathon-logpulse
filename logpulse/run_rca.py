"""CLI entry point for LogPulse Root Cause Analysis (RCA) engine across all datasets.

Usage:
  python run_rca.py --dataset hdfs --mode live --file samples\\hdfs_demo.log
  python run_rca.py --dataset openstack --mode live --file samples\\openstack_demo.log
  python run_rca.py --dataset apache --mode processed --split val --limit 25
  python run_rca.py --dataset linux --mode live --file samples\\linux_demo.log --output linux_rca.html
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from logpulse.rca import OllamaClient, RCAEngine, export_rca_report, investigate_report_with_llm


def render_rca_text(report_dict: dict[str, Any], top_k: int = 10) -> None:
    w = 90
    print()
    print("=" * w)
    print(f"  LOGPULSE ROOT CAUSE ANALYSIS REPORT  |  Dataset: {report_dict['dataset_name'].upper()}")
    print("=" * w)
    print(f"  Source Mode          : {report_dict['source_mode']}")
    print(f"  Anomalous Units      : {report_dict['total_anomalous_blocks']}")
    print(f"  Correlated Incidents : {report_dict['total_incidents']}")
    print(f"  Unknown/Insufficient : {report_dict['unknown_or_insufficient_count']}")
    print("=" * w)

    prev_summary = report_dict.get("prevention_summary", [])
    if prev_summary:
        print()
        print("  CONSOLIDATED PREVENTION & MITIGATION PLAN")
        print("  " + "-" * (w - 2))
        for pm in prev_summary:
            print(
                f"  [{pm['priority'].upper():<10}] {pm['title']} "
                f"({pm['affected_incidents_count']} inc / {pm['affected_blocks_count']} blk)"
            )
            print(f"    Target : {pm['target_component']}")
            print(f"    Action : {pm['action']}")
            print(f"    Verify : {pm['verification']}")

    incidents = report_dict.get("incidents", [])
    if not incidents:
        print("\n  No anomalous blocks or incidents detected.\n")
        return

    for idx, inc_res in enumerate(incidents[:top_k], 1):
        inc = inc_res["incident"]
        print()
        print(f"  [{idx}/{min(len(incidents), top_k)}] {inc_res['incident_id']}  |  Risk: {inc['risk_level'].upper()}  |  Confidence: {inc_res['confidence_level'].upper()} ({inc_res['confidence_score']:.2f})")
        print("  " + "-" * (w - 2))
        print(f"  Primary Root Cause : {inc_res['primary_root_cause']}")
        print(f"  Units / Entities   : {', '.join(inc['block_ids'])}")
        print(f"  Time Span          : {inc['start_ts']} -> {inc['end_ts']} (duration={inc['duration_seconds']}s)")
        print(f"  Components         : {', '.join(inc['components']) or 'N/A'}")
        if inc["shared_datanodes"]:
            print(f"  Endpoints / IPs    : {', '.join(inc['shared_datanodes'])}")
        print(f"  Event Sequence     : {inc['sequence_summary']}")
        print(f"  Correlation        : {'; '.join(inc['correlation_reasons'])}")

        if inc_res["rule_matches"]:
            print("  Matched Rules      :")
            for rm in inc_res["rule_matches"]:
                print(f"    * {rm['rule_name']} [{rm['rule_id']}] ({len(rm['matched_log_ids'])} event(s))")

        print("  Ranked Root Cause Candidates:")
        for c in inc_res["candidates"]:
            print(
                f"    #{c['rank']} [{c['confidence_level'].upper():<12} | score={c['evidence_score']:.2f}] {c['title']}"
            )
            print(f"       Reason: {c['explanation']}")

        print(f"  Preserved Original Evidence ({len(inc['evidence_items'])} event(s)):")
        for ev in inc["evidence_items"][:8]:
            tid_s = "UNSEEN" if ev["template_id"] == -1 else f"T{ev['template_id']}"
            print(
                f"    - [{ev['log_id']}] {ev['timestamp']} | {ev['severity'] or '?'} | "
                f"{ev['component'] or '?'} | [{tid_s}] {ev['raw_line']}"
            )
        if inc["surrounding_events"]:
            print(f"  Surrounding Context Events ({len(inc['surrounding_events'])}):")
            for se in inc["surrounding_events"][:4]:
                off = f"{se['offset_seconds']:+.1f}s" if se["offset_seconds"] is not None else "nearby"
                print(f"    - ({se['relation']}, {off}) [{se['log_id']}] {se['raw_line']}")
        if inc_res.get("prevention_measures"):
            print("  Recommended Prevention Measures:")
            for pm in inc_res["prevention_measures"]:
                print(f"    * [{pm['priority'].upper()}] {pm['title']}: {pm['action']}")
    print()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Run the LogPulse Root Cause Analysis engine.")
    ap.add_argument(
        "--dataset",
        default="hdfs",
        choices=["hdfs", "openstack", "apache", "linux"],
        help="Target dataset (default: hdfs).",
    )
    ap.add_argument("--mode", default="live", choices=["live", "processed"], help="Analyze raw logs or processed artifacts.")
    ap.add_argument("--file", type=Path, help="Raw log file (for --mode live).")
    ap.add_argument("--text", type=str, help="Inline log lines (for --mode live).")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"], help="Split filter for --mode processed.")
    ap.add_argument("--block", action="append", dest="blocks", help="Specific unit/entity ID(s) to investigate.")
    ap.add_argument("--limit", type=int, default=20, help="Max anomalous units to analyze in --mode processed.")
    ap.add_argument("--top-k", type=int, default=10, help="Max incidents to display in text output.")
    ap.add_argument("--output", type=Path, help="Optional file path to export report (.md, .html, .json).")
    ap.add_argument("--format", choices=["md", "html", "json"], help="Override export format when --output is set.")
    ap.add_argument("--json", action="store_true", help="Emit full RCA JSON output.")
    ap.add_argument("--llm", action="store_true", help="Write AI investigation reports with a local Ollama model (falls back to rule-based text if Ollama is unavailable).")
    ap.add_argument("--llm-model", default=None, help="Ollama model name (default: $LOGPULSE_OLLAMA_MODEL or qwen3:8b).")
    ap.add_argument("--llm-top-k", type=int, default=3, help="Number of incidents to send to the LLM (default: 3).")
    ap.add_argument("--llm-output", type=Path, help="Optional Markdown file to save the AI investigation reports.")
    args = ap.parse_args()

    engine = RCAEngine()
    if args.mode == "live":
        if args.file:
            lines = args.file.read_text(encoding="utf-8", errors="replace").splitlines()
        elif args.text:
            lines = args.text.replace("\\n", "\n").splitlines()
        elif not sys.stdin.isatty():
            lines = sys.stdin.read().splitlines()
        else:
            ap.error("--mode live requires --file, --text, or stdin.")
            return
        report = engine.analyze_raw_lines(lines, dataset_name=args.dataset, target_block_ids=args.blocks)
    else:
        report = engine.analyze_processed(
            dataset_name=args.dataset,
            split=args.split,
            block_ids=args.blocks,
            limit=args.limit,
        )

    out = report.to_dict()
    if args.output:
        saved = export_rca_report(out, args.output, fmt=args.format)
        print(f"Saved RCA & Prevention report -> {saved}")
    if args.json:
        print(json.dumps(out, indent=2, default=str))
    elif not args.output and not args.llm:
        render_rca_text(out, top_k=args.top_k)

    if args.llm:
        run_llm_investigation(out, args)


def run_llm_investigation(report_dict: dict[str, Any], args: argparse.Namespace) -> None:
    client = OllamaClient(model=args.llm_model)
    n = min(args.llm_top_k, len(report_dict.get("incidents", [])))
    if n == 0:
        print("\nNo incidents to investigate with the LLM.")
        return
    print(f"\nGenerating {n} AI investigation report(s) with Ollama model '{client.model}' (this can take a minute)...")
    results = investigate_report_with_llm(report_dict, client=client, top_k=n)
    parts: list[str] = [f"# LogPulse AI Incident Investigations ({report_dict['dataset_name'].upper()})\n"]
    for r in results:
        parts.append(f"## {r.incident_id}  _(source: {r.source})_\n")
        if r.fallback_reason:
            parts.append(f"> LLM unavailable, rule-based report shown. Reason: {r.fallback_reason}\n")
        parts.append(r.report_markdown + "\n")
    text = "\n".join(parts)
    if args.llm_output:
        args.llm_output.write_text(text, encoding="utf-8")
        print(f"Saved AI investigation report(s) -> {args.llm_output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
