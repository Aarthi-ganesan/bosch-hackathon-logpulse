"""CLI tool to score new raw log lines against LogPulse's frozen Day 1 models (read-only).

Usage:
  python score_input.py --dataset hdfs --file samples\\hdfs_demo.log
  python score_input.py --dataset linux --text "Jan 24 10:12:01 combo rpc.statd[1234]: gethostbyname error for ^X%8x%hn"
  Get-Content samples\\hdfs_demo.log | python score_input.py --dataset hdfs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from logpulse.inference.bundle import _floor_timestamp, score_raw_lines
from logpulse.rca import RCAEngine

DETECTOR_LABELS: dict[str, str] = {
    "stat_rolling_zscore_volume": "Log volume spike above normal baseline (Z-score)",
    "stat_iqr_volume": "Log volume outside normal IQR range",
    "stat_zscore_error_count": "Error count spike above normal baseline (Z-score)",
    "stat_zscore_unit_length": "Unusual number of log events in unit (Z-score)",
    "stat_iqr_duration": "Lifecycle duration outside normal IQR range",
    "stat_zscore_value_max": "Unusual numeric metric / size / latency (Z-score)",
    "stat_template_jsd": "Event pattern mix diverges from normal baseline (JSD)",
    "ml_iforest_counts": "Isolation Forest flagged unusual template-count vector",
    "ml_pca_recon": "PCA reconstruction flagged abnormal event structure",
    "pattern_unseen_template": "Unseen log template (never observed in training)",
    "pattern_rare_transitions": "Rare or abnormal event sequence transition",
    "pattern_rare_template_burst": "Burst of rare log templates",
    "rule_hdfs_exception_templates": "HDFS exception / interrupted / deletion error template",
    "rule_hdfs_replica_deviation": "HDFS replica count deviated from normal (3 replicas)",
    "rule_openstack_extreme_latency": "OpenStack extreme VM / request latency",
    "rule_openstack_lifecycle_or_error": "OpenStack incomplete VM lifecycle or error",
    "rule_apache_error_burst": "Apache error burst above p99 baseline",
    "rule_apache_worker_fault": "Apache worker / mod_jk fault storm",
    "rule_linux_auth_security": "Linux exploit signature or auth brute-force burst",
    "rule_linux_kernel_fault_burst": "Linux kernel / OOM fault burst",
}

CATEGORY_LABELS: dict[str, str] = {
    "security_pattern": "Security / Exploit Pattern",
    "unseen_pattern": "Unseen Event Pattern",
    "repeated_failure": "Repeated Failure / Exception",
    "abnormal_sequence": "Abnormal Event Sequence",
    "frequency_spike": "Frequency / Metric Spike",
    "other": "General Behavioral Anomaly",
}


class _Ansi:
    def __init__(self, enabled: bool) -> None:
        self.on = enabled

    def _c(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def bold(self, s: str) -> str:
        return self._c("1", s)

    def dim(self, s: str) -> str:
        return self._c("2", s)

    def red(self, s: str) -> str:
        return self._c("1;31", s)

    def green(self, s: str) -> str:
        return self._c("1;32", s)

    def yellow(self, s: str) -> str:
        return self._c("1;33", s)

    def cyan(self, s: str) -> str:
        return self._c("1;36", s)

    def magenta(self, s: str) -> str:
        return self._c("1;35", s)


def _enable_windows_ansi() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if not sys.stdout.isatty():
        return False
    if os.name == "nt":
        try:
            import ctypes

            k32 = ctypes.windll.kernel32
            handle = k32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint32()
            if k32.GetConsoleMode(handle, ctypes.byref(mode)):
                k32.SetConsoleMode(handle, mode.value | 0x0004)
        except Exception:
            pass
    return True


def _bar(score: float | None, width: int = 16) -> str:
    if score is None:
        return "[" + "-" * width + "]  N/A "
    s = max(0.0, min(1.0, float(score)))
    filled = int(round(s * width))
    return "[" + "#" * filled + "." * (width - filled) + f"] {s:5.2f}"


def _fmt_num(val: Any) -> str:
    if val is None:
        return "N/A"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return str(val)
    if abs(v) >= 1_000_000:
        return f"{v:,.0f}"
    if abs(v) >= 100:
        return f"{v:,.1f}"
    return f"{v:.3f}"


def _short_unit(unit_id: str) -> str:
    parts = unit_id.split(":", 2)
    return parts[2] if len(parts) == 3 else unit_id


def _lines_for_unit(unit: dict[str, Any], parsed_lines: list[dict[str, Any]], dataset: str) -> list[dict[str, Any]]:
    ut = unit.get("unit_type")
    eid = unit.get("entity_id")
    if ut == "entity" and eid:
        return [
            r for r in parsed_lines
            if r.get("entity_id") == eid or eid in (r.get("entity_ids_all") or [])
        ]
    # Window unit: match timestamp bucket if available
    uid = unit.get("unit_id", "")
    win_str = uid.split(":window:", 1)[1] if ":window:" in uid else ""
    win_s = 300 if dataset == "openstack" else 3600
    matched = []
    for r in parsed_lines:
        ts = r.get("timestamp")
        if isinstance(ts, datetime) and win_str:
            floored = _floor_timestamp(ts, win_s)
            if floored.isoformat() == win_str:
                matched.append(r)
        elif not win_str:
            matched.append(r)
    return matched if matched else parsed_lines


def _risk_badge(risk: str, flagged: bool, c: _Ansi) -> str:
    r = risk.upper()
    if not flagged:
        return c.green(f"{r}")
    if r == "CRITICAL":
        return c.red(r)
    if r == "HIGH":
        return c.yellow(r)
    return c.cyan(r)


def _select_evidence_lines(unit_lines: list[dict[str, Any]], max_lines: int = 6) -> list[dict[str, Any]]:
    """Prioritize unseen templates, errors/warnings, exceptions, or notable lines."""
    suspicious_kw = (
        "exception", "interrupted", "error", "unexpected", "fail", "killed",
        "out of memory", "unable", "invalid", "gethostbyname", "authentication",
        "denied", "refused", "timeout", "corrupt",
    )

    def _priority(r: dict[str, Any]) -> tuple[int, int]:
        tid = int(r.get("template_id", -1))
        lvl = str(r.get("level_norm", "")).upper()
        msg = str(r.get("template", "") + " " + str(r.get("message", ""))).lower()
        if tid == -1:
            return (0, r["line_no"])
        if lvl in ("ERROR", "FATAL", "CRITICAL"):
            return (1, r["line_no"])
        if any(k in msg for k in suspicious_kw):
            return (2, r["line_no"])
        if lvl == "WARN":
            return (3, r["line_no"])
        return (4, r["line_no"])

    ranked = sorted(unit_lines, key=_priority)
    picked = ranked[:max_lines]
    return sorted(picked, key=lambda r: r["line_no"])


def render_report(
    res: dict[str, Any],
    source_label: str,
    show_all_lines: bool,
    use_color: bool,
) -> None:
    c = _Ansi(use_color)
    ds = res["dataset_name"].upper()
    parsed = res["parsed_lines"]
    units = res["units"]
    n_flagged = sum(1 for u in units if u["flagged"])
    n_normal = len(units) - n_flagged
    n_ok = sum(1 for r in parsed if r.get("parse_status") in ("ok", "continuation"))
    parse_pct = (100.0 * n_ok / len(parsed)) if parsed else 0.0

    w = 88
    print()
    print(c.cyan("=" * w))
    print(c.bold(f"  LOGPULSE LIVE ANOMALY DETECTION REPORT  |  Dataset: {ds}"))
    print(c.cyan("=" * w))
    print(f"  Input Source   : {source_label}")
    print(f"  Logs Parsed    : {len(parsed)} lines ({parse_pct:.1f}% parsed)  |  Units Analyzed: {len(units)}")
    print(
        f"  Alert Threshold: {res['operating_threshold']:.4f}  |  "
        f"Fusion Mode: {res['fusion_mode']}"
    )
    verdict_line = (
        c.red(f"{n_flagged} ANOMALY FLAGGED") if n_flagged > 0 else c.green("0 ANOMALIES FLAGGED")
    )
    print(f"  Overall Result : {verdict_line}  /  {c.green(f'{n_normal} NORMAL')}")
    print(c.cyan("=" * w))

    # 1. At-a-glance Summary Table
    print()
    print(c.bold("  SUMMARY BY UNIT"))
    print("  " + "-" * (w - 2))
    print(f"  {'VERDICT':<11} {'UNIT':<28} {'RISK':<9} {'SCORE':>7} {'THRESH':>7} {'LOGS':>5} {'UNSEEN':>6}")
    print("  " + "-" * (w - 2))
    for u in units:
        verdict_raw = "ANOMALY" if u["flagged"] else "NORMAL"
        verdict_col = c.red(f"{verdict_raw:<11}") if u["flagged"] else c.green(f"{verdict_raw:<11}")
        uname = _short_unit(u["unit_id"])
        if len(uname) > 27:
            uname = uname[:24] + "..."
        risk_str = f"{u['risk_level'].upper():<9}"
        risk_col = _risk_badge(risk_str, u["flagged"], c)
        print(
            f"  {verdict_col} {uname:<28} {risk_col} "
            f"{u['anomaly_score']:>7.4f} {u['operating_threshold']:>7.4f} "
            f"{u['n_logs']:>5d} {u['n_new_templates']:>6d}"
        )
    print("  " + "-" * (w - 2))

    # 2. Detailed Card per Unit
    for idx, u in enumerate(units, 1):
        uname = _short_unit(u["unit_id"])
        flagged = u["flagged"]
        cat_human = CATEGORY_LABELS.get(u["anomaly_category"], u["anomaly_category"])
        print()
        if flagged:
            banner = c.red(f"  [{idx}/{len(units)}] FLAGGED ANOMALY  |  {uname}")
        else:
            banner = c.green(f"  [{idx}/{len(units)}] NORMAL UNIT      |  {uname}")
        print(banner)
        print("  " + "-" * (w - 2))

        # Status & Verdict
        score_str = f"{u['anomaly_score']:.4f}"
        if flagged:
            override_txt = "  [CRITICAL DOMAIN RULE OVERRIDE]" if u["rule_override"] else ""
            print(
                f"  Verdict        : {c.red('ANOMALY DETECTED')} "
                f"(Risk: {_risk_badge(u['risk_level'], True, c)}, "
                f"Score: {c.bold(score_str)} >= Threshold {u['operating_threshold']:.4f})"
                f"{c.magenta(override_txt)}"
            )
            print(f"  Incident Type  : {c.bold(cat_human)}")
        else:
            print(
                f"  Verdict        : {c.green('NORMAL')} "
                f"(Score: {u['anomaly_score']:.4f} < Alert Threshold {u['operating_threshold']:.4f}; "
                f"Risk Band: {u['risk_level'].upper()})"
            )
            print(
                f"  Assessment     : No alert triggered. Routine behavior "
                f"({u['n_logs']} logs, {u['n_error']} errors, {u['n_new_templates']} unseen templates)."
            )

        # Detector Family Bars
        print()
        print(c.bold("  Detector Family Scores (0.00 = Normal, 1.00 = Highly Anomalous):"))
        fam = u["family_scores"]
        for label, key in [
            ("Statistical", "statistical"),
            ("ML (IF/PCA)", "ml"),
            ("Pattern    ", "pattern"),
            ("Domain Rule", "rule"),
        ]:
            val = fam.get(key)
            bar_str = _bar(val)
            if val is not None and val >= 0.85:
                bar_str = c.red(bar_str)
            elif val is not None and val >= 0.60:
                bar_str = c.yellow(bar_str)
            elif val is not None:
                bar_str = c.green(bar_str)
            print(f"    {label}  {bar_str}")

        # Fired Detectors Breakdown
        fired_dets = [d for d in u.get("detectors", []) if d.get("fired")]
        print()
        if fired_dets:
            title = "  Why It Was Flagged (Triggered Signals):" if flagged else "  Minor Signals Observed (Below Alert Threshold):"
            print(c.bold(title))
            for d in sorted(fired_dets, key=lambda x: -x["calibrated_score"]):
                dlabel = DETECTOR_LABELS.get(d["detector_name"], d["detector_name"])
                tag = c.magenta(" [CRITICAL RULE]") if d.get("is_critical_override") else ""
                print(
                    f"    * {dlabel}{tag}\n"
                    f"      Score={d['calibrated_score']:.2f} | "
                    f"Observed={_fmt_num(d['observed_value'])} vs Baseline={_fmt_num(d['baseline_value'])} "
                    f"({c.dim(d['detector_name'])})"
                )
        else:
            print(c.bold("  Triggered Signals:") + " None (all detectors within normal baseline)")

        # Supporting Evidence Log Lines
        unit_lines = _lines_for_unit(u, parsed, res["dataset_name"])
        if flagged and unit_lines:
            ev_lines = _select_evidence_lines(unit_lines, max_lines=6)
            print()
            print(c.bold(f"  Supporting Log Evidence ({len(ev_lines)} key lines from {len(unit_lines)} in unit):"))
            for r in ev_lines:
                tid = int(r["template_id"])
                tid_badge = c.red("UNSEEN") if tid == -1 else f"T{tid:<5d}"
                msg = str(r.get("message") or r.get("template") or "").strip()
                if len(msg) > 95:
                    msg = msg[:92] + "..."
                print(f"    L{r['line_no']:02d} [{tid_badge}] {msg}")
        elif not flagged and unit_lines:
            print()
            print(
                c.dim(
                    f"  Unit Log Summary: {len(unit_lines)} routine log lines "
                    f"(use --show-lines to inspect every parsed line)."
                )
            )

    # 3. Optional RCA Incidents Section (all datasets)
    rca_data = res.get("rca")
    if rca_data and rca_data.get("incidents"):
        print()
        print(c.cyan("=" * w))
        print(
            c.bold(
                f"  ROOT CAUSE ANALYSIS ({rca_data['dataset_name'].upper()})  |  "
                f"{rca_data['total_incidents']} Incident(s) across {rca_data['total_anomalous_blocks']} Anomalous Unit(s)"
            )
        )
        print(c.cyan("=" * w))
        for inc_res in rca_data["incidents"]:
            inc = inc_res["incident"]
            conf_lbl = inc_res["confidence_level"].upper()
            conf_badge = c.red(conf_lbl) if conf_lbl == "HIGH" else (c.yellow(conf_lbl) if conf_lbl == "MEDIUM" else c.cyan(conf_lbl))
            print()
            print(
                f"  {c.bold(inc_res['incident_id'])} | Primary Cause: {c.bold(inc_res['primary_root_cause'])} "
                f"(Confidence: {conf_badge}, {inc_res['confidence_score']:.2f})"
            )
            print(f"    Units      : {', '.join(inc['block_ids'])}")
            print(f"    Components : {', '.join(inc['components']) or 'N/A'}")
            print(f"    Sequence   : {inc['sequence_summary']}")
            if inc_res["rule_matches"]:
                rnames = ", ".join(r["rule_name"] for r in inc_res["rule_matches"])
                print(f"    Rules      : {rnames}")
            print("    Ranked Candidates:")
            for cand in inc_res["candidates"][:4]:
                print(
                    f"      #{cand['rank']} [{cand['confidence_level'].upper():<12} {cand['evidence_score']:.2f}] {cand['title']}"
                )
            if inc["surrounding_events"]:
                print(f"    Surrounding Context ({len(inc['surrounding_events'])} nearby log event(s)):")
                for se in inc["surrounding_events"][:3]:
                    off = f"{se['offset_seconds']:+.1f}s" if se["offset_seconds"] is not None else "nearby"
                    print(f"      - ({se['relation']}, {off}) {se['raw_line'][:95]}")
            if inc_res.get("prevention_measures"):
                print("    Prevention Measures:")
                for pm in inc_res["prevention_measures"][:3]:
                    print(f"      * [{pm['priority'].upper()}] {pm['title']}")

    # 4. Optional Full Parsed Lines View
    if show_all_lines:
        print()
        print(c.cyan("=" * w))
        print(c.bold(f"  ALL PARSED LOG LINES ({len(parsed)} lines)"))
        print(c.cyan("=" * w))
        for r in parsed:
            tid = int(r["template_id"])
            tid_s = c.red("  -1") if tid == -1 else f"{tid:>4d}"
            ent = r.get("entity_id") or "-"
            val = "-" if r.get("value") is None else _fmt_num(r["value"])
            tmpl = str(r.get("template", ""))
            wrapped = textwrap.shorten(tmpl, width=70, placeholder="...")
            print(f"  L{r['line_no']:02d} [{r['parse_status']:<4}] tid={tid_s} | ent={ent:<24} | val={val:<8} | {wrapped}")
    print()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Score new raw log lines with LogPulse frozen models.")
    ap.add_argument("--dataset", required=True, choices=["hdfs", "openstack", "apache", "linux"])
    inp = ap.add_mutually_exclusive_group(required=False)
    inp.add_argument("--file", type=Path, help="Path to raw .log/.txt file to score.")
    inp.add_argument("--text", type=str, help="Raw log text (use \\n for multiple lines).")
    ap.add_argument("--show-lines", action="store_true", help="Also print every parsed log line at the bottom.")
    ap.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors.")
    ap.add_argument("--no-rca", action="store_true", help="Skip Root Cause Analysis.")
    ap.add_argument("--json", action="store_true", help="Output full JSON result.")
    args = ap.parse_args()

    if args.file:
        lines = args.file.read_text(encoding="utf-8", errors="replace").splitlines()
        source_label = str(args.file)
    elif args.text:
        lines = args.text.replace("\\n", "\n").splitlines()
        source_label = "inline --text"
    elif not sys.stdin.isatty():
        lines = sys.stdin.read().splitlines()
        source_label = "stdin"
    else:
        ap.error("Provide --file, --text, or pipe log lines via stdin.")
        return

    res = score_raw_lines(args.dataset, lines)
    if not args.no_rca:
        rca_report = RCAEngine().analyze_raw_lines(lines, dataset_name=args.dataset, score_result=res)
        res["rca"] = rca_report.to_dict()
    if args.json:
        print(json.dumps(res, indent=2, default=str))
        return

    use_color = (not args.no_color) and _enable_windows_ansi()
    render_report(res, source_label=source_label, show_all_lines=args.show_lines, use_color=use_color)


if __name__ == "__main__":
    main()
