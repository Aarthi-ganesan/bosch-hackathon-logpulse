"""CLI tool to score new raw log lines against LogPulse's frozen Day 1 models (read-only).

Usage:
  python score_input.py --dataset hdfs --file my_block.log
  python score_input.py --dataset linux --text "Jan 24 10:12:01 combo rpc.statd[1234]: gethostbyname error for ^X%8x%hn"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from logpulse.inference.bundle import score_raw_lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Score new raw log lines with LogPulse frozen models.")
    ap.add_argument("--dataset", required=True, choices=["hdfs", "openstack", "apache", "linux"])
    inp = ap.add_mutually_exclusive_group(required=True)
    inp.add_argument("--file", type=Path, help="Path to raw .log/.txt file to score.")
    inp.add_argument("--text", type=str, help="Raw log text (use \\n for multiple lines).")
    ap.add_argument("--json", action="store_true", help="Output full JSON result.")
    args = ap.parse_args()

    if args.file:
        lines = args.file.read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        lines = args.text.replace("\\n", "\n").splitlines()

    res = score_raw_lines(args.dataset, lines)
    if args.json:
        print(json.dumps(res, indent=2, default=str))
        return

    print(f"=== LogPulse Live Score [{args.dataset.upper()}] | lines={len(res['parsed_lines'])} | units={len(res['units'])} ===")
    for u in res["units"]:
        status = "FLAGGED ANOMALY" if u["flagged"] else "NORMAL"
        print(
            f"\n[{status}] {u['unit_id']} | risk={u['risk_level'].upper()} | score={u['anomaly_score']:.4f} "
            f"(threshold={u['operating_threshold']:.4f}) | category={u['anomaly_category']} | rule_override={u['rule_override']}"
        )
        print(f"  Families: {u['family_scores']}")
        print(f"  Explanation: {u['explanation']}")
    print("\n--- Parsed Lines ---")
    for r in res["parsed_lines"]:
        print(
            f"  L{r['line_no']:02d} [{r['parse_status']}] tid={r['template_id']:>3d} | ent={r['entity_id']} | val={r['value']} | {r['template']}"
        )


if __name__ == "__main__":
    main()
