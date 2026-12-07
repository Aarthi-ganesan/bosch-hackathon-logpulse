"""CLI entry point for the LogPulse Day 1 LogAnalysisAgent.

Usage:
  python run_agent.py --mode checkpoint
  python run_agent.py --mode explore --dataset hdfs
  python run_agent.py --mode metrics --dataset openstack
  python run_agent.py --mode anomalies --dataset linux --top-k 5
  python run_agent.py --mode live --dataset hdfs --file samples\\hdfs_demo.log
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from logpulse.agent import LogAnalysisAgent


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the LogPulse Day 1 LogAnalysisAgent.")
    ap.add_argument(
        "--mode",
        default="checkpoint",
        choices=["checkpoint", "explore", "metrics", "anomalies", "live"],
        help="Agent action to run (default: checkpoint).",
    )
    ap.add_argument(
        "--dataset",
        default="hdfs",
        choices=["hdfs", "openstack", "apache", "linux"],
        help="Target dataset (used for explore/metrics/anomalies/live modes).",
    )
    ap.add_argument("--top-k", type=int, default=10, help="Number of top anomalies to include.")
    ap.add_argument("--file", type=Path, help="Raw log file path (for --mode live).")
    ap.add_argument("--text", type=str, help="Inline log text (for --mode live).")
    args = ap.parse_args()

    agent = LogAnalysisAgent()
    if args.mode == "checkpoint":
        json_path, md_path = agent.export_day1_artifacts(top_k=args.top_k)
        print(f"Generated {json_path}")
        print(f"Generated {md_path}")
        return

    if args.mode == "explore":
        out = agent.explore(args.dataset)
    elif args.mode == "metrics":
        out = agent.discover_key_events_and_metrics(args.dataset)
    elif args.mode == "anomalies":
        out = agent.get_top_anomalies_and_affected_services(args.dataset, top_k=args.top_k)
    else:
        if args.file:
            lines = args.file.read_text(encoding="utf-8", errors="replace").splitlines()
        elif args.text:
            lines = args.text.replace("\\n", "\n").splitlines()
        else:
            ap.error("--mode live requires --file or --text")
            return
        out = agent.detect_live(args.dataset, lines)

    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
