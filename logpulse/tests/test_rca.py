"""Comprehensive tests for the LogPulse HDFS Root Cause Analysis (RCA) engine."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from logpulse.agent import LogAnalysisAgent
from logpulse.rca import (
    RCAEngine,
    export_rca_report,
    render_rca_html,
    render_rca_json,
    render_rca_markdown,
)
from logpulse.rca.investigator import UNKNOWN_ROOT_CAUSE


def test_evidence_extraction_preserves_originals_and_surrounding_events() -> None:
    lines = [
        "081111 100958 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_1000000000000000001 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
        "081111 100958 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/hadoop/mapred/system/job_200811111000_0001/job.jar. blk_1000000000000000001",
        "081111 100959 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_1000000000000000001 src: /10.250.10.6:40524 dest: /10.250.10.6:50010",
        "081111 100959 145 INFO dfs.DataNode$DataXceiver: Receiving block blk_1000000000000000001 src: /10.250.14.224:42420 dest: /10.250.14.224:50010",
        "081111 100959 145 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_1000000000000000001 terminating",
        "081111 100959 145 INFO dfs.DataNode$PacketResponder: PacketResponder 2 for block blk_1000000000000000001 terminating",
        "081111 100959 145 INFO dfs.DataNode$PacketResponder: Received block blk_1000000000000000001 of size 91178 from /10.250.10.6",
        "081111 100959 145 INFO dfs.DataNode$PacketResponder: Received block blk_1000000000000000001 of size 91178 from /10.250.19.102",
        "081111 100959 147 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_1000000000000000001 terminating",
        "081111 100959 147 INFO dfs.DataNode$PacketResponder: Received block blk_1000000000000000001 of size 91178 from /10.250.14.224",
        "081111 101000 29 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.250.10.6:50010 is added to blk_1000000000000000001 size 91178",
        "081111 101000 30 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.111.209:50010 is added to blk_1000000000000000001 size 91178",
        "081111 101000 31 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.250.14.224:50010 is added to blk_1000000000000000001 size 91178",
        "081111 101001 145 INFO dfs.DataNode$DataXceiver: Receiving block blk_-9999999999999999999 src: /10.250.19.102:39325 dest: /10.250.19.102:50010",
        "081111 101002 29 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/rand/_temporary/part-00001. blk_-9999999999999999999",
        "081111 101003 145 INFO dfs.DataNode$DataXceiver: writeBlock blk_-9999999999999999999 received exception java.io.IOException: Could not read from stream",
        "081111 101004 145 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-9999999999999999999 Interrupted.",
        "081111 101009 19 WARN dfs.FSDataset: Unexpected error trying to delete block blk_-9999999999999999999. BlockInfo not found in volumeMap.",
        "081111 101010 19 INFO dfs.FSNamesystem: BLOCK* NameSystem.delete: blk_1000000000000000001 is added to invalidSet of 10.250.10.6:50010",
        "081111 101010 19 INFO dfs.FSDataset: Deleting block blk_1000000000000000001 file /mnt/hadoop/dfs/data/current/subdir39/blk_1000000000000000001",
    ]
    report = RCAEngine(context_lines=2, context_seconds=3.0).analyze_raw_lines(lines)
    assert report.total_anomalous_blocks == 1
    assert report.total_incidents == 1

    res = report.results[0]
    inc = res.incident
    assert inc.block_ids == ["blk_-9999999999999999999"]
    assert len(inc.evidence_items) == 5

    # Verify extracted metadata and verbatim preservation of original log messages
    warn_ev = next(e for e in inc.evidence_items if "BlockInfo not found" in e.original_message)
    assert warn_ev.timestamp is not None
    assert warn_ev.severity == "WARN"
    assert warn_ev.component == "dfs.FSDataset"
    assert warn_ev.block_id == "blk_-9999999999999999999"
    assert "BlockInfo not found in volumeMap" in warn_ev.event_template
    assert warn_ev.raw_line == lines[17]
    assert warn_ev.original_message == "Unexpected error trying to delete block blk_-9999999999999999999. BlockInfo not found in volumeMap."

    # Verify surrounding non-block events were captured
    surr_msgs = [s.raw_line for s in inc.surrounding_events]
    assert any("blk_1000000000000000001" in m for m in surr_msgs)


def test_correlation_groups_related_blocks_and_separates_unrelated_ones() -> None:
    lines = [
        # Group 1: Two blocks failing within 3s on the SAME DataNode 10.250.19.102 with write/comm faults
        "081111 101001 145 INFO dfs.DataNode$DataXceiver: Receiving block blk_1111111111111111111 src: /10.250.19.102:39325 dest: /10.250.19.102:50010",
        "081111 101002 145 INFO dfs.DataNode$DataXceiver: writeBlock blk_1111111111111111111 received exception java.io.IOException: Connection reset by peer",
        "081111 101003 145 INFO dfs.DataNode$DataXceiver: Receiving block blk_2222222222222222222 src: /10.250.19.102:41100 dest: /10.250.19.102:50010",
        "081111 101004 145 INFO dfs.DataNode$DataXceiver: writeBlock blk_2222222222222222222 received exception java.io.IOException: Connection reset by peer",
        # Unrelated Incident A: Same timestamp window (10:10:03), DIFFERENT DataNode IP 10.250.88.99 and DIFFERENT fault (transfer failure)
        "081111 101003 19 WARN dfs.DataNode$DataXceiver: 10.250.88.99:50010:Failed to transfer blk_3333333333333333333 to 10.250.77.66:50010 got java.io.IOException: Connection reset by peer",
        # Unrelated Incident B: Same DataNode 10.250.19.102, but 2 hours later (far apart in time)
        "081111 121005 19 WARN dfs.FSDataset: Unexpected error trying to delete block blk_4444444444444444444. BlockInfo not found in volumeMap.",
    ]
    report = RCAEngine(time_window_seconds=60.0).analyze_raw_lines(lines)
    assert report.total_anomalous_blocks == 4
    assert report.total_incidents == 3

    block_groups = [set(r.incident.block_ids) for r in report.results]
    assert {"blk_1111111111111111111", "blk_2222222222222222222"} in block_groups
    assert {"blk_3333333333333333333"} in block_groups
    assert {"blk_4444444444444444444"} in block_groups


def test_event_ordering_and_compound_candidate_ranking_on_demo_log() -> None:
    demo_lines = (PROJECT_ROOT / "samples" / "hdfs_demo.log").read_text(encoding="utf-8").splitlines()
    report = RCAEngine().analyze_raw_lines(demo_lines)

    # Only blk_-9999999999999999999 is anomalous; blk_1111111111111111111 is normal
    assert report.total_anomalous_blocks == 1
    assert report.total_incidents == 1

    res = report.results[0]
    assert res.incident.block_ids == ["blk_-9999999999999999999"]
    assert len(res.incident.component_interactions) >= 1
    assert res.confidence_level == "high"
    assert res.confidence_score >= 0.75
    assert "BlockInfo not found in volumeMap" in res.primary_root_cause
    assert len(res.candidates) >= 3
    # Candidates must be sorted descending by evidence_score
    scores = [c.evidence_score for c in res.candidates]
    assert scores == sorted(scores, reverse=True)
    # Chronological order must start with RECEIVE_START and include WRITE_EXCEPTION before DELETE_VOLUMEMAP_ERROR
    stages = [s.stage for s in res.incident.ordered_timeline]
    assert stages.index("WRITE_EXCEPTION") < stages.index("DELETE_VOLUMEMAP_ERROR")


def test_all_six_hdfs_investigation_rules() -> None:
    engine = RCAEngine()

    # 1 & 2. BlockInfo not found in volumeMap + Unexpected block deletion error
    r_vol = engine.analyze_raw_lines([
        "081111 101009 19 WARN dfs.FSDataset: Unexpected error trying to delete block blk_5000000000000000001. BlockInfo not found in volumeMap."
    ])
    matched_ids_vol = {m.rule_id for m in r_vol.results[0].rule_matches if m.matched}
    assert "HDFS_BLOCKINFO_NOT_FOUND" in matched_ids_vol
    assert "HDFS_UNEXPECTED_BLOCK_DELETION" in matched_ids_vol

    # 3. Block transfer failure
    r_xfer = engine.analyze_raw_lines([
        "081111 101010 19 WARN dfs.DataNode$DataXceiver: 10.250.10.6:50010:Failed to transfer blk_5000000000000000002 to 10.250.14.224:50010 got java.io.IOException: Connection reset by peer"
    ])
    matched_ids_xfer = {m.rule_id for m in r_xfer.results[0].rule_matches if m.matched}
    assert "HDFS_BLOCK_TRANSFER_FAILURE" in matched_ids_xfer
    assert "HDFS_DATANODE_COMM_ERROR" in matched_ids_xfer

    # 4. Replication failure (orphan addStoredBlock + explicit ask-to-replicate without transfer completion)
    r_rep = engine.analyze_raw_lines([
        "081111 101011 29 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: addStoredBlock request received for blk_5000000000000000003 on 10.250.10.6:50010 size 91178 But it does not belong to any file."
    ])
    matched_ids_rep = {m.rule_id for m in r_rep.results[0].rule_matches if m.matched}
    assert "HDFS_REPLICATION_FAILURE" in matched_ids_rep

    # 5. DataNode communication error
    r_comm = engine.analyze_raw_lines([
        "081111 101012 145 INFO dfs.DataNode$PacketResponder: PacketResponder blk_5000000000000000004 1 Exception java.net.SocketTimeoutException: 60000 millis timeout while waiting for channel to be ready for read."
    ])
    matched_ids_comm = {m.rule_id for m in r_comm.results[0].rule_matches if m.matched}
    assert "HDFS_DATANODE_COMM_ERROR" in matched_ids_comm

    # 6. Storage I/O error
    r_io = engine.analyze_raw_lines([
        "081111 101013 145 INFO dfs.DataNode$DataXceiver: writeBlock blk_5000000000000000005 received exception java.io.IOException: Block blk_5000000000000000005 is valid, and cannot be written to."
    ])
    matched_ids_io = {m.rule_id for m in r_io.results[0].rule_matches if m.matched}
    assert "HDFS_STORAGE_IO_ERROR" in matched_ids_io


def test_unknown_insufficient_evidence_fallback_and_routine_serve_exclusion() -> None:
    # Routine INFO + routine 'Got exception while serving' (frequent on normal HDFS blocks)
    lines = [
        "081111 102001 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_6000000000000000001 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
        "081111 102002 145 WARN dfs.DataNode$DataXceiver: 10.250.19.102:50010:Got exception while serving blk_6000000000000000001 to /10.250.10.6:",
    ]
    report = RCAEngine().analyze_raw_lines(lines, target_block_ids=["blk_6000000000000000001"])
    assert report.total_incidents == 1
    res = report.results[0]
    assert res.primary_root_cause == UNKNOWN_ROOT_CAUSE
    assert res.confidence_level == "insufficient"
    assert all(not rm.matched for rm in res.rule_matches)
    assert report.unknown_or_insufficient_count == 1


def test_processed_hdfs_and_agent_integration() -> None:
    agent = LogAnalysisAgent()
    proc_rca = agent.investigate_rca("hdfs", split="test", limit=25)
    assert proc_rca["dataset_name"] == "hdfs"
    assert proc_rca["total_anomalous_blocks"] == 25
    assert proc_rca["total_incidents"] >= 1
    assert len(proc_rca["incidents"]) == proc_rca["total_incidents"]

    demo_lines = (PROJECT_ROOT / "samples" / "hdfs_demo.log").read_text(encoding="utf-8").splitlines()
    live_rca = agent.investigate_live_rca("hdfs", demo_lines)
    assert live_rca["total_anomalous_blocks"] == 1
    assert live_rca["incidents"][0]["confidence_level"] == "high"
    assert len(live_rca["prevention_summary"]) >= 1


def test_prevention_measures_and_downloadable_reports(tmp_path: Path) -> None:
    demo_lines = (PROJECT_ROOT / "samples" / "hdfs_demo.log").read_text(encoding="utf-8").splitlines()
    report = RCAEngine().analyze_raw_lines(demo_lines)

    assert len(report.prevention_summary) >= 3
    res = report.results[0]
    assert len(res.prevention_measures) >= 3
    m_ids = {m.measure_id for m in res.prevention_measures}
    assert "PREV_HDFS_PIPELINE_RETRY_TIMEOUT" in m_ids
    assert "PREV_HDFS_VOLUMEMAP_RECONCILE" in m_ids
    assert all(m.action and m.verification for m in res.prevention_measures)

    # Insufficient evidence gets honest logging-retention prevention measure
    insuff = RCAEngine().analyze_raw_lines(
        [
            "081111 102001 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_6000000000000000001 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
        ],
        target_block_ids=["blk_6000000000000000001"],
    )
    assert insuff.results[0].prevention_measures[0].measure_id == "PREV_HDFS_DIAGNOSTIC_LOGGING"

    # Markdown, HTML, and JSON report rendering & file export
    md_text = render_rca_markdown(report)
    assert "Consolidated Prevention & Mitigation Plan" in md_text
    assert "blk_-9999999999999999999" in md_text
    assert "BlockInfo not found in volumeMap" in md_text

    html_text = render_rca_html(report)
    assert "<!DOCTYPE html>" in html_text
    assert "Consolidated Prevention &amp; Mitigation Plan" in html_text
    assert "&lt;BLK&gt;" not in html_text or "blk_-9999999999999999999" in html_text

    json_text = render_rca_json(report)
    assert '"prevention_summary"' in json_text

    md_file = export_rca_report(report, tmp_path / "rca.md")
    html_file = export_rca_report(report, tmp_path / "rca.html")
    json_file = export_rca_report(report, tmp_path / "rca.json")
    assert md_file.exists() and md_file.read_text(encoding="utf-8") == md_text
    assert html_file.exists() and html_file.read_text(encoding="utf-8") == html_text
    assert json_file.exists() and json_file.read_text(encoding="utf-8") == json_text


def test_all_datasets_rca_and_rca_grounded_prevention() -> None:
    engine = RCAEngine()
    expected_rules = {
        "openstack": "OPENSTACK_COMPUTE_ERROR_TIMEOUT",
        "apache": "APACHE_MODJK_WORKER_ERROR",
        "linux": "LINUX_RPC_STATD_EXPLOIT",
    }
    for ds, exp_rule in expected_rules.items():
        lines = (PROJECT_ROOT / "samples" / f"{ds}_demo.log").read_text(encoding="utf-8").splitlines()
        live_rep = engine.analyze_raw_lines(lines, dataset_name=ds)
        assert live_rep.dataset_name == ds
        assert live_rep.total_incidents >= 1
        res = live_rep.results[0]
        matched_ids = {m.rule_id for m in res.rule_matches if m.matched}
        assert exp_rule in matched_ids
        # Every prevention measure must reference at least one matched rule or primary cause
        for pm in res.prevention_measures:
            assert set(pm.linked_rules).issubset(matched_ids) or pm.linked_root_causes == ["unknown_insufficient_evidence"]
            assert "[RCA Finding:" in pm.action

        proc_rep = engine.analyze_processed(dataset_name=ds, split="test", limit=10)
        assert proc_rep.dataset_name == ds
        assert proc_rep.total_incidents >= 1
