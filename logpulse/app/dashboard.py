"""LogPulse Day 1 Read-Only Streamlit Dashboard.

Reads strictly from precomputed Parquet and JSON artifacts under data/processed/.
Never runs models, never parses raw logs, and never compares uncalibrated scores across datasets.

Run:
  streamlit run e:\Bosch\logpulse\app\dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from logpulse.inference.bundle import score_raw_lines
from logpulse.assistant import build_assistant_context, grounding_warning, stream_answer, suggested_questions
from logpulse.rca import OllamaClient, RCAEngine, render_rca_html, render_rca_json, render_rca_markdown
from logpulse.rca.llm_investigator import load_operating_threshold

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASETS = ["hdfs", "openstack", "apache", "linux"]
DS_LABELS = {
    "hdfs": "HDFS (HDFS_v1 — Block Sessions)",
    "openstack": "OpenStack (VM Instances + 5m Windows)",
    "apache": "Apache (Error Log — 1h Windows)",
    "linux": "Linux (Syslog — 1h Windows)",
}

st.set_page_config(
    page_title="LogPulse — DAHAD Day 1 Dashboard",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_json(path_str: str) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data
def load_parquet(path_str: str) -> pd.DataFrame:
    return pq.read_table(path_str).to_pandas()


@st.cache_resource
def load_inference_bundle(ds: str) -> dict:
    return joblib.load(PROCESSED_DIR / ds / "inference_bundle.joblib")


LIVE_EXAMPLES: dict[str, dict[str, str]] = {
    "hdfs": {
        "normal": "\n".join([
            "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
            "081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/hadoop/mapred/system/job_200811092030_0001/job.jar. blk_-1608999687919862906",
            "081109 203519 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.10.6:40524 dest: /10.250.10.6:50010",
            "081109 203519 145 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.14.224:42420 dest: /10.250.14.224:50010",
            "081109 203519 145 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-1608999687919862906 terminating",
            "081109 203519 145 INFO dfs.DataNode$PacketResponder: PacketResponder 2 for block blk_-1608999687919862906 terminating",
            "081109 203519 145 INFO dfs.DataNode$PacketResponder: Received block blk_-1608999687919862906 of size 91178 from /10.250.10.6",
            "081109 203519 145 INFO dfs.DataNode$PacketResponder: Received block blk_-1608999687919862906 of size 91178 from /10.250.19.102",
            "081109 203519 147 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_-1608999687919862906 terminating",
            "081109 203519 147 INFO dfs.DataNode$PacketResponder: Received block blk_-1608999687919862906 of size 91178 from /10.250.14.224",
            "081109 203519 29 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.250.10.6:50010 is added to blk_-1608999687919862906 size 91178",
            "081109 203519 30 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.111.209:50010 is added to blk_-1608999687919862906 size 91178",
            "081109 203519 31 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.250.14.224:50010 is added to blk_-1608999687919862906 size 91178",
            "081109 204524 19 INFO dfs.FSNamesystem: BLOCK* NameSystem.delete: blk_-1608999687919862906 is added to invalidSet of 10.250.10.6:50010",
            "081109 204524 19 INFO dfs.FSDataset: Deleting block blk_-1608999687919862906 file /mnt/hadoop/dfs/data/current/subdir39/blk_-1608999687919862906",
        ]),
        "anomaly": "\n".join([
            "081110 103512 145 INFO dfs.DataNode$DataXceiver: Receiving block blk_-3544583377289625738 src: /10.250.19.102:39325 dest: /10.250.19.102:50010",
            "081110 103513 29 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/rand/_temporary/part-00001. blk_-3544583377289625738",
            "081110 103514 145 INFO dfs.DataNode$DataXceiver: writeBlock blk_-3544583377289625738 received exception java.io.IOException: Could not read from stream",
            "081110 103515 145 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-3544583377289625738 Interrupted.",
            "081110 103519 19 WARN dfs.FSDataset: Unexpected error trying to delete block blk_-3544583377289625738. BlockInfo not found in volumeMap.",
        ]),
    },
    "openstack": {
        "normal": "\n".join([
            "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:03.215 2931 INFO nova.compute.claims [req-ebab86b4-70ec-4d4f-bad3-a50e0afa0ff8 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] [instance: 719832a5-1b99-41ab-81a2-4c9bc9c84e39] Claim successful",
            "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:04.500 2931 INFO nova.virt.libvirt.driver [req-ebab86b4-70ec-4d4f-bad3-a50e0afa0ff8 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] [instance: 719832a5-1b99-41ab-81a2-4c9bc9c84e39] Creating image",
            "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:10.302 2931 INFO nova.virt.libvirt.driver [-] [instance: 719832a5-1b99-41ab-81a2-4c9bc9c84e39] Instance spawned successfully.",
            "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:10.303 2931 INFO nova.compute.manager [req-ebab86b4-70ec-4d4f-bad3-a50e0afa0ff8 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] [instance: 719832a5-1b99-41ab-81a2-4c9bc9c84e39] Took 18.50 seconds to spawn the instance on the hypervisor.",
            "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:10.470 2931 INFO nova.compute.manager [req-ebab86b4-70ec-4d4f-bad3-a50e0afa0ff8 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] [instance: 719832a5-1b99-41ab-81a2-4c9bc9c84e39] Took 19.20 seconds to build instance.",
            "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:17.541 2931 INFO nova.compute.manager [req-c53a921a-16c7-422e-8c9d-c922a720d047 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] [instance: 719832a5-1b99-41ab-81a2-4c9bc9c84e39] Terminating instance",
            "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:17.754 2931 INFO nova.virt.libvirt.driver [-] [instance: 719832a5-1b99-41ab-81a2-4c9bc9c84e39] Instance destroyed successfully.",
        ]),
        "anomaly": "\n".join([
            "nova-compute.log.2017-05-14_21:27:09 2017-05-14 20:10:01.000 2931 INFO nova.virt.libvirt.driver [req-e285b551-587f-4c1d-8eba-dceb2673637f 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] [instance: a445709b-6ad0-40ec-8860-bec60b6ca0c2] Creating image",
            "nova-compute.log.2017-05-14_21:27:09 2017-05-14 20:10:55.000 2931 ERROR nova.compute.manager [req-e285b551-587f-4c1d-8eba-dceb2673637f 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] [instance: a445709b-6ad0-40ec-8860-bec60b6ca0c2] Took 51.59 seconds to spawn the instance on the hypervisor.",
            "nova-compute.log.2017-05-14_21:27:09 2017-05-14 20:11:15.560 2931 ERROR nova.compute.manager [req-e285b551-587f-4c1d-8eba-dceb2673637f 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] [instance: a445709b-6ad0-40ec-8860-bec60b6ca0c2] Instance build timeout failure on hypervisor.",
        ]),
    },
    "apache": {
        "normal": "\n".join([
            "[Thu Jun 09 12:08:57 2005] [error] [client 207.203.80.15] Directory index forbidden by rule: /var/www/html/",
            "[Thu Jun 09 12:17:49 2005] [error] [client 216.68.171.39] File does not exist: /var/www/html/favicon.ico",
        ]),
        "anomaly": "\n".join([
            "[Wed Nov 16 12:01:01 2005] [error] mod_jk child workerEnv in error state 6",
            "[Wed Nov 16 12:01:02 2005] [error] mod_jk child workerEnv in error state 7",
            "[Wed Nov 16 12:01:03 2005] [error] mod_jk child workerEnv in error state 8",
            "[Wed Nov 16 12:01:04 2005] [error] mod_jk child workerEnv in error state 9",
            "[Wed Nov 16 12:01:05 2005] [error] mod_jk child workerEnv in error state 10",
            "[Wed Nov 16 12:01:06 2005] [warn] child process 4321 still did not exit, sending a SIGTERM",
            "[Wed Nov 16 12:01:07 2005] [warn] child process 4322 still did not exit, sending a SIGTERM",
            "[Wed Nov 16 12:01:08 2005] [warn] child process 4323 still did not exit, sending a SIGTERM",
            "[Wed Nov 16 12:01:09 2005] [error] mod_jk child workerEnv in error state 11",
            "[Wed Nov 16 12:01:10 2005] [error] Critical upstream socket pool completely exhausted",
        ]),
    },
    "linux": {
        "normal": "\n".join([
            "Jun 12 04:02:01 combo su(pam_unix)[3101]: session opened for user cyrus by (uid=0)",
            "Jun 12 04:02:02 combo su(pam_unix)[3101]: session closed for user cyrus",
        ]),
        "anomaly": "\n".join([
            "Jan 24 10:12:01 combo rpc.statd[1234]: gethostbyname error for ^X\\xff\\xff\\xff%8x%8x%8x%hn\\220\\220\\220",
            "Jan 24 10:12:02 combo sshd(pam_unix)[9921]: authentication failure; logname= uid=0 euid=0 tty=NODEVssh ruser= rhost=218.188.2.4 user=root",
            "Jan 24 10:12:03 combo sshd(pam_unix)[9922]: check pass; user unknown",
            "Jan 24 10:12:04 combo kernel: Unexpected fatal hardware bus parity corruption detected",
        ]),
    },
}


def page_overview() -> None:
    st.title("LogPulse — Domain-Adaptive Hybrid Anomaly Detection (Day 1)")
    st.caption(
        "Read-only dashboard backed exclusively by precomputed Parquet & JSON artifacts. "
        "Each dataset runs an independent pipeline; anomaly scores are calibrated per dataset and never compared uncalibrated across datasets."
    )

    summary = load_json(str(PROCESSED_DIR / "day1_summary.json"))
    ds_map = summary["datasets"]

    total_logs = sum(v["total_logs"] for v in ds_map.values())
    total_errors = sum(v["error_count"] for v in ds_map.values())
    total_warns = sum(v["warn_count"] for v in ds_map.values())
    total_flagged = sum(v["flagged_anomalies_total"] for v in ds_map.values())
    total_ev = sum(v["evidence_records_total"] for v in ds_map.values())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Logs Parsed", f"{total_logs:,}")
    c2.metric("Total Errors (Original)", f"{total_errors:,}")
    c3.metric("Total Warnings (Original)", f"{total_warns:,}")
    c4.metric("Flagged Anomalies", f"{total_flagged:,}")
    c5.metric("Evidence Records", f"{total_ev:,}")

    st.subheader("Per-Dataset Summary (Isolated Pipelines)")
    rows = []
    for ds in DATASETS:
        d = ds_map[ds]
        he = d["headline_evaluation"]
        if ds == "hdfs":
            eval_str = f"Test F1={he['f1']:.3f} | PR-AUC={he['pr_auc']:.3f} | P={he['precision']:.3f} | R={he['recall']:.3f}"
        elif ds == "openstack":
            eval_str = f"Test Entities (n=4 pos): PR-AUC={he['pr_auc']:.3f} | Ranks={he['injected_ranks']}"
        else:
            syn = he.get("synthetic_injection", {})
            eval_str = f"Unlabelled proxy | Syn burst={syn.get('volume_burst_5x_p99_recovery_rate', 'n/a')}, unseen={syn.get('unseen_template_injection_recovery_rate', 'n/a')}"
        rows.append(
            {
                "Dataset": ds.upper(),
                "Total Logs": d["total_logs"],
                "Parse Rate": f"{100 * d['parse_success_rate']:.2f}%",
                "Errors": d["error_count"],
                "Warnings": d["warn_count"],
                "Templates": d["template_count"],
                "Flagged Units": d["flagged_anomalies_total"],
                "Evidence Rows": d["evidence_records_total"],
                "Headline Evaluation (Per-Dataset)": eval_str,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Risk Level Distribution per Dataset")
    risk_rows = []
    for ds in DATASETS:
        for rlvl, cnt in ds_map[ds]["anomaly_counts_by_risk"].items():
            risk_rows.append({"Dataset": ds.upper(), "Risk Level": rlvl, "Units": cnt})
    rdf = pd.DataFrame(risk_rows)
    fig = px.bar(
        rdf,
        x="Dataset",
        y="Units",
        color="Risk Level",
        barmode="group",
        log_y=True,
        color_discrete_map={"low": "#6baed6", "medium": "#fdae6b", "high": "#fd8d3c", "critical": "#d62728"},
        title="Unit Counts by Calibrated Risk Level (Log Scale)",
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Non-Negotiable Assumptions & Limitations")
    for ds in DATASETS:
        with st.expander(f"{DS_LABELS[ds]} — Caveats & Limitations"):
            for cav in ds_map[ds]["caveats"]:
                st.write(f"- {cav}")


def page_service_distribution(ds: str) -> None:
    st.header(f"Service & Component Distribution — {DS_LABELS[ds]}")
    eda = load_json(str(PROCESSED_DIR / ds / "eda_summary.json"))
    prep = load_json(str(PROCESSED_DIR / ds / "parse_report.json"))

    col1, col2 = st.columns(2)
    with col1:
        svc_df = pd.DataFrame(
            list(eda["service_distribution_top20"].items()),
            columns=["Service / Component", "Log Lines"],
        )
        fig = px.bar(
            svc_df,
            x="Log Lines",
            y="Service / Component",
            orientation="h",
            title=f"Top Components ({eda['service_cardinality']} total)",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, width="stretch")

    with col2:
        lvl_df = pd.DataFrame(list(eda["level_counts"].items()), columns=["Severity Level", "Log Lines"])
        fig2 = px.pie(lvl_df, names="Severity Level", values="Log Lines", title="Normalized Severity Distribution")
        st.plotly_chart(fig2, width="stretch")

    st.subheader("Top 20 Mined Templates (Drain3)")
    tdf = pd.DataFrame(prep["top_20_templates"])
    st.dataframe(tdf, width="stretch", hide_index=True)


def page_metric_trends(ds: str) -> None:
    st.header(f"Metric Trends & Early-Warning Bursts — {DS_LABELS[ds]}")
    eda = load_json(str(PROCESSED_DIR / ds / "eda_summary.json"))
    tdf = load_parquet(str(PROCESSED_DIR / ds / "metric_trends.parquet"))

    vs = eda["volume_stats"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bucket Size", f"{eda['bucket_seconds']}s ({eda['n_buckets']} buckets)")
    c2.metric("Median Volume", f"{vs['median']:,.1f}")
    c3.metric("P99 Volume", f"{vs['p99']:,.1f}")
    c4.metric("Max Burst", f"{vs['max']:,}")

    fig_vol = px.line(tdf, x="bucket_start", y="n_logs", title="Log Volume Over Time")
    fig_vol.add_hline(y=vs["burst_threshold"], line_dash="dash", line_color="red", annotation_text="Burst threshold")
    st.plotly_chart(fig_vol, width="stretch")

    if ds != "linux":
        y_col = "warn_rate" if ds == "hdfs" else "error_rate"
        title = "WARN Rate Over Time (HDFS has no ERROR lines)" if ds == "hdfs" else "ERROR Rate Over Time"
        fig_err = px.line(tdf, x="bucket_start", y=y_col, title=title)
        st.plotly_chart(fig_err, width="stretch")
    else:
        st.info("Linux syslog carries no original severity field (`severity_source = none`); error rate is intentionally omitted rather than invented.")

    # Top 5 templates over time
    top5_meta = eda["top5_templates"]
    rename_map = {m["slot"]: f"T{m['template_id']}: {m['template'][:48]}" for m in top5_meta if m["slot"] in tdf.columns}
    plot_cols = list(rename_map.keys())
    if plot_cols:
        melted = tdf[["bucket_start"] + plot_cols].rename(columns=rename_map).melt(
            id_vars=["bucket_start"], var_name="Template", value_name="Count"
        )
        fig_t = px.line(melted, x="bucket_start", y="Count", color="Template", title="Top 5 Templates Over Time")
        st.plotly_chart(fig_t, width="stretch")

    st.subheader("Early-Warning Volume Burst Candidates")
    bursts = eda["early_warning_burst_candidates"]
    if bursts:
        st.dataframe(pd.DataFrame(bursts), width="stretch", hide_index=True)
    else:
        st.info("No extreme volume bursts above threshold (e.g., OpenStack polling rate is steady; anomalies are latency/lifecycle-driven).")


def page_anomaly_timeline(ds: str) -> None:
    st.header(f"Anomaly Timeline — {DS_LABELS[ds]}")
    tl = load_parquet(str(PROCESSED_DIR / ds / "anomaly_timeline.parquet"))
    ev_rep = load_json(str(PROCESSED_DIR / ds / "evaluation_report.json"))

    st.caption(
        f"Fusion mode: `{ev_rep['fusion_mode']}` | Weights: `{ev_rep['fusion_weights']}` | Operating threshold: `{ev_rep['operating_threshold']}`"
    )

    fig = go.Figure()
    for sp, color in [("train", "#6baed6"), ("val", "#fdae6b"), ("test", "#d62728")]:
        sub = tl[tl["split"] == sp]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["bucket"],
                y=sub["score_max"],
                mode="lines+markers",
                name=f"Max Score ({sp})",
                line={"color": color},
                marker={"size": 4},
            )
        )
    fig.add_hline(y=ev_rep["operating_threshold"], line_dash="dash", line_color="black", annotation_text="Operating Threshold")
    fig.update_layout(title="Max Calibrated Anomaly Score Over Time (Colored by Split)", yaxis_title="Calibrated Score [0..1]", xaxis_title="Time")
    st.plotly_chart(fig, width="stretch")

    fig2 = px.bar(tl, x="bucket", y="n_flagged", color="split", title="Flagged Anomalous Units per Time Bucket")
    st.plotly_chart(fig2, width="stretch")

    fam_cols = [c for c in ["s_statistical_max", "s_ml_max", "s_pattern_max", "s_rule_max"] if c in tl.columns]
    melted = tl[["bucket"] + fam_cols].melt(id_vars=["bucket"], var_name="Family", value_name="Max Score")
    fig3 = px.line(melted, x="bucket", y="Max Score", color="Family", title="Per-Detector-Family Max Calibrated Score Over Time")
    st.plotly_chart(fig3, width="stretch")


def page_anomaly_detail(ds: str) -> None:
    st.header(f"Anomaly Detail & Evidence Viewer — {DS_LABELS[ds]}")
    anom_df = load_parquet(str(PROCESSED_DIR / ds / "anomaly_results.parquet"))
    ev_df = load_parquet(str(PROCESSED_DIR / ds / "evidence_records.parquet"))

    c1, c2, c3, c4 = st.columns(4)
    splits = ["ALL"] + sorted(anom_df["split"].astype(str).unique().tolist())
    risks = ["ALL"] + sorted(anom_df["risk_level"].astype(str).unique().tolist())
    cats = ["ALL"] + sorted(anom_df["anomaly_category"].astype(str).unique().tolist())

    sel_split = c1.selectbox("Split", splits, index=splits.index("test") if "test" in splits else 0)
    sel_risk = c2.selectbox("Risk Level", risks)
    sel_cat = c3.selectbox("Category", cats)
    only_override = c4.checkbox("Rule Override Only", value=False)

    filt = anom_df.copy()
    if sel_split != "ALL":
        filt = filt[filt["split"].astype(str) == sel_split]
    if sel_risk != "ALL":
        filt = filt[filt["risk_level"].astype(str) == sel_risk]
    if sel_cat != "ALL":
        filt = filt[filt["anomaly_category"].astype(str) == sel_cat]
    if only_override:
        filt = filt[filt["rule_override"] == True]

    st.write(f"Showing **{len(filt):,}** flagged anomalies (top 200 displayed in selector).")
    top_view = filt.sort_values("anomaly_score", ascending=False).head(200)
    display_cols = [
        "anomaly_id", "split", "timestamp", "entity_id", "anomaly_category",
        "anomaly_score", "risk_level", "s_statistical", "s_ml", "s_pattern", "s_rule", "rule_override", "ground_truth",
    ]
    st.dataframe(top_view[display_cols], width="stretch", hide_index=True)

    if top_view.empty:
        st.warning("No anomalies match the current filters.")
        return

    chosen_aid = st.selectbox("Inspect Anomaly Evidence", top_view["anomaly_id"].tolist())
    row = top_view[top_view["anomaly_id"] == chosen_aid].iloc[0]

    st.subheader("Explanation (Evidence-Grounded)")
    st.info(row["explanation"])

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Final Score", f"{row['anomaly_score']:.4f}")
    m2.metric("Statistical", f"{row['s_statistical']:.3f}" if pd.notna(row["s_statistical"]) else "N/A")
    m3.metric("ML", f"{row['s_ml']:.3f}" if pd.notna(row["s_ml"]) else "N/A")
    m4.metric("Pattern", f"{row['s_pattern']:.3f}" if pd.notna(row["s_pattern"]) else "N/A")
    m5.metric("Rule", f"{row['s_rule']:.3f}" if pd.notna(row["s_rule"]) else "N/A")

    st.subheader("Supporting Evidence Log Lines (`evidence_records.parquet`)")
    ev_sub = ev_df[ev_df["anomaly_id"] == chosen_aid].sort_values("rank")
    st.dataframe(
        ev_sub[["rank", "log_id", "timestamp", "template_id", "detector_name", "observed_value", "baseline_value", "reason", "message"]],
        width="stretch",
        hide_index=True,
    )


def page_evaluation(ds: str) -> None:
    st.header(f"Evaluation & Documented Rules — {DS_LABELS[ds]}")
    ev = load_json(str(PROCESSED_DIR / ds / "evaluation_report.json"))

    st.write(f"**Label Level**: `{ev.get('label_level')}` | **Confidence**: `{ev.get('label_confidence')}` | **Fusion**: `{ev['fusion_mode']}`")

    if ds == "hdfs":
        st.subheader("HDFS Test Split — Ensemble vs. Individual Detectors (Operating Threshold Tuned on Validation Only)")
        rows = []
        ens = ev["test_metrics"]["ensemble"]
        rows.append({"Model": "FUSED ENSEMBLE", **{k: ens[k] for k in ["precision", "recall", "f1", "pr_auc", "fpr", "tp", "fp", "fn"]}})
        for dname, dm in ev["test_metrics"]["single_detectors"].items():
            rows.append({"Model": dname, **{k: dm[k] for k in ["precision", "recall", "f1", "pr_auc", "fpr", "tp", "fp", "fn"]}})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if ens.get("ci_95"):
            st.caption(f"Ensemble Test 95% Bootstrap CIs: {ens['ci_95']}")
    elif ds == "openstack":
        st.subheader("OpenStack Instance-Level Ranks (n=4 Injected Anomalies in Test)")
        st.dataframe(pd.DataFrame(ev["instance_level_test_metrics"]["injected_anomaly_ranks"]), width="stretch", hide_index=True)
        st.subheader("Coarse File-Level Separation (Val Normal2 Holdout vs Test Abnormal)")
        st.json(ev["coarse_file_level_separation"])
        st.subheader("Top-20 Manual Review Table")
        st.dataframe(pd.DataFrame(ev["top_20_review"]), width="stretch", hide_index=True)
    else:
        st.warning(ev.get("accuracy_claim", "Unlabelled dataset — proxy evaluation only."))
        st.subheader("Synthetic Injection Sanity Check (Explicitly Labelled Synthetic)")
        st.json(ev["synthetic_injection_test"])
        st.subheader("Top-20 Ranked Unusual-Behaviour Review Table")
        st.dataframe(pd.DataFrame(ev["top_20_review"]), width="stretch", hide_index=True)

    st.subheader("Temporal Stability Across Splits")
    st.dataframe(pd.DataFrame(ev["temporal_stability"]).T, width="stretch")

    st.subheader("Documented Domain Rules")
    st.dataframe(pd.DataFrame(ev["documented_rules"]), width="stretch", hide_index=True)


def page_live_tester(ds: str) -> None:
    st.header(f"Test Live Input (Read-Only Sandbox) — {DS_LABELS[ds]}")
    st.caption(
        "Paste raw log lines or upload a .log/.txt file to test LogPulse end-to-end against the frozen training-baseline models. "
        "This sandbox is strictly read-only and never modifies Day 1 Parquet artifacts or Drain3 templates."
    )

    bundle_path = PROCESSED_DIR / ds / "inference_bundle.joblib"
    if not bundle_path.exists():
        st.error(f"Frozen inference bundle not found at `{bundle_path}`. Run `python -m logpulse.inference.bundle` first.")
        return

    state_key = f"live_input_text_{ds}"
    if state_key not in st.session_state:
        st.session_state[state_key] = LIVE_EXAMPLES[ds]["anomaly"]

    b1, b2, b3 = st.columns([1, 1, 2])
    if b1.button("Load Normal Example", key=f"btn_norm_{ds}"):
        st.session_state[state_key] = LIVE_EXAMPLES[ds]["normal"]
    if b2.button("Load Anomalous Example", key=f"btn_anom_{ds}"):
        st.session_state[state_key] = LIVE_EXAMPLES[ds]["anomaly"]

    uploaded = st.file_uploader("Or upload a raw .log / .txt file", type=["log", "txt"], key=f"upl_{ds}")
    if uploaded is not None:
        st.session_state[state_key] = uploaded.getvalue().decode("utf-8", errors="replace")

    raw_text = st.text_area("Raw Log Lines (Input)", key=state_key, height=210)
    run_btn = st.button("Run Anomaly Detection", type="primary", key=f"run_{ds}")

    if run_btn or raw_text.strip():
        lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        if not lines:
            st.warning("Paste at least one raw log line above.")
            return

        bundle = load_inference_bundle(ds)
        res = score_raw_lines(ds, lines, bundle=bundle)

        st.subheader(f"Detection Output ({len(res['units'])} unit(s) from {len(res['parsed_lines'])} line(s))")
        for u in res["units"]:
            banner = f"**{'FLAGGED ANOMALY' if u['flagged'] else 'NORMAL'}** — `{u['unit_id']}` | Risk: **{u['risk_level'].upper()}** | Score: **{u['anomaly_score']:.4f}** (Threshold: `{u['operating_threshold']:.4f}`) | Category: `{u['anomaly_category']}`"
            if u["risk_level"] in ("critical", "high"):
                st.error(banner)
            elif u["risk_level"] == "medium":
                st.warning(banner)
            else:
                st.success(banner)

            st.write(u["explanation"])

            c1, c2 = st.columns([1, 2])
            with c1:
                fam_df = pd.DataFrame(
                    [{"Family": k, "Calibrated Score": (0.0 if v is None else v)} for k, v in u["family_scores"].items()]
                )
                fig = px.bar(
                    fam_df,
                    x="Family",
                    y="Calibrated Score",
                    range_y=[0, 1.05],
                    title="Per-Family Calibrated Scores",
                    color="Family",
                )
                fig.add_hline(y=u["operating_threshold"], line_dash="dash", line_color="red")
                st.plotly_chart(fig, width="stretch")

            with c2:
                st.dataframe(pd.DataFrame(u["detectors"]), width="stretch", hide_index=True)

        st.subheader("Parsed Log Lines & Matched Templates (`-1` = Unseen Template)")
        p_df = pd.DataFrame([
            {
                "line_no": r["line_no"],
                "parse_status": r["parse_status"],
                "timestamp": r["timestamp"],
                "timestamp_quality": r["timestamp_quality"],
                "level": r["level_norm"],
                "entity_id": r["entity_id"],
                "template_id": r["template_id"],
                "template": r["template"],
                "value": r["value"],
                "message": r["message"][:120],
            }
            for r in res["parsed_lines"]
        ])
        st.dataframe(p_df, width="stretch", hide_index=True)

        rca_rep = RCAEngine(processed_root=PROCESSED_DIR).analyze_raw_lines(
            lines, dataset_name=ds, score_result=res
        ).to_dict()
        st.subheader(
            f"Root Cause Analysis ({ds.upper()}) — {rca_rep['total_incidents']} Incident(s) / "
            f"{rca_rep['total_anomalous_blocks']} Anomalous Unit(s)"
        )
        if not rca_rep["incidents"]:
            st.info(f"No anomalous {ds.upper()} units require root cause investigation.")
        else:
            for inc_res in rca_rep["incidents"]:
                inc = inc_res["incident"]
                hdr = (
                    f"{inc_res['incident_id']} — {inc_res['primary_root_cause']} "
                    f"| Confidence: {inc_res['confidence_level'].upper()} ({inc_res['confidence_score']:.2f}) "
                    f"| Units: {', '.join(inc['block_ids'])}"
                )
                with st.expander(hdr, expanded=True):
                    st.write(inc_res["investigation_summary"])
                    st.write(f"**Event Sequence:** `{inc['sequence_summary']}`")
                    st.write(f"**Components:** {', '.join(inc['components']) or 'N/A'}")
                    if inc_res["rule_matches"]:
                        st.write("**Matched Investigation Rules:**")
                        st.dataframe(
                            pd.DataFrame([
                                {
                                    "Rule ID": r["rule_id"],
                                    "Rule": r["rule_name"],
                                    "Matches": len(r["matched_log_ids"]),
                                    "Rationale": r["rationale"],
                                }
                                for r in inc_res["rule_matches"]
                            ]),
                            width="stretch",
                            hide_index=True,
                        )
                    st.write("**Ranked Root Cause Candidates:**")
                    st.dataframe(
                        pd.DataFrame([
                            {
                                "Rank": c["rank"],
                                "Root Cause Candidate": c["title"],
                                "Confidence": c["confidence_level"].upper(),
                                "Score": c["evidence_score"],
                                "Explanation": c["explanation"],
                            }
                            for c in inc_res["candidates"]
                        ]),
                        width="stretch",
                        hide_index=True,
                    )
                    st.write("**Preserved Original Log Evidence:**")
                    st.dataframe(
                        pd.DataFrame([
                            {
                                "log_id": e["log_id"],
                                "timestamp": e["timestamp"],
                                "severity": e["severity"],
                                "component": e["component"],
                                "unit_entity": e["block_id"],
                                "template_id": e["template_id"],
                                "original_message": e["raw_line"],
                            }
                            for e in inc["evidence_items"]
                        ]),
                        width="stretch",
                        hide_index=True,
                    )
                    if inc["surrounding_events"]:
                        st.write("**Surrounding Log Context:**")
                        st.dataframe(
                            pd.DataFrame([
                                {
                                    "relation": s["relation"],
                                    "offset_s": s["offset_seconds"],
                                    "log_id": s["log_id"],
                                    "unit_entity": s["block_id"],
                                    "original_message": s["raw_line"],
                                }
                                for s in inc["surrounding_events"]
                            ]),
                            width="stretch",
                            hide_index=True,
                        )
                    if inc_res.get("prevention_measures"):
                        st.write("**Recommended Prevention Measures (Grounded in RCA Findings):**")
                        _render_prevention_table(inc_res["prevention_measures"])

            if rca_rep.get("prevention_summary"):
                st.subheader("Consolidated Prevention & Mitigation Plan")
                _render_prevention_table(rca_rep["prevention_summary"])

            _render_rca_download_buttons(rca_rep, key_prefix=f"live_rca_{ds}")


def page_day1_insights(ds: str) -> None:
    st.header(f"Day 1 Checkpoint & Insights — {DS_LABELS[ds]}")
    st.caption(
        'Day 1 Checkpoint: "Show us how you explored the logs, what key patterns you found, and what early signals indicate risk."'
    )

    ins_path = PROCESSED_DIR / "day1_insights.json"
    if not ins_path.exists():
        st.error("`day1_insights.json` not found. Run `python run_agent.py --mode checkpoint` first.")
        return

    payload = load_json(str(ins_path))
    d = payload["datasets"][ds]
    exp = d["exploration"]
    bm = d["baseline_metrics"]
    vol = bm["log_volume_per_bucket"]

    st.subheader("1. Early-Warning Risk Signals Summary")
    st.info(d["early_warning_signal_summary"])

    st.subheader("2. How We Explored the Logs & Data Quality Findings")
    for note in exp["data_quality_findings"]:
        st.write(f"- {note}")

    st.subheader("3. Baseline Metrics (Volume, Error/Warn Rate, Latency / Duration)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Median Volume ({bm['bucket_seconds']}s)", f"{vol['median']:,.1f}")
    c2.metric("Max Volume Burst", f"{vol['max']:,.0f}")
    er = bm["error_rate_per_bucket"]
    wr = bm["warn_rate_per_bucket"]
    if er["available"]:
        c3.metric("Error Rate (mean / max)", f"{er['mean']:.3f} / {er['max']:.3f}")
    elif wr["available"]:
        c3.metric("Warn Rate (mean / max)", f"{wr['mean']:.3f} / {wr['max']:.3f}")
    else:
        c3.metric("Severity Rate", "N/A (no field)")

    num = bm["response_time_or_numeric_metric"]
    if num.get("available"):
        c4.metric(f"{num['metric_name']} (median / max)", f"{num['median']:,.1f} / {num['max']:,.1f} {num['unit']}")
    else:
        c4.metric("Response Time / Resource", "Not in raw logs")

    st.subheader("4. Key Events Discovered (Errors, Restarts, Slow Requests, Timeouts, Security)")
    ke = d["key_events"]
    ev_rows = []
    for k, v in ke.items():
        ex = v["top_examples"][0]["template"] if v.get("top_examples") else v.get("note", "-")
        ev_rows.append(
            {
                "Category": v["label"],
                "Total Events": v["total_events"],
                "Matching Templates": "-" if v["template_count"] is None else str(v["template_count"]),
                "Representative Pattern / Note": ex,
            }
        )
    st.dataframe(pd.DataFrame(ev_rows), width="stretch", hide_index=True)

    st.subheader("5. Affected Services & Components (Flagged Anomalies)")
    svc_rows = d["affected_services"]
    if svc_rows:
        st.dataframe(pd.DataFrame(svc_rows), width="stretch", hide_index=True)
    else:
        st.info("No flagged anomalies in this dataset.")

    st.subheader("6. Top Anomalies & Supporting Evidence Snippets")
    for a in d["top_anomalies"][:5]:
        with st.expander(
            f"[{a['risk_level'].upper()}] {a['unit_id']} | service={a['service_or_component']} | score={a['anomaly_score']:.4f}"
        ):
            st.write(a["explanation"])
            if a["evidence_snippets"]:
                st.dataframe(pd.DataFrame(a["evidence_snippets"]), width="stretch", hide_index=True)


def _render_prevention_table(measures: list[dict]) -> None:
    if not measures:
        st.info("No prevention measures triggered.")
        return
    st.dataframe(
        pd.DataFrame([
            {
                "Priority": m["priority"].upper(),
                "Prevention Measure": m["title"],
                "Target Component": m["target_component"],
                "Incidents": m["affected_incidents_count"],
                "Blocks": m["affected_blocks_count"],
                "Action": m["action"],
                "Verification": m["verification"],
            }
            for m in measures
        ]),
        width="stretch",
        hide_index=True,
    )


def _render_rca_download_buttons(report_dict: dict, key_prefix: str) -> None:
    st.subheader("Download RCA & Prevention Report")
    d1, d2, d3 = st.columns(3)
    ds_name = report_dict.get("dataset_name", "hdfs")
    d1.download_button(
        label="Download Markdown (.md)",
        data=render_rca_markdown(report_dict),
        file_name=f"logpulse_{ds_name}_rca_report.md",
        mime="text/markdown",
        key=f"{key_prefix}_dl_md",
    )
    d2.download_button(
        label="Download HTML Report (.html)",
        data=render_rca_html(report_dict),
        file_name=f"logpulse_{ds_name}_rca_report.html",
        mime="text/html",
        key=f"{key_prefix}_dl_html",
    )
    d3.download_button(
        label="Download JSON (.json)",
        data=render_rca_json(report_dict),
        file_name=f"logpulse_{ds_name}_rca_report.json",
        mime="application/json",
        key=f"{key_prefix}_dl_json",
    )


@st.cache_data
def run_cached_dataset_rca(dataset_name: str, split: str, limit: int, unit_filter: str) -> dict:
    units = [b.strip() for b in unit_filter.split(",") if b.strip()] or None
    return RCAEngine(processed_root=PROCESSED_DIR).analyze_processed(
        dataset_name=dataset_name,
        split=split,
        block_ids=units,
        limit=limit,
    ).to_dict()


def page_rca(ds: str) -> None:
    st.header(f"Root Cause Analysis (RCA) — {DS_LABELS[ds]}")

    c1, c2, c3 = st.columns(3)
    split = c1.selectbox("Split", ["test", "val", "train", "all"], index=0)
    limit = c2.slider("Max Anomalous Units to Correlate", min_value=10, max_value=300, value=60, step=10)
    unit_filter = c3.text_input("Optional Unit / Entity ID(s) (comma-separated)", value="")

    report = run_cached_dataset_rca(ds, split, limit, unit_filter)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Anomalous Units Analyzed", report["total_anomalous_blocks"])
    m2.metric("Correlated Incidents", report["total_incidents"])
    m3.metric("Unknown / Insufficient", report["unknown_or_insufficient_count"])
    m4.metric("Evidence Source", report["source_mode"])

    incidents = report.get("incidents", [])
    if not incidents:
        st.warning("No incidents found for the selected filter.")
        return

    _render_rca_download_buttons(report, key_prefix=f"page_rca_{ds}")

    if report.get("prevention_summary"):
        st.subheader("Consolidated Prevention & Mitigation Plan (Based on RCA Findings)")
        _render_prevention_table(report["prevention_summary"])

    st.subheader("Correlated Incidents")

    rows = [
        {
            "Incident": r["incident_id"],
            "Units": len(r["incident"]["block_ids"]),
            "Unit / Entity IDs": ", ".join(r["incident"]["block_ids"][:3]) + ("..." if len(r["incident"]["block_ids"]) > 3 else ""),
            "Risk": r["incident"]["risk_level"].upper(),
            "Confidence": r["confidence_level"].upper(),
            "Score": r["confidence_score"],
            "Primary Root Cause": r["primary_root_cause"],
            "Matched Rules": len(r["rule_matches"]),
        }
        for r in incidents
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    chosen_id = st.selectbox("Inspect Incident", [r["incident_id"] for r in incidents])
    sel = next(r for r in incidents if r["incident_id"] == chosen_id)
    inc = sel["incident"]

    st.subheader(f"{sel['incident_id']} — {sel['primary_root_cause']}")
    st.info(sel["investigation_summary"])
    st.write(f"**Correlation Reasons:** {'; '.join(inc['correlation_reasons'])}")
    st.write(f"**Components:** {', '.join(inc['components']) or 'N/A'} | **Endpoints / IPs:** {', '.join(inc['shared_datanodes']) or 'N/A'}")
    st.write(f"**Ordered Event Sequence:** `{inc['sequence_summary']}`")

    if sel["rule_matches"]:
        st.subheader("Matched Investigation Rules")
        st.dataframe(pd.DataFrame(sel["rule_matches"]), width="stretch", hide_index=True)

    st.subheader("Ranked Root Cause Candidates")
    st.dataframe(
        pd.DataFrame([
            {
                "Rank": c["rank"],
                "Candidate": c["title"],
                "Confidence": c["confidence_level"].upper(),
                "Evidence Score": c["evidence_score"],
                "Matched Rules": ", ".join(c["matched_rules"]) or "-",
                "Explanation": c["explanation"],
            }
            for c in sel["candidates"]
        ]),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Preserved Evidence & Event Timeline")
    st.dataframe(
        pd.DataFrame([
            {
                "log_id": e["log_id"],
                "timestamp": e["timestamp"],
                "severity": e["severity"],
                "component": e["component"],
                "block_id": e["block_id"],
                "stage": e["event_stage"],
                "template_id": e["template_id"],
                "original_message": e["raw_line"],
            }
            for e in inc["evidence_items"]
        ]),
        width="stretch",
        hide_index=True,
    )

    if inc["surrounding_events"]:
        st.subheader("Surrounding Log Events")
        st.dataframe(
            pd.DataFrame([
                {
                    "relation": s["relation"],
                    "offset_s": s["offset_seconds"],
                    "log_id": s["log_id"],
                    "block_id": s["block_id"],
                    "component": s["component"],
                    "original_message": s["raw_line"],
                }
                for s in inc["surrounding_events"]
            ]),
            width="stretch",
            hide_index=True,
        )

    if sel.get("prevention_measures"):
        st.subheader("Recommended Prevention Measures (Incident-Specific)")
        _render_prevention_table(sel["prevention_measures"])


@st.cache_data(ttl=30)
def _ollama_models() -> tuple[bool, str, list[str]]:
    client = OllamaClient()
    try:
        return True, "ok", client.list_models()
    except Exception as exc:  # noqa: BLE001 - any connection problem means "offline"
        return False, f"Ollama is not reachable at {client.host} ({exc}).", []


def page_ai_assistant(ds: str) -> None:
    st.header(f"🤖 AI Assistant (Local LLM) — {DS_LABELS[ds]}")
    st.caption(
        "Ask questions about this dataset's anomalies, root causes and fixes. Answers come from a "
        "local Ollama model and are grounded only in LogPulse's RCA findings. No data leaves this machine."
    )

    ok, msg, models = _ollama_models()
    if not ok or not models:
        st.error("The local LLM is offline. " + (msg if not ok else "No Ollama models are installed."))
        st.markdown(
            "To enable the assistant: install Ollama from https://ollama.com, run "
            "`ollama pull qwen3:8b`, then refresh this page."
        )
        return

    default_model = OllamaClient().model
    model = st.selectbox(
        "Local model",
        models,
        index=models.index(default_model) if default_model in models else 0,
        key="ai_model",
    )

    # Grounding context: the dataset's RCA findings, plus optional user-supplied logs.
    report = run_cached_dataset_rca(ds, "test", 60, "")
    logs_key = f"ai_userlogs_{ds}"
    with st.expander("Add your own log lines to the conversation (optional)"):
        raw = st.text_area("Paste raw log lines", key=f"ai_logs_text_{ds}", height=150)
        b1, b2 = st.columns(2)
        if b1.button("Analyze and add to context", key=f"ai_logs_add_{ds}"):
            lines = [ln for ln in raw.splitlines() if ln.strip()]
            if lines:
                with st.spinner("Running anomaly detection and RCA on your logs..."):
                    st.session_state[logs_key] = RCAEngine(processed_root=PROCESSED_DIR).analyze_raw_lines(
                        lines, dataset_name=ds
                    ).to_dict()
            else:
                st.warning("Paste at least one log line first.")
        if st.session_state.get(logs_key) is not None:
            st.success(f"Your logs are included: {st.session_state[logs_key]['total_incidents']} incident(s) found.")
            if b2.button("Remove my logs", key=f"ai_logs_rm_{ds}"):
                st.session_state.pop(logs_key, None)
                st.rerun()

    context = build_assistant_context(
        report,
        detection_threshold=load_operating_threshold(ds, PROCESSED_DIR),
        user_logs_report=st.session_state.get(logs_key),
    )
    with st.expander("What the assistant can see (grounding context)"):
        st.json(context)

    hist_key = f"ai_chat_{ds}"
    history: list[dict] = st.session_state.setdefault(hist_key, [])

    st.write("**Suggested questions:**")
    cols = st.columns(2)
    picked = None
    for i, q in enumerate(suggested_questions(ds)):
        if cols[i % 2].button(q, key=f"ai_q_{ds}_{i}", width="stretch"):
            picked = q
    typed = st.chat_input("Ask anything about these logs and incidents...")
    question = typed or picked

    for m in history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("warning"):
                st.warning(m["warning"])

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            st.caption(f"Answering with {model} on this machine. On a CPU-only laptop the first answer can take a few minutes.")
            answer = None
            try:
                answer = st.write_stream(stream_answer(context, history, question, client=OllamaClient(model=model)))
            except Exception as exc:  # noqa: BLE001 - show any LLM failure to the user
                st.error(f"The local LLM request failed: {exc}")
            if isinstance(answer, list):
                answer = "".join(str(a) for a in answer)
            if answer:
                warn = grounding_warning(answer, context)
                if warn:
                    st.warning(warn)
                history.append({"role": "user", "content": question})
                history.append({"role": "assistant", "content": answer, "warning": warn})

    if history and st.button("Clear chat", key=f"ai_clear_{ds}"):
        st.session_state[hist_key] = []
        st.rerun()


def main() -> None:
    st.sidebar.title("LogPulse DAHAD")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Day 1 Checkpoint & Insights",
            "Service Distribution",
            "Metric Trends",
            "Anomaly Timeline",
            "Anomaly Detail with Evidence",
            "Root Cause Analysis (RCA)",
            "Evaluation & Rules",
            "Test Live Input",
            "AI Assistant (Local LLM)",
        ],
    )
    ds = st.sidebar.selectbox("Dataset", DATASETS, format_func=lambda x: DS_LABELS[x])

    if page == "Overview":
        page_overview()
    elif page == "Day 1 Checkpoint & Insights":
        page_day1_insights(ds)
    elif page == "Service Distribution":
        page_service_distribution(ds)
    elif page == "Metric Trends":
        page_metric_trends(ds)
    elif page == "Anomaly Timeline":
        page_anomaly_timeline(ds)
    elif page == "Anomaly Detail with Evidence":
        page_anomaly_detail(ds)
    elif page == "Root Cause Analysis (RCA)":
        page_rca(ds)
    elif page == "Evaluation & Rules":
        page_evaluation(ds)
    elif page == "Test Live Input":
        page_live_tester(ds)
    elif page == "AI Assistant (Local LLM)":
        page_ai_assistant(ds)


if __name__ == "__main__":
    main()
