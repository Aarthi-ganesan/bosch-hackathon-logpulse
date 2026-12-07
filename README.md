# LogPulse — Domain-Adaptive Hybrid Anomaly Detection (DAHAD)

**LogPulse** is an end-to-end, evidence-backed log anomaly detection and early-warning system built for the **Bosch Hackathon**. It ingests raw system logs across four distinct LogHub domains (**HDFS**, **OpenStack**, **Apache**, and **Linux**), mines structured event templates with Drain3, runs four complementary detector families calibrated strictly on training baselines, fuses scores per domain, links every alert to verifiable raw log evidence, and serves both an interactive 7-page **Streamlit dashboard** and a **live log-scoring sandbox**.

---

## Core Principles

1. **Strict Dataset Isolation** — Every dataset runs an independent parsing, unit-construction, detection, calibration, and fusion pipeline. Uncalibrated scores are never compared across domains, and events are never correlated across unrelated datasets.
2. **Strict Label Separation** — Ground-truth labels live exclusively in `labels.parquet` and are never merged into feature tables (`event_windows.parquet` / `unit_template_counts.parquet`).
3. **Zero Data Leakage** — Drain3 templates, statistical baselines, Isolation Forest / PCA models, pattern transition tables, and score calibrators are fitted on training data only.
4. **Honest Evaluation** — Outputs represent **anomaly detection and early-warning indicators**, not timestamped failure prediction. Accuracy/F1 metrics are reported only where strong labels exist (HDFS); weak/unlabelled datasets report rank analysis, manual top-20 review, and clearly labelled synthetic sanity checks.
5. **Verifiable Evidence** — Every flagged anomaly links directly to real supporting log lines (`evidence_records.parquet`) and deterministic, value-grounded explanations (observed value, training baseline, deviation, and fired detectors).

---

## Real-Data Quality Findings Built Into the Pipeline

Inspecting each raw dataset before modeling uncovered domain quirks that would have quietly corrupted results if ignored:

- **Linux (`named` UTC offset):** One chrooted service (`named[PID]`) logged in UTC while the host used US Eastern local time, creating 84 artificial 4h/5h backward timestamp jumps. Adjusting `named` timestamps to local time (EDT/EST) reduced backward jumps >60s from **84 → 0** (`timestamp_quality="tz_adjusted"`).
- **OpenStack (date leakage & zero `ERROR` lines):** The abnormal file (`2017-05-14`) is trivially separable from the normal files (`2017-05-16/17`) by date or filename alone, and contains **0 `ERROR` lines**. We ban source filenames and absolute dates as features and detect anomalies strictly from behavioral/latency patterns.
- **HDFS (Drain3 similarity threshold):** Default Drain3 `sim_th=0.5` merged `PacketResponder ... terminating` (normal) with `PacketResponder ... Interrupted.` (anomalous). Raising `sim_th` to `0.85` and learning on the first 500k lines separated them cleanly with only `0.0014%` unseen templates across 10.68M subsequent lines.
- **Apache (headerless continuation lines):** 4,478 lines (`script not found or unable to stat`) lacked standard Apache timestamp headers. Rather than dropping them, the parser tags them as `parse_status="continuation"` inheriting the preceding timestamp (`timestamp_quality="inherited"`), achieving **100% parse coverage**.

---

## Pipeline Architecture

```text
Raw Logs (HDFS / OpenStack / Apache / Linux)
   │
   ▼
1. Domain Adapters + Drain3 Template Miner  (parse_logs.py)
   └─ Regex parsing, dynamic masking (<IP>, <BLK>, <UUID>, <NUM>, <PATH>),
      structured_logs.parquet + templates.parquet
   │
   ▼
2. Unit Builder  (build_units.py)
   ├─ HDFS:      per-block entities (blk_*)
   ├─ OpenStack: per-VM entities (instance UUID) + 5-min windows
   └─ Apache / Linux: 1-hour time windows
   │
   ▼
3. Four-Family Hybrid Detectors  (run_detection_pipeline.py)
   ├─ Statistical: rolling / baseline z-score, IQR, template JSD
   ├─ ML:          Isolation Forest + PCA reconstruction on template-count vectors
   ├─ Pattern:     unseen templates (template_id == -1) + rare template transitions
   └─ Rule:        justified domain rules with explicit rationale & critical override
   │
   ▼
4. Training-Baseline Calibration & Per-Dataset Fusion
   ├─ HDFS:  validation-tuned weights (evaluated once on held-out test split)
   └─ Other: untuned equal rank-average + manual top-20 review
   │
   ▼
5. Evidence & Explanations  →  anomaly_results.parquet + evidence_records.parquet
   │
   ▼
6. Serving  →  7-Page Streamlit Dashboard (app/dashboard.py) & Live Scorer (score_input.py)
```

---

## Dataset Coverage & Verified Results

| Dataset | Total Logs | Parse Rate | Templates | Unit Granularity | Flagged Anomalies | Evidence Records | Headline Evaluation |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **HDFS** | 11,175,629 | 100.0% | 37 | Block entity (`575,061` blocks) | 17,998 | 51,044 | **Test F1 = 0.9090** (95% CI `[0.8991, 0.9174]`), **PR-AUC = 0.9333**, Precision = `0.8699`, Recall = `0.9518`, FPR = `0.00211` (+5.66 F1 over best single detector `ml_pca_recon` at `0.8524`) |
| **OpenStack** | 207,820 | 100.0% | 74 | VM entity (`2,069` VMs) + `357` 5m windows | 47 | 141 | All 4 injected slow-VM anomalies ranked **#9–#12** of 198 test VMs (untuned ensemble PR-AUC = `0.2667`; `rule_openstack_extreme_latency` alone: Recall = `1.00`, PR-AUC = `0.8000`) |
| **Apache** | 56,482 | 100.0%* | 30 | 1-hour windows (`3,449` windows) | 241 | 723 | Unlabelled — flagged Nov 2005 `mod_jk` crash storms; `100%` recovery on synthetic volume-burst & unseen-template sanity checks |
| **Linux** | 25,567 | 100.0% | 324 | 1-hour windows (`1,118` windows) | 18 | 51 | Unlabelled — Rank #1 caught `rpc.statd` format-string exploit, Rank #2 caught `sshd` brute-force burst; `100%` synthetic sanity-check recovery |

*\*Apache strict header parse rate is `92.07%`; including the 4,478 tagged continuation lines gives `100.0%` total coverage.*

---

## Quickstart (Works Immediately After `git clone`)

Lightweight processed artifacts (`anomaly_results.parquet`, `evidence_records.parquet`, `metric_trends.parquet`, `anomaly_timeline.parquet`, `templates.parquet`, JSON reports, and frozen `inference_bundle.joblib` models) are included in the repository so you can launch the dashboard and test live logs right away without downloading the ~24.5 GB raw LogHub datasets.

### 1. Create a Virtual Environment & Install Dependencies

```powershell
git clone https://github.com/Parit-gupta/Bosch_Hackathon.git
cd Bosch_Hackathon
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r logpulse\requirements.txt
```

### 2. Launch the Interactive Streamlit Dashboard

```powershell
cd logpulse
streamlit run app\dashboard.py
```

The dashboard includes **8 pages**:
1. **Overview** — Total logs, errors, warnings, parse rates, and top templates per dataset.
2. **Day 1 Checkpoint & Insights** — Data-quality findings, key operational events (errors, restarts, slow requests, timeouts, resource/security), baseline metrics, affected services, and top evidence snippets.
3. **Service Distribution** — Component/service breakdown and severity distributions.
4. **Metric Trends** — Time-series log volume, error rate, and early-warning bursts.
5. **Anomaly Timeline** — Anomaly score progression and risk-level timeline.
6. **Anomaly Detail with Evidence** — Drill-down into individual flagged units with supporting log lines and grounded explanations.
7. **Evaluation & Rules** — Honest per-dataset metrics, ensemble vs single-detector comparisons, documented rules, and caveats.
8. **Test Live Input** — Paste raw logs or load sample files to score them live with the frozen inference bundles.

### 3. Run the Day 1 LogAnalysisAgent or Live Log Scorer

```powershell
cd logpulse
# Export Day 1 insights JSON & checkpoint markdown report (DAY1_INSIGHTS_REPORT.md)
python run_agent.py --mode checkpoint

# Query individual datasets via the agent
python run_agent.py --mode explore --dataset hdfs
python run_agent.py --mode metrics --dataset openstack
python run_agent.py --mode anomalies --dataset linux --top-k 5

# Readable formatted live anomaly detection on sample logs
python score_input.py --dataset hdfs --file samples\hdfs_demo.log
python score_input.py --dataset openstack --file samples\openstack_demo.log
python score_input.py --dataset apache --file samples\apache_demo.log
python score_input.py --dataset linux --file samples\linux_demo.log
```

You can also score inline log text or pipe stdin:

```powershell
Get-Content samples\hdfs_demo.log | python score_input.py --dataset hdfs
```

### 4. Run Tests

```powershell
cd logpulse
pytest tests\test_schemas.py tests\test_agent_and_insights.py
```

> **Note:** `tests/test_schemas.py` and `tests/test_agent_and_insights.py` run out of the box after cloning. `tests/test_units.py` and `tests/test_evidence_and_eval.py` (which verify all 51,044 HDFS evidence `log_id`s against the full structured logs) require regenerating the large local Parquet tables from raw LogHub datasets (all **42/42** tests pass locally on the full data).

---

## Reproducing the Full Pipeline from Raw LogHub Data

Large raw and intermediate files (`logpulse/data/raw/`, `structured_logs*`, `detector_scores.parquet`, `event_windows.parquet`, `unit_template_counts.parquet`, `labels.parquet`) are excluded via `.gitignore`. To rebuild everything from scratch, place the LogHub raw datasets under `logpulse/data/raw/{hdfs,openstack,apache,linux}` and run:

```powershell
cd logpulse
python parse_logs.py --dataset all
python build_units.py --dataset all
python run_detection_pipeline.py --dataset all
pytest tests\
```

---

## Repository Structure

```text
Bosch_Hackathon/
├── README.md
├── .gitignore
└── logpulse/
    ├── DAY1_INSIGHTS_REPORT.md        # Day 1 Checkpoint findings, key events, metrics & signals
    ├── DAY2_HANDOFF.md              # Frozen Day 1 → Day 2 agent interface contract
    ├── requirements.txt             # Pinned Python dependencies
    ├── parse_logs.py                # CLI: profiling + parsing + Drain3 template mining
    ├── build_units.py               # CLI: entity/window unit builder + label separation
    ├── run_detection_pipeline.py    # CLI: EDA, 4 detector families, fusion, eval, evidence, bundles
    ├── run_agent.py                 # CLI: LogAnalysisAgent (explore, metrics, anomalies, checkpoint)
    ├── score_input.py               # CLI: formatted live log anomaly scorer
    ├── export_spec_view.py          # Helper to export spec-aligned views
    ├── app/
    │   └── dashboard.py             # 8-page read-only Streamlit dashboard + insights + live tester
    ├── configs/
    │   ├── default.yaml             # Shared defaults & seeds
    │   ├── hdfs.yaml                # HDFS adapter, Drain3 (sim_th=0.85), entity config
    │   ├── openstack.yaml           # OpenStack adapter, VM+window & anti-leakage config
    │   ├── apache.yaml              # Apache adapter & continuation-line config
    │   └── linux.yaml               # Linux adapter & named UTC-offset correction config
    ├── samples/
    │   ├── hdfs_demo.log            # Demo HDFS log (normal block + anomalous block)
    │   ├── openstack_demo.log       # Demo OpenStack log
    │   ├── apache_demo.log          # Demo Apache log
    │   └── linux_demo.log           # Demo Linux log
    ├── src/logpulse/
    │   ├── adapters/                # Per-dataset log parsers (hdfs, openstack, apache, linux)
    │   ├── agent/                   # Day 1 LogAnalysisAgent & checkpoint insights exporter
    │   ├── common/                  # Frozen PyArrow schemas, IO helpers, manifests
    │   ├── parsing/                 # Dataset profiler, Drain3 miner, chunked parser
    │   ├── units/                   # Entity & time-window aggregation
    │   ├── detectors/               # statistical.py, ml.py, pattern.py, rules.py
    │   ├── fusion/                  # Training-baseline calibration & per-dataset fusion
    │   ├── evaluation/              # Metrics, proxy evaluation, EDA time-series trends
    │   ├── evidence/                # Streaming evidence attachment & grounded explanations
    │   └── inference/               # Frozen live inference bundle serializer & scorer
    ├── data/processed/
    │   ├── day1_summary.json        # Cross-dataset summary JSON
    │   ├── day1_insights.json       # Key events, baseline metrics, services & top evidence JSON
    │   └── {hdfs,openstack,apache,linux}/
    │       ├── anomaly_results.parquet
    │       ├── evidence_records.parquet
    │       ├── metric_trends.parquet
    │       ├── anomaly_timeline.parquet
    │       ├── templates.parquet
    │       ├── inference_bundle.joblib
    │       └── *.json               # Profiles, parse/unit/EDA/eval reports & manifests
    └── tests/
        ├── test_agent_and_insights.py
        ├── test_schemas.py
        ├── test_units.py
        └── test_evidence_and_eval.py
```

---

## Day 2 Handoff

Downstream Day 2 agents (Incident Correlation, Advisor, Triage) consume only the precomputed artifacts under `logpulse/data/processed/` without touching raw logs. See [`logpulse/DAY2_HANDOFF.md`](logpulse/DAY2_HANDOFF.md) for the exact table schemas, primary/foreign keys, and guardrails.
