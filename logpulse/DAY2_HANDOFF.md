# LogPulse — Day 1 to Day 2 Handoff Note

Day 2 agents (Incident Correlation, Advisor, Triage) consume **only** the precomputed files under `e:\Bosch\logpulse\data\processed\` without needing to touch raw logs.

## Per-Dataset Directory (`data/processed/<dataset>/`)
Datasets: `hdfs`, `openstack`, `apache`, `linux` (strictly independent pipelines; never compare uncalibrated scores across datasets, and never correlate events across unrelated datasets).

| File | Primary / Join Keys | Purpose for Day 2 Agents |
| --- | --- | --- |
| `anomaly_results.parquet` | PK `anomaly_id`, FK `unit_id`, `evidence_ids[]`, `dataset_name` | Shared output interface of flagged anomalies with calibrated `anomaly_score` `[0,1]`, `risk_level`, per-family scores (`s_statistical`, `s_ml`, `s_pattern`, `s_rule`), `detection_methods`, `rule_override`, `explanation`, and `split`. |
| `evidence_records.parquet` | PK `evidence_id`, FK `anomaly_id`, FK `log_id` | Self-contained supporting log lines (`timestamp`, `message`, `template_id`, `observed_value`, `baseline_value`, `deviation`, `detector_name`, `reason`) so Day 2 agents do **not** need `structured_logs`. |
| `event_windows.parquet` | PK `unit_id` | Unit-level scalar summaries (`n_logs`, `n_error`, `n_warn`, `n_unique_templates`, `n_new_templates`, `duration_s`, `value_mean`, `value_max`, `split`, `is_baseline`). Strictly label-free. |
| `unit_template_counts.parquet` | FK `unit_id`, `template_id` | Long-format per-unit template frequencies. |
| `templates.parquet` | Composite PK `(dataset_name, template_id)` | Mined Drain3 templates with `count_total`, `count_train`, `level_distribution`, `miner_version`, and `config_hash`. |
| `detector_scores.parquet` | FK `unit_id`, `detector_name` | Full raw + calibrated scores and thresholds for every detector across every unit. |
| `labels.parquet` | `(dataset_name, label_level, unit_key)` | Ground-truth labels kept strictly separate from features (`hdfs`: 575,061 strong block labels; `openstack`: 3 weak file labels + 2,069 strong instance labels with 4 anomalous UUIDs; `apache`/`linux`: empty). |
| `evaluation_report.json` | — | Honest per-dataset metrics, ensemble vs single-detector comparisons, documented rules, synthetic injection sanity checks, top-20 review tables, and limitations. |
| `dataset_profile.json` & `parse_report.json` | — | Verified schemas, regexes, parse rates, assumptions, and unit decisions. |
| `metric_trends.parquet` & `anomaly_timeline.parquet` | `bucket_start` / `bucket` | Precomputed time-series aggregates read directly by the Streamlit dashboard. |
| `run_manifest.json` / `units_manifest.json` / `detection_manifest.json` | — | Reproducibility hashes, library versions, random seeds, and row counts. |

## Cross-Dataset Overview (`data/processed/day1_summary.json`)
Single JSON summary of all four datasets (totals, parse rates, time ranges, headline evaluations, early-warning bursts, and caveats).

## Guardrails for Day 2 Agents
1. Correlate events **only within one dataset** where shared evidence exists (same `entity_id`, same `service_or_component`, overlapping time window).
2. Generate answers strictly from `evidence_records.parquet` and `anomaly_results.parquet` — never invent metrics, causes, or cross-dataset links.
3. Describe Day 1 outputs as **anomaly detection / early-warning indicators**, not timestamped failure predictions.
