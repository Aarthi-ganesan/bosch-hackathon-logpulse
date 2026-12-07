# LogPulse — Day 1 Findings, Key Events & Checkpoint Report

> **Day 1 Checkpoint:** *"Show us how you explored the logs, what key patterns you found, and what early signals indicate risk."*

---

## 1. Executive Summary (Across 4 Isolated LogHub Datasets)

| Dataset | Logs Parsed | Parse Rate | Templates | Flagged Anomalies | Top Affected Service | Primary Early-Warning Signal |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **HDFS** | 11,175,629 | 100.0% | 37 | 17,998 | `dfs.FSNamesystem` (10,182) | Exception templates, replica deviation, unseen templates |
| **OPENSTACK** | 207,820 | 100.0% | 74 | 47 | `nova-compute:nova.compute.manager` (34) | VM spawn/lifecycle latency spikes (>20.4s baseline) |
| **APACHE** | 56,482 | 100.0% | 30 | 241 | `httpd` (241) | mod_jk worker fault storms, SIGTERM restarts, 300x-680x bursts |
| **LINUX** | 25,567 | 100.0% | 324 | 18 | `sshd(pam_unix)` (9) | rpc.statd exploit, SSH auth brute-force, kernel OOM kills |

---

## 2. How We Explored the Logs (Data-Quality Findings)

### HDFS (`2008-11-09T20:35:18` → `2008-11-11T11:16:28`)
- 100.0% parse success across 11,175,629 lines using chunked streaming parsing (56 parts).
- Raised Drain3 sim_th to 0.85 (500k learn window) to keep PacketResponder terminating separate from Interrupted. (0.0014% unseen on remaining 10.68M lines).
- HDFS contains 0 ERROR lines (only INFO and WARN), so detection relies on behavioral, template, replica, and exception patterns.

### OPENSTACK (`2017-05-14 19:39:01.445` → `2017-05-17 12:02:35.320`)
- 100.0% parse success across 207,820 lines including multi-line traceback continuations.
- Abnormal file (2017-05-14) is trivially separable from normal files (2017-05-16/17) by date/filename; both are strictly banned as features to prevent leakage.
- Abnormal file has 0 ERROR lines; anomalies are slow-VM latency/lifecycle deviations detected without relying on severity.

### APACHE (`2005-06-09T06:07:04` → `2006-02-28T03:49:01`)
- 100.0% coverage across 56,482 lines (92.07% strict header + 4,478 headerless 'script not found or unable to stat' lines preserved via timestamp inheritance).
- No ground-truth labels exist; evaluated with untuned equal rank-average, manual top-20 review, and explicitly labelled synthetic sanity checks.

### LINUX (`2005-06-09T06:06:17` → `2006-02-28T04:48:54`)
- 100.0% parse success across 25,567 lines after handling optional component headers.
- Corrected chrooted named[PID] UTC offset (-4h EDT / -5h EST), eliminating 84 artificial backward timestamp jumps (>60s) down to 0.
- Syslog carries no native severity field (severity_source=none); error rates are intentionally omitted rather than invented.

---

## 3. Key Events & Baseline Metrics Discovered

### HDFS
- **Volume Baseline (300s buckets, n=465):** median `8335.0`, p99 `223306.32`, max `379335.0` (burst threshold `223306.32`).
- **Warning Rate Baseline:** mean `0.1542`, p95 `0.7`, max `0.7145` (HDFS has 0 ERROR lines; track warn_rate instead.).
- **HDFS Block Size (value_max):** median `67,108,864.00` bytes, p95 `67,108,864.00`, max `67,108,864.00` bytes.

| Key Event Category | Event Count | Matching Templates | Example Pattern |
| :--- | ---: | ---: | :--- |
| Original Severity: ERROR / CRITICAL | 0 | - | `HDFS logs contain only INFO/WARN (0 ERROR lines).` |
| Original Severity: WARN | 362,793 | - | `From native log severity.` |
| Errors & Exceptions | 1,761,565 | 18 | `BLOCK* NameSystem.delete: <BLK> is added to invalidSet of <IP_PORT>` |
| Restarts & Lifecycle Events | 3,108,726 | 2 | `PacketResponder <NUM> for block <BLK> terminating` |
| Timeouts & Interruptions | 305 | 10 | `Exception in receiveBlock for block <BLK> java.io.IOException: Connection reset ` |
| Resource & Memory Events | 5,545 | 1 | `Unexpected error trying to delete block <BLK>. BlockInfo not found in volumeMap.` |

### OPENSTACK
- **Volume Baseline (300s buckets, n=357):** median `673.0`, p99 `710.76`, max `724.0` (burst threshold `751.0`).
- **Error Rate Baseline:** mean `0.0013`, p95 `0.0`, max `0.2`.
- **VM Spawn / Request Latency (value_max):** median `20.55` seconds, p95 `21.81`, max `51.59` seconds.

| Key Event Category | Event Count | Matching Templates | Example Pattern |
| :--- | ---: | ---: | :--- |
| Original Severity: ERROR / CRITICAL | 196 | - | `From native log severity.` |
| Original Severity: WARN | 3,118 | - | `From native log severity.` |
| Errors & Exceptions | 2,102 | 6 | `HTTP exception thrown: No instances found for any event` |
| Restarts & Lifecycle Events | 14,459 | 6 | `<INSTANCE> VM Resumed (Lifecycle Event)` |
| Slow Requests & Latency | 113,107 | 14 | `<IP> "GET <PATH> HTTP/<NUM>" status: <NUM> len: <NUM> time: <NUM>` |
| Resource & Memory Events | 15,900 | 13 | `<INSTANCE> Attempting claim: memory <NUM> MB, disk <NUM> GB, vcpus <NUM> CPU` |

### APACHE
- **Volume Baseline (3600s buckets, n=3449):** median `2.0`, p99 `290.52`, max `1359.0` (burst threshold `290.52`).
- **Error Rate Baseline:** mean `0.9247`, p95 `1.0`, max `1.0`.
- **Response Time / Telemetry:** Raw APACHE logs do not contain numeric response-time or CPU/memory telemetry columns.

| Key Event Category | Event Count | Matching Templates | Example Pattern |
| :--- | ---: | ---: | :--- |
| Original Severity: ERROR / CRITICAL | 38,081 | - | `From native log severity.` |
| Original Severity: WARN | 168 | - | `From native log severity.` |
| Errors & Exceptions | 13,566 | 10 | `script not found or unable to stat` |
| Restarts & Lifecycle Events | 14,555 | 6 | `jk2_init() Found child <NUM> in scoreboard slot <NUM>` |
| Security & Authentication | 6,746 | 2 | `<CLIENT> Directory index forbidden by rule: <PATH>` |

### LINUX
- **Volume Baseline (3600s buckets, n=1118):** median `10.0`, p99 `238.13`, max `744.0` (burst threshold `238.13`).
- **Severity Rate:** Linux syslog has no native severity column.
- **Response Time / Telemetry:** Raw LINUX logs do not contain numeric response-time or CPU/memory telemetry columns.

| Key Event Category | Event Count | Matching Templates | Example Pattern |
| :--- | ---: | ---: | :--- |
| Original Severity: ERROR / CRITICAL | 0 | - | `Linux syslog has no native severity column.` |
| Original Severity: WARN | 0 | - | `Linux syslog has no native severity column.` |
| Errors & Exceptions | 4,534 | 26 | `authentication failure; <*> <UID> <UID> <*> ruser= <*> <USER>` |
| Restarts & Lifecycle Events | 145 | 16 | `restart.` |
| Slow Requests & Latency | 8 | 1 | `Calibrating delay loop... <NUM> BogoMIPS` |
| Timeouts & Interruptions | 141 | 8 | `ttloop: read: Connection timed out` |
| Resource & Memory Events | 10,484 | 11 | `Out of Memory: Killed process <NUM> <*>` |
| Security & Authentication | 5,194 | 16 | `authentication failure; <*> <UID> <UID> <*> ruser= <*> <USER>` |

---

## 4. Top Anomalies, Affected Services & Early-Warning Signals

### HDFS
**Early Risk Indicators:** Replica-count deviations from the 3-replica baseline, WriteBlock IOException / PacketResponder Interrupted templates, abrupt block-length drops (e.g., 6 events vs 21.2 baseline), and unseen templates precede block failure.

**Affected Services / Components (Flagged Anomalies):**

| Service / Component | Flagged Anomalies | Share | Critical | High | Max Score | Dominant Category |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `dfs.FSNamesystem` | 10,182 | 56.6% | 5,790 | 4,392 | 0.9950 | `repeated_failure` |
| `dfs.DataNode$DataXceiver` | 7,466 | 41.5% | 4,501 | 2,965 | 0.9950 | `repeated_failure` |
| `dfs.DataNode$PacketResponder` | 350 | 1.9% | 90 | 260 | 0.9950 | `abnormal_sequence` |

**Top 5 Highlighted Anomalies (with Evidence):**

- **`hdfs:entity:blk_6433457870339981231`** (`dfs.FSNamesystem` | `CRITICAL` | score `0.9950` | `repeated_failure`): [HDFS | CRITICAL | score=0.995] Unit hdfs:entity:blk_6433457870339981231 flagged as repeated_failure (n_logs=20, n_error=0, n_new_templates=0). Lead signal: rule_hdfs_exception_templates observed=1.000 vs training baseline=0.000. Fired detectors (2): pattern_rare_transitions, rule_hdfs_exception_templates. Critical domain rule override applied.  
  *Evidence snippet:* `Unexpected error trying to delete block blk_6433457870339981231. BlockInfo not found in volumeMap.`
- **`hdfs:entity:blk_8198176738685442793`** (`dfs.FSNamesystem` | `CRITICAL` | score `0.9950` | `repeated_failure`): [HDFS | CRITICAL | score=0.995] Unit hdfs:entity:blk_8198176738685442793 flagged as repeated_failure (n_logs=20, n_error=0, n_new_templates=0). Lead signal: rule_hdfs_exception_templates observed=1.000 vs training baseline=0.000. Fired detectors (2): pattern_rare_transitions, rule_hdfs_exception_templates. Critical domain rule override applied.  
  *Evidence snippet:* `Unexpected error trying to delete block blk_8198176738685442793. BlockInfo not found in volumeMap.`
- **`hdfs:entity:blk_6395657248058709375`** (`dfs.FSNamesystem` | `CRITICAL` | score `0.9950` | `repeated_failure`): [HDFS | CRITICAL | score=0.995] Unit hdfs:entity:blk_6395657248058709375 flagged as repeated_failure (n_logs=20, n_error=0, n_new_templates=0). Lead signal: rule_hdfs_exception_templates observed=1.000 vs training baseline=0.000. Fired detectors (2): pattern_rare_transitions, rule_hdfs_exception_templates. Critical domain rule override applied.  
  *Evidence snippet:* `Unexpected error trying to delete block blk_6395657248058709375. BlockInfo not found in volumeMap.`
- **`hdfs:entity:blk_1304146096147655717`** (`dfs.DataNode$DataXceiver` | `CRITICAL` | score `0.9950` | `repeated_failure`): [HDFS | CRITICAL | score=0.995] Unit hdfs:entity:blk_1304146096147655717 flagged as repeated_failure (n_logs=4, n_error=0, n_new_templates=0). Lead signal: stat_template_jsd observed=0.814 vs training baseline=0.255. Fired detectors (6): stat_zscore_unit_length, stat_template_jsd, ml_pca_recon, pattern_rare_transitions, rule_hdfs_exception_templates, rule_hdfs_replica_deviation. Critical domain rule override applied.  
  *Evidence snippet:* `writeBlock blk_1304146096147655717 received exception java.io.IOException: Could not read from stream`
- **`hdfs:entity:blk_6733502670823678822`** (`dfs.FSNamesystem` | `CRITICAL` | score `0.9950` | `repeated_failure`): [HDFS | CRITICAL | score=0.995] Unit hdfs:entity:blk_6733502670823678822 flagged as repeated_failure (n_logs=20, n_error=0, n_new_templates=0). Lead signal: rule_hdfs_exception_templates observed=1.000 vs training baseline=0.000. Fired detectors (2): pattern_rare_transitions, rule_hdfs_exception_templates. Critical domain rule override applied.  
  *Evidence snippet:* `Unexpected error trying to delete block blk_6733502670823678822. BlockInfo not found in volumeMap.`

### OPENSTACK
**Early Risk Indicators:** VM spawn/build latency spikes above the 20.4s baseline (up to 51.6s), prolonged VM lifecycle durations (>44s median), and incomplete VM start-without-spawn sequences signal degraded hypervisor/compute behavior.

**Affected Services / Components (Flagged Anomalies):**

| Service / Component | Flagged Anomalies | Share | Critical | High | Max Score | Dominant Category |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `nova-compute:nova.compute.manager` | 34 | 72.3% | 0 | 34 | 0.8546 | `abnormal_sequence` |
| `nova-api:nova.osapi_compute.wsgi.server` | 10 | 21.3% | 9 | 1 | 0.9950 | `abnormal_sequence` |
| `nova-compute:nova.compute.claims` | 2 | 4.3% | 1 | 1 | 0.9950 | `abnormal_sequence` |
| `nova-compute:nova.virt.libvirt.imagecache` | 1 | 2.1% | 1 | 0 | 0.9950 | `abnormal_sequence` |

**Top 5 Highlighted Anomalies (with Evidence):**

- **`openstack:entity:657e9e59-0d1a-4043-b413-5f8912e6fecb`** (`nova-compute:nova.compute.manager` | `HIGH` | score `0.8331` | `abnormal_sequence`): [OPENSTACK | HIGH | score=0.833] Unit openstack:entity:657e9e59-0d1a-4043-b413-5f8912e6fecb flagged as abnormal_sequence (n_logs=27, n_error=0, n_new_templates=0). Lead signal: ml_iforest_counts observed=0.177 vs training baseline=-0.122. Fired detectors (4): stat_zscore_value_max, ml_iforest_counts, ml_pca_recon, rule_openstack_extreme_latency.  
  *Evidence snippet:* `[instance: 657e9e59-0d1a-4043-b413-5f8912e6fecb] Took 22.68 seconds to build instance.`
- **`openstack:entity:748f18b4-88e3-4b60-822a-f2b25fac50b2`** (`nova-compute:nova.compute.manager` | `HIGH` | score `0.8200` | `abnormal_sequence`): [OPENSTACK | HIGH | score=0.820] Unit openstack:entity:748f18b4-88e3-4b60-822a-f2b25fac50b2 flagged as abnormal_sequence (n_logs=27, n_error=0, n_new_templates=0). Lead signal: ml_iforest_counts observed=0.136 vs training baseline=-0.122. Fired detectors (2): stat_iqr_duration, ml_iforest_counts.  
  *Evidence snippet:* `[instance: 748f18b4-88e3-4b60-822a-f2b25fac50b2] Took 21.99 seconds to build instance.`
- **`openstack:entity:9f9aa39d-178d-4d17-9d1a-9632f2f33055`** (`nova-compute:nova.compute.manager` | `HIGH` | score `0.7669` | `abnormal_sequence`): [OPENSTACK | HIGH | score=0.767] Unit openstack:entity:9f9aa39d-178d-4d17-9d1a-9632f2f33055 flagged as abnormal_sequence (n_logs=29, n_error=0, n_new_templates=0). Lead signal: pattern_rare_transitions observed=6.552 vs training baseline=1.136.  
  *Evidence snippet:* `[instance: 9f9aa39d-178d-4d17-9d1a-9632f2f33055] Took 21.41 seconds to build instance.`
- **`openstack:entity:2ba39df0-2723-4431-a4c9-b3335298f0be`** (`nova-compute:nova.compute.manager` | `HIGH` | score `0.7600` | `abnormal_sequence`): [OPENSTACK | HIGH | score=0.760] Unit openstack:entity:2ba39df0-2723-4431-a4c9-b3335298f0be flagged as abnormal_sequence (n_logs=29, n_error=0, n_new_templates=0). Lead signal: pattern_rare_transitions observed=6.552 vs training baseline=1.136.  
  *Evidence snippet:* `[instance: 2ba39df0-2723-4431-a4c9-b3335298f0be] Took 21.08 seconds to build instance.`
- **`openstack:window:2017-05-16T03:15:00`** (`nova-api:nova.osapi_compute.wsgi.server` | `CRITICAL` | score `0.9950` | `abnormal_sequence`): [OPENSTACK | CRITICAL | score=0.995] Unit openstack:window:2017-05-16T03:15:00 flagged as abnormal_sequence (n_logs=487, n_error=24, n_new_templates=0). Lead signal: rule_openstack_lifecycle_or_error observed=5.000 vs training baseline=0.000. Fired detectors (2): stat_template_jsd, rule_openstack_lifecycle_or_error. Critical domain rule override applied.  
  *Evidence snippet:* `Error during ComputeManager._run_image_cache_manager_pass`

### APACHE
**Early Risk Indicators:** Bursts of mod_jk child workerEnv error states, worker SIGTERM restart waves, and sudden 300x-680x hourly volume spikes above the median (e.g., Nov 2005 mod_jk storms and Jul 2005 404 floods) indicate service degradation.

**Affected Services / Components (Flagged Anomalies):**

| Service / Component | Flagged Anomalies | Share | Critical | High | Max Score | Dominant Category |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `httpd` | 241 | 100.0% | 191 | 50 | 0.9950 | `repeated_failure` |

**Top 5 Highlighted Anomalies (with Evidence):**

- **`apache:window:2006-01-26T12:00:00`** (`httpd` | `CRITICAL` | score `0.9950` | `repeated_failure`): [APACHE | CRITICAL | score=0.995] Unit apache:window:2006-01-26T12:00:00 flagged as repeated_failure (n_logs=115, n_error=9, n_new_templates=0). Lead signal: ml_iforest_counts observed=0.301 vs training baseline=-0.197. Fired detectors (5): stat_iqr_volume, stat_template_jsd, ml_iforest_counts, pattern_rare_template_burst, rule_apache_worker_fault. Critical domain rule override applied.  
  *Evidence snippet:* `env.createBean2(): Factory error creating channel.jni:jni ( channel.jni, jni)`
- **`apache:window:2006-02-20T04:00:00`** (`httpd` | `HIGH` | score `0.8672` | `frequency_spike`): [APACHE | HIGH | score=0.867] Unit apache:window:2006-02-20T04:00:00 flagged as frequency_spike (n_logs=214, n_error=130, n_new_templates=0). Lead signal: stat_iqr_volume observed=214.000 vs training baseline=1.000. Fired detectors (5): stat_iqr_volume, stat_zscore_error_count, ml_iforest_counts, pattern_rare_template_burst, rule_apache_error_burst.  
  *Evidence snippet:* `[client 222.66.5.9] File does not exist: /var/www/html/awstats/awstats.pl`
- **`apache:window:2006-01-24T20:00:00`** (`httpd` | `HIGH` | score `0.8666` | `frequency_spike`): [APACHE | HIGH | score=0.867] Unit apache:window:2006-01-24T20:00:00 flagged as frequency_spike (n_logs=203, n_error=84, n_new_templates=0). Lead signal: stat_iqr_volume observed=203.000 vs training baseline=1.000. Fired detectors (6): stat_iqr_volume, stat_zscore_error_count, stat_template_jsd, ml_iforest_counts, pattern_rare_template_burst, rule_apache_error_burst.  
  *Evidence snippet:* `jk2_init() Can't find child 452 in scoreboard`
- **`apache:window:2006-02-20T05:00:00`** (`httpd` | `HIGH` | score `0.8654` | `frequency_spike`): [APACHE | HIGH | score=0.865] Unit apache:window:2006-02-20T05:00:00 flagged as frequency_spike (n_logs=187, n_error=41, n_new_templates=0). Lead signal: pattern_rare_template_burst observed=26.590 vs training baseline=0.096. Fired detectors (5): stat_iqr_volume, stat_zscore_error_count, stat_template_jsd, ml_iforest_counts, pattern_rare_template_burst.  
  *Evidence snippet:* `jk2_init() Can't find child 5533 in scoreboard`
- **`apache:window:2006-02-10T07:00:00`** (`httpd` | `HIGH` | score `0.8610` | `frequency_spike`): [APACHE | HIGH | score=0.861] Unit apache:window:2006-02-10T07:00:00 flagged as frequency_spike (n_logs=210, n_error=150, n_new_templates=0). Lead signal: pattern_rare_template_burst observed=29.423 vs training baseline=0.096. Fired detectors (5): stat_rolling_zscore_volume, stat_iqr_volume, stat_zscore_error_count, pattern_rare_template_burst, rule_apache_error_burst.  
  *Evidence snippet:* `[client 66.132.131.11] File does not exist: /var/www/html/mambo`

### LINUX
**Early Risk Indicators:** rpc.statd format-string exploit signatures (gethostbyname), SSH/PAM authentication brute-force bursts, and kernel Out-of-Memory (OOM) process kills (10,404 lines overall) are the primary risk indicators.

**Affected Services / Components (Flagged Anomalies):**

| Service / Component | Flagged Anomalies | Share | Critical | High | Max Score | Dominant Category |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `sshd(pam_unix)` | 9 | 50.0% | 9 | 0 | 0.9950 | `security_pattern` |
| `rpc.statd` | 5 | 27.8% | 5 | 0 | 0.9950 | `security_pattern` |
| `kernel` | 3 | 16.7% | 1 | 2 | 0.9950 | `unseen_pattern` |
| `ftpd` | 1 | 5.6% | 1 | 0 | 0.9950 | `security_pattern` |

**Top 5 Highlighted Anomalies (with Evidence):**

- **`linux:window:2006-01-13T17:00:00`** (`sshd(pam_unix)` | `CRITICAL` | score `0.9950` | `security_pattern`): [LINUX | CRITICAL | score=0.995] Unit linux:window:2006-01-13T17:00:00 flagged as security_pattern (n_logs=44, n_error=0, n_new_templates=0). Lead signal: rule_linux_auth_security observed=44.000 vs training baseline=43.860. Fired detectors (1): rule_linux_auth_security. Critical domain rule override applied.  
  *Evidence snippet:* `authentication failure; logname= uid=0 euid=0 tty=NODEVssh ruser= rhost=219.72.254.36 `
- **`linux:window:2006-01-16T04:00:00`** (`sshd(pam_unix)` | `CRITICAL` | score `0.9950` | `security_pattern`): [LINUX | CRITICAL | score=0.995] Unit linux:window:2006-01-16T04:00:00 flagged as security_pattern (n_logs=85, n_error=0, n_new_templates=0). Lead signal: rule_linux_auth_security observed=80.000 vs training baseline=43.860. Fired detectors (2): stat_rolling_zscore_volume, rule_linux_auth_security. Critical domain rule override applied.  
  *Evidence snippet:* `authentication failure; logname= uid=0 euid=0 tty=NODEVssh ruser= rhost=212-41-230-229.hebragasse.xdsl-line.inode.at `
- **`linux:window:2006-01-19T08:00:00`** (`rpc.statd` | `CRITICAL` | score `0.9950` | `security_pattern`): [LINUX | CRITICAL | score=0.995] Unit linux:window:2006-01-19T08:00:00 flagged as security_pattern (n_logs=3, n_error=0, n_new_templates=0). Lead signal: rule_linux_auth_security observed=3.000 vs training baseline=43.860. Fired detectors (2): stat_template_jsd, rule_linux_auth_security. Critical domain rule override applied.  
  *Evidence snippet:* `gethostbyname error for ^X���^X���^Z���^Z���%8x%8x%8x%8x%8x%8x%8x%8x%8x%62716x%hn%51859x%hn\220\220\220\220\220\220\220\220\220\220\220\220\220\220\220\220\220\`
- **`linux:window:2006-01-24T10:00:00`** (`rpc.statd` | `CRITICAL` | score `0.9950` | `security_pattern`): [LINUX | CRITICAL | score=0.995] Unit linux:window:2006-01-24T10:00:00 flagged as security_pattern (n_logs=5, n_error=0, n_new_templates=0). Lead signal: rule_linux_auth_security observed=5.000 vs training baseline=43.860. Fired detectors (2): stat_template_jsd, rule_linux_auth_security. Critical domain rule override applied.  
  *Evidence snippet:* `gethostbyname error for ^X���^X���^Z���^Z���%8x%8x%8x%8x%8x%8x%8x%8x%8x%62716x%hn%51859x%hn\220\220\220\220\220\220\220\220\220\220\220\220\220\220\220\220\220\`
- **`linux:window:2005-06-13T11:00:00`** (`rpc.statd` | `CRITICAL` | score `0.9950` | `security_pattern`): [LINUX | CRITICAL | score=0.995] Unit linux:window:2005-06-13T11:00:00 flagged as security_pattern (n_logs=6, n_error=0, n_new_templates=0). Lead signal: rule_linux_auth_security observed=6.000 vs training baseline=43.860. Fired detectors (2): stat_template_jsd, rule_linux_auth_security. Critical domain rule override applied.  
  *Evidence snippet:* `gethostbyname error for ^X���^X���^Z���^Z���%8x%8x%8x%8x%8x%8x%8x%8x%8x%62716x%hn%51859x%hn\220\220\220\220\220\220\220\220\220\220\220\220\220\220\220\220\220\`

---

## 5. Readiness for Day 2 (Correlation & Prediction)

- **Machine-Readable Interface:** Day 2 agents read strictly from `data/processed/<dataset>/anomaly_results.parquet`, `evidence_records.parquet`, `day1_summary.json`, and `day1_insights.json` (zero raw-log parsing needed).
- **Contract & Guardrails:** See [`DAY2_HANDOFF.md`](DAY2_HANDOFF.md) for primary/foreign keys and strict single-dataset correlation rules.
- **Interactive & CLI Verification:** Run `streamlit run app/dashboard.py` (8 pages including **Day 1 Checkpoint & Insights** and **Test Live Input**), `python run_agent.py --mode checkpoint`, or `python score_input.py --dataset hdfs --file samples/hdfs_demo.log`.
