"""Per-dataset Drain3 template mining wrapper for LogPulse."""

from __future__ import annotations

import importlib.metadata
import json
from collections import Counter
from datetime import datetime
from typing import Any

from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

from logpulse.common.io import config_hash


class DatasetTemplateMiner:
    """Thin, reproducible Drain3 wrapper supporting learn and match-only (-1 unseen) modes."""

    def __init__(self, dataset_name: str, config: dict[str, Any]) -> None:
        self.dataset_name = dataset_name
        self.config = config
        self.miner_name = "drain3"
        try:
            self.miner_version = importlib.metadata.version("drain3")
        except importlib.metadata.PackageNotFoundError:
            self.miner_version = "unknown"

        d_cfg = config["parsing"]["drain3"]
        self.cfg_hash = config_hash({"dataset": dataset_name, "drain3": d_cfg})

        tm_cfg = TemplateMinerConfig()
        tm_cfg.drain_depth = int(d_cfg.get("depth", 4))
        tm_cfg.drain_sim_th = float(d_cfg.get("sim_th", 0.5))
        tm_cfg.drain_max_children = int(d_cfg.get("max_children", 100))
        tm_cfg.drain_max_clusters = int(d_cfg.get("max_clusters", 4096))
        tm_cfg.drain_extra_delimiters = list(d_cfg.get("extra_delimiters", []))
        tm_cfg.parametrize_numeric_tokens = bool(d_cfg.get("parametrize_numeric_tokens", True))
        tm_cfg.mask_prefix = str(d_cfg.get("mask_prefix", "<"))
        tm_cfg.mask_suffix = str(d_cfg.get("mask_suffix", ">"))
        tm_cfg.masking_instructions = [
            MaskingInstruction(rule["regex_pattern"], rule["mask_with"])
            for rule in d_cfg.get("masking", [])
        ]

        self.miner = TemplateMiner(config=tm_cfg)
        self._counts_total: Counter[int] = Counter()
        self._counts_train: Counter[int] = Counter()
        self._first_seen: dict[int, datetime] = {}
        self._last_seen: dict[int, datetime] = {}
        self._level_dist: dict[int, Counter[str]] = {}
        self.unseen_count: int = 0

    def _record_stats(
        self,
        tid: int,
        timestamp: datetime | None,
        level_norm: str | None,
        is_train: bool,
    ) -> None:
        self._counts_total[tid] += 1
        if is_train:
            self._counts_train[tid] += 1
        if timestamp is not None:
            if tid not in self._first_seen or timestamp < self._first_seen[tid]:
                self._first_seen[tid] = timestamp
            if tid not in self._last_seen or timestamp > self._last_seen[tid]:
                self._last_seen[tid] = timestamp
        lvl_key = level_norm if level_norm is not None else "NONE"
        if tid not in self._level_dist:
            self._level_dist[tid] = Counter()
        self._level_dist[tid][lvl_key] += 1

    def mine_message(
        self,
        message: str,
        timestamp: datetime | None = None,
        level_norm: str | None = None,
        extract_params: bool = True,
    ) -> tuple[int, str, list[str]]:
        """Learn/update Drain3 cluster and return (template_id, template, params)."""
        res = self.miner.add_log_message(message)
        tid = int(res["cluster_id"])
        tmpl = str(res["template_mined"])
        self._record_stats(tid, timestamp, level_norm, is_train=True)

        params: list[str] = []
        if extract_params:
            extracted = self.miner.extract_parameters(tmpl, message, exact_matching=False)
            if extracted:
                params = [str(p.value) for p in extracted]
        return tid, tmpl, params

    def match_message(
        self,
        message: str,
        timestamp: datetime | None = None,
        level_norm: str | None = None,
        extract_params: bool = True,
    ) -> tuple[int, str | None, list[str]]:
        """Match message against frozen Drain3 clusters without learning. Unseen -> (-1, None, [])."""
        cluster = self.miner.match(message)
        if cluster is None:
            self.unseen_count += 1
            return -1, None, []

        tid = int(cluster.cluster_id)
        tmpl = cluster.get_template()
        self._record_stats(tid, timestamp, level_norm, is_train=False)

        params: list[str] = []
        if extract_params:
            extracted = self.miner.extract_parameters(tmpl, message, exact_matching=False)
            if extracted:
                params = [str(p.value) for p in extracted]
        return tid, tmpl, params

    def final_template_map(self) -> dict[int, str]:
        return {
            int(c.cluster_id): c.get_template()
            for c in self.miner.drain.clusters
        }

    def build_template_records(self) -> list[dict[str, Any]]:
        tmap = self.final_template_map()
        rows: list[dict[str, Any]] = []
        for tid, cnt in self._counts_total.most_common():
            rows.append(
                {
                    "dataset_name": self.dataset_name,
                    "template_id": int(tid),
                    "template": tmap.get(tid, ""),
                    "count_total": int(cnt),
                    "count_train": int(self._counts_train.get(tid, 0)),
                    "first_seen_ts": self._first_seen.get(tid),
                    "last_seen_ts": self._last_seen.get(tid),
                    "level_distribution": json.dumps(dict(self._level_dist.get(tid, {})), sort_keys=True),
                    "miner_name": self.miner_name,
                    "miner_version": self.miner_version,
                    "config_hash": self.cfg_hash,
                }
            )
        return rows
