"""HDFS_v1 domain adapter."""

from __future__ import annotations

import csv
import re
from datetime import datetime
from typing import Any

from logpulse.adapters.base import BaseLogAdapter, normalize_level

RE_BLK = re.compile(r"blk_-?\d+")
RE_SIZE = re.compile(r"\bsize (\d+)\b")
RE_PATH = re.compile(r"(/mnt/\S+|/user/\S+)")


class HDFSAdapter(BaseLogAdapter):
    dataset_name = "hdfs"

    def __init__(self, config: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.line_re = re.compile(config["parsing"]["line_regex"])

    def parse_line(self, source_file: str, line_no: int, raw_line: str) -> dict[str, Any]:
        log_id = f"{self.dataset_name}:{source_file}:{line_no}"
        m = self.line_re.match(raw_line)
        if not m:
            return {
                "log_id": log_id,
                "dataset_name": self.dataset_name,
                "source_file": source_file,
                "line_no": line_no,
                "raw_line": raw_line,
                "ts_raw": None,
                "timestamp": None,
                "timestamp_quality": "missing",
                "service_or_component": None,
                "host": None,
                "process_id": None,
                "level_raw": None,
                "level_norm": None,
                "severity_source": "none",
                "entity_id": None,
                "entity_type": "none",
                "entity_ids_all": [],
                "request_id": None,
                "message": raw_line,
                "template_id": -1,
                "template": None,
                "parameters": [],
                "error_code": None,
                "resource": None,
                "value": None,
                "value_name": None,
                "parse_status": "failed",
            }

        d_str = m.group("date")
        t_str = m.group("time")
        ts = datetime(
            2000 + int(d_str[0:2]),
            int(d_str[2:4]),
            int(d_str[4:6]),
            int(t_str[0:2]),
            int(t_str[2:4]),
            int(t_str[4:6]),
        )
        level_raw = m.group("level")
        content = m.group("content")

        size_m = RE_SIZE.search(content)
        val = float(size_m.group(1)) if size_m else None
        val_name = "block_size_bytes" if size_m else None

        res_m = RE_PATH.search(content)
        resource = res_m.group(1).rstrip(".") if res_m else None

        row = {
            "log_id": log_id,
            "dataset_name": self.dataset_name,
            "source_file": source_file,
            "line_no": line_no,
            "raw_line": raw_line,
            "ts_raw": f"{d_str} {t_str}",
            "timestamp": ts,
            "timestamp_quality": "parsed",
            "service_or_component": m.group("component"),
            "host": None,
            "process_id": int(m.group("pid")),
            "level_raw": level_raw,
            "level_norm": normalize_level(level_raw),
            "severity_source": "original",
            "entity_id": None,
            "entity_type": "none",
            "entity_ids_all": [],
            "request_id": None,
            "message": content,
            "template_id": -1,
            "template": None,
            "parameters": [],
            "error_code": None,
            "resource": resource,
            "value": val,
            "value_name": val_name,
            "parse_status": "ok",
        }
        return self.extract_entities(row)

    def extract_entities(self, parsed: dict[str, Any]) -> dict[str, Any]:
        # Deduplicate preserving order (E21 repeats same block ID in file path)
        blks = list(dict.fromkeys(RE_BLK.findall(parsed["message"])))
        if blks:
            parsed["entity_id"] = blks[0]
            parsed["entity_type"] = "block"
            parsed["entity_ids_all"] = blks
        else:
            parsed["entity_id"] = None
            parsed["entity_type"] = "none"
            parsed["entity_ids_all"] = []
        return parsed

    def label_loader(self) -> list[dict[str, Any]]:
        rel = self.config["paths"].get("label_file")
        if not rel:
            return []
        label_path = self.raw_root / rel
        rows: list[dict[str, Any]] = []
        with label_path.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for r in reader:
                lbl_str = r["Label"].strip()
                rows.append(
                    {
                        "dataset_name": self.dataset_name,
                        "label_level": "entity",
                        "unit_key": r["BlockId"].strip(),
                        "label": 1 if lbl_str.lower() == "anomaly" else 0,
                        "label_source": f"{label_path.name}:Label",
                        "label_confidence": "strong",
                    }
                )
        return rows
