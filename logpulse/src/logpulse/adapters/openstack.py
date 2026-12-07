"""OpenStack domain adapter."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from logpulse.adapters.base import BaseLogAdapter, normalize_level

RE_REQ_ID = re.compile(r"\b(req-[0-9a-f-]{36})\b")
RE_INST = re.compile(
    r"(?:\[instance:\s*|for instance |servers/|instance\s+)([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
)
RE_HTTP = re.compile(r'"(?:GET|POST|PUT|DELETE|HEAD|PATCH) ([^\s"]+) HTTP/[^"]+" status:\s*(\d+)\s+len:\s*(\d+)\s+time:\s*(\d+\.\d+)')
RE_TOOK = re.compile(r"\bTook (\d+\.\d+) seconds\b")
RE_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")


class OpenStackAdapter(BaseLogAdapter):
    dataset_name = "openstack"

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

        ts = datetime.strptime(f"{m.group('date')} {m.group('time')}", "%Y-%m-%d %H:%M:%S.%f")
        # Extract service prefix only (e.g. 'nova-api'), stripping date suffix to avoid date leakage
        service = m.group("logrecord").split(".log")[0]
        comp = m.group("component")
        svc_comp = f"{service}:{comp}"
        level_raw = m.group("level")
        req_ctx = m.group("req_ctx") or ""
        content = m.group("content") or ""

        req_m = RE_REQ_ID.search(req_ctx)
        request_id = req_m.group(1) if req_m else None

        error_code = None
        resource = None
        val = None
        val_name = None

        hm = RE_HTTP.search(content)
        if hm:
            resource = hm.group(1)
            error_code = hm.group(2)
            val = float(hm.group(4))
            val_name = "api_response_time_s"
        else:
            tm = RE_TOOK.search(content)
            if tm:
                val = float(tm.group(1))
                val_name = "operation_duration_s"

        row = {
            "log_id": log_id,
            "dataset_name": self.dataset_name,
            "source_file": source_file,
            "line_no": line_no,
            "raw_line": raw_line,
            "ts_raw": f"{m.group('date')} {m.group('time')}",
            "timestamp": ts,
            "timestamp_quality": "parsed",
            "service_or_component": svc_comp,
            "host": None,
            "process_id": int(m.group("pid")),
            "level_raw": level_raw,
            "level_norm": normalize_level(level_raw),
            "severity_source": "original",
            "entity_id": None,
            "entity_type": "none",
            "entity_ids_all": [],
            "request_id": request_id,
            "message": content,
            "template_id": -1,
            "template": None,
            "parameters": [],
            "error_code": error_code,
            "resource": resource,
            "value": val,
            "value_name": val_name,
            "parse_status": "ok",
        }
        return self.extract_entities(row)

    def extract_entities(self, parsed: dict[str, Any]) -> dict[str, Any]:
        insts = list(dict.fromkeys(RE_INST.findall(parsed["message"])))
        if insts:
            parsed["entity_id"] = insts[0]
            parsed["entity_type"] = "instance"
            parsed["entity_ids_all"] = insts
        else:
            parsed["entity_id"] = None
            parsed["entity_type"] = "none"
            parsed["entity_ids_all"] = []
        return parsed

    def label_loader(self, all_instance_ids: set[str] | None = None) -> list[dict[str, Any]]:
        """Load both file-level (weak) and instance-level (anomaly_labels.txt) labels."""
        rows: list[dict[str, Any]] = []

        # 1. File-level weak labels (normal1/normal2 -> 0, abnormal -> 1)
        for rel in self.config["paths"].get("raw_files", []):
            fname = rel.split("/")[-1]
            is_abn = "abnormal" in fname.lower()
            rows.append(
                {
                    "dataset_name": self.dataset_name,
                    "label_level": "file",
                    "unit_key": fname,
                    "label": 1 if is_abn else 0,
                    "label_source": "filename:normal_vs_abnormal_file",
                    "label_confidence": "weak",
                }
            )

        # 2. Instance-level labels from anomaly_labels.txt (4 injected anomalous VM UUIDs)
        rel = self.config["paths"].get("label_file")
        anomalous_uuids: set[str] = set()
        label_fname = "anomaly_labels.txt"
        if rel:
            label_path = self.raw_root / rel
            label_fname = label_path.name
            anomalous_uuids = set(RE_UUID.findall(label_path.read_text(encoding="utf-8", errors="replace")))

        if all_instance_ids is not None:
            for uuid in sorted(all_instance_ids | anomalous_uuids):
                rows.append(
                    {
                        "dataset_name": self.dataset_name,
                        "label_level": "entity",
                        "unit_key": uuid,
                        "label": 1 if uuid in anomalous_uuids else 0,
                        "label_source": f"{label_fname}:injected_anomalous_instances",
                        "label_confidence": "strong",
                    }
                )
        else:
            for uuid in sorted(anomalous_uuids):
                rows.append(
                    {
                        "dataset_name": self.dataset_name,
                        "label_level": "entity",
                        "unit_key": uuid,
                        "label": 1,
                        "label_source": f"{label_fname}:injected_anomalous_instances",
                        "label_confidence": "strong",
                    }
                )
        return rows
