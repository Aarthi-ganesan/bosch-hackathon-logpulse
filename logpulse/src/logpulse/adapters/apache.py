"""Apache error-log domain adapter."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from logpulse.adapters.base import BaseLogAdapter, normalize_level

RE_CLIENT = re.compile(r"^\[client (?P<ip>[^\]]+)\]\s*")
RE_CHILD = re.compile(r"\bchild (\d+)\b")
RE_PATH = re.compile(r"(/var/\S+|/etc/\S+|/usr/\S+)")


class ApacheAdapter(BaseLogAdapter):
    dataset_name = "apache"

    def __init__(self, config: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.line_re = re.compile(config["parsing"]["line_regex"])
        self.ts_fmt = config["parsing"]["timestamp_format"]
        cont_pat = config["parsing"].get("continuation_regex")
        self.continuation_re = re.compile(cont_pat) if cont_pat else None
        self._last_timestamp: datetime | None = None

    def reset_state(self) -> None:
        self._last_timestamp = None

    def parse_line(self, source_file: str, line_no: int, raw_line: str) -> dict[str, Any]:
        log_id = f"{self.dataset_name}:{source_file}:{line_no}"
        m = self.line_re.match(raw_line)
        if not m:
            # ASSUMPTION: Headerless CGI stderr lines ('script not found or unable to stat')
            # belong near the immediately preceding parsed line because Apache.log file order
            # approximates time order within ~7s jitter (190 out-of-order lines out of 52,004).
            is_cont = (
                self.continuation_re is not None
                and self.continuation_re.match(raw_line) is not None
                and self._last_timestamp is not None
            )
            return {
                "log_id": log_id,
                "dataset_name": self.dataset_name,
                "source_file": source_file,
                "line_no": line_no,
                "raw_line": raw_line,
                "ts_raw": None,
                "timestamp": self._last_timestamp if is_cont else None,
                "timestamp_quality": "inherited" if is_cont else "missing",
                "service_or_component": "httpd",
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
                "parse_status": "continuation" if is_cont else "failed",
            }

        ts = datetime.strptime(m.group("timestamp"), self.ts_fmt)
        self._last_timestamp = ts
        level_raw = m.group("level")
        content = m.group("content")

        child_m = RE_CHILD.search(content)
        pid = int(child_m.group(1)) if child_m else None

        res_m = RE_PATH.search(content)
        resource = res_m.group(1) if res_m else None

        row = {
            "log_id": log_id,
            "dataset_name": self.dataset_name,
            "source_file": source_file,
            "line_no": line_no,
            "raw_line": raw_line,
            "ts_raw": m.group("timestamp"),
            "timestamp": ts,
            "timestamp_quality": "parsed",
            "service_or_component": "httpd",
            "host": None,
            "process_id": pid,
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
            "value": None,
            "value_name": None,
            "parse_status": "ok",
        }
        return self.extract_entities(row)

    def extract_entities(self, parsed: dict[str, Any]) -> dict[str, Any]:
        cm = RE_CLIENT.match(parsed["message"])
        if cm:
            ip = cm.group("ip")
            parsed["entity_id"] = ip
            parsed["entity_type"] = "client_ip"
            parsed["entity_ids_all"] = [ip]
        else:
            parsed["entity_id"] = None
            parsed["entity_type"] = "none"
            parsed["entity_ids_all"] = []
        return parsed

    def label_loader(self) -> list[dict[str, Any]]:
        return []
