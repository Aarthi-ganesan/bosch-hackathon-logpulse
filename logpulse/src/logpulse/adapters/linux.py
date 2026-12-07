"""Linux syslog domain adapter."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from logpulse.adapters.base import BaseLogAdapter

MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}
RE_RHOST = re.compile(r"\brhost=(\S+)")
RE_USER = re.compile(r"\buser=(\S+)")


class LinuxAdapter(BaseLogAdapter):
    dataset_name = "linux"

    def __init__(self, config: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.line_re = re.compile(config["parsing"]["line_regex"])
        self.start_year = int(config["parsing"].get("inferred_start_year", 2005))
        tz_cfg = config["parsing"].get("tz_adjustment") or {}
        self.tz_mode = tz_cfg.get("mode", "none")
        self.tz_components = set(tz_cfg.get("components", []))
        self.tz_require_pid = bool(tz_cfg.get("require_pid", True))
        self.edt_start = datetime.fromisoformat(tz_cfg["edt_start"]) if "edt_start" in tz_cfg else None
        self.edt_end = datetime.fromisoformat(tz_cfg["edt_end"]) if "edt_end" in tz_cfg else None
        self.edt_offset_h = int(tz_cfg.get("edt_offset_hours", 4))
        self.est_offset_h = int(tz_cfg.get("est_offset_hours", 5))
        self._current_year = self.start_year
        self._prev_month: int | None = None
        self._last_local_ts: datetime | None = None

    def reset_state(self) -> None:
        self._current_year = self.start_year
        self._prev_month = None
        self._last_local_ts = None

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

        mon = MONTH_MAP[m.group("month")]
        if self._prev_month is not None and self._prev_month >= 10 and mon <= 3:
            self._current_year += 1
        self._prev_month = mon

        hh, mm, ss = map(int, m.group("time").split(":"))
        ts = datetime(self._current_year, mon, int(m.group("day")), hh, mm, ss)

        comp = (m.group("component") or "syslogd_control").strip()
        pid_str = m.group("pid")
        pid = int(pid_str) if pid_str else None
        content = m.group("content")

        ts_quality = "inferred_year"
        # ASSUMPTION: Chrooted `named` daemon (with PID) logs in UTC while the host
        # logs in US Eastern local time (EDT = UTC-4 in Apr-Oct 2005, EST = UTC-5 in Nov-Mar).
        # Verified 100% consistent across all 308 named[PID] lines in Linux.log (84 -> 0 jumps >60s).
        if (
            self.tz_mode == "tz_adjusted"
            and comp in self.tz_components
            and (not self.tz_require_pid or pid is not None)
        ):
            offset_h: int | None = None
            if self._last_local_ts is not None:
                delta_h = (ts - self._last_local_ts).total_seconds() / 3600.0
                if 3.5 <= delta_h <= 4.5:
                    offset_h = self.edt_offset_h
                elif 4.5 < delta_h <= 5.5:
                    offset_h = self.est_offset_h
            if offset_h is None and self.edt_start is not None and self.edt_end is not None:
                offset_h = self.edt_offset_h if (self.edt_start <= ts < self.edt_end) else self.est_offset_h
            if offset_h is not None:
                ts = ts - timedelta(hours=offset_h)
                ts_quality = "tz_adjusted"
        else:
            self._last_local_ts = ts

        ts_raw = raw_line[: m.end("time")]
        row = {
            "log_id": log_id,
            "dataset_name": self.dataset_name,
            "source_file": source_file,
            "line_no": line_no,
            "raw_line": raw_line,
            "ts_raw": ts_raw,
            "timestamp": ts,
            "timestamp_quality": ts_quality,
            "service_or_component": comp,
            "host": m.group("host"),
            "process_id": pid,
            "level_raw": None,
            "level_norm": None,
            "severity_source": "none",
            "entity_id": None,
            "entity_type": "none",
            "entity_ids_all": [],
            "request_id": None,
            "message": content,
            "template_id": -1,
            "template": None,
            "parameters": [],
            "error_code": None,
            "resource": None,
            "value": None,
            "value_name": None,
            "parse_status": "ok",
        }
        return self.extract_entities(row)

    def extract_entities(self, parsed: dict[str, Any]) -> dict[str, Any]:
        rm = RE_RHOST.search(parsed["message"])
        if rm:
            rhost = rm.group(1)
            parsed["entity_id"] = rhost
            parsed["entity_type"] = "rhost"
            parsed["entity_ids_all"] = [rhost]
        else:
            parsed["entity_id"] = None
            parsed["entity_type"] = "none"
            parsed["entity_ids_all"] = []
        return parsed

    def label_loader(self) -> list[dict[str, Any]]:
        return []
