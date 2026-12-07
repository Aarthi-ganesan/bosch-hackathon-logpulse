"""Base adapter interface for LogPulse Layer 1 (Section 4.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from logpulse.common.io import RAW_DIR


def normalize_level(level_raw: str | None) -> str | None:
    if not level_raw:
        return None
    u = level_raw.strip().upper()
    if u in {"DEBUG", "TRACE"}:
        return "DEBUG"
    if u in {"INFO", "NOTICE"}:
        return "INFO"
    if u in {"WARN", "WARNING"}:
        return "WARN"
    if u in {"ERR", "ERROR"}:
        return "ERROR"
    if u in {"CRIT", "CRITICAL", "FATAL", "ALERT", "EMERG"}:
        return "CRITICAL"
    return None


class BaseLogAdapter(ABC):
    """Common interface for all domain-specific dataset adapters."""

    dataset_name: str

    def __init__(self, config: dict[str, Any], raw_root: Path = RAW_DIR) -> None:
        self.config = config
        self.raw_root = raw_root

    def get_input_files(self, sample_2k: bool = False) -> list[tuple[Path, int | None]]:
        """Return list of (file_path, max_lines_or_None) for sample or full runs."""
        paths_cfg = self.config["paths"]
        if sample_2k:
            rel_files = paths_cfg["sample_2k_files"]
            per_file_limit = paths_cfg.get("sample_2k_limit_per_file")
            total_limit = paths_cfg.get("sample_2k_limit")
            out: list[tuple[Path, int | None]] = []
            for rel in rel_files:
                limit = per_file_limit if per_file_limit is not None else total_limit
                out.append((self.raw_root / rel, limit))
            return out
        return [(self.raw_root / rel, None) for rel in paths_cfg["raw_files"]]

    def read_raw(self, sample_2k: bool = False) -> Iterator[tuple[str, int, str]]:
        """Stream (source_file_name, 1-based line_no, raw_line_without_newline)."""
        for path, limit in self.get_input_files(sample_2k=sample_2k):
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line_no, raw in enumerate(f, 1):
                    if limit is not None and line_no > limit:
                        break
                    yield path.name, line_no, raw.rstrip("\r\n")

    @abstractmethod
    def parse_line(self, source_file: str, line_no: int, raw_line: str) -> dict[str, Any]:
        """Parse a single raw line into a structured_logs row dict (pre-template mining)."""

    @abstractmethod
    def extract_entities(self, parsed: dict[str, Any]) -> dict[str, Any]:
        """Extract domain entities (entity_id, entity_type, entity_ids_all, request_id)."""

    @abstractmethod
    def label_loader(self) -> list[dict[str, Any]]:
        """Load dataset ground-truth labels into labels.parquet row dicts (separate table)."""

    def build_units(self, *args: Any, **kwargs: Any) -> Any:
        """Unit construction hook (implemented in Phase 3b units/ builders)."""
        raise NotImplementedError("Use logpulse.units builders for unit construction.")
