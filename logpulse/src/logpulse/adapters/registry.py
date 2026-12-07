"""Adapter factory for LogPulse datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from logpulse.adapters.apache import ApacheAdapter
from logpulse.adapters.base import BaseLogAdapter
from logpulse.adapters.hdfs import HDFSAdapter
from logpulse.adapters.linux import LinuxAdapter
from logpulse.adapters.openstack import OpenStackAdapter
from logpulse.common.io import RAW_DIR

ADAPTER_CLASSES: dict[str, type[BaseLogAdapter]] = {
    "hdfs": HDFSAdapter,
    "apache": ApacheAdapter,
    "linux": LinuxAdapter,
    "openstack": OpenStackAdapter,
}


def get_adapter(dataset_name: str, config: dict[str, Any], raw_root: Path = RAW_DIR) -> BaseLogAdapter:
    cls = ADAPTER_CLASSES.get(dataset_name)
    if cls is None:
        raise ValueError(f"Unknown dataset_name: {dataset_name!r}. Expected one of {sorted(ADAPTER_CLASSES)}")
    return cls(config=config, raw_root=raw_root)
