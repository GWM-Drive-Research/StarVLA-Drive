"""Collation helpers for StarVLA-Drive training samples."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def collate_driving_samples(batch: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Return list-style batches expected by current StarVLA VLA frameworks."""
    return list(batch)
