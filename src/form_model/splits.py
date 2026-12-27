"""Deterministic poem-level data splits for analyzer development."""

from __future__ import annotations

import hashlib
from typing import Literal

DataSplit = Literal["all", "development", "validation"]
_SPLIT_SALT = "form-model-analyzer-poem-split-v2"


def poem_in_split(identifier: str, split: DataSplit) -> bool:
    """Assign 80% of poems to development and 20% to validation.

    The assignment depends only on the poem identifier, never input order or
    Python's randomized hash function. ``all`` is intended for final baseline
    reporting, not iterative threshold selection.
    """
    if split == "all":
        return True
    if split not in {"development", "validation"}:
        raise ValueError(f"Unknown data split: {split}")
    digest = hashlib.sha256(f"{_SPLIT_SALT}:{identifier}".encode()).digest()
    is_validation = digest[0] % 5 == 0
    return is_validation if split == "validation" else not is_validation
