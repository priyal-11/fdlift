"""A roster as a table of string columns with cached partitions."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .partitions import Partition, product


class Table:
    """Columns of a dataset, factorised once, with partitions cached per column set."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)
        self.columns: list[str] = [str(c) for c in self.frame.columns]
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("column names must be unique")
        self.n = len(self.frame)
        self._codes: dict[str, np.ndarray] = {}
        self._partitions: dict[tuple[str, ...], Partition] = {}

    @classmethod
    def from_csv(cls, path: str | Path) -> Table:
        """Read a CSV with every cell kept as text; an empty cell is an ordinary value."""
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        return cls(frame)

    def codes(self, column: str) -> np.ndarray:
        """Integer code per row for the column's values (equal value, equal code)."""
        if column not in self._codes:
            codes, _ = pd.factorize(self.frame[column], sort=False)
            self._codes[column] = codes.astype(np.int64)
        return self._codes[column]

    def values(self, column: str) -> list[str]:
        return [str(v) for v in self.frame[column].tolist()]

    def partition(self, columns: Sequence[str]) -> Partition:
        """Stripped partition for a set of columns (order does not matter)."""
        unknown = [c for c in columns if c not in self.columns]
        if unknown:
            raise ValueError(f"unknown column {unknown[0]!r}")
        key = tuple(sorted(columns, key=self.columns.index))
        if key not in self._partitions:
            if not key:
                part = Partition.whole(self.n)
            elif len(key) == 1:
                part = Partition.from_codes(self.codes(key[0]))
            else:
                part = product(self.partition(key[:-1]), self.partition(key[-1:]))
            self._partitions[key] = part
        return self._partitions[key]
