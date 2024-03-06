"""Violating rows of a dependency, straight from the partitions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from .table import Table


@dataclass(frozen=True)
class Violation:
    """A row whose right-hand side differs from the majority of its left-hand-side class."""

    row: int
    lhs_values: tuple[str, ...]
    observed: str
    suggested: str


def majority(values: Sequence[str]) -> str:
    """Most frequent value; ties go to the smallest value."""
    counts = Counter(values)
    best = max(counts.values())
    return min(v for v, c in counts.items() if c == best)


def find_violations(table: Table, lhs: Sequence[str], rhs: str) -> list[Violation]:
    """Rows violating ``lhs -> rhs``, ordered by row index, with the majority value as fix."""
    for name in (*lhs, rhs):
        if name not in table.columns:
            raise ValueError(f"unknown column {name!r}")
    lhs = tuple(sorted(lhs, key=table.columns.index))
    rhs_values = table.values(rhs)
    lhs_columns = [table.values(c) for c in lhs]
    found: list[Violation] = []
    for rows in table.partition(lhs).classes():
        target = majority([rhs_values[r] for r in rows])
        for r in rows:
            if rhs_values[r] != target:
                found.append(
                    Violation(r, tuple(col[r] for col in lhs_columns), rhs_values[r], target)
                )
    found.sort(key=lambda v: v.row)
    return found
