"""Brute-force reference enumerator of minimal approximate functional dependencies."""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from .tane import ApproxFD, within


def _error_rows(frame: pd.DataFrame, lhs: tuple[str, ...], rhs: str) -> int:
    """Rows to delete for lhs -> rhs: group rows by lhs and keep the commonest rhs per group."""
    if not lhs:
        return len(frame) - int(frame[rhs].value_counts().max())
    kept = frame.groupby(list(lhs), sort=False)[rhs].agg(lambda s: s.value_counts().max())
    return len(frame) - int(kept.sum())


def oracle_fds(frame: pd.DataFrame, epsilon: float = 0.0, max_lhs: int = 3) -> list[ApproxFD]:
    """All minimal approximate FDs with |lhs| <= max_lhs, found by checking every subset.

    The empty set counts as a subset for minimality, so a near-constant right-hand side has no
    dependencies; empty-left-hand-side dependencies themselves are not reported.
    """
    columns = [str(c) for c in frame.columns]
    frame = frame.copy()
    frame.columns = columns
    n = len(frame)
    if n < 2:
        return []
    holds: dict[tuple[tuple[str, ...], str], int] = {}
    results: list[ApproxFD] = []
    for rhs in columns:
        others = [c for c in columns if c != rhs]
        for size in range(0, max_lhs + 1):
            for lhs in combinations(others, size):
                rows = _error_rows(frame, lhs, rhs)
                if not within(rows / n, epsilon):
                    continue
                holds[(lhs, rhs)] = rows
                has_smaller = any(
                    (sub, rhs) in holds for k in range(0, size) for sub in combinations(lhs, k)
                )
                if size and not has_smaller:
                    results.append(ApproxFD(lhs, rhs, rows, rows / n))
    results.sort(key=lambda fd: (fd.g3, fd.lhs, fd.rhs))
    return results
