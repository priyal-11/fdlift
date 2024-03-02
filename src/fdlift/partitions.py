"""Stripped partitions and the g3 error measure.

A partition groups row indices into equivalence classes (rows that agree on a set of columns).
It is *stripped*: classes of size one are dropped, because a row that is alone in its class can
never violate a dependency. Internally a partition is a label vector (class id per row, -1 for
stripped rows) plus the class sizes, which keeps products and error counts vectorised.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Partition:
    """Stripped partition of ``n`` rows."""

    n: int
    labels: np.ndarray  # int64, class id per row, -1 when the row is in a singleton class
    sizes: np.ndarray  # int64, size of each class, indexed by class id

    @classmethod
    def empty(cls, n: int) -> Partition:
        return cls(n, np.full(n, -1, dtype=np.int64), np.zeros(0, dtype=np.int64))

    @classmethod
    def whole(cls, n: int) -> Partition:
        """The partition of the empty attribute set: every row in one class."""
        if n < 2:
            return cls.empty(n)
        return cls(n, np.zeros(n, dtype=np.int64), np.array([n], dtype=np.int64))

    @classmethod
    def from_codes(cls, codes: np.ndarray) -> Partition:
        """Partition rows by equal integer code."""
        codes = np.asarray(codes)
        n = len(codes)
        if n == 0:
            return cls.empty(0)
        _, inverse, counts = np.unique(codes, return_inverse=True, return_counts=True)
        inverse = inverse.reshape(-1)
        keep = counts >= 2
        new_id = np.cumsum(keep) - 1
        new_id[~keep] = -1
        return cls(n, new_id[inverse].astype(np.int64), counts[keep].astype(np.int64))

    @classmethod
    def from_classes(cls, classes: Iterable[Sequence[int]], n: int) -> Partition:
        """Build a partition from explicit classes of row indices (singletons are dropped)."""
        labels = np.full(n, -1, dtype=np.int64)
        sizes: list[int] = []
        for members in classes:
            members = list(members)
            if len(members) < 2:
                continue
            labels[members] = len(sizes)
            sizes.append(len(members))
        return cls(n, labels, np.array(sizes, dtype=np.int64))

    @property
    def class_count(self) -> int:
        return len(self.sizes)

    def is_key(self) -> bool:
        """True when every row is alone in its class (the column set is unique)."""
        return self.class_count == 0

    def covered_rows(self) -> int:
        """Rows that sit in a non-singleton class."""
        return int(self.sizes.sum())

    def classes(self) -> list[tuple[int, ...]]:
        """Classes as sorted tuples of row indices, ordered by their smallest row index."""
        rows = np.flatnonzero(self.labels >= 0)
        if rows.size == 0:
            return []
        order = np.argsort(self.labels[rows], kind="stable")
        grouped: dict[int, list[int]] = {}
        for row in rows[order]:
            grouped.setdefault(int(self.labels[row]), []).append(int(row))
        return sorted((tuple(members) for members in grouped.values()), key=lambda c: c[0])


def product(a: Partition, b: Partition) -> Partition:
    """Partition product: rows share a class when they share one in both inputs."""
    if a.n != b.n:
        raise ValueError("partitions cover different row counts")
    rows = np.flatnonzero((a.labels >= 0) & (b.labels >= 0))
    if rows.size == 0:
        return Partition.empty(a.n)
    key = a.labels[rows] * np.int64(max(b.class_count, 1)) + b.labels[rows]
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    keep = counts >= 2
    new_id = np.cumsum(keep) - 1
    new_id[~keep] = -1
    labels = np.full(a.n, -1, dtype=np.int64)
    labels[rows] = new_id[inverse]
    return Partition(a.n, labels, counts[keep].astype(np.int64))


def g3_error_rows(pi_x: Partition, pi_xa: Partition) -> int:
    """Rows to delete so that X -> A holds exactly, from the partitions of X and of X + A.

    Within each class of X the rows that agree on A form classes of ``pi_xa``; keeping the
    largest one (or a single row when A is all distinct) and deleting the rest is optimal.
    """
    if pi_x.class_count == 0:
        return 0
    rows = np.flatnonzero(pi_xa.labels >= 0)
    keep = np.ones(pi_x.class_count, dtype=np.int64)
    if rows.size:
        x_class = pi_x.labels[rows]
        np.maximum.at(keep, x_class, pi_xa.sizes[pi_xa.labels[rows]])
    return int(pi_x.sizes.sum() - keep.sum())


def g3_error(pi_x: Partition, pi_xa: Partition) -> float:
    """g3 of X -> A as a fraction of all rows."""
    if pi_x.n == 0:
        return 0.0
    return g3_error_rows(pi_x, pi_xa) / pi_x.n


def g3_rows_for_codes(pi_x: Partition, rhs_codes: np.ndarray) -> int:
    """Same count as :func:`g3_error_rows`, straight from the right-hand-side value codes.

    Used for the permutation baseline, where a fresh partition of a shuffled column per round
    would be wasted work.
    """
    if pi_x.class_count == 0:
        return 0
    rows = np.flatnonzero(pi_x.labels >= 0)
    codes = np.asarray(rhs_codes, dtype=np.int64)
    width = np.int64(codes.max() + 1)
    key = pi_x.labels[rows] * width + codes[rows]
    unique_keys, counts = np.unique(key, return_counts=True)
    best = np.zeros(pi_x.class_count, dtype=np.int64)
    np.maximum.at(best, unique_keys // width, counts)
    return int(pi_x.sizes.sum() - best.sum())
