"""Permutation baseline and the acceptance gate.

g3 rewards a left-hand side whose values are nearly all distinct: such a column "determines"
everything because almost every class has one row. To tell a real rule from that artefact the
baseline asks how low g3(X -> A) gets by chance for the same partition of X: it shuffles column
A (keeping its value frequencies) and averages g3 over seeded rounds. ``lift = 1 - g3 / baseline``
is the share of that chance-level error the rule removes.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from .partitions import g3_rows_for_codes
from .table import Table
from .tane import ApproxFD

UNINFORMATIVE = "uninformative_lhs"
LOW_LIFT = "low_lift"


@dataclass(frozen=True)
class GateConfig:
    epsilon: float = 0.03
    beta: float = 0.15
    lift: float = 0.8
    permutations: int = 30
    seed: int = 0

    def __post_init__(self) -> None:
        if self.permutations < 1:
            raise ValueError("permutations must be at least 1")


@dataclass(frozen=True)
class ScoredFD:
    """A discovered dependency with its baseline, lift and gate verdict."""

    lhs: tuple[str, ...]
    rhs: str
    error_rows: int
    g3: float
    baseline: float
    lift: float
    accepted: bool
    reason: str | None

    @property
    def label(self) -> str:
        return f"{'+'.join(self.lhs)}->{self.rhs}"


def _rng_for(seed: int, lhs: tuple[str, ...], rhs: str) -> np.random.Generator:
    """One generator per dependency, so a result never depends on what else was scored."""
    tag = zlib.crc32(f"{','.join(lhs)}->{rhs}".encode())
    return np.random.default_rng([seed, tag])


def permutation_baseline(
    table: Table, lhs: tuple[str, ...], rhs: str, permutations: int = 30, seed: int = 0
) -> float:
    """Mean g3 of lhs -> rhs over ``permutations`` seeded shuffles of the rhs column."""
    if permutations < 1:
        raise ValueError("permutations must be at least 1")
    if table.n == 0:
        return 0.0
    pi_x = table.partition(lhs)
    codes = table.codes(rhs)
    rng = _rng_for(seed, lhs, rhs)
    total = 0
    for _ in range(permutations):
        total += g3_rows_for_codes(pi_x, rng.permutation(codes))
    return total / permutations / table.n


def lift_of(g3: float, baseline: float) -> float:
    """1 - g3 / baseline; zero when the baseline is zero (nothing to lift over)."""
    return 1.0 - g3 / baseline if baseline > 0 else 0.0


def score(table: Table, fd: ApproxFD, config: GateConfig) -> ScoredFD:
    """Attach the baseline and gate verdict to a dependency already known to have g3 <= epsilon."""
    baseline = permutation_baseline(table, fd.lhs, fd.rhs, config.permutations, config.seed)
    lift = lift_of(fd.g3, baseline)
    if baseline < config.beta:
        accepted, reason = False, UNINFORMATIVE
    elif lift < config.lift:
        accepted, reason = False, LOW_LIFT
    else:
        accepted, reason = True, None
    return ScoredFD(fd.lhs, fd.rhs, fd.error_rows, fd.g3, baseline, lift, accepted, reason)


def score_all(table: Table, fds: list[ApproxFD], config: GateConfig) -> list[ScoredFD]:
    scored = [score(table, fd, config) for fd in fds]
    scored.sort(key=lambda s: (s.g3, s.lhs, s.rhs))
    return scored
