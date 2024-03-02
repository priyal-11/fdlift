"""End-to-end discovery: TANE, then the permutation-baseline gate."""

from __future__ import annotations

from dataclasses import dataclass

from .baseline import GateConfig, ScoredFD, score_all
from .table import Table
from .tane import tane


@dataclass(frozen=True)
class Discovery:
    """Accepted and rejected dependencies, each sorted by (g3, lhs, rhs)."""

    accepted: list[ScoredFD]
    rejected: list[ScoredFD]
    config: GateConfig
    max_lhs: int


def discover(table: Table, config: GateConfig | None = None, max_lhs: int = 3) -> Discovery:
    config = config or GateConfig()
    scored = score_all(table, tane(table, config.epsilon, max_lhs), config)
    return Discovery(
        accepted=[s for s in scored if s.accepted],
        rejected=[s for s in scored if not s.accepted],
        config=config,
        max_lhs=max_lhs,
    )
