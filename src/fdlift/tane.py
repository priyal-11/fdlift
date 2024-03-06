"""Level-wise TANE search for minimal approximate functional dependencies.

The search walks the attribute lattice one level at a time. Each set X carries a candidate set
C+(X) of right-hand sides that can still give a *minimal* dependency X \\ {A} -> A:

* A is dropped from C+(X) as soon as X \\ {A} -> A holds within epsilon (a larger left-hand side
  would not be minimal);
* when that dependency holds exactly, every attribute outside X is dropped too, because for any
  superset Y of X the partitions of Y and Y \\ {A} coincide;
* sets with an empty C+ are pruned, and a set whose partition is a key is pruned after emitting
  the dependencies it determines.

g3 only ever shrinks when attributes are added to the left-hand side, which is what makes the
pruning safe at any epsilon.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from .partitions import Partition, g3_error_rows, product
from .table import Table

_SLACK = 1e-12


@dataclass(frozen=True)
class ApproxFD:
    """A minimal approximate dependency ``lhs -> rhs`` with its g3 error."""

    lhs: tuple[str, ...]
    rhs: str
    error_rows: int
    g3: float

    @property
    def label(self) -> str:
        return f"{'+'.join(self.lhs)}->{self.rhs}"


def within(g3: float, epsilon: float) -> bool:
    """Shared threshold test so the oracle and TANE agree on boundary cases."""
    return g3 <= epsilon + _SLACK


def _bits(mask: int) -> Iterator[int]:
    while mask:
        low = mask & -mask
        yield low
        mask ^= low


def tane(table: Table, epsilon: float = 0.0, max_lhs: int = 3) -> list[ApproxFD]:
    """Every minimal approximate FD X -> A with |X| <= max_lhs and g3 <= epsilon.

    Minimal means no proper subset Y of X (the empty set included) has g3(Y -> A) <= epsilon.
    Dependencies with an empty left-hand side (near-constant columns) are used for pruning but
    not reported. The result is sorted by (g3, lhs, rhs).
    """
    n, names = table.n, table.columns
    m = len(names)
    if n < 2 or m < 2 or max_lhs < 1:
        return []
    full = (1 << m) - 1
    index = {1 << i: i for i in range(m)}

    def names_of(mask: int) -> tuple[str, ...]:
        return tuple(names[index[b]] for b in _bits(mask))

    cplus: dict[int, int] = {0: full}
    previous: dict[int, Partition] = {0: Partition.whole(n)}
    current: dict[int, Partition] = {1 << i: table.partition([names[i]]) for i in range(m)}
    found: dict[int, list[int]] = {1 << i: [] for i in range(m)}  # rhs bit -> lhs masks
    results: list[ApproxFD] = []

    def emit(lhs: int, rhs: int, error_rows: int) -> None:
        found[rhs].append(lhs)
        if lhs:
            results.append(ApproxFD(names_of(lhs), names[index[rhs]], error_rows, error_rows / n))

    level = sorted(current)
    size = 1
    while level and size <= max_lhs + 1:
        for x in level:
            candidates = full
            for a in _bits(x):
                candidates &= cplus.get(x ^ a, 0)
            cplus[x] = candidates

        for x in level:
            for a in _bits(x & cplus[x]):
                lhs = x ^ a
                error_rows = g3_error_rows(previous[lhs], current[x])
                if within(error_rows / n, epsilon):
                    emit(lhs, a, error_rows)
                    cplus[x] &= ~a
                    if error_rows == 0:
                        cplus[x] &= x

        survivors: list[int] = []
        for x in level:
            if cplus[x] == 0:
                continue
            if current[x].is_key():
                if size <= max_lhs:
                    for a in _bits(cplus[x] & ~x):
                        if not any(y & ~x == 0 for y in found[a]):
                            emit(x, a, 0)
                continue
            survivors.append(x)

        if size > max_lhs:
            break
        alive = set(survivors)
        nxt: dict[int, Partition] = {}
        for x in survivors:
            top = 1 << (x.bit_length() - 1)
            for a in _bits(full & ~((top << 1) - 1)):
                y = x | a
                if all((y ^ b) in alive for b in _bits(y)):
                    nxt[y] = product(current[x], current[y ^ top])
        previous, current = current, nxt
        level = sorted(current)
        size += 1

    results.sort(key=lambda fd: (fd.g3, fd.lhs, fd.rhs))
    return results
