"""Export accepted dependencies as DuckDB SQL checks and YAML, and run them."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import duckdb
import yaml

from .baseline import ScoredFD

TABLE_NAME = "roster"
_NO_NULL = "__fdlift_no_null__"


def quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def fd_to_sql(lhs: Sequence[str], rhs: str, table: str = TABLE_NAME) -> str:
    """SQL listing the left-hand-side values that map to more than one right-hand-side value."""
    cols = ", ".join(quote(c) for c in lhs)
    return (
        f"SELECT {cols} FROM {quote(table)} GROUP BY {cols} HAVING COUNT(DISTINCT {quote(rhs)}) > 1"
    )


def export_sql(fds: Sequence[ScoredFD], table: str = TABLE_NAME) -> str:
    """One commented SQL check per dependency; a check passes when it returns no rows."""
    blocks = []
    for fd in fds:
        blocks.append(
            f"-- {fd.label}  g3={fd.g3:.4f} baseline={fd.baseline:.4f} lift={fd.lift:.4f}\n"
            f"{fd_to_sql(fd.lhs, fd.rhs, table)};"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def export_yaml(fds: Sequence[ScoredFD], table: str = TABLE_NAME) -> str:
    rules = [
        {
            "name": fd.label,
            "lhs": list(fd.lhs),
            "rhs": fd.rhs,
            "g3": round(fd.g3, 6),
            "baseline": round(fd.baseline, 6),
            "lift": round(fd.lift, 6),
            "sql": fd_to_sql(fd.lhs, fd.rhs, table),
        }
        for fd in fds
    ]
    return yaml.safe_dump({"table": table, "rules": rules}, sort_keys=False, width=1000)


def run_rules(
    csv_path: str | Path, fds: Sequence[ScoredFD], table: str = TABLE_NAME
) -> dict[str, list[tuple[str, ...]]]:
    """Run each dependency's SQL on the CSV in an in-memory DuckDB.

    Returns, per dependency label, the sorted left-hand-side value tuples that violate it.
    Cells are read as text and an empty cell is an ordinary value, as in the partition code.
    """
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"CREATE TABLE {quote(table)} AS "
            "SELECT * FROM read_csv(?, header=true, delim=',', quote='\"', "
            "all_varchar=true, nullstr=?)",
            [str(csv_path), _NO_NULL],
        )
        out: dict[str, list[tuple[str, ...]]] = {}
        for fd in fds:
            rows = con.execute(fd_to_sql(fd.lhs, fd.rhs, table)).fetchall()
            out[fd.label] = sorted(tuple(str(v) for v in row) for row in rows)
        return out
    finally:
        con.close()
