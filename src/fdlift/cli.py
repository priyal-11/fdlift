"""Command-line interface: generate, discover, violations, export-rules."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .baseline import GateConfig, ScoredFD
from .discover import Discovery, discover
from .generate import write_roster
from .rules import export_sql, export_yaml
from .table import Table
from .violations import find_violations


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Left-aligned fixed-width table; the last column is not padded."""
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(cell)) for w, cell in zip(widths, row, strict=True)]

    def line(cells: Sequence[str]) -> str:
        padded = [c.ljust(w) for c, w in zip(cells, widths, strict=True)]
        return "  ".join(padded).rstrip()

    return "\n".join([line(headers), *(line(r) for r in rows)])


def render_accepted(fds: Sequence[ScoredFD]) -> str:
    return format_table(
        ["lhs", "rhs", "g3", "baseline", "lift", "violating_rows"],
        [
            [
                "+".join(f.lhs),
                f.rhs,
                f"{f.g3:.6f}",
                f"{f.baseline:.4f}",
                f"{f.lift:.4f}",
                str(f.error_rows),
            ]
            for f in fds
        ],
    )


def render_rejected(fds: Sequence[ScoredFD]) -> str:
    return format_table(
        ["lhs", "rhs", "g3", "baseline", "reason"],
        [["+".join(f.lhs), f.rhs, f"{f.g3:.6f}", f"{f.baseline:.4f}", f.reason or ""] for f in fds],
    )


def render_discovery(table: Table, found: Discovery, show_rejected: bool) -> str:
    c = found.config
    parts = [
        f"{table.n} rows, {len(table.columns)} columns; epsilon={c.epsilon} "
        f"max_lhs={found.max_lhs} beta={c.beta} lift>={c.lift} "
        f"permutations={c.permutations} seed={c.seed}",
        "",
        f"Accepted dependencies ({len(found.accepted)})",
        render_accepted(found.accepted),
    ]
    if show_rejected:
        parts += [
            "",
            f"Rejected candidates ({len(found.rejected)})",
            render_rejected(found.rejected),
        ]
    return "\n".join(parts)


def parse_fd(spec: str, columns: Sequence[str]) -> tuple[tuple[str, ...], str]:
    """Parse ``"a,b->c"`` (``+`` also separates left-hand-side columns)."""
    if "->" not in spec:
        raise ValueError(f"expected 'lhs->rhs', got {spec!r}")
    left, right = (part.strip() for part in spec.split("->", 1))
    lhs = tuple(c.strip() for c in left.replace("+", ",").split(",") if c.strip())
    if not lhs or not right:
        raise ValueError(f"expected 'lhs->rhs', got {spec!r}")
    for name in (*lhs, right):
        if name not in columns:
            raise ValueError(f"unknown column {name!r}; columns are {', '.join(columns)}")
    if right in lhs:
        raise ValueError("the right-hand side must not appear on the left")
    return lhs, right


def _add_gate_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("csv", help="roster CSV")
    p.add_argument("--epsilon", type=float, default=0.03, help="largest g3 error (default 0.03)")
    p.add_argument("--max-lhs", type=int, default=3, help="largest left-hand side (default 3)")
    p.add_argument("--beta", type=float, default=0.15, help="minimum baseline (default 0.15)")
    p.add_argument("--lift", type=float, default=0.8, help="minimum lift (default 0.8)")
    p.add_argument("--permutations", type=int, default=30, help="baseline rounds (default 30)")
    p.add_argument("--seed", type=int, default=0, help="baseline seed (default 0)")


def _config(args: argparse.Namespace) -> GateConfig:
    return GateConfig(args.epsilon, args.beta, args.lift, args.permutations, args.seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fdlift", description="Approximate functional dependencies, gated by a baseline."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a synthetic roster CSV and its ground truth")
    gen.add_argument("--seed", type=int, default=7)
    gen.add_argument("--out", required=True, help="CSV path to write")
    gen.add_argument("--truth", help="ground-truth JSON path (default: <out>.truth.json)")

    dis = sub.add_parser("discover", help="find approximate functional dependencies")
    _add_gate_options(dis)
    dis.add_argument("--show-rejected", action="store_true", help="also list rejected FDs")

    vio = sub.add_parser("violations", help="list rows violating one dependency")
    vio.add_argument("csv")
    vio.add_argument("--fd", required=True, help='for example "zip->city"')
    vio.add_argument("--limit", type=int, default=0, help="show at most this many rows")

    exp = sub.add_parser("export-rules", help="export accepted FDs as DuckDB SQL or YAML")
    _add_gate_options(exp)
    exp.add_argument("--format", choices=["sql", "yaml"], default="sql")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generate":
            truth = write_roster(args.out, args.seed, args.truth)
            print(f"wrote {args.out} and {truth}")
        elif args.command == "discover":
            table = Table.from_csv(args.csv)
            found = discover(table, _config(args), args.max_lhs)
            print(render_discovery(table, found, args.show_rejected))
        elif args.command == "violations":
            table = Table.from_csv(args.csv)
            lhs, rhs = parse_fd(args.fd, table.columns)
            found_rows = find_violations(table, lhs, rhs)
            shown = found_rows[: args.limit] if args.limit else found_rows
            print(f"{len(found_rows)} violating rows for {'+'.join(lhs)}->{rhs}")
            print(
                format_table(
                    ["row", "+".join(lhs), f"{rhs} (observed)", f"{rhs} (suggested)"],
                    [[str(v.row), "+".join(v.lhs_values), v.observed, v.suggested] for v in shown],
                )
            )
        else:
            table = Table.from_csv(args.csv)
            found = discover(table, _config(args), args.max_lhs)
            exporter = export_sql if args.format == "sql" else export_yaml
            sys.stdout.write(exporter(found.accepted))
    except (ValueError, OSError) as exc:
        print(f"fdlift: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
