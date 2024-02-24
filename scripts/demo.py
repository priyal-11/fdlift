"""End to end demo: generate a roster, discover dependencies, list violations, cross-check SQL."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from fdlift.baseline import GateConfig
from fdlift.cli import format_table, render_accepted, render_rejected
from fdlift.discover import discover
from fdlift.generate import write_roster
from fdlift.rules import export_sql, run_rules
from fdlift.table import Table
from fdlift.violations import find_violations


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "roster.csv"
        truth_path = write_roster(csv_path, seed=7)
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        table = Table.from_csv(csv_path)
        config = GateConfig(epsilon=0.03)
        found = discover(table, config, max_lhs=3)

        print(f"roster: {table.n} rows, {len(table.columns)} columns (synthetic, seed 7)")
        print(f"\nAccepted dependencies ({len(found.accepted)})")
        print(render_accepted(found.accepted))
        near_key = [fd for fd in found.rejected if "intake_ref" in fd.lhs]
        print(
            f"\nRejected candidates ({len(found.rejected)}); "
            f"{len(near_key)} have the near-unique intake_ref on the left"
        )
        print(
            f"Selection of 10 of {len(found.rejected)}: the first 6 intake_ref rows, "
            "then the first 4 rows overall (each part sorted by g3)"
        )
        print(render_rejected(near_key[:6] + found.rejected[:4]))

        city = find_violations(table, ("zip",), "city")
        planted = {c["row"]: c["true"] for c in truth["corrupted_cells"] if c["column"] == "city"}
        hits = [v for v in city if v.row in planted]
        fixed = sum(1 for v in hits if v.suggested == planted[v.row])
        print(
            f"\nzip->city: {len(city)} violating rows, {len(planted)} planted typos; "
            f"recall {len(hits) / len(planted):.3f}, precision {len(hits) / len(city):.3f}, "
            f"correct suggestions {fixed}/{len(hits)}"
        )
        print(
            format_table(
                ["row", "zip", "city (observed)", "city (suggested)"],
                [[str(v.row), v.lhs_values[0], v.observed, v.suggested] for v in city[:10]],
            )
        )

        sql = export_sql(found.accepted)
        print("\nFirst exported check")
        print(sql.split("\n\n")[0])
        sql_hits = run_rules(csv_path, found.accepted)
        agree = 0
        for fd in found.accepted:
            lhs = tuple(sorted(fd.lhs, key=table.columns.index))
            expected = sorted({v.lhs_values for v in find_violations(table, lhs, fd.rhs)})
            actual = sorted(tuple(sorted_row) for sorted_row in sql_hits[fd.label])
            agree += expected == actual
        print(f"\nSQL vs partitions: {agree}/{len(found.accepted)} dependencies agree")
        return 0 if agree == len(found.accepted) else 1


if __name__ == "__main__":
    sys.exit(main())
