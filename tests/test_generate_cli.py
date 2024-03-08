import csv
import json
import re
import subprocess
import sys

import pytest

from fdlift.cli import main, parse_fd
from fdlift.generate import (
    COLUMNS,
    generate_roster,
    is_valid_npi,
    npi_check_digit,
    write_roster,
)
from fdlift.table import Table


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\x1b\[[0-9;]*m", "", text)).strip()


def test_npi_check_digit_matches_the_published_example():
    assert npi_check_digit("123456789") == 3
    assert is_valid_npi("1234567893")
    assert not is_valid_npi("1234567890")
    assert not is_valid_npi("123456789")


def test_roster_shape_and_counts(roster_table):
    t = roster_table
    assert t.columns == COLUMNS
    assert 2500 <= t.n <= 3500
    distinct = {c: t.frame[c].nunique() for c in t.columns}
    assert distinct["npi"] == 420
    assert distinct["location_id"] == 260
    assert distinct["zip"] == 45
    assert distinct["state"] == 3
    assert distinct["taxonomy_code"] == 25
    assert distinct["specialty"] == 18
    assert all(is_valid_npi(v) for v in t.frame["npi"])


def test_intake_ref_is_about_97_percent_unique(roster_table):
    counts = roster_table.frame["intake_ref"].value_counts()
    unique_rows = int((counts == 1).sum())
    assert 0.96 <= unique_rows / roster_table.n <= 0.98


def test_providers_work_at_one_to_six_locations(roster_table):
    per = roster_table.frame.groupby("npi")["location_id"].nunique()
    assert per.min() >= 1 and per.max() <= 6 and per.max() >= 5


def test_some_locations_list_two_phone_numbers(roster_table):
    phones = roster_table.frame.groupby("location_id")["phone"].nunique()
    assert 0.02 <= (phones == 2).mean() <= 0.10
    assert phones.max() == 2


def test_a_phone_number_belongs_to_one_location(roster_table):
    assert roster_table.frame.groupby("phone")["location_id"].nunique().max() == 1


def test_several_taxonomy_codes_share_a_label(roster_table):
    per_label = roster_table.frame.groupby("specialty")["taxonomy_code"].nunique()
    assert (per_label > 1).sum() >= 5


def test_ground_truth_lists_planted_fds_and_corruptions(roster_truth):
    assert {(tuple(f["lhs"]), f["rhs"]) for f in roster_truth["planted_fds"]} == {
        (("zip",), "city"),
        (("zip",), "state"),
        (("location_id",), "street"),
        (("location_id",), "zip"),
        (("npi",), "provider_name"),
        (("taxonomy_code",), "specialty"),
    }
    by_column: dict[str, int] = {}
    for cell in roster_truth["corrupted_cells"]:
        by_column[cell["column"]] = by_column.get(cell["column"], 0) + 1
        assert cell["value"] != cell["true"]
    n = roster_truth["rows"]
    assert by_column["city"] == round(0.015 * n)
    assert by_column["provider_name"] == round(0.01 * n)
    assert by_column["specialty"] == round(0.01 * n)


def test_same_seed_same_bytes_and_other_seed_differs(tmp_path):
    write_roster(tmp_path / "a.csv", 7)
    write_roster(tmp_path / "b.csv", 7)
    write_roster(tmp_path / "c.csv", 8)
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()
    assert (tmp_path / "a.csv").read_bytes() != (tmp_path / "c.csv").read_bytes()
    assert generate_roster(7).truth == generate_roster(7).truth


def test_csv_round_trips_through_table(roster_csv):
    with roster_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    table = Table.from_csv(roster_csv)
    assert table.n == len(rows)
    assert table.values("npi")[0] == rows[0]["npi"]


def test_parse_fd():
    cols = ["a", "b", "c"]
    assert parse_fd("a->b", cols) == (("a",), "b")
    assert parse_fd("a, b -> c", cols) == (("a", "b"), "c")
    assert parse_fd("a+b->c", cols) == (("a", "b"), "c")
    for bad in ["a", "a->", "->a", "a->z", "a->a", "a,b->b"]:
        with pytest.raises(ValueError):
            parse_fd(bad, cols)


def test_cli_generate_then_discover_is_deterministic(tmp_path, capsys):
    out = tmp_path / "r.csv"
    assert main(["generate", "--seed", "7", "--out", str(out)]) == 0
    assert (tmp_path / "r.truth.json").exists()
    capsys.readouterr()
    args = ["discover", str(out), "--epsilon", "0.03", "--max-lhs", "3", "--show-rejected"]
    assert main(args) == 0
    first = plain(capsys.readouterr().out)
    assert main(args) == 0
    assert plain(capsys.readouterr().out) == first
    assert "Accepted dependencies" in first and "Rejected candidates" in first
    assert "intake_ref city 0." in first and "uninformative_lhs" in first


def test_cli_discover_rows_sorted_by_g3_lhs_rhs(roster_csv, capsys):
    assert main(["discover", str(roster_csv), "--epsilon", "0.03"]) == 0
    lines = capsys.readouterr().out.splitlines()
    start = lines.index(next(x for x in lines if x.startswith("lhs"))) + 1
    rows = []
    for line in lines[start:]:
        cells = line.split()
        rows.append((float(cells[2]), cells[0], cells[1]))
    assert len(rows) > 10
    assert rows == sorted(rows)


def test_cli_discover_hides_rejected_by_default(roster_csv, capsys):
    main(["discover", str(roster_csv)])
    assert "Rejected" not in capsys.readouterr().out


def test_cli_violations(roster_csv, capsys):
    assert main(["violations", str(roster_csv), "--fd", "zip->city", "--limit", "3"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith("violating rows for zip->city")
    assert len(out) == 1 + 1 + 3


def test_cli_export_rules_sql_and_yaml(roster_csv, capsys):
    assert main(["export-rules", str(roster_csv), "--format", "sql"]) == 0
    sql = capsys.readouterr().out
    assert 'HAVING COUNT(DISTINCT "city") > 1' in sql
    assert main(["export-rules", str(roster_csv), "--format", "yaml"]) == 0
    assert capsys.readouterr().out.startswith("table: roster")


def test_cli_reports_errors_with_exit_code_2(roster_csv, tmp_path, capsys):
    assert main(["violations", str(roster_csv), "--fd", "zip->nope"]) == 2
    assert "unknown column" in capsys.readouterr().err
    assert main(["discover", str(tmp_path / "missing.csv")]) == 2


def test_module_entry_point_runs():
    proc = subprocess.run(
        [sys.executable, "-m", "fdlift", "--help"], capture_output=True, text=True, check=True
    )
    assert "discover" in proc.stdout


def test_json_truth_is_valid_json(roster_csv):
    assert json.loads(roster_csv.with_suffix(".truth.json").read_text())["seed"] == 7


def test_cli_rejects_zero_permutations_even_without_candidates(tmp_path, capsys):
    csv = tmp_path / "tiny.csv"
    csv.write_text("a,b\n1,x\n2,y\n", encoding="utf-8")
    assert main(["discover", str(csv), "--permutations", "0"]) == 2
    assert "permutations must be at least 1" in capsys.readouterr().err
