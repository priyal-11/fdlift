import json

import pandas as pd
import pytest
import yaml

from fdlift.rules import export_sql, export_yaml, fd_to_sql, quote, run_rules
from fdlift.table import Table
from fdlift.violations import find_violations, majority


def test_majority_breaks_ties_by_smallest_value():
    assert majority(["b", "a", "b", "a"]) == "a"
    assert majority(["z", "y", "y"]) == "y"


def test_violations_on_a_small_table():
    table = Table(pd.DataFrame({"k": list("aaabbc"), "v": ["x", "x", "y", "p", "q", "r"]}))
    found = find_violations(table, ["k"], "v")
    assert [(v.row, v.observed, v.suggested) for v in found] == [
        (2, "y", "x"),
        (4, "q", "p"),
    ]
    assert found[0].lhs_values == ("a",)


def test_violations_empty_for_an_exact_dependency():
    table = Table(pd.DataFrame({"k": list("aabb"), "v": list("xxyy")}))
    assert find_violations(table, ["k"], "v") == []


def test_violations_count_matches_g3_rows(roster_table):
    from fdlift.partitions import g3_error_rows

    got = find_violations(roster_table, ["zip"], "city")
    pi_x = roster_table.partition(["zip"])
    pi_xa = roster_table.partition(["zip", "city"])
    assert len(got) == g3_error_rows(pi_x, pi_xa)


def test_every_planted_city_typo_is_found_and_corrected(roster_table, roster_truth):
    planted = {
        c["row"]: c["true"] for c in roster_truth["corrupted_cells"] if c["column"] == "city"
    }
    found = find_violations(roster_table, ["zip"], "city")
    flagged = {v.row for v in found}
    assert len(planted) >= 40
    assert set(planted) <= flagged  # recall 1.0
    assert len(set(planted) & flagged) / len(flagged) >= 0.9
    right = sum(1 for v in found if v.row in planted and v.suggested == planted[v.row])
    assert right / len(planted) >= 0.95


def test_name_and_specialty_noise_is_found_too(roster_table, roster_truth):
    for column, lhs in [("provider_name", "npi"), ("specialty", "taxonomy_code")]:
        planted = {c["row"] for c in roster_truth["corrupted_cells"] if c["column"] == column}
        flagged = {v.row for v in find_violations(roster_table, [lhs], column)}
        # A class of two rows is a tie, and the tie goes to the smallest value, so the clean
        # row can be flagged instead of the noisy one; recall stays high regardless.
        assert len(planted & flagged) / len(planted) >= 0.9


def test_sql_text():
    assert fd_to_sql(("zip",), "city") == (
        'SELECT "zip" FROM "roster" GROUP BY "zip" HAVING COUNT(DISTINCT "city") > 1'
    )
    assert quote('a"b') == '"a""b"'


def test_exported_sql_matches_partition_violations_for_every_accepted_fd(
    roster_table, roster_csv, found
):
    by_sql = run_rules(roster_csv, found.accepted)
    assert set(by_sql) == {fd.label for fd in found.accepted}
    for fd in found.accepted:
        lhs = tuple(sorted(fd.lhs, key=roster_table.columns.index))
        expected = sorted({v.lhs_values for v in find_violations(roster_table, lhs, fd.rhs)})
        assert by_sql[fd.label] == expected, fd.label


def test_exact_fd_has_no_sql_violations_and_zip_city_has_some(roster_csv, found):
    by_sql = run_rules(roster_csv, found.accepted)
    assert by_sql["zip->state"] == []
    assert 20 <= len(by_sql["zip->city"]) <= 44


def test_run_rules_treats_empty_cells_as_values(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("k,v\na,\na,x\nb,y\n", encoding="utf-8")
    from fdlift.baseline import ScoredFD

    fd = ScoredFD(("k",), "v", 1, 0.3, 0.5, 0.4, True, None)
    assert run_rules(path, [fd]) == {"k->v": [("a",)]}


def test_export_sql_lists_each_check_with_its_numbers(found):
    text = export_sql(found.accepted)
    assert text.count("GROUP BY") == len(found.accepted)
    assert "-- zip->city  g3=0.0149" in text
    assert text.endswith(";\n")
    assert export_sql([]) == ""


def test_export_yaml_round_trips(found):
    doc = yaml.safe_load(export_yaml(found.accepted))
    assert doc["table"] == "roster"
    names = [r["name"] for r in doc["rules"]]
    assert names == [fd.label for fd in found.accepted]
    rule = doc["rules"][names.index("zip->city")]
    assert rule["lhs"] == ["zip"] and rule["rhs"] == "city"
    assert rule["sql"].startswith('SELECT "zip" FROM "roster"')
    assert json.dumps(rule["lift"]) and rule["lift"] >= 0.9


def test_find_violations_unknown_column_raises(roster_table):
    with pytest.raises(ValueError, match="unknown column 'nope'"):
        find_violations(roster_table, ["nope"], "city")
