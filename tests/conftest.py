from pathlib import Path

import pytest

from fdlift.baseline import GateConfig
from fdlift.discover import discover
from fdlift.generate import write_roster
from fdlift.table import Table


@pytest.fixture(scope="session")
def roster_csv(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("roster") / "roster.csv"
    write_roster(path, seed=7)
    return path


@pytest.fixture(scope="session")
def roster_table(roster_csv) -> Table:
    return Table.from_csv(roster_csv)


@pytest.fixture(scope="session")
def roster_truth(roster_csv) -> dict:
    import json

    return json.loads(roster_csv.with_suffix(".truth.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def found(roster_table):
    return discover(roster_table, GateConfig(epsilon=0.03), max_lhs=3)
