import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from fdlift.oracle import oracle_fds
from fdlift.table import Table
from fdlift.tane import tane


def random_frame(seed: int, rows: int = 40, cols: int = 5) -> pd.DataFrame:
    """Columns of 2-4 values; the last two are (noisy) functions of earlier ones so FDs exist."""
    rng = np.random.default_rng(seed)
    values: list[np.ndarray] = []
    for j in range(cols):
        card = int(rng.integers(2, 5))
        if j >= cols - 2:
            source = values[int(rng.integers(0, j))]
            mapping = rng.integers(0, card, size=int(source.max()) + 1)
            column = mapping[source]
            noisy = rng.random(rows) < (0.04 if seed % 2 else 0.0)
            column = np.where(noisy, rng.integers(0, card, size=rows), column)
        else:
            column = rng.integers(0, card, size=rows)
        values.append(column)
    return pd.DataFrame({f"c{j}": [str(v) for v in col] for j, col in enumerate(values)})


def keyed(fds):
    return [(fd.lhs, fd.rhs, fd.error_rows) for fd in fds]


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("epsilon", [0.0, 0.05])
def test_tane_equals_oracle_on_seeded_random_tables(seed, epsilon):
    frame = random_frame(seed)
    assert keyed(tane(Table(frame), epsilon, 3)) == keyed(oracle_fds(frame, epsilon, 3))


def test_random_tables_actually_contain_dependencies():
    total = sum(len(oracle_fds(random_frame(s), 0.05, 3)) for s in range(30))
    assert total > 30


@settings(
    max_examples=60, derandomize=True, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
@given(
    st.lists(st.lists(st.integers(0, 2), min_size=4, max_size=4), min_size=2, max_size=14),
    st.sampled_from([0.0, 0.1, 0.25]),
    st.integers(1, 3),
)
def test_tane_equals_oracle_on_hypothesis_tables(rows, epsilon, max_lhs):
    frame = pd.DataFrame(rows, columns=list("abcd")).astype(str)
    assert keyed(tane(Table(frame), epsilon, max_lhs)) == keyed(oracle_fds(frame, epsilon, max_lhs))


def test_known_exact_dependency_is_found_and_minimal():
    frame = pd.DataFrame(
        {"zip": list("aabbcc"), "city": list("xxyyzz"), "id": list("123456"), "tag": list("pqpqpq")}
    )
    fds = {(fd.lhs, fd.rhs) for fd in tane(Table(frame), 0.0, 3)}
    assert (("zip",), "city") in fds
    assert (("city",), "zip") in fds
    assert (("zip", "tag"), "city") not in fds  # not minimal


def test_results_are_sorted_by_g3_then_names():
    fds = tane(Table(random_frame(4)), 0.1, 3)
    keys = [(fd.g3, fd.lhs, fd.rhs) for fd in fds]
    assert keys == sorted(keys)


def test_max_lhs_limits_left_hand_side_size():
    fds = tane(Table(random_frame(5)), 0.05, 2)
    assert fds and all(len(fd.lhs) <= 2 for fd in fds)
    assert fds == [fd for fd in tane(Table(random_frame(5)), 0.05, 3) if len(fd.lhs) <= 2]


def test_degenerate_inputs_return_nothing():
    assert tane(Table(pd.DataFrame({"a": ["1"], "b": ["2"]})), 0.0, 3) == []
    assert tane(Table(pd.DataFrame({"a": ["1", "2"]})), 0.0, 3) == []
