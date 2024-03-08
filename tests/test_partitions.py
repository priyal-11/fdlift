import numpy as np
import pytest

from fdlift.partitions import (
    Partition,
    g3_error,
    g3_error_rows,
    g3_rows_for_codes,
    product,
)
from fdlift.table import Table


def test_g3_on_hand_built_table_is_exactly_one_quarter():
    # X classes hold A values {a: x,x,y; b: z,z; c: w; d: v,u}: delete 1 + 0 + 0 + 1 of 8 rows.
    x = ["a", "a", "a", "b", "b", "c", "d", "d"]
    a = ["x", "x", "y", "z", "z", "w", "v", "u"]
    pi_x = Partition.from_codes(np.unique(x, return_inverse=True)[1])
    pi_xa = Partition.from_codes(
        np.unique([f"{p}{q}" for p, q in zip(x, a, strict=True)], return_inverse=True)[1]
    )
    assert g3_error_rows(pi_x, pi_xa) == 2
    assert g3_error(pi_x, pi_xa) == 0.25


def test_stripped_partition_drops_singletons():
    part = Partition.from_codes(np.array([5, 5, 7, 9, 9, 9, 2]))
    assert part.classes() == [(0, 1), (3, 4, 5)]
    assert part.class_count == 2
    assert part.covered_rows() == 5
    assert not part.is_key()


def test_unique_column_is_a_key_with_no_classes():
    part = Partition.from_codes(np.arange(6))
    assert part.is_key()
    assert part.classes() == []


def test_product_matches_hand_computed_classes():
    a = Partition.from_classes([(0, 1, 2, 3), (4, 5), (6, 7)], 9)
    b = Partition.from_classes([(0, 1, 4), (2, 3, 6, 7), (5, 8)], 9)
    # a x b: {0,1} (both), {2,3} (both), {6,7} (both); 4 is alone in b's class with 0/1 only.
    assert product(a, b).classes() == [(0, 1), (2, 3), (6, 7)]


def test_product_is_commutative_and_drops_new_singletons():
    a = Partition.from_classes([(0, 1, 2), (3, 4)], 6)
    b = Partition.from_classes([(0, 3), (1, 4), (2, 5)], 6)
    assert product(a, b).classes() == []
    assert product(b, a).classes() == []


def test_product_rejects_different_sizes():
    with pytest.raises(ValueError):
        product(Partition.empty(3), Partition.empty(4))


def test_whole_partition_has_one_class():
    assert Partition.whole(4).classes() == [(0, 1, 2, 3)]
    assert Partition.whole(1).classes() == []


def test_g3_rows_for_codes_matches_partition_based_count():
    rng = np.random.default_rng(3)
    lhs = rng.integers(0, 6, size=60)
    rhs = rng.integers(0, 3, size=60)
    pi_x = Partition.from_codes(lhs)
    pi_xa = product(pi_x, Partition.from_codes(rhs))
    assert g3_rows_for_codes(pi_x, rhs) == g3_error_rows(pi_x, pi_xa)


def test_exact_dependency_has_zero_error():
    import pandas as pd

    table = Table(pd.DataFrame({"k": list("aabbc"), "v": list("xxyyz")}))
    assert g3_error(table.partition(["k"]), table.partition(["k", "v"])) == 0.0


def test_table_partition_ignores_column_order_and_caches():
    import pandas as pd

    table = Table(pd.DataFrame({"a": list("xxyy"), "b": list("pqpq"), "c": list("uuuu")}))
    assert table.partition(["b", "a"]) is table.partition(["a", "b"])
    assert table.partition(["c"]).classes() == [(0, 1, 2, 3)]


def test_table_rejects_duplicate_column_names():
    import pandas as pd

    with pytest.raises(ValueError):
        Table(pd.DataFrame([[1, 2]], columns=["a", "a"]))
