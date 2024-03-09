import pandas as pd
import pytest

from fdlift.baseline import (
    LOW_LIFT,
    UNINFORMATIVE,
    GateConfig,
    lift_of,
    permutation_baseline,
    score,
)
from fdlift.discover import discover
from fdlift.table import Table
from fdlift.tane import ApproxFD, tane

PLANTED = [
    (("zip",), "city"),
    (("zip",), "state"),
    (("location_id",), "street"),
    (("location_id",), "zip"),
    (("npi",), "provider_name"),
    (("taxonomy_code",), "specialty"),
]


def accepted_keys(found):
    return {(fd.lhs, fd.rhs) for fd in found.accepted}


def test_planted_dependencies_are_accepted(found):
    keys = accepted_keys(found)
    for lhs, rhs in PLANTED:
        assert (lhs, rhs) in keys, f"{lhs}->{rhs}"


def test_traps_are_not_accepted(found):
    keys = accepted_keys(found)
    assert (("npi",), "zip") not in keys
    assert (("specialty",), "taxonomy_code") not in keys


def test_npi_zip_and_specialty_code_fail_g3_not_the_gate(roster_table):
    fds = {(fd.lhs, fd.rhs) for fd in tane(roster_table, 0.03, 3)}
    assert (("npi",), "zip") not in fds
    assert (("specialty",), "taxonomy_code") not in fds


def test_every_intake_ref_dependency_is_rejected_as_uninformative(found):
    with_ref = [fd for fd in found.accepted + found.rejected if "intake_ref" in fd.lhs]
    assert len(with_ref) >= 8
    assert all(fd.reason == UNINFORMATIVE and not fd.accepted for fd in with_ref)
    assert not any("intake_ref" in fd.lhs for fd in found.accepted)


def test_minimality_of_accepted_dependencies(roster_table, found):
    everything = tane(roster_table, 0.03, 3)
    for fd in found.accepted:
        for other in everything:
            if other.rhs == fd.rhs and set(other.lhs) < set(fd.lhs):
                pytest.fail(f"{fd.label} is not minimal: {other.lhs}->{other.rhs}")


def test_accepted_and_rejected_partition_the_tane_output(roster_table, found):
    everything = tane(roster_table, 0.03, 3)
    assert len(found.accepted) + len(found.rejected) == len(everything)
    assert all(fd.reason in {UNINFORMATIVE, LOW_LIFT} for fd in found.rejected)
    assert all(fd.reason is None for fd in found.accepted)


def test_baseline_is_reproducible_for_a_seed_and_differs_across_seeds(roster_table):
    a = permutation_baseline(roster_table, ("zip",), "city", 30, seed=0)
    assert a == permutation_baseline(roster_table, ("zip",), "city", 30, seed=0)
    assert a != permutation_baseline(roster_table, ("zip",), "city", 30, seed=1)


def test_baseline_does_not_depend_on_what_else_is_scored(roster_table):
    alone = permutation_baseline(roster_table, ("zip",), "state", 10, seed=4)
    permutation_baseline(roster_table, ("npi",), "city", 10, seed=4)
    assert alone == permutation_baseline(roster_table, ("zip",), "state", 10, seed=4)


def test_lift_of_zip_city_and_baseline_of_near_key(found, roster_table):
    zip_city = next(fd for fd in found.accepted if fd.lhs == ("zip",) and fd.rhs == "city")
    assert zip_city.lift >= 0.9
    assert permutation_baseline(roster_table, ("intake_ref",), "specialty", 30, seed=0) < 0.15


def test_baseline_of_a_key_is_zero(roster_table):
    assert permutation_baseline(roster_table, ("npi", "location_id", "intake_ref"), "city") == 0.0


def test_lift_arithmetic():
    assert lift_of(0.01, 0.5) == pytest.approx(0.98)
    assert lift_of(0.0, 0.5) == 1.0
    assert lift_of(0.2, 0.0) == 0.0


def test_gate_reasons_from_thresholds(roster_table):
    fd = ApproxFD(("zip",), "city", 44, 44 / roster_table.n)
    assert score(roster_table, fd, GateConfig()).accepted
    low = score(roster_table, fd, GateConfig(lift=0.999))
    assert (low.accepted, low.reason) == (False, LOW_LIFT)
    flat = score(roster_table, fd, GateConfig(beta=0.99))
    assert (flat.accepted, flat.reason) == (False, UNINFORMATIVE)


def test_permutation_count_must_be_positive(roster_table):
    with pytest.raises(ValueError):
        permutation_baseline(roster_table, ("zip",), "city", 0)


def test_discovery_is_sorted_and_deterministic(roster_table, found):
    again = discover(roster_table, GateConfig(epsilon=0.03), max_lhs=3)
    assert again == found
    for group in (found.accepted, found.rejected):
        keys = [(fd.g3, fd.lhs, fd.rhs) for fd in group]
        assert keys == sorted(keys)


def _noisy_rule_table() -> Table:
    """10 classes of 20 rows, each with a majority A (three even values) and 3 rows breaking it."""
    rows = []
    for k in range(10):
        for j in range(20):
            a = "pqr"[k % 3] if j >= 3 else "pqr"[(k + 1 + j % 2) % 3]
            rows.append({"x": f"x{k}", "a": a, "pad": f"{k}-{j}"})
    return Table(pd.DataFrame(rows))


def test_low_lift_rejection_at_default_thresholds():
    table = _noisy_rule_table()
    config = GateConfig(epsilon=0.2)
    assert (config.beta, config.lift) == (0.15, 0.8)
    found = discover(table, config, max_lhs=1)
    fd = next(f for f in found.rejected if f.lhs == ("x",) and f.rhs == "a")
    assert fd.g3 <= config.epsilon
    assert fd.baseline >= config.beta
    assert fd.lift < config.lift
    assert fd.reason == LOW_LIFT


def test_permutations_below_one_is_rejected_when_the_config_is_built():
    for bad in (0, -3):
        with pytest.raises(ValueError, match="permutations must be at least 1"):
            GateConfig(permutations=bad)
