"""Seeded synthetic provider-directory roster with planted dependencies and noise.

Everything is derived from ``random.Random(seed).random()`` only, so a seed gives the same
roster on every Python version. All names, codes and numbers are invented.
"""

from __future__ import annotations

import csv
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

COLUMNS = [
    "npi",
    "provider_name",
    "taxonomy_code",
    "specialty",
    "location_id",
    "street",
    "city",
    "state",
    "zip",
    "phone",
    "accepting_new",
    "roster_source",
    "intake_ref",
]

PLANTED_FDS = [
    (("zip",), "city"),
    (("zip",), "state"),
    (("location_id",), "street"),
    (("location_id",), "zip"),
    (("npi",), "provider_name"),
    (("taxonomy_code",), "specialty"),
]

N_PROVIDERS = 420
N_LOCATIONS = 260
CITY_TYPO_RATE = 0.015
NAME_VARIANT_RATE = 0.01
SPECIALTY_NOISE_RATE = 0.01
INTAKE_DUPLICATE_PAIRS = (
    45  # 90 of ~3,000 rows share a reference, so ~97% of rows have a unique one
)

_CITIES = {
    "CA": [
        "Alder Falls",
        "Birchwood",
        "Cedar Hollow",
        "Dunmore Bay",
        "Elmridge",
        "Fairhaven",
        "Granite Run",
        "Harlow Point",
        "Ironwood",
        "Juniper Glen",
    ],
    "TX": [
        "Kestrel Mills",
        "Larkspur",
        "Maple Crossing",
        "Northgate",
        "Oakmoor",
        "Pinecrest",
        "Quarry Hill",
        "Redwater",
        "Silverton",
        "Thornfield",
    ],
    "WA": [
        "Umber Cove",
        "Valewood",
        "Willowmere",
        "Yarrow Bend",
        "Zephyr Lake",
        "Ashby Landing",
        "Brightwater",
        "Copperfield",
        "Driftwood",
        "Eastvale",
    ],
}
_ZIP_BASE = {"CA": 90001, "TX": 75001, "WA": 98001}
_AREA = {"CA": "415", "TX": "512", "WA": "206"}
_STREETS = [
    "Main",
    "Oak",
    "Maple",
    "Cedar",
    "Elm",
    "Pine",
    "Lake",
    "Hill",
    "Park",
    "River",
    "Sunset",
    "Ridge",
    "Spring",
    "Mill",
    "Church",
    "Highland",
    "Meadow",
    "Forest",
    "Orchard",
    "Prospect",
    "Bridge",
    "Harbor",
    "Summit",
    "Valley",
    "College",
]
_SUFFIXES = ["St", "Ave", "Blvd", "Rd", "Way", "Dr", "Ln"]
_FIRST = [
    "Alicia",
    "Brandon",
    "Carmen",
    "Derek",
    "Elena",
    "Farid",
    "Grace",
    "Hector",
    "Irene",
    "Jamal",
    "Katya",
    "Liam",
    "Mina",
    "Noah",
    "Olivia",
    "Pedro",
    "Quinn",
    "Rosa",
    "Samir",
    "Tessa",
    "Umar",
    "Vera",
    "Wesley",
    "Ximena",
    "Yusuf",
    "Zoe",
    "Andre",
    "Bianca",
    "Cyrus",
    "Dalia",
]
_LAST = [
    "Abbott",
    "Banerjee",
    "Castillo",
    "Dunn",
    "Eriksen",
    "Fong",
    "Garrett",
    "Haddad",
    "Ibarra",
    "Jensen",
    "Kowalski",
    "Lindqvist",
    "Mendoza",
    "Nakamura",
    "Okafor",
    "Petrov",
    "Quintero",
    "Rahman",
    "Soto",
    "Tran",
    "Ueda",
    "Valdez",
    "Whitfield",
    "Xu",
    "Yilmaz",
    "Zielinski",
    "Archer",
    "Bishop",
    "Calloway",
    "Donovan",
]
# (code, specialty label); the last seven codes share a label with an earlier code.
_TAXONOMY = [
    ("207Q00000X", "Family Medicine"),
    ("207R00000X", "Internal Medicine"),
    ("208000000X", "Pediatrics"),
    ("207V00000X", "Obstetrics and Gynecology"),
    ("207X00000X", "Orthopaedic Surgery"),
    ("2084P0800X", "Psychiatry"),
    ("207N00000X", "Dermatology"),
    ("207T00000X", "Neurological Surgery"),
    ("208D00000X", "General Practice"),
    ("207W00000X", "Ophthalmology"),
    ("207Y00000X", "Otolaryngology"),
    ("208600000X", "General Surgery"),
    ("2085R0202X", "Diagnostic Radiology"),
    ("207L00000X", "Anesthesiology"),
    ("207P00000X", "Emergency Medicine"),
    ("207RE0101X", "Endocrinology"),
    ("207RG0100X", "Gastroenterology"),
    ("207RC0000X", "Cardiovascular Disease"),
    ("207QG0300X", "Family Medicine"),
    ("207RA0000X", "Internal Medicine"),
    ("2080P0006X", "Pediatrics"),
    ("207VG0400X", "Obstetrics and Gynecology"),
    ("207XS0117X", "Orthopaedic Surgery"),
    ("2084N0400X", "Psychiatry"),
    ("207ND0101X", "Dermatology"),
]


class _Rng:
    """Tiny wrapper so every draw goes through ``random()``, whose stream is stable."""

    def __init__(self, seed: int):
        self._r = random.Random(seed)

    def below(self, n: int) -> int:
        return min(int(self._r.random() * n), n - 1)

    def chance(self, p: float) -> bool:
        return self._r.random() < p

    def pick(self, items: Sequence[Any]) -> Any:
        return items[self.below(len(items))]

    def shuffle(self, items: list[Any]) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = self.below(i + 1)
            items[i], items[j] = items[j], items[i]

    def sample(self, items: Sequence[Any], k: int) -> list[Any]:
        pool = list(items)
        self.shuffle(pool)
        return pool[:k]


def npi_check_digit(first_nine: str) -> int:
    """Luhn check digit for an NPI: computed over the constant prefix 80840 + nine digits."""
    digits = [int(c) for c in "80840" + first_nine]
    total = 0
    for position, digit in enumerate(reversed(digits)):
        if position % 2 == 0:  # the digit next to the (absent) check digit is doubled
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return (10 - total % 10) % 10


def is_valid_npi(npi: str) -> bool:
    return len(npi) == 10 and npi.isdigit() and npi_check_digit(npi[:9]) == int(npi[9])


def _misspell(rng: _Rng, word: str, forbidden: set[str]) -> str:
    """A different, never-valid spelling: swap two letters, drop one or double one."""
    for _ in range(50):
        pos = 1 + rng.below(len(word) - 2)
        kind = rng.below(3)
        if kind == 0:
            variant = word[:pos] + word[pos + 1] + word[pos] + word[pos + 2 :]
        elif kind == 1:
            variant = word[:pos] + word[pos + 1 :]
        else:
            variant = word[:pos] + word[pos] + word[pos:]
        if variant != word and variant not in forbidden:
            return variant
    raise RuntimeError("could not misspell " + word)  # pragma: no cover


@dataclass(frozen=True)
class Roster:
    columns: list[str]
    rows: list[dict[str, str]]
    truth: dict[str, Any]


def generate_roster(seed: int = 7) -> Roster:
    """Build the roster rows and the ground truth for ``seed``."""
    rng = _Rng(seed)

    zips: dict[str, tuple[str, str]] = {}  # zip -> (city, state)
    for state, cities in _CITIES.items():
        codes = rng.sample(range(0, 900), 15)
        assigned = list(cities) + [rng.pick(cities) for _ in range(5)]
        rng.shuffle(assigned)
        for offset, city in zip(sorted(codes), assigned, strict=True):
            zips[str(_ZIP_BASE[state] + offset)] = (city, state)
    zip_codes = sorted(zips)

    locations: list[dict[str, str]] = []
    used_streets: set[str] = set()
    for i in range(N_LOCATIONS):
        while True:
            street = f"{100 + rng.below(9800)} {rng.pick(_STREETS)} {rng.pick(_SUFFIXES)}"
            if street not in used_streets:
                used_streets.add(street)
                break
        code = rng.pick(zip_codes)
        city, state = zips[code]
        locations.append(
            {
                "location_id": f"LOC-{i + 1:04d}",
                "street": street,
                "city": city,
                "state": state,
                "zip": code,
                "phone": f"({_AREA[state]}) 555-{i:04d}",
                "phone2": f"({_AREA[state]}) 555-{1000 + i:04d}" if rng.chance(0.05) else "",
            }
        )

    providers: list[dict[str, str]] = []
    used_npis: set[str] = set()
    for _ in range(N_PROVIDERS):
        while True:
            first_nine = "1" + "".join(str(rng.below(10)) for _ in range(8))
            if first_nine not in used_npis:
                used_npis.add(first_nine)
                break
        code, label = rng.pick(_TAXONOMY)
        providers.append(
            {
                "npi": first_nine + str(npi_check_digit(first_nine)),
                "provider_name": f"{rng.pick(_FIRST)} {rng.pick(_LAST)}",
                "taxonomy_code": code,
                "specialty": label,
            }
        )

    rows: list[dict[str, str]] = []
    for provider in providers:
        for loc in rng.sample(locations, 1 + rng.below(6)):
            submissions = 1 + rng.below(3)  # the same pair arrives in 1-3 monthly rosters
            for _ in range(submissions):
                phone = loc["phone2"] if loc["phone2"] and rng.chance(0.5) else loc["phone"]
                rows.append(
                    {
                        **provider,
                        "location_id": loc["location_id"],
                        "street": loc["street"],
                        "city": loc["city"],
                        "state": loc["state"],
                        "zip": loc["zip"],
                        "phone": phone,
                        "accepting_new": "Y" if rng.chance(0.7) else "N",
                        "roster_source": f"group-{1 + rng.below(12):02d}",
                        "intake_ref": "",
                    }
                )
    rng.shuffle(rows)
    n = len(rows)

    refs = [f"INT-{100000 + i * 7 + rng.below(7):06d}" for i in range(n)]
    pairs = rng.sample(range(n), 2 * INTAKE_DUPLICATE_PAIRS)
    for first, second in zip(pairs[::2], pairs[1::2], strict=True):
        refs[second] = refs[first]
    for row, ref in zip(rows, refs, strict=True):
        row["intake_ref"] = ref

    cities = {city for entries in _CITIES.values() for city in entries}
    labels = sorted({label for _, label in _TAXONOMY})
    corrupted: list[dict[str, Any]] = []

    def corrupt(column: str, rate: float, make: Any) -> None:
        for r in sorted(rng.sample(range(n), round(rate * n))):
            true = rows[r][column]
            rows[r][column] = make(true)
            corrupted.append({"row": r, "column": column, "value": rows[r][column], "true": true})

    corrupt("city", CITY_TYPO_RATE, lambda v: _misspell(rng, v, cities))
    corrupt(
        "provider_name",
        NAME_VARIANT_RATE,
        lambda v: f"{v.split()[0][0]}. {v.split()[1]}" if rng.chance(0.5) else f"{v}, MD",
    )
    corrupt("specialty", SPECIALTY_NOISE_RATE, lambda v: rng.pick([x for x in labels if x != v]))
    corrupted.sort(key=lambda c: (c["column"], c["row"]))

    truth = {
        "seed": seed,
        "rows": n,
        "planted_fds": [{"lhs": list(lhs), "rhs": rhs} for lhs, rhs in PLANTED_FDS],
        "corrupted_cells": corrupted,
    }
    return Roster(list(COLUMNS), [{c: r[c] for c in COLUMNS} for r in rows], truth)


def write_roster(csv_path: str | Path, seed: int = 7, truth_path: str | Path | None = None) -> Path:
    """Write the roster CSV and its ground-truth JSON; returns the truth path."""
    roster = generate_roster(seed)
    csv_path = Path(csv_path)
    truth_path = Path(truth_path) if truth_path else csv_path.with_suffix(".truth.json")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=roster.columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(roster.rows)
    truth_path.write_text(
        json.dumps(roster.truth, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return truth_path
