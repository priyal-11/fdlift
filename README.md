# fdlift

[![CI](https://github.com/priyal-11/fdlift/actions/workflows/ci.yml/badge.svg)](https://github.com/priyal-11/fdlift/actions/workflows/ci.yml)

![fdlift](assets/hero.png)

fdlift finds approximate functional dependencies in provider-directory rosters (a ZIP code determines its city, a location ID its street, an NPI its provider name) and turns the ones it trusts into DuckDB checks. It searches the lattice of left-hand sides with TANE, measures each rule with the g3 error, and accepts a rule only when it beats a permutation baseline, so a near-unique column cannot pass as a rule. All data in this repository is synthetic.

## The problem

Health plans publish provider directories assembled from rosters that provider groups send every month, and audits keep finding large shares of entries wrong. Column-level checks miss the errors that matter most: a misspelt city or a provider name changed at one of six locations is valid on its own and wrong only against the other rows that share its ZIP code or NPI. Those rules are dependencies nobody wrote down.

Mining them naively fails in a specific way. g3, the share of rows to delete so that X -> A holds exactly, is tiny for any X whose values are almost all distinct, because almost every class has one row. A near-unique reference column "determines" every other column and floods the output. fdlift asks how low g3 gets by chance for the same partition of X, and accepts X -> A only when the observed g3 is far below that chance level.

## How it works

```mermaid
flowchart TD
    A[Roster CSV] --> B[Stripped partitions<br/>per column set]
    B --> C[TANE lattice search<br/>minimal FDs with g3 <= epsilon]
    C --> D{Permutation baseline gate<br/>baseline >= beta and lift >= lambda}
    D -->|fails| E[Rejected FDs<br/>uninformative_lhs or low_lift]
    D -->|passes| F[Accepted FDs]
    F --> G[Violating rows<br/>with suggested correction]
    F --> H[DuckDB SQL and YAML checks]
    G --> I{Cross-check<br/>same violating X values}
    H --> I
```

- `partitions.py` stores a stripped partition (classes of row indices, singletons removed) as a label vector. The partition product and g3 are vectorised with NumPy. g3 of X -> A comes from the partitions of X and of X plus A: in each X class, keep the largest A class and delete the rest.
- `tane.py` walks the lattice level by level with C+ candidate sets, minimality pruning and key pruning, and returns every minimal FD with g3 <= epsilon and at most `max_lhs` columns on the left.
- `baseline.py` shuffles column A `R` times (seeded, default 30), averages g3 of X -> A over the shuffles, and defines `lift = 1 - g3 / baseline`. A rule is accepted when g3 <= epsilon, baseline >= beta (0.15) and lift >= lambda (0.8). A rejected rule keeps its reason: `uninformative_lhs` when baseline < beta, otherwise `low_lift`.
- `violations.py` lists the rows whose A differs from the majority A of their X class (ties go to the smallest value) and suggests that majority value.
- `rules.py` writes `SELECT x FROM roster GROUP BY x HAVING COUNT(DISTINCT a) > 1` for each accepted FD, as SQL or YAML, and `run_rules()` executes the SQL on a CSV in an in-memory DuckDB.
- `oracle.py` is a brute-force enumerator over every left-hand-side subset with pandas `groupby`, used only as the test reference. `generate.py` writes the synthetic roster and a ground-truth JSON.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

fdlift generate --seed 7 --out roster.csv          # also writes roster.truth.json
fdlift discover roster.csv --epsilon 0.03 --max-lhs 3 --show-rejected
fdlift violations roster.csv --fd "zip->city" --limit 10
fdlift export-rules roster.csv --format sql        # or --format yaml

python scripts/demo.py                             # the output shown below
pytest
```

`discover` and `export-rules` also take `--beta`, `--lift`, `--permutations` and `--seed`.

## Example output

`python scripts/demo.py` on the seed-7 roster. Rows of the accepted table that are left out are marked with `...` (the rest are consecutive rows of the real output; the six planted dependencies are all shown). The rejected table is a selection of 10 of its rows, as its caption says.

```text
roster: 2952 rows, 13 columns (synthetic, seed 7)

Accepted dependencies (45)
lhs                               rhs            g3        baseline  lift    violating_rows
city                              state          0.000000  0.6096    1.0000  0
location_id                       state          0.000000  0.5225    1.0000  0
location_id                       street         0.000000  0.8906    1.0000  0
location_id                       zip            0.000000  0.8346    1.0000  0
...
zip                               state          0.000000  0.6072    1.0000  0
...
npi                               provider_name  0.010163  0.8432    0.9879  30
taxonomy_code                     specialty      0.010163  0.8767    0.9884  30
...
zip                               city           0.014905  0.8902    0.9833  44
...
npi+zip                           street         0.029810  0.5106    0.9416  88

Rejected candidates (54); 12 have the near-unique intake_ref on the left
Selection of 10 of 54: the first 6 intake_ref rows, then the first 4 rows overall (each part sorted by g3)
lhs                               rhs            g3        baseline  reason
intake_ref                        accepting_new  0.007114  0.0064    uninformative_lhs
intake_ref                        state          0.010163  0.0100    uninformative_lhs
intake_ref                        roster_source  0.014228  0.0137    uninformative_lhs
intake_ref                        specialty      0.014228  0.0144    uninformative_lhs
intake_ref                        taxonomy_code  0.014566  0.0148    uninformative_lhs
intake_ref                        city           0.014905  0.0147    uninformative_lhs
npi+zip+roster_source             phone          0.004743  0.0608    uninformative_lhs
provider_name+zip+roster_source   location_id    0.004743  0.0613    uninformative_lhs
provider_name+zip+roster_source   street         0.004743  0.0615    uninformative_lhs
provider_name+city+roster_source  specialty      0.005759  0.0628    uninformative_lhs

zip->city: 44 violating rows, 44 planted typos; recall 1.000, precision 1.000, correct suggestions 44/44
row  zip    city (observed)  city (suggested)
37   75372  Oakomor          Oakmoor
231  90597  Harlow oint      Harlow Point
284  75591  Laarkspur        Larkspur
316  75460  Northgtae        Northgate
331  75372  Oakmor           Oakmoor
438  90855  Fairhhaven       Fairhaven
459  98639  Vaalewood        Valewood
477  98543  Zephy rLake      Zephyr Lake
491  90182  Juniper len      Juniper Glen
573  98433  Driftwodo        Driftwood

First exported check
-- city->state  g3=0.0000 baseline=0.6096 lift=1.0000
SELECT "city" FROM "roster" GROUP BY "city" HAVING COUNT(DISTINCT "state") > 1;

SQL vs partitions: 45/45 dependencies agree
```

Besides the six planted rules, the accepted set contains rules that hold on this data for structural reasons, for example `street -> location_id` (every street is unique to a location), `phone -> location_id` (each phone number belongs to one location) and `phone -> state`. Many accepted rules have a compound left-hand side that is nearly a key, for example `npi+zip -> location_id` (g3 0.0298, 88 violating rows): the baseline only rules out a left-hand side whose chance g3 is low, and a combination such as npi+zip is not unique enough for that. These are true here but not independent findings, and exported as checks they would flag false alarms on a new roster. The guarantee that "a near-unique column cannot pass as a rule" holds for single columns, not for such combinations.

## Design decisions

- **g3 as the error measure.** It equals the share of rows a data steward must fix for the rule to hold, and the violating rows come straight from the partitions. The cost is the near-key weakness described above, which the baseline addresses.
- **Permutation baseline over a threshold on key-ness.** Shuffling A keeps its value frequencies and the partition of X, so the baseline is specific to each (X, A) pair. A fixed rule such as "ignore columns that are 90% unique" would also drop real rules such as `npi -> provider_name`. The cost is `R` extra passes per candidate; the pass is a single NumPy group count, so it stays cheap.
- **One seeded generator per dependency.** The shuffle for (X, A) is seeded from the run seed and a CRC of the dependency's name, so a result does not change when other dependencies are scored or the order changes.
- **Minimal FDs only, empty left-hand side not reported.** A near-constant column would otherwise make every other column a "determinant"; it is used for pruning and not listed.
- **SQL as the exported form.** The check is a plain `GROUP BY ... HAVING COUNT(DISTINCT ...) > 1` that a data team can run in any warehouse. It reads cells as text and treats an empty cell as an ordinary value, matching the partition code; a test compares the two for every accepted rule.
- **Majority correction with a smallest-value tie-break.** The suggestion is deterministic. In an X class of two rows the tie goes to the smaller string, so the clean row is sometimes the one flagged; the tests allow for this.

## Testing

`pytest` runs 126 tests, about 20 seconds:

- g3 on a hand-built 8-row table (exactly 0.25) and a hand-computed partition product.
- TANE against the brute-force oracle on 30 seeded random tables at epsilon 0 and 0.05, plus a Hypothesis test (`derandomize=True`).
- On the seed-7 roster: the six planted rules are accepted, `npi -> zip` and `specialty -> taxonomy_code` are not, and every rule with `intake_ref` on the left is rejected as `uninformative_lhs`.
- Minimality of accepted rules, a reproducible baseline for a seed, `lift(zip -> city) >= 0.9`, `baseline(intake_ref -> specialty) < 0.15`.
- Recall 1.0 and precision >= 0.9 of the planted city typos, with at least 95% correct suggestions.
- The exported SQL returns the same violating X values as the partition code for every accepted rule.
- CLI output is deterministic and sorted by (g3, lhs, rhs).
- `low_lift` rejection at the default `beta` and `lift` on a hand-built table, a phone number belonging to one location, and `--permutations 0` rejected up front.

Lint and format use `ruff` (`ruff check .`, `ruff format --check .`).

## Project layout

```text
src/fdlift/
  partitions.py   stripped partitions, product, g3
  table.py        CSV table with cached partitions
  tane.py         level-wise TANE search
  baseline.py     permutation baseline and acceptance gate
  discover.py     TANE plus gate
  oracle.py       brute-force reference enumerator
  violations.py   violating rows and suggested corrections
  rules.py        SQL and YAML export, run_rules()
  generate.py     seeded synthetic roster and ground truth
  cli.py          fdlift command
scripts/demo.py   end-to-end demo
tests/            pytest suite
```

## License

MIT, see `LICENSE`.

## Maintainer

Originally developed under the `priyal-11` GitHub account; currently maintained by Priyal Shah, a Data Governance & Analytics Analyst with 4+ years of experience in data analytics, governance, and business intelligence.

- Email: [priyalshah968@gmail.com](mailto:priyalshah968@gmail.com)
- LinkedIn: [linkedin.com/in/priyal-shah11](https://www.linkedin.com/in/priyal-shah11/)