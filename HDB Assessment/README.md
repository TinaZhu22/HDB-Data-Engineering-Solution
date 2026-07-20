

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest                                # full test suite, all synthetic data
python -m hdb_etl.pipeline            # run the pipeline end to end
jupyter notebook notebooks/hdb_pipeline.ipynb   # walk through it interactively
```

## Outputs

Every run writes all 5 output groups under `data/`, plus a manifest:

| Group | Path | Contents |
|---|---|---|
| **Raw** | `data/raw/` | Byte-for-byte copies of the source files, checksummed before any parsing happens. `ResaleFlatPrices/` itself is never touched. |
| **Cleaned** | `data/cleaned/` | Records that made it through validation and duplicate resolution — remaining lease and anomaly flags included. |
| **Transformed** | `data/transformed/` | Cleaned + `resale_identifier`, the constructed plain-text code. |
| **Hashed** | `data/hashed/` | Cleaned + `resale_identifier_hash` (SHA-256 of the code). |
| **Failed** | `data/failed/` | Validation rejects and lower-priced duplicates, in one shared reason-code schema. |
| Manifest | `data/manifest/run_manifest_<timestamp>.json` | Run date, `as_of_date`, input counts, and the validation/duplicate/anomaly/collision counts with reconciliation checks. |

## Pipeline stages

`src/hdb_etl/pipeline.py:run()` runs everything in order: discover the source files, copy them raw,
read and union the schemas (this is where `record_id` gets assigned), normalize the categorical
text, filter down to the target period, build a profile of the data, coerce numeric columns,
validate, resolve duplicate business keys, recompute remaining lease as of today, flag statistical
anomalies (that's Cleaned), build and hash the Resale Identifier (Transformed / Hashed), fold the
validation rejects and duplicate discards together (Failed), and write everything out with a
manifest. Each of those steps lives in its own module under `src/hdb_etl/` — the notebook just
calls into the package and narrates what's happening.


## Validation policy

`validate.py` only hard-rejects things that are unambiguous: a blank required field, a `month` that
won't parse, a category value that's never been observed, a non-positive `floor_area_sqm` or
`resale_price`, a `lease_commence_date` that won't parse, or one that's after the transaction year.
Every reject keeps `source_file`, `source_row_number`, and a `STAGE:REASON_CODE` in
`validation_failure_stages`/`validation_reject_reasons`, and ends up in Failed. Nothing is dropped
quietly — every row that survives the period filter lands in either accepted or rejected, and every
accepted row lands in either Cleaned or the duplicate-discard pile. The manifest's
`reconciliation_validation_ok` and `reconciliation_duplicates_ok` fields check both of those.

Town, Flat Type, Flat Model, and storey_range are checked against a domain built from the full,
all-years dataset (the broadest reference available, so a town that only shows up outside 2012–2016
still counts as valid) — anything outside that domain gets rejected. `month` itself is checked for
parseability and for falling inside the configured window. Both the domain and the boundaries below
are computed fresh on every run, never hand-typed, and the categorical text is normalized first
(trimmed, uppercased, hyphen/space runs collapsed) so spelling variants like "MULTI GENERATION" and
"MULTI-GENERATION" land in the same bucket. The original value is kept around in a `{column}_raw`
column either way.

Price and floor-area outliers are handled separately, in `anomalies.py`: anything more than 1.5×IQR
past Q1/Q3 gets flagged, using bounds computed from the target-period rows only. These are flags,
not rejections — an unusually expensive Executive flat is still a real sale.

### Extra rules, and how they're demonstrated

A few checks go beyond the fields named in the brief: non-positive floor area or price
(`RANGE:FLOOR_AREA_INVALID`/`RESALE_PRICE_INVALID`), and a lease that supposedly commenced after
the flat was sold (`CONSISTENCY:LEASE_COMMENCE_AFTER_TRANSACTION`). Same goes for flagging floor
area as an anomaly alongside price. These catch structural nonsense the named checks wouldn't.

None of them ever fire on the real data — a full run over all 92,544 target-period rows comes back
completely clean (`rejected_row_count: 0`). That's not a bug, it matches what the brief says might
happen. Since the rule against modifying source data to fake bad rows still applies, each of these
is instead exercised with a synthetic, deliberately-broken record in `tests/test_validate.py` and
`tests/test_anomalies.py` — see `test_lease_commence_after_transaction_year_is_rejected`,
`test_non_positive_floor_area_is_rejected`, `test_statistical_outlier_is_not_rejected`. The logic
is proven by the tests, not by hoping the real data happens to contain something broken.

## Remaining lease

HDB leases are assumed to run 99 years (`Config.lease_term_years` — an industry-standard figure,
not something stated anywhere in the source data), and remaining lease gets recomputed as of the
day the pipeline actually runs (`Config.as_of_date`, defaulting to `date.today()`), rounded down to
whole years and months. Not as of the sale date, and not read off whatever's in the source
`remaining_lease` column — that column means something different (lease left *at the time of sale*)
and doesn't even exist in 3 of the 5 files. The original column sticks around as an attribute, it
just isn't used for this.

Since `lease_commence_date` only gives a year, `transform.compute_remaining_lease_as_of()` assumes
the lease starts on 1 January of that year, so `lease_end = date(lease_commence_year + 99, 1, 1)`.
Rounding down works the same way you'd calculate someone's age from a birthdate — subtract the
calendar months, then borrow a month back if today's day-of-month falls past the 1st. Every
Cleaned/Transformed/Hashed record ends up with `remaining_lease_years`, `remaining_lease_months`,
`lease_end_date`, and `remaining_lease_as_of_date`, since the figure changes every day and it's
worth being able to tell which day a given run used.

## Resale Identifier design

Two different identifiers get assigned, for two different jobs:

- **`record_id`** — `"{source_file}#{source_row_number}"`. Assigned right after schema union, so
  every row has one from that point on regardless of what happens to it later. It's a lineage key,
  not a hash, and it's unique by construction.
- **`resale_identifier`** — the constructed code, built on the Cleaned dataset:
  - `"S"`
  - the first 3 digits of `block`, non-digit characters stripped, zero-padded if there are fewer
    than 3 (`"19"` → `"019"`, matching the brief's own example)
  - the first 2 digits of the average `resale_price` for that `(month, town, flat_type)` group,
    computed over the Cleaned population (`"23"` for a $230,000 average, again matching the brief)
  - the transaction month, 2 digits (`"2012-01"` → `"01"`)
  - the town's first letter, uppercased (`"Ang Mo Kio"` → `"A"`)

  `resale_identifier_hash` is the SHA-256 digest of that code — see below.

### Hashing algorithm

`identifier.assign_resale_identifier()` runs the plain `resale_identifier` string through SHA-256
(`hashlib.sha256(code.encode("utf-8")).hexdigest()`), giving a 64-character hex digest. A few
reasons SHA-256 specifically:

- It's irreversible — there's no way to work backward from the digest to the original code, which
  is the whole point of hashing it in the first place.
- It's deterministic, so the same code always hashes to the same value, run after run. Without
  that, none of this would be auditable.
- It's collision-resistant. Two different inputs landing on the same digest is astronomically
  unlikely, so the hash step itself doesn't introduce any new collisions beyond what was already
  there in the input.
- It's in the standard library — no extra dependency.

Python's built-in `hash()` was ruled out on purpose (this is also one of the fixed project rules).
It's not cryptographic — it's built for fast dict/set lookups, and gives you nothing in the way of
irreversibility. It's also not stable across runs by default: `PYTHONHASHSEED` randomizes string
hashing per process specifically to stop hash-flooding attacks, so the same string could hash to a
different value the next time you start Python. That would make `resale_identifier_hash` useless
for anything you'd want to reproduce later.

One thing worth being upfront about: the hash preserves uniqueness perfectly fine, but the *input*
to it doesn't start out globally unique. The 9-character code only uses 5 fairly coarse pieces of
information and skips `street_name`, `storey_range`, `floor_area_sqm`, `flat_model`, and
`lease_commence_date` entirely — so two genuinely different sales in the same
block/month/town/flat_type/price-band will land on the same code, and therefore the same hash. That
comes from the brief's own formula, not from any weakness in SHA-256. It's why
`resale_identifier_collision` exists as its own flag (24,645 rows in the real dataset, tracked in
the manifest), and why `record_id` is still the thing you'd use if you actually needed every row to
have a distinct key.

## Duplicate handling

The composite key is every original business column except `resale_price`, per the brief.
`duplicates.resolve_duplicates()` groups accepted records by that key (using the `{column}_raw`
value where one's available, so it matches the source data as closely as possible), keeps the
highest-priced row in each group, and sends the rest to Failed. If two rows tie exactly on price —
a true full duplicate — the one with the lower `source_row_number` wins; the brief doesn't specify
a rule for that case, so this is a judgment call. Discarded rows get tagged
`DUPLICATE:DUPLICATE_LOWER_PRICE_DISCARDED` or `DUPLICATE:DUPLICATE_EXACT_MATCH_DISCARDED`, plus a
`duplicate_kept_record_id` pointing back at whichever row survived — so nothing just disappears.
Rows that were kept carry `duplicate_flag`, `duplicate_group_id`, `duplicate_group_size`, and
`duplicate_exact_flag` (true if there was a price tie at the top of the group).

## Testing

Every module under `src/hdb_etl/` has synthetic-data tests — the real dataset never gets modified
to manufacture an edge case. Worth calling out: period-filter boundary conditions, the identifier
construction checked against the brief's own worked example, an engineered hash collision,
remaining-lease math pinned to a fixed date (including the month-borrow edge case), duplicate
resolution with both a clean win and a price tie, every hard-reject rule on its own and combined
with others, and a made-up category that's never appeared in the data before, to prove the domains
really are computed at runtime and not hardcoded somewhere. `tests/test_pipeline.py` runs the whole
thing end to end against a tiny synthetic input directory and checks that all 5 outputs land with
row counts that add up.

Run `pytest` from the repo root, or target one test with
`pytest tests/test_<module>.py::test_name -v`.


