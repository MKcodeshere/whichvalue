# whichvalue

Open-source value resolver for Text-to-SQL. It maps what a person says to what a database
stores, and asks when a phrase could mean more than one thing.

Status: v0. The resolver and the BIRD dev benchmark are built. There are no benchmark results
yet, because no full run exists.

## Install

whichvalue needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repository>
cd whichvalue
uv sync
```

## Library

Save this as `example.py` and run `uv run python example.py`. It writes `shop.sqlite` and an
index folder in the current directory.

```python
import sqlite3
from pathlib import Path
from whichvalue import Resolver, build_index, check_literals, format_links, open_index
sqlite3.connect("shop.sqlite").executescript(
    "DROP TABLE IF EXISTS vendors; CREATE TABLE vendors (name TEXT);"
    "INSERT INTO vendors VALUES ('Apple'), ('Nikon'), ('Contoso');")
resolver = Resolver(open_index(build_index(Path("shop.sqlite"), Path(".whichvalue_index"))))
print(resolver.resolve("Contso", role="filter_value"))  # Resolved, NeedsClarification or NoMatch
print(format_links(resolver.link("How many orders did Nikon place?")))  # block for an LLM prompt
print(check_literals("SELECT * FROM vendors WHERE name = 'nikon'", resolver))  # suspect literal
```

## Benchmark

The benchmark asks one model the BIRD dev questions with and without the `whichvalue` block, and
compares execution accuracy. The [benchmark spec](docs/specs/benchmark.md) defines it.

You need the BIRD dev folder (`dev.json` and `dev_databases/`). Pass it with `--data` or set
`WHICHVALUE_BIRD`.

```bash
uv run python -m whichvalue.bench --dry-run      # counts, tokens and cost, no model calls
uv run python -m whichvalue.bench --limit 100    # smoke test
uv run python -m whichvalue.bench --arms baseline,whichvalue,baseline_repeat --no-use-evidence
uv run python -m whichvalue.bench --arms baseline,whichvalue,baseline_repeat --use-evidence
```

The default model is `gemma-4-31b-it` on the Gemini API, which reads `GEMINI_API_KEY`.
`--model qwen/qwen3.8-27b` uses Groq and reads `GROQ_API_KEY`. `--help` lists every flag.

To keep the Gemini key in another variable, name that variable. Give the name, not the key, and
write it in upper case. Either form works, and `--key-env` wins.

```bash
uv run python -m whichvalue.bench --limit 100 --key-env MY_GEMINI_KEY
WHICHVALUE_GEMINI_KEY_ENV=MY_GEMINI_KEY uv run python -m whichvalue.bench --limit 100
```

No other variable is tried when the named one is empty. Switching keys continues the same run.

A run writes `bench_runs/<model>-<hash>/`. If it stops, for example at a daily limit or at
`--max-cost`, it exits with code 3. Run the same command again to continue. Saved replies are
not sent again.

Run folders hold stored values from BIRD, which is CC BY-SA 4.0. Publish them under that
license, and do not commit them to this MIT repository.

## Limits of the resolver

- SQLite only, one file per index.
- A changed database is rebuilt in full. All 11 BIRD databases take about 44 seconds.
- Typos in column and metric names are not corrected.
- `link` corrects typos only in capitalized words. It misses "nikn" in lower case. `resolve`
  finds it.
- Values longer than 200 characters, and parts of comma-separated lists, are not found.
- A phrase that is part of a longer value is not matched, such as "Barcelona-Catalunya" for
  `Circuit de Barcelona-Catalunya`.
- Aliases do the work for coded values, and someone has to supply them.
- `check_literals` returns `ok` when a value is stored in its column. It does not prove that the
  filter is what the user meant.

## What the benchmark does not show

- It does not compare with an agent that can query the database. Neither arm can run
  `SELECT DISTINCT`.
- It has almost no typos. BIRD questions mostly spell values correctly, so the fuzzy search is
  barely tested.
- It has no metrics and no business synonyms, so column and metric resolution is not tested.
- BIRD's gold answers contain errors. An audit found errors in 52.8% of BIRD Mini-Dev. Errors add
  noise to both arms alike.
- The headline run has no evidence, so it is not a leaderboard number. Published BIRD results use
  evidence.
- It covers one model. A stronger or weaker model may gain more or less.

## Development

```bash
uv run ruff check .
uv run pytest
```
