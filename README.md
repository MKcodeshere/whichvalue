# whichvalue

Open-source value resolver for Text-to-SQL. It maps what a person says to what a database
stores, and asks when a phrase could mean more than one thing.

Status: v0. The resolver and the BIRD dev benchmark are built. There are no benchmark results
yet, because no full run exists.

## Install

whichvalue needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MKcodeshere/whichvalue.git
cd whichvalue
uv sync
```

## Library

Save this as `example.py` and run `uv run python example.py`. It writes `shop.sqlite` and an
index folder in the current directory.

```python
import sqlite3
from contextlib import closing
from pathlib import Path
from whichvalue import Resolver, build_index, check_literals, format_links, open_index
with closing(sqlite3.connect("shop.sqlite")) as db:
    db.executescript(
        "DROP TABLE IF EXISTS vendors; CREATE TABLE vendors (name TEXT);"
        "INSERT INTO vendors VALUES ('Apple'), ('Nikon'), ('Contoso');")
resolver = Resolver(open_index(build_index(Path("shop.sqlite"), Path(".whichvalue_index"))))
print(resolver.resolve("Contso", role="filter_value"))  # finds 'Contoso'
print(format_links(resolver.link("How many orders did Nikon place?")))  # block for an LLM prompt
print(check_literals("SELECT * FROM vendors WHERE name = 'nikon'", resolver))  # suspect literal
```

`resolve` returns `Resolved`, `NeedsClarification`, `NoMatch` or `Unchecked`. `Unchecked` means that
none of the columns you passed is in the index, so nothing was searched.

An index folder is named after the content of the database file. Each run of this example rewrites
that file, so it adds a new `.whichvalue_index/shop-<hash>` folder. You can delete the old ones.

## Benchmark

The benchmark asks one model the BIRD dev questions with and without the `whichvalue` block, and
compares execution accuracy. The [benchmark spec](docs/specs/benchmark.md) defines it.

You need the BIRD dev set, release `dev_20240627`:

1. Download the dev set from the [BIRD site](https://bird-bench.github.io/). The site does not name
   the release behind its link, so check that the zip holds a folder called `dev_20240627`.
2. Unzip it, then unzip `dev_databases.zip` inside that folder.
3. Pass the folder with `--data`, or set `WHICHVALUE_BIRD` as below.

The runner refuses any other `dev.json`, including the cleaner release of November 2025. The
SHA-256 of the right file starts with `630272f2b1c44d8c`. `--allow-other-data` skips this check, but
the counts in the spec and the results then no longer apply.

```bash
export WHICHVALUE_BIRD=path/to/dev_20240627
uv run python -m whichvalue.bench --dry-run      # counts, tokens and cost, no model calls
uv run python -m whichvalue.bench --limit 100    # smoke test
uv run python -m whichvalue.bench --arms baseline,whichvalue,baseline_repeat --no-use-evidence
uv run python -m whichvalue.bench --arms baseline,whichvalue,baseline_repeat --use-evidence
```

The default model is `gemini-3.5-flash-lite` on the Gemini API, which reads `GEMINI_API_KEY`. At
paid-tier prices, our smoke test cost $0.14, and we estimate about $2.70 for each three-arm run. A
run stops at $10 unless you change `--max-cost`, which always counts paid-tier prices. A free-tier
key works too. Ours was limited to 15 requests per minute, so a three-arm run would take about 4
hours, or longer if the key also has a daily limit. The model's weights are closed, so nobody can
repeat the benchmark on it after Google withdraws it.

`--model qwen/qwen3.8-27b` uses Groq and reads `GROQ_API_KEY`. `--help` lists every flag.

To keep the Gemini key in another variable, name that variable. Give the name, not the key, and
write it in upper case. Either form works, and `--key-env` wins.

```bash
uv run python -m whichvalue.bench --limit 100 --key-env MY_GEMINI_KEY
WHICHVALUE_GEMINI_KEY_ENV=MY_GEMINI_KEY uv run python -m whichvalue.bench --limit 100
```

No other variable is tried when the named one is empty. Switching keys continues the same run.

A run writes `bench_runs/<model>-<hash>/`, with any `/` in the model name changed to `_`. Every
command, `--dry-run` included, also builds the indexes in `bench_runs/index/`.

If a run stops early, it exits with code 3 and keeps its replies. Saved replies are not sent again.
How to continue depends on why it stopped:

- **Cost cap.** Run the command again with a higher `--max-cost`. The cap covers everything the
  run folder has already cost, so the same command stops at the cap again.
- **Daily limit.** Wait for the limit to reset, or use another key. Then run the same command.
- **HTTP 402, no credits.** Add credits or use another key. Then run the same command.
- **Anything else.** Deal with the error it names, then run the same command.

Run folders hold stored values from BIRD, which is CC BY-SA 4.0. Publish them under that
license, and do not commit them to this MIT repository.

## Limits of the resolver

- SQLite only, one file per index.
- A changed database is rebuilt in full. All 11 BIRD databases take about 44 seconds.
- Typos in column and metric names are not corrected.
- `link` corrects a typo only in a capitalized word or phrase of at least 5 characters, and not in
  a lone capitalized first word. It finds `Contoso` in "orders from Contso", but not in "orders
  from contso" or "Contso orders this year". It also misses "Nikn", which is too short. `resolve`
  finds both names.
- Values longer than 200 characters, and parts of comma-separated lists, are not found.
- A phrase that is part of a longer value is not matched, such as "Barcelona-Catalunya" for
  `Circuit de Barcelona-Catalunya`.
- Aliases do the work for coded values, and someone has to supply them.
- `check_literals` returns `ok` when a value is stored in its column. It does not prove that the
  filter is what the user meant.

## How the comparison works

- **Aliases come from BIRD's own files.** The runner reads them from
  `database_description/*.csv`. Both arms see the full descriptions in the schema, so the
  `whichvalue` arm has no private source of data.
- **Identical prompts share one reply.** When the block is empty, both arms send the same prompt, so
  the runner sends it once. This covers 571 of 1,534 questions, and 443 of the 540 non-value
  questions. Those questions cannot differ, which pulls the overall difference towards zero.
- **Some questions shaped the rules.** We inspected 115 questions during design. All 100 questions of
  `--limit 100` are among them, so the smoke test holds out nothing and proves nothing about
  accuracy. A full run also reports the 1,419 held-out questions on their own.

## What the benchmark does not show

- It does not compare with an agent that can query the database. Neither arm can run
  `SELECT DISTINCT`.
- It has almost no typos. BIRD questions mostly spell values correctly, so the fuzzy search is
  barely tested.
- It has no metrics and no business synonyms, so column and metric resolution is not tested.
- BIRD's gold answers contain errors. An [audit](https://arxiv.org/abs/2601.08778) found errors
  in 52.8% of BIRD Mini-Dev. Errors add noise to both arms alike.
- The headline run has no evidence, so it is not a leaderboard number. Published BIRD results use
  evidence.
- It covers one model. A stronger or weaker model may gain more or less.

## Development

```bash
uv run ruff check .
uv run pytest
```
