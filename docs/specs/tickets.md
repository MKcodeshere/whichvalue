# Build tickets for whichvalue v0

Five tickets for Sonnet 5.6 workers, each in its own worktree and branch. [v0-resolver.md](v0-resolver.md) and [benchmark.md](benchmark.md) are the contract. If a ticket and a spec disagree, the spec wins. Report the conflict and do not guess.

## Order

```mermaid
flowchart LR
  W1["W1 contracts"] --> W2["W2 index"]
  W1 --> W3["W3 resolver and prompt"]
  W1 --> W4["W4 dataset, evaluator, statistics"]
  W2 --> W5["W5 client, runner, integration"]
  W3 --> W5
  W4 --> W5
```

1. Merge W1 first. It is small, and every other ticket imports it.
2. Run W2, W3 and W4 in parallel. They share no files, so they merge in any order.
3. Start W5 after all three are merged.

At most three workers run at once. Only W2 and W5 build the full BIRD index, and the prototype's build peaked at 328 MiB.

## File ownership

A worker edits only the files of its own ticket. Nobody edits `pyproject.toml`, `uv.lock`, `TEAM.md`, `CLAUDE.md` or `docs/specs/`. All dependencies are already installed.

| Ticket | Branch | Files |
|---|---|---|
| W1 | `v0/w1-contracts` | `src/whichvalue/types.py`, `src/whichvalue/text.py`, `src/whichvalue/bench/__init__.py` (empty), `tests/conftest.py`, `tests/test_text.py` |
| W2 | `v0/w2-index` | `src/whichvalue/index.py`, `tests/test_index.py`, `tests/test_index_bird.py` |
| W3 | `v0/w3-resolver` | `src/whichvalue/resolver.py`, `src/whichvalue/prompt.py`, `tests/test_resolver.py`, `tests/test_prompt.py` |
| W4 | `v0/w4-bench-core` | `src/whichvalue/bench/dataset.py`, `evaluate.py` and `stats.py` in the same folder, `tests/test_dataset.py`, `tests/test_evaluate.py`, `tests/test_stats.py` |
| W5 | `v0/w5-runner` | `src/whichvalue/bench/client.py`, `runner.py` and `__main__.py` in the same folder, `src/whichvalue/__init__.py`, `README.md`, `tests/test_client.py`, `tests/test_runner.py`, `tests/test_integration_bird.py` |

If a worker needs a change in a file it does not own, it stops and reports the change.

## Rules for every ticket

- Start with `/pstack:poteto-mode`. Read `CLAUDE.md`, `TEAM.md`, the rulebook, both specs and this file.
- Finish with `uv run ruff check .` and `uv run pytest`, both with exit code 0.
- Tests that need BIRD read the folder from `WHICHVALUE_BIRD`, and fall back to the path in `TEAM.md`. They skip when the folder is missing. The `bird_dir` fixture from W1 does this.
- Unit tests make no network calls. Only W5 calls a model API, and only for the pilot and the smoke test.
- Never print, log or save `GEMINI_API_KEY` or `GROQ_API_KEY`.
- Open BIRD databases with `mode=ro&immutable=1`, and call `build_index(..., immutable=True)` on them. Never write inside the dataset folder. After the tests, it must hold no `*.sqlite-wal` or `*.sqlite-shm` file.
- One commit per ticket. Do not push.
- Report the command output that proves each acceptance test.

---

## W1. Contracts and shared fixtures

**Goal.** Put the shared types, text rules and test fixtures on `main`, so that three workers can build at once.

**Build**

1. `types.py`, copied from section 3 of the resolver spec.
2. `text.py`, copied from section 4, with the stop words exactly as listed.
3. `tests/conftest.py` with these fixtures:
   - `bird_dir`: the BIRD folder, or a skip.
   - `shop_db`: a SQLite file in `tmp_path` with the tables below.
   - `shop_aliases`: the aliases below.
   - `shop_index`: a `MemoryIndex` over `shop_db`, `shop_aliases` and `MetricTarget("discount rate")`.
4. `MemoryIndex`, a small class in `conftest.py` that implements `Lookup` with plain lists. `similar` uses a `rapidfuzz` scan. It marks `customers.tier` and `bonds.kind` as code-like, and `products.url` as skipped with reason `url`. W3 tests against it while W2 builds the real index.

| Table | Columns and rows |
|---|---|
| `vendors` | `name`: `Apple`, `Nikon`, `Contoso` |
| `customers` | `company`: `Apple`, `Fabrikam`, `O'Brien Ltd`; `tier`: `ENT_TIER_1`, `ENT_TIER_2`, `SMB_TIER_1` |
| `products` | `brand`: `Apple`, `Nikon`, `Northwind`; `url`: one `https://` address per row |
| `plans` | `name`: `Discount`, `Basic`, `Premium` |
| `bonds` | `kind`: `#`, `=`, `-` |

| Alias | Target |
|---|---|
| enterprise tier 2 | `customers.tier = 'ENT_TIER_2'` |
| top tier | `customers.tier = 'ENT_TIER_1'` and, as a second alias, `'ENT_TIER_2'` |
| triple bond | `bonds.kind = '#'` |

**Acceptance tests**

- `normalize("ENT_TIER_2") == "ent tier 2"`, `normalize("Ｏ'Brien  Ltd.") == "o brien ltd"` (the first letter is full-width) and `normalize("#") == ""`.
- `split_identifier` gives "Mail City" for `MailCity`, "CDS Code" for `CDSCode` and `k_symbol` unchanged.
- `fold_plural` gives "school" for "schools", and leaves "is" and "class" unchanged.
- `shop_index.exact("apple", kinds={"value"})` returns 3 entries with 3 different columns.
- `shop_index.similar("ENT_TIER_3")` returns nothing from `customers.tier`.
- `shop_index.exact("apple", columns=[])` returns nothing.
- `shop_index.catalog("discount")` returns the metric "discount rate" and no value.
- `shop_index.contains(ColumnRef("bonds", "kind"), "#")` is `True`, and `contains` on `products.url` is `None`.

---

## W2. SQLite profiler and Tantivy index

**Goal.** Turn a SQLite file into a compact, reproducible index that implements `Lookup`.

**Build** section 5 of the resolver spec. Use Context7 for the current `tantivy-py` documentation. The installed version is 0.27.0.

**Acceptance tests on `shop_db`**

- Every `MemoryIndex` check from W1 passes on the real index.
- A column filter applies before the limit: `exact("apple", columns=[vendors.name], limit=1)` returns the vendor and is not truncated. Without the filter, `limit=1` is truncated.
- `similar("nikn")` returns Nikon. No query returns a value from a code-like column through `similar`.
- `similar("al bo")` runs without an error, although it has no long word.
- `similar("triple bnd")` does not return the alias of `bonds.kind`, because alias documents carry the column's code flag.
- `catalog("url")` returns `products.url`, although its values are skipped.
- One alias each for a missing value, an unknown column and an unknown metric are all dropped, and `dropped_aliases` is 3.
- A column that holds only a tab or a space has the skip reason `not_text`.
- On a column with 6,000 values, `indexed_values` is 6,000.
- `allow` returning false for `customers.company` gives `not_allowed`, and `O'Brien Ltd` cannot be found.
- A second `build_index` call returns the same folder without writing to it. One changed row gives a new snapshot.
- With `immutable=True` on a WAL-mode copy of `shop_db`, no `-wal` or `-shm` file appears.
- Two builds in different roots have the same `content_sha256`.
- A folder without `whichvalue.json`, as left by a killed build, is not used.
- A column that stores only `+` and `-` is indexed. A column of dates is skipped.

**Acceptance tests on BIRD** (no aliases)

- Values indexed across the 11 databases: 605,720, within 1%.
- Total size under 120 MiB, build under 180 seconds, and peak memory under 600 MiB.
- `toxicology.molecule.label` is indexed, `cards.uuid` in `card_games` is skipped as `uuid`, and `financial.loan.status` is code-like.

---

## W3. Resolver, prompt block and literal check

**Goal.** Return one right target, or an honest question, and never a silent guess.

**Build** sections 6, 7 and 8 of the resolver spec. Test against `MemoryIndex`. Do not import `index.py`.

**Acceptance tests for `resolve`**

| Call | Result |
|---|---|
| `"enterprise tier 2"`, role `filter_value` | `Resolved`, `ENT_TIER_2`, match type `alias`, score 0.99 |
| `"Apple"`, role `filter_value` | `column_collision` with 3 candidates |
| `"Apple"`, role `filter_value`, question "units sold by product brand Apple" | `Resolved`, `products.brand` |
| `"Apple"`, role `filter_value`, columns `[vendors.name]` | `Resolved`, `vendors.name` |
| `"top tier"`, role `filter_value` | `value_collision` with 2 candidates |
| `"discount"`, no role | `kind_collision` that includes the plan and the metric |
| `"Discount"`, role `filter_value` | `Resolved`, `plans.name` |
| `"rate"`, no role | `Resolved`, metric "discount rate", match type `partial` |
| `"Fabrikan"`, role `filter_value` | `Resolved`, Fabrikam, match type `fuzzy`, score 0.875 |
| `"ENT_TIER_3"`, role `filter_value` | Not `Resolved` |
| `"Zyxwvut"`, role `filter_value` | `NoMatch` |
| `"#"`, role `filter_value`, columns `[bonds.kind]` | `Resolved`, `#` |
| `"Apple"`, role `filter_value`, columns `[products.url]` or `[]` | `Unchecked` |

Add one property test without a new dependency. For 200 seeded random typos of the tier codes, `resolve` never returns `Resolved` with a fuzzy match.

**Acceptance tests for `link` and `format_links`**

- "How many customers does Apple have?" gives one line that lists all 3 columns.
- "Which molecules have a triple bond?" gives `bonds.kind = '#'` and the dictionary note.
- "Show the basic plan names" gives `plans.name = 'Basic'`, because the column has at most 100 values.
- "What is the average?" gives no links, and `format_links(())` is an empty string.
- In a column with 101 values, a lower-case word gives a link only when it is in quotes.
- "Which orders came from Fabrikan?" links to `Fabrikam`. The same question with "fabrikan" gives no link, which is a documented limit.
- A link is marked as an alias only if all its columns matched through an alias.
- `O'Brien Ltd` is printed as `'O''Brien Ltd'`. A stored value with a line break stays on one line.
- `max_chars` drops whole lines only.

**Acceptance tests for `check_literals`**

| SQL | Result |
|---|---|
| `SELECT * FROM customers WHERE tier = 'ENT_TIER_2'` | `ok` |
| `select * from CUSTOMERS where 'ENT_TIER_2' = Tier` | `ok`, on `customers.tier` |
| `SELECT * FROM customers WHERE tier = 'enterprise tier 2'` | `suspect`, suggests `ENT_TIER_2` |
| `SELECT * FROM vendors v WHERE v.name = 'Nikon' AND EXISTS (SELECT 1 FROM products v WHERE v.brand = 'Northwind')` | Both `ok`, on `vendors.name` and `products.brand` |
| `WITH c AS (SELECT tier FROM customers) SELECT * FROM c WHERE tier = 'x'` | `unchecked` |
| `SELECT * FROM customers WHERE` followed by `LOWER(tier) = 'x'`, `NOT tier = 'x'`, `tier != 'x'`, `tier NOT IN ('x')` or `tier LIKE 'x%'` | One `unchecked` each |
| `SELECT * FROM customers WHERE tier IN ('ENT_TIER_1', 'x')` | One `ok`, one `suspect` |
| `SELECT (` | Empty tuple |

---

## W4. Dataset, evaluator and statistics

**Goal.** Load BIRD, tag and sample questions, score SQL as BIRD does, and compute the statistics.

**Build**

```python
# dataset.py (sections 1, 2, 4 and 8 of the benchmark spec)
@dataclass(frozen=True)
class Question:
    question_id: int
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: str
    tag: str

    @property
    def is_value(self) -> bool: ...

def load_questions(root: Path, *, allow_other_data: bool = False) -> list[Question]: ...
def value_literals(sql: str) -> set[str]: ...
def question_tag(sql: str) -> str: ...
def stratified(items: list[tuple[int, str, bool]], n: int, seed: int = 20270101) -> list[int]: ...
def database_path(root: Path, db_id: str) -> Path: ...
def column_descriptions(root: Path, db_id: str) -> dict[tuple[str, str], tuple[str, str]]: ...
    # case-folded (table, column) to (column description, value description), never cut
def schema_text(root: Path, db_id: str) -> str: ...
def dictionary_aliases(root: Path, db_id: str) -> list[Alias]: ...

# evaluate.py (section 6)
@dataclass(frozen=True)
class Score:
    ex: int
    outcome: str
    seconds: float
    error: str

@dataclass(frozen=True)
class EvalTask:
    question_id: int
    database: Path
    gold_sql: str
    predictions: tuple[tuple[str, str], ...]  # (arm, SQL)

def extract_sql(reply: str) -> str: ...
def score_question(task: EvalTask, timeout: float = 30.0) -> dict[str, Score]: ...  # by arm
def score_all(
    tasks: Iterable[EvalTask], *, workers: int = 2, memory_mib: int = 1024
) -> Iterator[tuple[int, dict[str, Score]]]: ...

# stats.py (section 7)
@dataclass(frozen=True)
class Comparison:
    n: int
    ex_a: float
    ex_b: float
    delta: float
    ci_low: float
    ci_high: float
    wins: int
    losses: int
    p_value: float

def compare(
    a: Sequence[int], b: Sequence[int], *, resamples: int = 10_000, seed: int = 20270101
) -> Comparison: ...
```

EX, the difference and the interval are in points from 0 to 100.

**Rules for `dictionary_aliases`.** Read both descriptions from `column_descriptions`, the same source as `schema_text`, so Arm A sees every text that an alias comes from. Find a stored value, with optional quotes, at the start of a line or after a bullet, comma or semicolon. It must be followed by `:`, `：`, `=`, `-->`, `means`, `refers to` or `stands for`. The label is the text up to the next line break, comma, semicolon, period or opening parenthesis. Keep a label that has at most 5 words, has a letter, has no double quote, and differs from the value. Try longer values first. Take the stored values from the database, at most 5,000 per column. Do not apply the index's skip rules and do not import `index.py`. The index drops an alias for a skipped column.

**Acceptance tests**

- The tag counts are 994, 211, 188 and 141, in the order of the table in the spec. All 1,534 questions load.
- `stratified` with 100 gives 65 value questions, and the id hash starts with `97fb8812410d0f6c`.
- A changed copy of `dev.json` raises an error.
- `dictionary_aliases` finds 18 aliases for `toxicology` and 26 for `financial`, each within 2. They include `#` as "triple bond" and `VYDAJ` as "withdrawal".
- `schema_text("toxicology")` has the descriptions in it, and two calls give the same text.
- For every database, the text of every alias label appears in `schema_text` after both are normalized.
- `schema_text("formula_1")` has the descriptions of `results.time` and `qualifying.q1`, whose CSV names end in spaces.
- Every gold query scored against itself gives 1, except 518 and 701. Mark this test slow with an environment variable, because it takes minutes.
- Seeded errors score 0: a wrong value, a missing row, an extra row, swapped columns and invalid SQL. Changed row order and duplicate rows score 1.
- `WITH RECURSIVE x(a) AS (SELECT 1 UNION ALL SELECT a + 1 FROM x) SELECT a FROM x` against gold `SELECT 1` returns 0 in under 1 second. With `SELECT 1 FROM x` as the last part, the outcome is `timeout` at a 1-second limit.
- `SELECT a.*, b.* FROM cards a, cards b ORDER BY a.name || b.uuid` on `card_games` gives `error` through a memory limit, and the next task still scores correctly.
- A worker killed from outside does not stop `score_all`.
- A query that tries to write to the database gives `error`, and the file's hash does not change.
- `extract_sql` handles a fenced block, an unclosed fence, plain SQL, an `sql` block followed by a `text` block, two `sql` blocks (it takes the last), a leading `-- Query with filter` comment, "Here is the query with care:" before the SQL, and "I cannot select anything." (empty).
- `compare` on equal lists gives a difference of 0, an interval of [0, 0] and a p-value of 1. With 10 wins and 2 losses in 100 pairs, the p-value is 0.0386. The same seed gives the same interval.

---

## W5. Model client, runner and integration

**Goal.** One command produces the benchmark, survives interruption, and never spends more than its limit.

**Build** sections 4, 5, 7 and 8 of the benchmark spec.

1. `client.py`: an async `httpx` client with bounded concurrency, retries, token counts and cost. Give it two small adapters, Gemini and Groq, as in the request table of section 4. Keep one model table with a row for each model in section 5 except `gemini-3.8-flash`: provider, prices, their date and the thinking setting. An unknown model is an error that lists the known ones.
2. `runner.py`: build indexes, prompts and arms, send each distinct request once, score, and write the files of a run folder. Key each request by a hash of its JSON body and its repeat number. `baseline_repeat` uses repeat 1 where the `whichvalue` block is not empty, and 0 elsewhere. Every other arm uses 0. `is_hard` also lives here, copied from section 2.
3. `__main__.py`: the flags in the spec.
4. `__init__.py`: export `build_index`, `open_index`, `Resolver`, `format_links`, `check_literals` and the public types.
5. `README.md`: install, a 10-line library example that runs, the benchmark commands, and the limits from section 9 of both specs. Do not put in a result until a full run exists.

**Acceptance tests with a fake HTTP transport**

- When the block is empty, all three arms share one request. When it is not, they make three.
- A run with two arms, started again with `baseline_repeat` and another `--max-cost` and `--concurrency`, uses the same folder and sends only the new requests.
- Apart from the block, the messages of both arms are equal as strings.
- For one question, both adapters send the same system and user text. The Gemini request has the key in its header and not in its URL.
- A Gemini reply with a `thought: true` part gives only the other text, and its thinking tokens are billed.
- A Gemini reply with no candidates is stored, scores 0 and is not sent again.
- A 429 with `retry-after: 0.5`, with a Gemini `retryDelay` of `"0.5s"`, or with neither, is retried. During the delay, no other request starts.
- A 429 with `retry-after: 900`, and a Gemini 429 whose `quotaId` contains `PerDay`, each end the run with exit code 3. A second run sends only the missing requests.
- A 402 with the status `RESOURCE_EXHAUSTED` ends the run with exit code 3 after one try.
- With `GEMINI_API_KEY` missing and `GOOGLE_API_KEY` set, a Gemini run fails with a message that names `GEMINI_API_KEY`.
- After a kill in the middle of a write, a partial last line in `responses.jsonl` is ignored on resume.
- With 8 requests in flight, each costing its reserved worst case, spending never passes `--max-cost`.
- A missing reply blocks the report. It is not scored 0.
- A fake key and a fake organization id in an error message appear in no file and no output.

**Integration tests on BIRD, no model calls**

- `--dry-run` reports 1,534 questions, 994 value questions, no evidence, and between 5.7 and 7.2 million input tokens without reuse.
- `link` finds at least 77% of the 1,383 grounded gold literals, with at most 1.1 lines per question.
- At least 400 of the 540 non-value questions have an empty block.
- `is_hard` marks 493 questions, within 3.
- The report has changed-prompt and held-out rows, and the held-out set has 1,419 questions.
- `check_literals` on all gold SQL returns at most 6 `suspect` results, and they include questions 271, 640 and 1323.

**Live tests, in this order.** They need credits on `GEMINI_API_KEY`. If it still returns 402, deliver the rest of W5 and report these as blocked.

1. Run the 35-question pilot of section 5 on both models, with a throwaway script that calls `client.py`. Report the results, the limits that were hit, and which model the rule selects. Do not edit the spec.
2. Run the smoke test on the selected model:

```bash
uv run python -m whichvalue.bench --limit 100
```

It finishes with a complete report and costs at most $0.50. Do not start the full run. MK or Grok Bot decides that after reading the smoke report.

---

## After W5

1. Neon reviews the merged code once against both specs.
2. Read 20 questions where the arms differ in the smoke report. Fix bugs, then freeze the prompts and rules in a commit.
3. Record the pilot results, the selected model and the measured wall time in section 5 of the benchmark spec. MK then approves two runs with `baseline_repeat`, first without evidence and then with it. Each costs $0 on Gemma, or about $2.70 on Flash-Lite.
4. Publish both tables, with section 9 of the benchmark spec next to them.
