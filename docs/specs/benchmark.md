# BIRD dev benchmark for whichvalue v0

This spec defines one comparison. The same model answers the same BIRD dev questions with and without the `whichvalue` context block. Everything else is identical. The resolver is specified in [v0-resolver.md](v0-resolver.md) and the build plan is in [tickets.md](tickets.md).

Numbers marked "measured" come from `/workspace/papers/bird-research/dev_20240627/` on 2027-01-01, with sqlglot 30.41.0, tantivy 0.27.0 and SQLite 3.53.1. Numbers marked "prototype" come from throwaway code that is not in this repository. MiB means bytes divided by 2^20.

## Decisions

| Question | Decision | Deciding evidence |
|---|---|---|
| Model | `qwen/qwen3.8-27b` on Groq, `reasoning_effort: "none"` | 27 of 35 correct in the baseline pilot, against 20 of 35 for each gpt-oss model |
| Cost of a full two-arm run | $4.71, or $5.72 if nothing is reused | Live Groq prices and measured token counts |
| Evidence | Included by default. A second full run without it is part of the published result. | With evidence, only 32 questions have a gold value the model cannot already read in its prompt. Without it, 310 do. |
| Value subset | 995 value questions, 539 others | The `sqlglot` rule below |
| Headline statistic | Change in EX on all 1,534 questions, with the value subset beside it | Both are always reported |

**Two facts MK must know before the full run**

1. **The current Groq key cannot finish it in a useful time.** Its response headers show 100 requests per day and 8,000 tokens per minute for each model. The full run needs 2,495 requests, so it would take 25 days. Groq's model page lists 1,000 requests and 250,000 tokens per minute on the Developer plan. Upgrade the key first.
2. **The lift with evidence may be close to zero.** In the 35-question pilot, the block changed the number of correct answers by 0 for Qwen, 0 for gpt-oss-120b and +2 for gpt-oss-20b. That sample is too small to prove anything, but the headroom table below explains why a large gain is unlikely.

## 1. Dataset

| File | SHA-256, first 16 characters |
|---|---|
| `dev.json` | `630272f2b1c44d8c` |
| `dev_tables.json` | `35e7f73f2bc3a3bc` |
| `dev_databases.zip` | `8132aacfe61ecec7` |

The runner verifies the `dev.json` hash and refuses a different file unless `--allow-other-data` is passed. The council's research used the November 2025 release of BIRD dev, so its counts differ from the counts here.

`dev.json` has 1,534 questions: 925 simple, 464 moderate and 145 challenging. 148 have an empty `evidence` field. All 1,534 gold queries parse with `sqlglot`, and `dev.sql` matches `dev.json` line by line. `dev_tied_append.json` holds 42 alternative entries for tied answers. The official evaluator does not read it, so neither do we.

Measured database sizes:

| Database | File MiB | Tables | Columns | Rows | Distinct values, all columns | Distinct text values | Questions | Value questions |
|---|---|---|---|---|---|---|---|---|
| california_schools | 10.6 | 3 | 89 | 29,941 | 267,935 | 198,390 | 89 | 53 |
| card_games | 249.7 | 6 | 115 | 803,445 | 2,286,104 | 1,272,672 | 191 | 154 |
| codebase_community | 459.1 | 8 | 71 | 740,646 | 2,722,777 | 1,634,102 | 186 | 89 |
| debit_card_specializing | 33.0 | 5 | 21 | 423,050 | 353,720 | 1,165 | 64 | 30 |
| european_football_2 | 570.1 | 7 | 199 | 222,796 | 469,701 | 96,901 | 129 | 68 |
| financial | 68.0 | 8 | 55 | 1,079,680 | 1,276,648 | 9,959 | 106 | 65 |
| formula_1 | 21.3 | 13 | 94 | 514,287 | 287,710 | 112,209 | 174 | 108 |
| student_club | 2.5 | 8 | 48 | 42,511 | 63,793 | 21,810 | 158 | 121 |
| superhero | 0.2 | 10 | 31 | 10,614 | 4,396 | 1,527 | 129 | 96 |
| thrombosis_prediction | 7.0 | 3 | 64 | 15,952 | 19,356 | 7,987 | 163 | 78 |
| toxicology | 2.6 | 4 | 11 | 49,813 | 62,916 | 62,916 | 145 | 133 |
| **Total** | **1,424.1** | **75** | **798** | **3,932,735** | **7,815,056** | **3,419,638** | **1,534** | **995** |

Distinct values are counted per column and then added up.

## 2. Subset rule

A question is a **value question** when its gold SQL compares something with a stored-looking string inside a `WHERE` clause. This code is the definition. Copy it into `bench/dataset.py`.

```python
import re
import sqlglot
from sqlglot import exp

DATE_OR_NUMBER = re.compile(r"^(?=.*\d|\s*$)[\d\s\-:/.,%+]*$")
PREDICATES = (exp.EQ, exp.NEQ, exp.In, exp.Like, exp.ILike, exp.Glob)
WRAPPERS = (exp.Paren, exp.Lower, exp.Upper, exp.Trim, exp.Tuple)


def question_tag(sql: str) -> str:
    literals = [
        lit
        for where in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Where)
        for lit in where.find_all(exp.Literal)
    ]
    for lit in literals:
        if not lit.is_string or DATE_OR_NUMBER.match(lit.this):
            continue
        node = lit.parent
        while isinstance(node, WRAPPERS):
            node = node.parent
        if isinstance(node, PREDICATES):
            return "value"
    if any(lit.is_string for lit in literals):
        return "date_or_format_only"
    return "numeric_only" if literals else "no_where_literal"
```

Measured result:

| Tag | Questions | Subset |
|---|---|---|
| `value` | **995** | value |
| `numeric_only` | 211 | non-value |
| `no_where_literal` | 188 | non-value |
| `date_or_format_only` | 140 | non-value |
| **Total** | **1,534** | 995 value, **539 non-value** |

By difficulty, the value subset has 570 simple, 323 moderate and 102 challenging questions.

- **Why not every string?** A looser rule, "any string literal in `WHERE`", gives 1,135 questions. The extra 140 contain only dates such as `'2012-01-01'` or formats such as `'%Y'`. A value index cannot help with those.
- **Why not numbers?** 1,346 questions have a string or numeric literal in `WHERE`. Numbers such as `amount > 1000` are thresholds and not stored names. The `numeric_only` tag is saved for every question, so a reader can regroup them.
- **The lookahead matters.** Without `(?=.*\d)`, the pattern also matches `+` and `-`, which are stored labels in `toxicology` and `thrombosis_prediction`. That mistake moves 47 questions to the wrong side.
- **Known leak.** 48 non-value questions compare a string outside `WHERE`, for example in `CASE WHEN label = '+'`. They stay in the non-value subset, and the report states the count.

### The hard subset

A value question is also **hard** when at least one of its grounded gold literals is missing from the question or is stored in two or more columns. It has **496** questions: 281 with a missing value, 317 with a value in several columns, and some with both. "Grounded" means an `=` or `IN` literal that traces to an indexed column and exists there. 964 of the 995 value questions have one. Hard results are secondary. Ticket W5 computes this subset with the real index, and the count must be within 15 of 496.

### Headroom: what the resolver can add

Of the 1,383 grounded gold literals anywhere in the gold queries (prototype, distinct per question):

| Where the model can read the value | Literals | Found by the resolver | Found without aliases |
|---|---|---|---|
| Word for word in the question | 835 | 801 | 801 |
| In the question, different case or punctuation | 152 | 134 | 133 |
| Only in the evidence | 346 | 146 | 5 |
| In neither | 50 | 2 | 2 |
| **Total** | **1,383** | **1,083 (78.3%)** | **941 (68.0%)** |

With evidence, 1,333 of 1,383 values (96.4%) are already in the prompt in some form. 32 questions have a value in neither place, and the resolver found 2 of those 50 literals. The gain in that setting must come from exact spelling and column choice.

Without evidence, 310 questions have at least one value the question does not state. The resolver recovers 148 of those 396 literals, nearly all through data-dictionary aliases. That is the setting where value linking can show its worth.

## 3. Evidence

`--use-evidence` is on by default, and `--no-use-evidence` turns it off.

- **With evidence is the primary run.** Official BIRD gives every system the evidence field, so this is the only setting that compares with published results.
- **Without evidence is the pre-registered second run.** Real users do not write hints such as "'POPLATEK TYDNE' stands for weekly issuance". Publish both runs side by side, whatever they show. Never show the second without the first.
- **The resolver never reads the evidence or the gold SQL.** It sees only the question and its index. The block is therefore identical in both settings.

## 4. Arms and prompt

| Arm | Block | Purpose |
|---|---|---|
| `baseline` | None | Arm A |
| `whichvalue` | `format_links(resolver.link(question))` | Arm B |
| `baseline_repeat` | None, sampled again | Noise floor. It shows how much EX moves when nothing changed. |
| `no_alias` | Arm B with an index built without aliases | Stretch. Value of the aliases. |
| `substring` | Stored values that appear as whole words in the question, longest first, at most 10, same formatter | Stretch. The cheap alternative. |

System message:

```text
You are an expert SQLite analyst. Write one SQLite query that answers the question. Return only the query in a ```sql code block. Select exactly the columns the question asks for, in the order asked, and nothing else.
```

User message. The `{block}` and evidence lines are omitted when they are empty:

```text
Database schema:

{schema}

{block}

External knowledge: {evidence}

Question: {question}
```

The schema comes first so that Groq can cache it across questions on one database. Requests are ordered by database for the same reason.

**Schema text, the same for every arm.** Emit one `CREATE TABLE` per table in name order, from `PRAGMA table_info` and `PRAGMA foreign_key_list`. Each column line is `"name" TYPE, -- {column_description} | {value_description}`, with whitespace collapsed and the value description cut at 300 characters. Drop a description that only repeats the column name.

**Both arms see the data dictionary.** The aliases in Arm B come from `database_description/*.csv`. If Arm A did not see those descriptions, the benchmark would measure the dictionary and not the resolver. Some of these files contain text headed "commonsense evidence". It ships with the database and not with the question, and both arms see it.

- The CSV files mix encodings. 71 of 75 decode as UTF-8 (with an optional BOM) and 4 need cp1252.
- Some UTF-8 files hold control characters U+0091 to U+0095 in place of quotes and bullets. Replace them **after** CSV parsing. Replacing them before parsing corrupts the `bond_type` row, which costs two aliases.

**Request settings.** `temperature: 0`, `seed: 0`, `max_completion_tokens: 2048` and `reasoning_effort: "none"`. For gpt-oss models, use `reasoning_effort: "medium"`.

**SQL extraction.** Take the last fenced code block, or the whole reply if there is none. Start at the first `SELECT` or `WITH`, and strip trailing semicolons. A reply with neither scores 0. This also stops a reply from running `ATTACH` or `PRAGMA`.

### Identical prompts are sent once

When the block is empty, both arms have byte-identical prompts. The runner sends each distinct request once and uses the reply for both arms. Groq does not promise identical output at temperature 0, so a second call would add noise and no information.

Questions whose prompt differs between the arms (prototype):

| All | Value | Non-value | Hard |
|---|---|---|---|
| 961 of 1,534 | 864 of 995 | 97 of 539 | 402 of 496 |

So 442 of the 539 non-value questions cannot change at all. The report prints this table, because it is part of the "does not hurt" result.

## 5. Model and cost

Prices come from Groq's `/openai/v1/models` response for this key, and the input and output prices match [Groq's model page](https://console.groq.com/docs/models). They rose in December 2026, [according to PricingSaaS](https://pricingsaas.com/news/article/groq-raised-gpt-oss-120b-and-20b-token-prices), so older price lists are wrong. Dollars are per million tokens.

| Model | Input | Cached input | Output | Status | Baseline pilot, 35 questions | Mean output tokens |
|---|---|---|---|---|---|---|
| **`qwen/qwen3.8-27b`** | 0.80 | 0.40 | 4.00 | Preview | **27 correct** | 55 |
| `openai/gpt-oss-120b` | 0.33 | 0.17 | 0.71 | Production | 20 correct | 266 |
| `openai/gpt-oss-20b` | 0.17 | 0.09 | 0.36 | Production | 20 correct | 354 |

The pilot used evidence, the prompt above and an earlier version of the block rules. On the same questions, Qwen was right 7 times when gpt-oss-120b was wrong, and never the reverse (exact McNemar p = 0.016). 35 questions cannot rank models in general. They are enough to prefer Qwen here.

**Risk.** Groq calls Qwen a preview model, which it may withdraw at short notice. The weights are open, so another host can rerun the benchmark. If Groq withdraws it, use `--model openai/gpt-oss-120b`.

Cost for two arms with evidence, from exact prompt lengths for all 1,534 questions and the pilot's characters per token. These figures assume no cache discount:

| Run | Model | Requests | Input tokens | Output tokens | Cost | Cost without reuse |
|---|---|---|---|---|---|---|
| Smoke, 100 questions | Qwen | 171 | 359,545 | 9,405 | **$0.33** | $0.37 |
| Full, 1,534 questions | **Qwen** | 2,495 | 5,199,899 | 137,225 | **$4.71** | $5.72 |
| Full, 1,534 questions | gpt-oss-120b | 2,495 | 5,394,148 | 701,095 | $2.28 | $2.77 |
| Full, 1,534 questions | gpt-oss-20b | 2,495 | 5,114,887 | 883,230 | $1.19 | $1.45 |

The second full run, without evidence, costs $4.65 on Qwen. `baseline_repeat` adds about $2.86. The runner stops before a request that could pass `--max-cost`, which defaults to $10 per run.

At 250,000 tokens per minute, the token limit alone sets a floor of about 21 minutes for the full run.

## 6. Execution accuracy

The reference is BIRD's [`evaluation.py`](https://github.com/AlibabaResearch/DAMO-ConvAI/blob/main/bird/llm/src/evaluation.py). It scores 1 when `set(predicted_rows) == set(gold_rows)`. Row order and duplicates do not count, and column order does. An error scores 0. One 30-second limit covers the predicted and the gold query together.

Our version gives the same score with bounded memory:

1. Open the database with `sqlite3.connect("file:...?mode=ro&immutable=1", uri=True)` and the default text decoding. `card_games` uses WAL mode, so `mode=ro` alone creates `-wal` and `-shm` files in the dataset folder.
2. Run each gold query once per benchmark run, with a 30-second limit, and share its row set and its time between all arms.
3. Stream the predicted rows. Stop with 0 at the first row that is not in the gold set. Otherwise score 1 if the number of distinct rows equals the size of the gold set.
4. Enforce the time limit with `set_progress_handler`. Score 0 if gold time plus predicted time passes 30 seconds.
5. Run queries in 4 worker processes, each with `RLIMIT_DATA` set to 2 GiB. A `MemoryError` scores 0.

Step 3 matters on a machine without swap. A wrong join can return billions of rows, and the official code loads them all. I compared steps 1 and 3 with the official set comparison on 3,053 query pairs, made of each gold query against itself and against the next one in its database. They disagreed on 0.

Gold query health (measured):

- **Two gold queries cannot finish in 30 seconds on this machine.** Question 518 takes 42.6 seconds, and question 701 was still running after 120. Both score 0 in every arm, as they would in the official evaluator. The highest possible score here is 1,532 of 1,534, or 99.87%.
- The other 1,532 gold queries all run without an error and return at least one row. The 99th percentile is 0.30 seconds.

Each result also stores an outcome: `match`, `mismatch`, `empty`, `error`, `timeout`, `no_sql` or `gold_timeout`. A `mismatch` is a wrong, non-empty answer, which the council called a silent error.

## 7. Statistics

For each arm, and for the pair, report these groups: all, value, non-value, hard, each difficulty and each database.

- **EX** for both arms, and the difference in points.
- **95% interval** from 10,000 paired bootstrap resamples with seed 20270101. Resample questions and keep both arms of a question together. Use the 2.5 and 97.5 percentiles.
- **McNemar's exact test**, two-sided, as `scipy.stats.binomtest(wins, wins + losses)`. The p-value is 1.0 when there are no discordant pairs.
- **Wins and losses** as counts, with the question ids in `report.json`.
- **Held-out check.** Repeat the all, value and non-value rows on the 1,419 questions not used in design. That set leaves out the 100 smoke questions and 15 others: pilot questions 1055, 1478 and 1515, and questions 90, 210, 330, 450, 570, 690, 810, 930, 1050, 1170, 1290 and 1410, whose blocks were read while choosing rules.

The prototype's retrieval recall was also computed on all questions while the rules were being written. No threshold was tuned on it, but the held-out set is not fully unseen.

**Claims fixed before the run**

| Claim | Condition |
|---|---|
| "whichvalue improves BIRD EX" | The interval for all questions is above 0, with evidence |
| "whichvalue improves value questions" | The interval for the value subset is above 0. Name the evidence setting. |
| "It does not hurt other questions" | The lower bound for the non-value subset is at or above -2.0 points |
| No significant difference | Publish the table and say so |

Smallest true effect with about 80% power, in points:

| Share of pairs that change | All, 1,534 | Value, 995 | Non-value, 539 | Hard, 496 |
|---|---|---|---|---|
| 5% | 1.6 | 2.0 | 2.7 | 2.8 |
| 10% | 2.3 | 2.8 | 3.8 | 4.0 |

These figures assume independent questions. The 11 databases share templates, so the true uncertainty is larger. The per-database table shows whether one database drives the result.

## 8. Runner

```bash
uv run python -m whichvalue.bench --dry-run                    # counts, tokens and cost, no model calls
uv run python -m whichvalue.bench --limit 100                  # smoke test
uv run python -m whichvalue.bench --arms baseline,whichvalue,baseline_repeat   # primary
uv run python -m whichvalue.bench --no-use-evidence            # second run
```

| Flag | Default | Meaning |
|---|---|---|
| `--data` | `/workspace/papers/bird-research/dev_20240627` | Dataset folder. `WHICHVALUE_BIRD` overrides it. |
| `--limit` | None | Stratified sample size |
| `--arms` | `baseline,whichvalue` | Comma-separated arms |
| `--use-evidence`, `--no-use-evidence` | On | Evidence setting |
| `--model` | `qwen/qwen3.8-27b` | Groq model id |
| `--concurrency` | 8 | Requests in flight |
| `--max-cost` | 10.0 | Dollar cap for the run |
| `--out` | `bench_runs` | Output folder, already in `.gitignore` |
| `--dry-run` | Off | Build every prompt, call nothing |
| `--allow-other-data` | Off | Skip the `dev.json` hash check |

**Stratified sample.** This code is the definition. With `n = 100` it returns 66 value questions, 39 of them hard, and questions from all 11 databases. The first 16 characters of `sha256(json.dumps(ids))` are `456ffa90dce46706`.

```python
import hashlib
from collections import defaultdict


def stratified(items: list[tuple[int, str, bool]], n: int, seed: int = 20270101) -> list[int]:
    """items: (question_id, db_id, is_value). Largest-remainder quotas, then hash order."""
    strata = defaultdict(list)
    for qid, db, is_value in items:
        strata[db, is_value].append(qid)
    quota = {k: n * len(v) / len(items) for k, v in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    by_remainder = sorted(strata, key=lambda k: (-(quota[k] - take[k]), k))
    for k in by_remainder[: n - sum(take.values())]:
        take[k] += 1

    def order(qid: int) -> str:
        return hashlib.sha256(f"{seed}:{qid}".encode()).hexdigest()

    return sorted(q for k, v in strata.items() for q in sorted(v, key=order)[: take[k]])
```

**Use of the smoke test.** It checks the pipeline. Its interval is too wide to support a claim. Prompts and rules may change after it, and are frozen before the full run.

**Resume.** The run folder is named after a hash of the configuration, the prompt text and the index snapshots. Replies are appended to disk as they arrive. Running the same command again continues the run and never pays for the same request twice.

**Rate limits.** Retry status 429 after the `retry-after` header, and 5xx or network errors with backoff, up to 8 tries. If `retry-after` passes 120 seconds, the daily limit is spent. Save, print how to resume, and exit with code 3. An API failure is never scored as a wrong answer. The report refuses to print a result until every question has a reply in every arm.

**Secrets.** Read `GROQ_API_KEY` from the environment and use it only in the request header. Groq's 429 messages contain the organization id, so save only the status code and the error type.

### Files in a run folder

| File | Content |
|---|---|
| `config.json` | Model, settings, prompts, dataset hash, index snapshots, package versions, git commit, prices and their date |
| `responses.jsonl` | One line per request: key, model, reply text, finish reason, token counts, latency |
| `results.jsonl` | One line per question and arm |
| `report.json`, `report.md` | All tables in this spec |

Fields of `results.jsonl`: `question_id`, `db_id`, `difficulty`, `tag`, `is_value`, `is_hard`, `held_out`, `arm`, `request_key`, `block`, `sql`, `ex`, `outcome`, `error`, `exec_seconds`, `literal_checks`.

BIRD is CC BY-SA 4.0. These files hold question ids and never the question text or the gold SQL. The blocks still contain stored values, so publish run folders as a separate download under CC BY-SA 4.0 and do not commit them to this MIT repository.

`literal_checks` holds the report-only literal check for the SQL of both arms. It never changes a score. It shows whether the block reduced the number of literals that are not stored in their column, which is the mechanism behind any gain.

## 9. What this benchmark does not show

- **It does not compare with an agent that can query the database.** The council named that as the real competitor. Here, neither arm can run `SELECT DISTINCT`. Say so wherever the result is published.
- **It has no typos to speak of.** BIRD questions mostly spell values correctly, so the fuzzy search is barely tested.
- **It has no metrics and no business synonyms,** so column and metric resolution is not tested.
- **BIRD's gold answers contain errors.** An audit cited in the council's research found errors in 52.8% of BIRD Mini-Dev. Errors add noise to both arms alike.
- **It covers one model.** A stronger or weaker model may gain more or less.
