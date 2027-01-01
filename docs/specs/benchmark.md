# BIRD dev benchmark for whichvalue v0

This spec defines one comparison. The same model answers the same BIRD dev questions with and without the `whichvalue` context block. Everything else is identical. The resolver is specified in [v0-resolver.md](v0-resolver.md) and the build plan is in [tickets.md](tickets.md).

Numbers marked "measured" come from `/workspace/papers/bird-research/dev_20240627/` on 2027-01-01, with sqlglot 30.41.0, tantivy 0.27.0 and SQLite 3.53.1. Numbers marked "prototype" come from throwaway code that is not in this repository. MiB means bytes divided by 2^20.

## Decisions

| Question | Decision | Deciding evidence |
|---|---|---|
| Model | `gemini-3.5-flash-lite` on the Gemini API, at its lowest thinking level | MK dropped Gemma 4 31B on 2027-01-01 because it was too slow. Flash-Lite finished the smoke run. |
| Cost of a full three-arm run | About $2.64 without evidence and $2.67 with it | Measured input tokens, published prices, assumed output length |
| Evidence | **The headline run has none.** A second full run with evidence is published beside it. | Real users do not supply hints. Without evidence, 310 questions have a gold value the question does not state. With it, only 32 have one that appears nowhere in the prompt. |
| Value subset | 994 value questions, 540 others | The `sqlglot` rule below |
| Headline statistic | Change in EX without evidence on all 1,534 questions, with the value subset beside it | Both are always reported |

**Two facts MK must know before the full run**

1. **The key is on the free tier, with 15 requests per minute.** One three-arm run then takes at least 3.8 hours. Its daily limit is unknown, because the smoke run did not reach one. A daily limit would stop the run, and the same command continues it after the reset.
2. **The lift with evidence may be close to zero.** In the 35-question Groq pilot with evidence, the block changed the number of correct answers by 0 for Qwen, 0 for gpt-oss-120b and +2 for gpt-oss-20b. That sample is too small to prove anything, but the headroom table below explains why a large gain is unlikely.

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
| student_club | 2.5 | 8 | 48 | 42,511 | 63,793 | 21,810 | 158 | 120 |
| superhero | 0.2 | 10 | 31 | 10,614 | 4,396 | 1,527 | 129 | 96 |
| thrombosis_prediction | 7.0 | 3 | 64 | 15,952 | 19,356 | 7,987 | 163 | 78 |
| toxicology | 2.6 | 4 | 11 | 49,813 | 62,916 | 62,916 | 145 | 133 |
| **Total** | **1,424.1** | **75** | **798** | **3,932,735** | **7,815,056** | **3,419,638** | **1,534** | **994** |

Distinct values are counted per column and then added up.

## 2. Subset rule

A question is a **value question** when its gold SQL compares something with a stored-looking string inside a `WHERE` clause. This code is the definition. Copy it into `bench/dataset.py`.

```python
import re

import sqlglot
from sqlglot import exp

DATE_OR_NUMBER = re.compile(r"^(?=.*\d|\s*$)[\d\s\-:/.,%+TZ]*$")
PREDICATES = (exp.EQ, exp.NEQ, exp.In, exp.Like, exp.ILike, exp.Glob)
WRAPPERS = (exp.Paren, exp.Lower, exp.Upper, exp.Trim, exp.Tuple)


def where_literals(sql: str) -> list[exp.Literal]:
    tree = sqlglot.parse_one(sql, read="sqlite")
    return [lit for where in tree.find_all(exp.Where) for lit in where.find_all(exp.Literal)]


def value_literals(sql: str) -> set[str]:
    found = set()
    for lit in where_literals(sql):
        if not lit.is_string or DATE_OR_NUMBER.match(lit.this):
            continue
        node = lit.parent
        while isinstance(node, WRAPPERS):
            node = node.parent
        if isinstance(node, PREDICATES):
            found.add(lit.this)
    return found


def question_tag(sql: str) -> str:
    if value_literals(sql):
        return "value"
    literals = where_literals(sql)
    if any(lit.is_string for lit in literals):
        return "date_or_format_only"
    return "numeric_only" if literals else "no_where_literal"
```

Measured result:

| Tag | Questions | Subset |
|---|---|---|
| `value` | **994** | value |
| `numeric_only` | 211 | non-value |
| `no_where_literal` | 188 | non-value |
| `date_or_format_only` | 141 | non-value |
| **Total** | **1,534** | 994 value, **540 non-value** |

By difficulty, the value subset has 569 simple, 323 moderate and 102 challenging questions.

- **Why not every string?** A looser rule, "any string literal in `WHERE`", gives 1,135 questions. The extra 141 contain only dates such as `'2012-01-01'` or formats such as `'%Y'`. A value index cannot help with those.
- **Why not numbers?** 1,346 questions have a string or numeric literal in `WHERE`. Numbers such as `amount > 1000` are thresholds and not stored names. The `numeric_only` tag is saved for every question, so a reader can regroup them.
- **`T` and `Z` cover timestamps.** They move one question, 1419, whose only string is `'2020-03-24T12:00:00'`.
- **The lookahead matters.** Without `(?=.*\d)`, the pattern also matches `+` and `-`, which are stored labels in `toxicology` and `thrombosis_prediction`. That mistake moves 47 questions to the wrong side.
- **Known leak.** 48 non-value questions compare a string outside `WHERE`, for example in `CASE WHEN label = '+'`. They stay in the non-value subset, and the report states the count.

### The hard subset

A value question is also **hard** when a gold `WHERE` value is missing from the question, or is stored in two or more columns. Only values that `check_literals` marks `ok` count. This code is the definition. It belongs in `bench/runner.py`, because it needs a built index.

```python
def is_hard(question: str, gold_sql: str, index: Lookup, resolver: Resolver) -> bool:
    wanted = value_literals(gold_sql)
    words = f" {normalize(question)} "
    for check in check_literals(gold_sql, resolver):
        if check.verdict != "ok" or check.value not in wanted:
            continue
        surface = normalize(check.value)
        stated = bool(surface) and f" {surface} " in words
        holders = sum(index.contains(p.ref, check.value) is True for p in index.profiles)
        if not stated or holders >= 2:
            return True
    return False
```

"Stated" compares normalized whole words, so a difference in case or punctuation still counts as stated. "Stored in" compares the exact stored string and ignores aliases.

The hard subset has **493** questions: 278 with a missing value, 314 with a value in several columns, and some with both. 961 of the 994 value questions have at least one `ok` value. Hard results are secondary.

### Headroom: what the resolver can add

Of the 1,383 grounded gold literals anywhere in the gold queries (prototype, distinct per question):

| Where the model can read the value | Literals | Found by the resolver | Found without aliases |
|---|---|---|---|
| Word for word in the question | 835 | 801 | 801 |
| In the question, different case or punctuation | 152 | 134 | 133 |
| Only in the evidence | 346 | 148 | 7 |
| In neither | 50 | 2 | 2 |
| **Total** | **1,383** | **1,085 (78.5%)** | **943 (68.2%)** |

With evidence, 1,333 of 1,383 values (96.4%) are already in the prompt in some form. 32 questions have a value in neither place, and the resolver found 2 of those 50 literals. The gain in that setting must come from exact spelling and column choice.

Without evidence, 310 questions have at least one value the question does not state. The resolver recovers 150 of those 396 literals, nearly all through data-dictionary aliases. That is the setting where value linking can show its worth.

## 3. Evidence

`--no-use-evidence` is the default, and `--use-evidence` turns evidence on.

- **Without evidence is the headline run.** It matches production, where users do not write hints such as "'POPLATEK TYDNE' stands for weekly issuance".
- **With evidence is the second run.** Official BIRD gives every system the evidence field, so only this run can be set beside published results. Say so wherever the headline appears.
- **Publish both side by side, whatever they show.** Never show one without the other.
- **The resolver never reads the evidence or the gold SQL.** It sees only the question and its index. The block is therefore identical in both settings.

## 4. Arms and prompt

| Arm | Block | Purpose |
|---|---|---|
| `baseline` | None | Arm A |
| `whichvalue` | `format_links(resolver.link(question))` | Arm B |
| `baseline_repeat` | None, sampled again only where the `whichvalue` block is not empty | Noise floor. It shows how much EX moves when nothing changed. |

`baseline_repeat` reuses the `baseline` reply wherever the block is empty. It therefore resamples exactly the questions that `whichvalue` resamples, and the two differences can be compared directly.

Two more arms are **out of scope for v0**: `no_alias`, and a cheap `substring` retriever. Add them only if the first result raises the question.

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

The schema comes first so that a provider can cache it across questions on one database. Requests are ordered by database for the same reason.

**Schema text, the same for every arm.** Emit one `CREATE TABLE` per table in name order, from `PRAGMA table_info` and `PRAGMA foreign_key_list`. Each column line is `"name" TYPE, -- {column_description} | {value_description}`, with whitespace collapsed and nothing cut. Drop a description that only repeats the column name.

**Both arms see the data dictionary.** The aliases in Arm B come from `database_description/*.csv`. If Arm A did not see those descriptions, the benchmark would measure the dictionary and not the resolver. Some of these files contain text headed "commonsense evidence". It ships with the database and not with the question, and both arms see it.

- **Nothing is cut, and both arms read one source.** `schema_text` and `dictionary_aliases` both take their text from `column_descriptions`. An earlier draft cut descriptions at 300 characters for the schema only. 16 columns are longer, and 3 aliases came from the hidden part, including `schools.Virtual = 'P'`. Showing everything adds 2.8% to the baseline's input tokens.
- **Strip the CSV cells and match column names without regard to case.** 90 `original_column_name` cells have leading or trailing spaces, most of them in `formula_1`.
- The CSV files mix encodings. 71 of 75 decode as UTF-8 (with an optional BOM) and 4 need cp1252.
- Some UTF-8 files hold control characters in place of quotes and bullets. Map U+0091 and U+0092 to `'`, U+0093 and U+0094 to `"`, and U+0095 to `•`. Do it **after** CSV parsing. Doing it before corrupts the `bond_type` row, which costs two aliases.

**Request settings.** Every arm uses the same template, the same settings and the same model. Each provider has one adapter that turns the system and user messages into its request.

| | Gemini API (primary) | Groq (optional) |
|---|---|---|
| Endpoint | `POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` | `POST https://api.groq.com/openai/v1/chat/completions` |
| Key | `GEMINI_API_KEY`, in the `x-goog-api-key` header | `GROQ_API_KEY`, in the `Authorization` header |
| System message | `systemInstruction.parts[0].text` | `messages[0]` |
| User message | `contents[0].parts[0].text`, role `user` | `messages[1]` |
| Settings | `generationConfig`: `temperature: 0`, `seed: 0`, `maxOutputTokens: 2048`, `thinkingConfig.thinkingLevel: "MINIMAL"` | `temperature: 0`, `seed: 0`, `max_completion_tokens: 2048`, `reasoning_effort: "none"` |
| Reply text | Every part of `candidates[0].content.parts` without `thought: true`, joined | `choices[0].message.content` |
| Output tokens billed | `candidatesTokenCount` plus `thoughtsTokenCount` | `completion_tokens` |

- Never put the Gemini key in the URL, where it can reach logs and error messages.
- Both counts under "Output tokens billed" are in `usageMetadata`. A missing count is 0.
- A 200 reply with no candidate or no text is a finished reply with no SQL. It scores 0, and the report counts these replies per arm.
- `gemini-3.5-flash-lite` accepts these Gemini settings. All 171 replies of its smoke run, on 2027-01-01, ended with `STOP` and held a SQL code block. So did the 38 replies of `gemma-4-31b-it`, before it was dropped.

**SQL extraction.** This code is the definition. It belongs in `bench/evaluate.py`.

````python
import re

FENCE = re.compile(r"```[ \t]*(\w*)[ \t]*\n?(.*?)(?:```|\Z)", re.S)
COMMENTS = re.compile(r"\A(?:\s*(?:--[^\n]*(?:\n|\Z)|/\*.*?\*/))+", re.S)
QUERY = re.compile(
    r"^[ \t]*(?:SELECT\b|WITH\s+(?:RECURSIVE\s+)?[\w\"`\[\]]+\s*(?:\([^)]*\)\s*)?AS\b)",
    re.I | re.M,
)


def extract_sql(reply: str) -> str:
    """The query in a model reply, or an empty string."""
    blocks = FENCE.findall(reply)
    tagged = [body for tag, body in blocks if tag.lower() in ("sql", "sqlite")]
    text = (tagged or [body for _, body in blocks] or [reply])[-1]
    text = COMMENTS.sub("", text)
    start = QUERY.search(text)
    if start is None:
        return ""
    return re.split(r";\s*(?:\n|\Z)", text[start.start():], maxsplit=1)[0].strip()
````

An empty string scores 0. A query must start a line with `SELECT` or `WITH name AS`, so English words and comments do not match, and a reply cannot run `ATTACH` or `PRAGMA`. All 210 pilot replies give a query.

### Identical prompts are sent once

When the block is empty, both arms have byte-identical prompts. The runner sends each distinct request once and uses the reply for both arms. Providers do not promise identical output at temperature 0, so a second call would add noise and no information.

Questions whose prompt differs between the arms (prototype):

| All | Value | Non-value | Hard |
|---|---|---|---|
| 963 of 1,534 | 866 of 994 | 97 of 540 | 404 of 493 |

So 443 of the 540 non-value questions cannot change at all. The report prints this table next to every non-value result.

## 5. Model and cost

**Status on 2027-01-01: Flash-Lite is the model, and its smoke run is complete.** The first key returned HTTP 402, "Your prepayment credits are depleted", for all four Gemini candidates. A second key works. The smoke run on Gemma 4 31B was stopped at 38 of 171 requests. The other two candidates have not answered a question.

The Flash-Lite smoke run used 100 questions, two arms and no evidence, at commit `e72eec1`. It scored 52.00 EX for `baseline` and 54.00 for `whichvalue`, with 4 wins and 2 losses. The 95% interval of the difference is -3.00 to +7.00 (p = 0.69), so it shows no effect either way. All 100 questions were used in design. It checks the pipeline and is not a result.

| Model | Weights | Input | Output | Lowest thinking level | Role |
|---|---|---|---|---|---|
| **`gemini-3.5-flash-lite`** | Closed | 0.30 | 2.50 | `MINIMAL` | Primary |
| `gemma-4-31b-it` | Open | Free | Free | `MINIMAL` (off) | Dropped, too slow. No longer in the runner |
| `gemma-4-26b-a4b-it` | Open | Free | Free | `MINIMAL` (off) | Dropped with it, never run |
| `gemini-3.8-flash` | Closed | 1.50 | 7.50 | `LOW` | Rejected, over the cost cap |
| `qwen/qwen3.8-27b` on Groq | Open | 0.80 | 4.00 | `none` | Optional second model |

Dollars are per million tokens, standard tier, from [Google's pricing page](https://ai.google.dev/gemini-api/docs/pricing) and Groq's `/openai/v1/models`. Gemini output prices include thinking tokens. `gemini-3.8-flash` doubled in price on 2027-01-01.

### Why Flash-Lite

- Gemma 4 31B was too slow. Its smoke run saved 38 replies in 17 minutes, with 4 requests in flight. At that pace, a three-arm run takes about 26 hours. MK put this down to HTTP 503 errors. The run folder does not record retries, so it cannot confirm the cause.
- `gemini-3.8-flash` fails on cost. Its input alone is $10.83 for three arms without evidence, above the $10 cap before any output. Its thinking cannot be turned off either.
- Flash-Lite fits under the cap, even at 300 tokens per reply.

The choice has two costs. Flash-Lite has closed weights, so nobody can rerun the benchmark after Google withdraws it. It also has a price per token on the paid tier, while Gemma was free.

An earlier version of this spec planned a 35-question pilot to choose between Gemma and Flash-Lite by accuracy. It has no recorded result, and dropping Gemma removed the need for it. The choice rests on speed and not on any EX result. **Never choose a model by how much `whichvalue` helps it.**

### Cost

Input tokens are from `countTokens` over every prompt. It returned the same totals for `gemma-4-31b-it`, `gemini-3.8-flash` and `gemini-3.5-flash-lite`.

| Run, three arms | Requests | Input tokens | Flash-Lite | 3.8 Flash | Qwen on Groq |
|---|---|---|---|---|---|
| **Without evidence (headline)** | 3,459 | 7,217,002 | **$2.64** | $12.25 | $6.63 |
| With evidence | 3,460 | 7,318,259 | **$2.67** | $12.40 | $6.73 |
| Smoke, 100 questions, two arms, without evidence | 171 | about 356,000 | $0.13 | $0.61 | $0.33 |

The two request counts differ by one. Questions 863 and 875 have the same text, database and empty block, so they share a request without evidence. Their evidence differs. The token total without evidence still counts that prompt twice, an error below 0.1%.

Output is an **assumption** for the Gemini models: 55 tokens per reply, the mean measured on Qwen with thinking off. At 300 tokens, a Flash-Lite run costs $4.76 without evidence and $4.79 with it. It reaches $10 only at about 900 tokens per reply. The smoke run measured 64 tokens per reply and cost $0.1362 at paid-tier prices. At 64 tokens, the full runs cost $2.72 and $2.75. The Qwen figures use Groq's own token counts, and its smoke figure is with evidence.

`--max-cost` defaults to $10 per run folder. Before each request, the runner reserves its worst case under a lock: characters divided by 3 as input tokens, plus the output limit. The measured mean is 3.65 characters per token. It sends the request only if spent plus reserved cost stays under the cap, and replaces the reservation with the real cost when the reply arrives.

### Wall time

Google does not publish the limits of these models. Its [rate-limit page](https://ai.google.dev/gemini-api/docs/rate-limits) says to read them in AI Studio, and that they apply per project. The Flash-Lite smoke run hit one limit, `GenerateRequestsPerMinutePerProjectPerModel-FreeTier`, with the value 15. At that rate, one three-arm run takes at least 3.8 hours. The daily and token limits are still unknown. The largest of these three values is the floor for one three-arm run:

| Limit | Floor | To finish in 24 hours | To finish in 1 hour |
|---|---|---|---|
| Requests per day | 3,460 / limit, in days | 3,460 | 3,460 |
| Requests per minute | 3,460 / limit, in minutes | 3 | 58 |
| Input tokens per minute | 7.3 million / limit, in minutes | 5,100 | 122,000 |

Groq remains too slow on the current key. Its headers show 100 requests per day, which is 35 days for one three-arm run.

### Earlier Groq pilot

These results are **with evidence** and use an earlier version of the block rules. Each model answered the same 35 questions.

| Model | `baseline` correct | Mean output tokens |
|---|---|---|
| `qwen/qwen3.8-27b` | 27 | 55 |
| `openai/gpt-oss-120b` | 20 | 266 |
| `openai/gpt-oss-20b` | 20 | 354 |

Qwen was right 7 times when gpt-oss-120b was wrong, and never the reverse (exact McNemar p = 0.016). That is why Qwen is the optional Groq model. Groq calls it a preview model, which it may withdraw at short notice.

## 6. Execution accuracy

The reference is BIRD's [`evaluation.py`](https://github.com/AlibabaResearch/DAMO-ConvAI/blob/main/bird/llm/src/evaluation.py). It scores 1 when `set(predicted_rows) == set(gold_rows)`. Row order and duplicates do not count, and column order does. An error scores 0. One 30-second limit covers the predicted and the gold query together.

Our version gives the same score with bounded memory:

1. Open the database with `sqlite3.connect("file:...?mode=ro&immutable=1", uri=True)` and the default text decoding. `card_games` uses WAL mode, so `mode=ro` alone creates `-wal` and `-shm` files in the dataset folder. Then run `PRAGMA temp_store = MEMORY`.
2. Run the gold query once per question, with a 30-second limit.
3. Stream the predicted rows. Stop with 0 at the first row that is not in the gold set. Otherwise score 1 if the number of distinct rows equals the size of the gold set.
4. Enforce the time limit in `set_progress_handler`, which sets a `timed_out` flag before it interrupts. The flag separates `timeout` from a SQL `error`. Score 0 if gold time plus predicted time passes 30 seconds.
5. Use **2 worker processes, each with `RLIMIT_DATA` set to 1 GiB**. One task is one question: its gold query and the SQL of every arm. Gold rows stay in the worker and are freed with the task, and only small `Score` records go back to the parent.
6. Inside the worker, turn every `sqlite3.Error` and `MemoryError` into a `Score` with outcome `error`, and replace the worker process after a `MemoryError`. If a worker still dies, start a new pool and retry its question once with each arm alone. An arm that kills the worker again scores 0 with outcome `error`.

These limits matter on a machine without swap. The box had 8,330 MiB available when I measured.

- A wrong join can return billions of rows, and the official code loads them all. Step 3 does not.
- A sorted cross join of `cards` with the default `temp_store` wrote 7.1 GB to disk in 15 seconds. With `temp_store = MEMORY` it raised `MemoryError` after 1.9 seconds at 1 GiB.
- Under these settings, all gold queries except 518 and 701 finish, in 49 seconds total with 2 workers.

The evaluator decodes text strictly, as the official one does. The index replaces invalid bytes instead. Keep that difference.
 I compared streaming with the official set comparison on 3,053 query pairs, made of each gold query against itself and against the next one in its database. They disagreed on 0.

Gold query health (measured):

- **Two gold queries cannot finish in 30 seconds on this machine.** Question 518 takes 42.6 seconds, and question 701 was still running after 120. Both score 0 in every arm, as they would in the official evaluator. The highest possible score here is 1,532 of 1,534, or 99.87%.
- The other 1,532 gold queries all run without an error and return at least one row. The 99th percentile is 0.30 seconds.

Each result also stores an outcome: `match`, `mismatch`, `empty`, `error`, `timeout`, `no_sql` or `gold_timeout`. A `mismatch` is a wrong, non-empty answer, which the council called a silent error.

## 7. Statistics

For `whichvalue` against `baseline`, and for `baseline_repeat` against `baseline`, report these groups: all, value, non-value, hard, each difficulty and each database. Report all, value and non-value a second time for the **changed-prompt** questions only, where the block is not empty.

- **EX** for both arms, and the difference in points.
- **95% interval** from 10,000 paired bootstrap resamples with seed 20270101. Resample questions and keep both arms of a question together. Use the 2.5 and 97.5 percentiles.
- **McNemar's exact test**, two-sided, as `scipy.stats.binomtest(wins, wins + losses)`. The p-value is 1.0 when there are no discordant pairs.
- **Wins and losses** as counts, with the question ids in `report.json`.
- **Held-out check.** Repeat all of those rows on the 1,419 questions not used in design: 921 value and 498 non-value.

Design used 115 questions: the 100 smoke questions, 3 more pilot questions (1055, 1478 and 1515), and 12 whose blocks were read while choosing rules (90, 210, 330, 450, 570, 690, 810, 930, 1050, 1170, 1290 and 1410). The 35 pilot questions were 53, 60, 67, 96, 134, 209, 261, 297, 314, 343, 378, 403, 490, 499, 632, 638, 686, 820, 862, 878, 962, 977, 1055, 1091, 1097, 1169, 1187, 1220, 1264, 1275, 1339, 1348, 1358, 1478 and 1515. The other 32 are in the smoke sample.

The prototype's retrieval recall was also computed on all questions while the rules were being written. No threshold was tuned on it, but the held-out set is not fully unseen.

**Claims fixed before the run**

| Claim | Condition |
|---|---|
| "whichvalue improves EX on BIRD questions without evidence" (headline) | The interval for all questions is above 0 in the run without evidence |
| "whichvalue improves BIRD EX" | The interval for all questions is above 0 in the run with evidence |
| "whichvalue improves value questions" | The interval for the value subset is above 0. Name the evidence setting. |
| "Across non-value questions, EX falls by less than 2 points" | The lower bound for the non-value subset is above -2.0 points. State in the same sentence that 443 of 540 prompts were identical, and give the result for the 97 that changed. |
| No significant difference | Publish the table and say so |

**Each condition must hold twice**, on all 1,534 questions and on the 1,419 held-out questions. If only one holds, report both numbers and make no claim.

**Do not write "it does not hurt".** The 443 identical prompts dilute the average. A 2-point fall across 540 questions is an 11-point fall across the 97 that changed. Those 97 are too few for a tight bound of their own: one win and one loss already give an interval of -3.1 to +3.1. So they have no pass mark. Their wins, losses and interval are always published, and a reader can judge.

Smallest true effect with about 80% power, in points:

| Share of pairs that change | All, 1,534 | Value, 994 | Non-value, 540 | Hard, 493 |
|---|---|---|---|---|
| 5% | 1.6 | 2.0 | 2.7 | 2.8 |
| 10% | 2.3 | 2.8 | 3.8 | 4.0 |

These figures assume independent questions. The 11 databases share templates, so the true uncertainty is larger. The per-database table shows whether one database drives the result.

## 8. Runner

```bash
uv run python -m whichvalue.bench --dry-run                    # counts, tokens and cost, no model calls
uv run python -m whichvalue.bench --limit 100                  # smoke test
uv run python -m whichvalue.bench --arms baseline,whichvalue,baseline_repeat --no-use-evidence   # headline
uv run python -m whichvalue.bench --arms baseline,whichvalue,baseline_repeat --use-evidence      # second
```

| Flag | Default | Meaning |
|---|---|---|
| `--data` | `WHICHVALUE_BIRD` | Dataset folder. Without the flag or the variable, the runner exits with code 2. |
| `--limit` | None | Stratified sample size |
| `--arms` | `baseline,whichvalue` | Comma-separated arms |
| `--use-evidence`, `--no-use-evidence` | Off | Evidence setting |
| `--model` | `gemini-3.5-flash-lite` | A row of the model table, which fixes its provider, prices and settings |
| `--key-env` | `WHICHVALUE_GEMINI_KEY_ENV`, then `GEMINI_API_KEY` | Name of the variable that holds the Gemini key, in upper case. Not the key itself. Gemini models only. |
| `--concurrency` | 8 | Requests in flight |
| `--max-cost` | 10.0 | Dollar cap for the run |
| `--out` | `bench_runs` | Output folder, already in `.gitignore` |
| `--dry-run` | Off | Build every prompt, call nothing |
| `--allow-other-data` | Off | Skip the `dev.json` hash check |

**Stratified sample.** This code is the definition. With `n = 100` it returns 65 value questions, 38 hard questions, and questions from all 11 databases. The first 16 characters of `sha256(json.dumps(ids))` are `97fb8812410d0f6c`.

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

**Resume.** The run folder is named after a hash of what defines the experiment: provider, model, decoding settings, evidence setting, `--limit`, dataset hash, prompt templates, index snapshots, and the rendered schemas and blocks. So a change to a resolver or block rule starts a new folder. `--arms`, `--concurrency`, `--max-cost` and the name of the key variable are not in the hash, so a run can gain an arm or a higher cap and keep its replies. Replies are appended to disk as they arrive. Running the same command again continues the run and never sends a request again once its reply is saved.

After a stop at the cost cap, the same command stops at the cap again, because the cap covers all that the folder has cost. That includes replies of an arm that is no longer selected. Raise `--max-cost` to continue.

**Errors and rate limits.** An API failure is never scored as a wrong answer. The report refuses to print a result until every question has a reply in every arm. "Stop" means save, print how to resume, and exit with code 3.

| Response | Action |
|---|---|
| 402 | Stop at once. Gemini sends it with the status `RESOURCE_EXHAUSTED`, which elsewhere means a rate limit, so test the HTTP code first. |
| 429 for a daily limit | Stop. On Gemini, a `quotaId` in the error details contains `PerDay`. On Groq, `retry-after` is above 120 seconds. |
| Other 429 | Pause **all** requests for the stated delay, then go on. |
| 200 with a body that is not JSON or is malformed | Count its worst-case cost and stop. It was answered, so it may be billed. |
| 5xx or a network error | Retry that request, up to 8 tries, then stop. |
| Any other 4xx | Stop. Sending it again cannot help. |

- Read the delay from the `retry-after` header as a decimal number of seconds. Without it, read `retryDelay` in the Gemini error details, such as `"34s"`. Without either, back off from 2 seconds to 60, with jitter.
- Minute-limit 429s do not use up the 8 tries, because a slow key is normal here. Stop if no request succeeds for 10 minutes.
- Save the `quotaId` and `quotaValue` of each limit that was hit in `config.json`. They are the key's real limits.
- A request that timed out after it was sent, or got a malformed 200, may be billed. Its worst-case cost goes into `timeouts.jsonl` and counts towards the cap.
- The Gemini 402 was observed. A 429 for the minute limit was also observed, and its `quotaId` and `quotaValue` were read as described. A 429 for a daily limit has not been seen.

**Secrets.** Read only the key of the selected provider from the environment, and use it only in the request header. Never fall back to another key, such as `GOOGLE_API_KEY`. Error messages can contain account details, so save only the HTTP code, the error status and the quota fields above.

### Files in a run folder

| File | Content |
|---|---|
| `config.json` | Provider, model, settings, prompts, dataset hash, index snapshots, package versions, git commit, whether the package had uncommitted changes (`git_dirty`), prices and their date |
| `responses.jsonl` | One line per request: key, model, reply text, finish reason, token counts, latency |
| `timeouts.jsonl` | One worst-case cost per request that may be billed but gave no usable reply. Absent when there are none. |
| `results.jsonl` | One line per question and arm |
| `report.json`, `report.md` | All tables in this spec. `cost_dollars` covers the scored replies, and `unanswered_cost_dollars` is the sum of `timeouts.jsonl`. |

Fields of `results.jsonl`: `question_id`, `db_id`, `difficulty`, `tag`, `is_value`, `is_hard`, `held_out`, `arm`, `request_key`, `block`, `sql`, `ex`, `outcome`, `error`, `exec_seconds`, `literal_checks`.

BIRD is CC BY-SA 4.0. These files hold question ids and never the question text or the gold SQL. The blocks still contain stored values, so publish run folders as a separate download under CC BY-SA 4.0 and do not commit them to this MIT repository.

`literal_checks` holds the report-only literal check for the SQL of both arms. It never changes a score. It shows whether the block reduced the number of literals that are not stored in their column, which is the mechanism behind any gain.

## 9. What this benchmark does not show

- **It does not compare with an agent that can query the database.** The council named that as the real competitor. Here, neither arm can run `SELECT DISTINCT`. Say so wherever the result is published.
- **It has no typos to speak of.** BIRD questions mostly spell values correctly, so the fuzzy search is barely tested.
- **It has no metrics and no business synonyms,** so column and metric resolution is not tested.
- **BIRD's gold answers contain errors.** An [audit](https://arxiv.org/abs/2601.08778) found errors in 52.8% of BIRD Mini-Dev. Errors add noise to both arms alike.
- **The headline is not a leaderboard number.** Published BIRD results use evidence. Only the second run can be set beside them.
- **It covers one model.** A stronger or weaker model may gain more or less.
