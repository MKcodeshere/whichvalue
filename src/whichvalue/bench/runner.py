"""Build the arms, send each distinct request once, score, and write a run folder."""

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import subprocess
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import httpx
import sqlglot
from sqlglot import exp

from whichvalue.bench.client import ADAPTERS, Client, Model, Reply, Stop, get_model
from whichvalue.bench.dataset import (
    DATE_OR_NUMBER,
    PREDICATES,
    WRAPPERS,
    Question,
    database_path,
    dictionary_aliases,
    load_questions,
    schema_text,
    stratified,
    value_literals,
)
from whichvalue.bench.evaluate import EvalTask, Score, extract_sql, score_all
from whichvalue.bench.stats import compare
from whichvalue.index import build_index, open_index
from whichvalue.prompt import HEADER, check_literals, format_links
from whichvalue.resolver import Resolver
from whichvalue.text import normalize
from whichvalue.types import Lookup

SYSTEM = (
    "You are an expert SQLite analyst. Write one SQLite query that answers the question. "
    "Return only the query in a ```sql code block. Select exactly the columns the question "
    "asks for, in the order asked, and nothing else."
)
SCHEMA_PART = "Database schema:\n\n{schema}"
EVIDENCE_PART = "External knowledge: {evidence}"
QUESTION_PART = "Question: {question}"

ARMS = ("baseline", "whichvalue", "baseline_repeat")
DEFAULT_ARMS = ("baseline", "whichvalue")
# Questions read while the rules were designed, besides the 100 smoke questions.
PILOT_AND_READ = (
    (1055, 1478, 1515) + (90, 210, 330, 450, 570, 690, 810, 930, 1050, 1170, 1290, 1410)
)
CHARS_PER_TOKEN = 3.65  # measured mean, for estimates only
OUTPUT_TOKENS_ASSUMED = 55
# Upper case only, so that a key pasted in place of a name is rejected and never printed.
ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")
PACKAGES = ("whichvalue", "tantivy", "sqlglot", "rapidfuzz", "httpx", "numpy", "scipy")


@dataclass(frozen=True)
class Settings:
    data: Path
    out: Path = Path("bench_runs")
    model: str = "gemini-3.5-flash-lite"
    arms: tuple[str, ...] = DEFAULT_ARMS
    use_evidence: bool = False
    limit: int | None = None
    concurrency: int = 8
    max_cost: float = 10.0
    allow_other_data: bool = False
    key_env: str | None = None  # the variable that holds the Gemini key

    def __post_init__(self) -> None:
        provider = get_model(self.model).provider
        if self.key_env is not None:
            if provider != "gemini":
                raise ValueError("--key-env names the key of a Gemini model only")
            if not ENV_NAME.fullmatch(self.key_env):
                raise ValueError(
                    "the key variable must be a name in upper case, such as MY_GEMINI_KEY"
                )
        unknown = [arm for arm in self.arms if arm not in ARMS]
        if unknown or len(set(self.arms)) != len(self.arms):
            raise ValueError(f"--arms takes each of {', '.join(ARMS)} at most once")
        if "baseline" not in self.arms:
            raise ValueError("--arms must include baseline, which the others are compared with")
        if self.concurrency < 1:
            raise ValueError("--concurrency must be at least 1")
        if self.limit is not None and self.limit < 1:
            raise ValueError("--limit must be at least 1")


@dataclass(frozen=True)
class Item:
    question: Question
    block: str
    is_hard: bool
    held_out: bool


@dataclass(frozen=True)
class Prepared:
    items: list[Item]  # ordered by database, so that a provider can cache each schema
    schemas: dict[str, str]
    resolvers: dict[str, Resolver]
    snapshots: dict[str, str]
    dataset_hash: str


@dataclass(frozen=True)
class Request:
    key: str
    body: dict
    characters: int


@dataclass(frozen=True)
class Cell:
    """One question in one arm."""

    item: Item
    arm: str
    block: str
    request: Request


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


def prepare(settings: Settings) -> Prepared:
    """Load the questions, build one index per database and link every question."""
    questions = load_questions(settings.data, allow_other_data=settings.allow_other_data)
    triples = [(q.question_id, q.db_id, q.is_value) for q in questions]
    designed = set(stratified(triples, min(100, len(triples)))) | set(PILOT_AND_READ)
    if settings.limit is not None:
        if settings.limit > len(questions):
            raise ValueError(f"--limit is above the {len(questions)} questions")
        chosen = set(stratified(triples, settings.limit))
        questions = [q for q in questions if q.question_id in chosen]
    questions.sort(key=lambda q: (q.db_id, q.question_id))

    schemas, resolvers, snapshots = {}, {}, {}
    for db_id in sorted({q.db_id for q in questions}):
        folder = build_index(
            database_path(settings.data, db_id),
            settings.out / "index",
            aliases=dictionary_aliases(settings.data, db_id),
            immutable=True,
        )
        index = open_index(folder)
        schemas[db_id] = schema_text(settings.data, db_id)
        resolvers[db_id] = Resolver(index)
        snapshots[db_id] = index.snapshot

    items = []
    for q in questions:
        resolver = resolvers[q.db_id]
        items.append(
            Item(
                q,
                format_links(resolver.link(q.question)),
                q.is_value and is_hard(q.question, q.gold_sql, resolver.index, resolver),
                q.question_id not in designed,
            )
        )
    digest = hashlib.sha256((settings.data / "dev.json").read_bytes()).hexdigest()[:16]
    return Prepared(items, schemas, resolvers, snapshots, digest)


def user_message(schema: str, block: str, evidence: str, question: str) -> str:
    parts = [
        SCHEMA_PART.format(schema=schema),
        block,
        EVIDENCE_PART.format(evidence=evidence) if evidence else "",
        QUESTION_PART.format(question=question),
    ]
    return "\n\n".join(part for part in parts if part)


def plan(settings: Settings, prepared: Prepared) -> list[Cell]:
    """One cell per question and arm. Equal requests share one key."""
    model = get_model(settings.model)
    adapter = ADAPTERS[model.provider]
    cells = []
    for item in prepared.items:
        q = item.question
        for arm in settings.arms:
            block = item.block if arm == "whichvalue" else ""
            # Resample the baseline exactly where the whichvalue prompt differs from it.
            repeat = int(arm == "baseline_repeat" and bool(item.block))
            evidence = q.evidence if settings.use_evidence else ""
            user = user_message(prepared.schemas[q.db_id], block, evidence, q.question)
            body = adapter.body(model, SYSTEM, user)
            text = json.dumps([body, repeat], sort_keys=True)
            key = hashlib.sha256(text.encode()).hexdigest()[:32]
            cells.append(Cell(item, arm, block, Request(key, body, len(SYSTEM) + len(user))))
    return cells


def dry_run(settings: Settings) -> None:
    """Print counts, tokens and cost. No model is called."""
    model = get_model(settings.model)
    prepared = prepare(settings)
    cells = plan(settings, prepared)
    distinct = {cell.request.key: cell.request for cell in cells}
    every = sum(cell.request.characters for cell in cells) / CHARS_PER_TOKEN
    sent = sum(request.characters for request in distinct.values()) / CHARS_PER_TOKEN
    cost = model.cost(sent, OUTPUT_TOKENS_ASSUMED * len(distinct))
    questions = [item.question for item in prepared.items]

    print(f"questions: {len(questions)}")
    print(f"value questions: {sum(q.is_value for q in questions)}")
    print(f"hard questions: {sum(item.is_hard for item in prepared.items)}")
    print(f"questions with a block: {sum(bool(item.block) for item in prepared.items)}")
    print(f"evidence: {'on' if settings.use_evidence else 'none'}")
    print(f"model: {model.name}")
    print(f"arms: {', '.join(settings.arms)}")
    print(f"input tokens without reuse (estimated): {round(every)}")
    print(f"distinct requests: {len(distinct)} of {len(cells)}")
    print(f"input tokens sent (estimated): {round(sent)}")
    print(f"cost (estimated, {OUTPUT_TOKENS_ASSUMED} output tokens per reply): ${cost:.2f}")


def run_folder(settings: Settings, prepared: Prepared) -> Path:
    """Named by what defines the experiment. Arms, concurrency and the cap do not."""
    model = get_model(settings.model)
    context = [[[i.question.question_id, i.block] for i in prepared.items], prepared.schemas]
    experiment = {
        "provider": model.provider,
        "model": model.name,
        "decoding": ADAPTERS[model.provider].body(model, "", ""),
        "use_evidence": settings.use_evidence,
        "limit": settings.limit,
        "dataset": prepared.dataset_hash,
        "prompts": [SYSTEM, SCHEMA_PART, EVIDENCE_PART, QUESTION_PART],
        "index_snapshots": prepared.snapshots,
        "context": hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest(),
    }
    digest = hashlib.sha256(json.dumps(experiment, sort_keys=True).encode()).hexdigest()[:12]
    return settings.out / f"{model.name.replace('/', '_')}-{digest}"


def _read_rows(path: Path) -> list[dict]:
    """Read a JSON lines file, and cut off a last line that a kill left half written."""
    if not path.is_file():
        return []
    data = path.read_bytes()
    complete = data.rfind(b"\n") + 1
    if complete < len(data):
        os.truncate(path, complete)
    return [json.loads(line) for line in data[:complete].splitlines()]


def load_replies(path: Path) -> dict[str, Reply]:
    replies = {}
    for row in _read_rows(path):
        key, _ = row.pop("key"), row.pop("model")
        replies[key] = Reply(**row)
    return replies


async def _fetch(
    client: Client, requests: Sequence[Request], path: Path, replies: dict[str, Reply]
) -> None:
    """Send every request and append each reply as it arrives."""
    with path.open("a", encoding="utf-8") as file:

        async def one(request: Request) -> None:
            reply = await client.send(request.body, request.characters)
            row = {"key": request.key, "model": client.model.name, **asdict(reply)}
            file.write(json.dumps(row) + "\n")
            file.flush()
            replies[request.key] = reply
            if len(replies) % 100 == 0:
                print(f"replies: {len(replies)}, spent: ${client.spent:.2f}", flush=True)

        async with client:
            # After a Stop, requests already in flight still finish and are saved.
            results = await asyncio.gather(
                *(one(request) for request in requests), return_exceptions=True
            )
    errors = [result for result in results if isinstance(result, BaseException)]
    if errors:
        raise next((e for e in errors if not isinstance(e, Stop)), errors[0])


def _git_commit() -> str:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip()


def _git_dirty() -> bool | None:
    """Whether the package differs from `_git_commit`, or None when git cannot say."""
    try:
        done = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal", "."],
            cwd=Path(__file__).parents[1],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(done.stdout.strip())


def _write_config(
    folder: Path, settings: Settings, prepared: Prepared, limits: dict[str, str]
) -> None:
    path = folder / "config.json"
    if path.is_file():
        limits = json.loads(path.read_text(encoding="utf-8"))["limits_hit"] | limits
    model = get_model(settings.model)
    config = {
        "provider": model.provider,
        "model": asdict(model),
        "settings": ADAPTERS[model.provider].body(model, "", ""),
        "use_evidence": settings.use_evidence,
        "limit": settings.limit,
        "arms": list(settings.arms),
        "max_cost": settings.max_cost,
        "concurrency": settings.concurrency,
        "prompts": {
            "system": SYSTEM,
            "block_header": HEADER,
            "user": [SCHEMA_PART, "{block}", EVIDENCE_PART, QUESTION_PART],
        },
        "dataset_hash": prepared.dataset_hash,
        "index_snapshots": prepared.snapshots,
        "packages": {name: metadata.version(name) for name in PACKAGES}
        | {"sqlite": sqlite3.sqlite_version},
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "limits_hit": limits,
    }
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _literal_checks(sql: str, resolver: Resolver) -> list[dict]:
    try:
        return [asdict(check) for check in check_literals(sql, resolver)]
    except Exception:  # model SQL is untrusted, and this column never changes a score
        return []


def score(settings: Settings, prepared: Prepared, cells: list[Cell], replies: dict) -> list[dict]:
    """The rows of results.jsonl. Every cell needs a reply: a missing one is never a 0."""
    missing = len({cell.request.key for cell in cells} - replies.keys())
    if missing:
        raise Stop(f"{missing} replies are missing, so there is no report yet")

    sql = {}
    for cell in cells:
        sql[cell.item.question.question_id, cell.arm] = extract_sql(replies[cell.request.key].text)
    tasks = [
        EvalTask(
            item.question.question_id,
            database_path(settings.data, item.question.db_id),
            item.question.gold_sql,
            tuple((arm, sql[item.question.question_id, arm]) for arm in settings.arms),
        )
        for item in prepared.items
    ]
    scores: dict[int, dict[str, Score]] = dict(score_all(tasks))

    rows = []
    for cell in cells:
        q = cell.item.question
        result = scores[q.question_id][cell.arm]
        query = sql[q.question_id, cell.arm]
        rows.append(
            {
                "question_id": q.question_id,
                "db_id": q.db_id,
                "difficulty": q.difficulty,
                "tag": q.tag,
                "is_value": q.is_value,
                "is_hard": cell.item.is_hard,
                "held_out": cell.item.held_out,
                "arm": cell.arm,
                "request_key": cell.request.key,
                "block": cell.block,
                "sql": query,
                "ex": result.ex,
                "outcome": result.outcome,
                "error": result.error,
                "exec_seconds": result.seconds,
                "literal_checks": _literal_checks(query, prepared.resolvers[q.db_id]),
            }
        )
    return rows


def compares_outside_where(sql: str) -> bool:
    """Whether the query compares a stored-looking string somewhere other than a WHERE."""
    for lit in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Literal):
        if not lit.is_string or DATE_OR_NUMBER.match(lit.this) or lit.find_ancestor(exp.Where):
            continue
        node = lit.parent
        while isinstance(node, WRAPPERS):
            node = node.parent
        if isinstance(node, PREDICATES):
            return True
    return False


def _groups(items: list[Item], changed: set[int]) -> list[tuple[str, set[int]]]:
    def ids(keep) -> set[int]:
        return {i.question.question_id for i in items if keep(i)}

    named = [
        ("all", ids(lambda i: True)),
        ("value", ids(lambda i: i.question.is_value)),
        ("non-value", ids(lambda i: not i.question.is_value)),
    ]
    groups = [*named, ("hard", ids(lambda i: i.is_hard))]
    for level in ("simple", "moderate", "challenging"):
        groups.append((level, ids(lambda i, level=level: i.question.difficulty == level)))
    for db_id in sorted({i.question.db_id for i in items}):
        groups.append((db_id, ids(lambda i, db_id=db_id: i.question.db_id == db_id)))
    groups += [(f"changed prompt: {name}", members & changed) for name, members in named]
    return groups


def build_report(
    settings: Settings,
    prepared: Prepared,
    rows: list[dict],
    replies: dict[str, Reply],
    unanswered_cost: float = 0.0,
) -> dict:
    items = prepared.items
    ex: dict[str, dict[int, int]] = {arm: {} for arm in settings.arms}
    for row in rows:
        ex[row["arm"]][row["question_id"]] = row["ex"]
    changed = {i.question.question_id for i in items if i.block}
    held_out = {i.question.question_id for i in items if i.held_out}

    comparisons = []
    for arm in settings.arms:
        if arm == "baseline":
            continue
        for split, allowed in (("all questions", None), ("held out", held_out)):
            for name, members in _groups(items, changed):
                ids = sorted(members if allowed is None else members & allowed)
                if not ids:
                    continue
                a = [ex["baseline"][i] for i in ids]
                b = [ex[arm][i] for i in ids]
                comparisons.append(
                    {
                        "arm": arm,
                        "split": split,
                        "group": name,
                        **asdict(compare(a, b)),
                        "changed": len(changed & set(ids)),
                        "win_ids": [i for i, x, y in zip(ids, a, b, strict=True) if y > x],
                        "loss_ids": [i for i, x, y in zip(ids, a, b, strict=True) if x > y],
                    }
                )

    arms = {}
    for arm in settings.arms:
        mine = [row for row in rows if row["arm"] == arm]
        answers = [replies[row["request_key"]] for row in mine]
        arms[arm] = {
            "ex": 100 * sum(row["ex"] for row in mine) / len(mine),
            "outcomes": dict(sorted(Counter(row["outcome"] for row in mine).items())),
            "replies_without_text": sum(not reply.text for reply in answers),
        }

    model = get_model(settings.model)
    used = {row["request_key"] for row in rows}
    return {
        "model": model.name,
        "use_evidence": settings.use_evidence,
        "limit": settings.limit,
        "questions": len(items),
        "value_questions": sum(i.question.is_value for i in items),
        "held_out_questions": len(held_out),
        "cost_dollars": _cost(model, [replies[key] for key in used]),
        "unanswered_cost_dollars": unanswered_cost,
        "prompts_that_differ": {
            name: {"changed": len(members & changed), "of": len(members)}
            for name, members in _groups(items, changed)[:4]
        },
        "non_value_comparing_outside_where": sum(
            not i.question.is_value and compares_outside_where(i.question.gold_sql)
            for i in items
        ),
        "arms": arms,
        "comparisons": comparisons,
    }


def _cost(model: Model, replies: list[Reply]) -> float:
    return sum(model.cost(r.input_tokens, r.output_tokens) for r in replies)


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows]


def _unanswered_cost(path: Path) -> float:
    return sum(row["cost"] for row in _read_rows(path))


def render_markdown(report: dict) -> str:
    evidence = "with" if report["use_evidence"] else "without"
    differ = report["prompts_that_differ"]
    cost = f"Cost ${report['cost_dollars']:.4f}."
    if report["unanswered_cost_dollars"] > 0:
        cost += (
            f" Up to ${report['unanswered_cost_dollars']:.4f} more for requests that may be "
            "billed but gave no usable reply."
        )
    lines = [
        f"# BIRD dev, {report['model']}, {evidence} evidence",
        "",
        f"{report['questions']} questions, {report['value_questions']} value questions, "
        f"{report['held_out_questions']} held out. {cost}",
        "Neither arm can query the database. Published BIRD results use evidence, so only a "
        "run with evidence can be set beside them.",
        "",
        "## Prompts that differ between the arms",
        "",
        *_table(
            ["Group", "Changed", "Of"],
            [[name, d["changed"], d["of"]] for name, d in differ.items()],
        ),
        "",
        "Non-value questions that compare a string outside WHERE: "
        f"{report['non_value_comparing_outside_where']}.",
        "",
        "## Arms",
        "",
        *_table(
            ["Arm", "EX", "Replies without text", "Outcomes"],
            [
                [
                    arm,
                    f"{a['ex']:.2f}",
                    a["replies_without_text"],
                    ", ".join(f"{k} {v}" for k, v in a["outcomes"].items()),
                ]
                for arm, a in report["arms"].items()
            ],
        ),
    ]
    header = ["Group", "n", "baseline EX", "arm EX", "Delta", "95% CI", "Wins", "Losses", "p"]
    sections: dict[tuple[str, str], list[list[object]]] = {}
    for c in report["comparisons"]:
        name = c["group"]
        if name == "non-value":
            # Identical prompts dilute this group, so say how many could change at all.
            name += f" ({c['changed']} of {c['n']} changed)"
        sections.setdefault((c["arm"], c["split"]), []).append(
            [
                name,
                c["n"],
                f"{c['ex_a']:.2f}",
                f"{c['ex_b']:.2f}",
                f"{c['delta']:+.2f}",
                f"[{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]",
                c["wins"],
                c["losses"],
                f"{c['p_value']:.4f}",
            ]
        )
    for (arm, split), table in sections.items():
        lines += ["", f"## {arm} against baseline, {split}", "", *_table(header, table)]
    return "\n".join(lines) + "\n"


def run(
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    backoff: float | None = None,
) -> Path:
    """Run or continue the benchmark. Raise `Stop` when it has to be continued later."""
    model = get_model(settings.model)
    prepared = prepare(settings)
    cells = plan(settings, prepared)
    folder = run_folder(settings, prepared)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"run folder: {folder}", flush=True)

    path = folder / "responses.jsonl"
    unanswered = folder / "timeouts.jsonl"
    replies = load_replies(path)
    missing = list(
        {c.request.key: c.request for c in cells if c.request.key not in replies}.values()
    )
    print(f"requests to send: {len(missing)}", flush=True)
    limits: dict[str, str] = {}
    _write_config(folder, settings, prepared, limits)

    if missing:
        key_env = settings.key_env or ADAPTERS[model.provider].key_env
        key = os.environ.get(key_env)
        if not key:
            raise ValueError(f"set {key_env} to call {model.name}")
        # A stray newline or accent would end up in an encoding error that quotes the key.
        if not (key.isascii() and key.isprintable()) or " " in key:
            raise ValueError(f"{key_env} holds characters that an API key cannot have")
        earlier = _unanswered_cost(unanswered)

        def save_unanswered(cost: float) -> None:
            with unanswered.open("a", encoding="utf-8") as file:
                file.write(json.dumps({"cost": cost}) + "\n")

        # An older report does not cover the requests that are about to be sent.
        for name in ("results.jsonl", "report.json", "report.md"):
            (folder / name).unlink(missing_ok=True)
        client = Client(
            model,
            key,
            concurrency=settings.concurrency,
            max_cost=settings.max_cost,
            spent=_cost(model, list(replies.values())) + earlier,
            on_unanswered=save_unanswered,
            transport=transport,
            **({} if backoff is None else {"backoff": backoff}),
        )
        try:
            asyncio.run(_fetch(client, missing, path, replies))
        finally:
            _write_config(folder, settings, prepared, client.limits)

    rows = score(settings, prepared, cells, replies)
    (folder / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    report = build_report(settings, prepared, rows, replies, _unanswered_cost(unanswered))
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (folder / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return folder
