"""BIRD execution accuracy with bounded time and memory."""

import multiprocessing
import queue
import re
import resource
import sqlite3
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

FENCE = re.compile(r"```[ \t]*(\w*)[ \t]*\n?(.*?)(?:```|\Z)", re.S)
COMMENTS = re.compile(r"\A(?:\s*(?:--[^\n]*(?:\n|\Z)|/\*.*?\*/))+", re.S)
QUERY = re.compile(
    r"^[ \t]*(?:SELECT\b|WITH\s+(?:RECURSIVE\s+)?[\w\"`\[\]]+\s*(?:\([^)]*\)\s*)?AS\b)",
    re.I | re.M,
)
PROGRESS_STEPS = 1000  # SQLite instructions between two looks at the clock


@dataclass(frozen=True)
class Score:
    ex: int
    outcome: str  # match, mismatch, empty, error, timeout, no_sql or gold_timeout
    seconds: float
    error: str


@dataclass(frozen=True)
class EvalTask:
    question_id: int
    database: Path
    gold_sql: str
    predictions: tuple[tuple[str, str], ...]  # (arm, SQL)


def extract_sql(reply: str) -> str:
    """The query in a model reply, or an empty string."""
    blocks = FENCE.findall(reply)
    tagged = [body for tag, body in blocks if tag.lower() in ("sql", "sqlite")]
    text = (tagged or [body for _, body in blocks] or [reply])[-1]
    text = COMMENTS.sub("", text)
    start = QUERY.search(text)
    if start is None:
        return ""
    return re.split(r";\s*(?:\n|\Z)", text[start.start() :], maxsplit=1)[0].strip()


def _run(database: Path, sql: str, limit: float, gold: set | None) -> tuple[str, set, float, str]:
    """Run one query. Return (outcome, distinct rows, seconds, error).

    Without `gold`, keep every row and return "ok". With it, stream the rows, stop at the
    first one that is not in `gold`, and return "match", "mismatch" or "empty".
    """
    rows: set = set()
    timed_out = False
    started = time.monotonic()

    def expired() -> bool:
        nonlocal timed_out
        timed_out = timed_out or time.monotonic() - started > limit
        return timed_out

    outcome, error = "ok", ""
    try:
        uri = f"{database.resolve().as_uri()}?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.execute("PRAGMA temp_store = MEMORY")
            connection.set_progress_handler(expired, PROGRESS_STEPS)
            for row in connection.execute(sql):
                if expired() or (gold is not None and row not in gold):
                    outcome = "mismatch"
                    break
                rows.add(row)
            else:
                if gold is not None:
                    same = len(rows) == len(gold)
                    outcome = "match" if same else "mismatch" if rows else "empty"
    except MemoryError as exc:
        rows.clear()
        outcome, error = "error", f"MemoryError: {exc}"
    except (sqlite3.Error, sqlite3.Warning, ValueError) as exc:  # ValueError: unencodable SQL
        outcome, error = "error", f"{type(exc).__name__}: {exc}"
    seconds = time.monotonic() - started
    # A MemoryError keeps its name, however long it took: the worker is replaced on that name.
    if expired() and not error.startswith("MemoryError"):
        outcome, error = "timeout", ""
    return outcome, rows, seconds, error


def score_question(task: EvalTask, timeout: float = 30.0) -> dict[str, Score]:
    """Score every arm of one question. One limit covers the gold and the predicted query."""
    outcome, gold, gold_seconds, error = _run(task.database, task.gold_sql, timeout, None)
    if outcome != "ok":
        outcome = "gold_timeout" if outcome == "timeout" else "error"
        return {arm: Score(0, outcome, 0.0, error) for arm, _ in task.predictions}

    scores = {}
    for arm, sql in task.predictions:
        if not sql:
            scores[arm] = Score(0, "no_sql", 0.0, "")
            continue
        outcome, _, seconds, error = _run(task.database, sql, timeout - gold_seconds, gold)
        scores[arm] = Score(int(outcome == "match"), outcome, seconds, error)
    return scores


def _limit_memory(memory_mib: int) -> None:
    hard = resource.getrlimit(resource.RLIMIT_DATA)[1]
    resource.setrlimit(resource.RLIMIT_DATA, (memory_mib * 2**20, hard))


class _Worker:
    """One process in its own pool, so that a death or a restart touches one task only."""

    def __init__(self, memory_mib: int) -> None:
        self._memory_mib = memory_mib
        self._pool: ProcessPoolExecutor | None = None

    def score(self, task: EvalTask) -> dict[str, Score]:
        if self._pool is None:
            # spawn: a forked child would count the parent's memory against its own limit.
            self._pool = ProcessPoolExecutor(
                1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_limit_memory,
                initargs=(self._memory_mib,),
            )
        try:
            scores = self._pool.submit(score_question, task).result()
        except BrokenProcessPool:
            self.close()
            raise
        if any(score.error.startswith("MemoryError") for score in scores.values()):
            self.close()
        return scores

    def score_or_isolate(self, task: EvalTask) -> dict[str, Score]:
        """If the process dies, retry once with each arm alone to find the one that kills it."""
        try:
            return self.score(task)
        except BrokenProcessPool:
            scores = {}
            for arm, sql in task.predictions:
                try:
                    scores |= self.score(replace(task, predictions=((arm, sql),)))
                except BrokenProcessPool:
                    scores[arm] = Score(0, "error", 0.0, "the worker process died")
            return scores

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None


def score_all(
    tasks: Iterable[EvalTask], *, workers: int = 2, memory_mib: int = 1024
) -> Iterator[tuple[int, dict[str, Score]]]:
    """Yield (question_id, scores by arm) in the order that the questions finish."""
    pool = [_Worker(memory_mib) for _ in range(workers)]
    idle: queue.SimpleQueue[_Worker] = queue.SimpleQueue()
    for worker in pool:
        idle.put(worker)

    def score(task: EvalTask) -> tuple[int, dict[str, Score]]:
        worker = idle.get()
        try:
            return task.question_id, worker.score_or_isolate(task)
        finally:
            idle.put(worker)

    remaining = iter(tasks)
    try:
        with ThreadPoolExecutor(workers) as threads:
            running = {threads.submit(score, task) for task in islice(remaining, workers)}
            while running:
                done, running = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    yield future.result()
                    running |= {threads.submit(score, task) for task in islice(remaining, 1)}
    finally:
        for worker in pool:
            worker.close()
