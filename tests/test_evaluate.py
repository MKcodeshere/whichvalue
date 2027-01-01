import hashlib
import multiprocessing
import os
import signal
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from whichvalue.bench.dataset import database_path, load_questions
from whichvalue.bench.evaluate import EvalTask, extract_sql, score_all, score_question

GOLD = "SELECT name, tier FROM t WHERE tier > 0"
SLOW = "WITH RECURSIVE x(a) AS (SELECT 1 UNION ALL SELECT a + 1 FROM x) SELECT {} FROM x"


def count_to(n: int) -> str:
    return SLOW.replace("FROM x) ", f"FROM x LIMIT {n}) ").format("count(*)")


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "t.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript(
        "CREATE TABLE t (name TEXT, tier INT); INSERT INTO t VALUES ('a', 1), ('b', 2), ('c', 0);"
    )
    connection.close()
    return path


def score(database: Path, sql: str, gold: str = GOLD, timeout: float = 30.0):
    return score_question(EvalTask(1, database, gold, (("arm", sql),)), timeout)["arm"]


@pytest.mark.parametrize(
    ("sql", "ex", "outcome"),
    [
        (GOLD, 1, "match"),
        ("SELECT name, tier FROM t WHERE tier > 0 ORDER BY tier DESC", 1, "match"),
        (f"{GOLD} UNION ALL {GOLD}", 1, "match"),
        ("SELECT name, tier FROM t WHERE tier > 1", 0, "mismatch"),  # missing row
        ("SELECT name, tier FROM t", 0, "mismatch"),  # extra row
        ("SELECT tier, name FROM t WHERE tier > 0", 0, "mismatch"),  # swapped columns
        ("SELECT name, tier FROM t WHERE name = 'z'", 0, "empty"),  # wrong value
        ("SELECT nothing FROM t", 0, "error"),
        ("SELECT (", 0, "error"),
        ("SELECT 1; SELECT 2", 0, "error"),
        ("", 0, "no_sql"),
    ],
)
def test_ex(db, sql, ex, outcome):
    result = score(db, sql)
    assert (result.ex, result.outcome) == (ex, outcome)
    assert bool(result.error) == (outcome == "error")


def test_empty_result_matches_empty_gold(db):
    assert score(db, "SELECT 1 WHERE 0", gold="SELECT 2 WHERE 0").outcome == "match"


def test_gold_failures(db):
    assert score(db, "SELECT 1", gold="SELECT nothing").outcome == "error"
    slow = score(db, "SELECT 1", gold=SLOW.format("count(*)"), timeout=0.2)
    assert (slow.ex, slow.outcome) == (0, "gold_timeout")


def test_endless_query_stops_at_the_first_wrong_row(db):
    started = time.monotonic()
    result = score(db, SLOW.format("a"), gold="SELECT 1")
    assert (result.ex, result.outcome) == (0, "mismatch")
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("select", ["1", "count(*)"])  # endless rows, and no row at all
def test_timeout(db, select):
    result = score(db, SLOW.format(select), gold="SELECT 1", timeout=1)
    assert (result.ex, result.outcome, result.error) == (0, "timeout", "")
    assert 0.9 < result.seconds < 5  # the limit minus the gold time


def test_write_is_refused(db):
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    result = score(db, "WITH x AS (SELECT 1) DELETE FROM t")
    assert (result.ex, result.outcome) == (0, "error")
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


@pytest.mark.parametrize(
    ("reply", "sql"),
    [
        ("```sql\nSELECT 1;\n```", "SELECT 1"),
        ("```sql\nSELECT 1", "SELECT 1"),
        ("SELECT 1", "SELECT 1"),
        ("```sql\nSELECT 1\n```\n```text\nSELECT 2\n```", "SELECT 1"),
        ("```sql\nSELECT 1\n```\n```sql\nSELECT 2\n```", "SELECT 2"),
        ("-- Query with filter\nSELECT 1", "SELECT 1"),
        ("Here is the query with care:\nSELECT 1", "SELECT 1"),
        ("I cannot select anything.", ""),
    ],
)
def test_extract_sql(reply, sql):
    assert extract_sql(reply) == sql


def test_score_all_returns_every_question(db):
    tasks = [EvalTask(i, db, GOLD, (("a", GOLD), ("b", "SELECT 1"))) for i in range(5)]
    results = dict(score_all(iter(tasks)))
    assert sorted(results) == list(range(5))
    assert all((r["a"].ex, r["b"].ex) == (1, 0) for r in results.values())


def kill_workers(stop: threading.Event, once: bool) -> None:
    while not stop.is_set():
        for child in multiprocessing.active_children():
            time.sleep(0.3)  # let the task start
            if child.is_alive():
                os.kill(child.pid, signal.SIGKILL)
                if once:
                    return
        time.sleep(0.02)


def run_while_killing(tasks: list[EvalTask], once: bool) -> dict:
    stop = threading.Event()
    killer = threading.Thread(target=kill_workers, args=(stop, once))
    killer.start()
    try:
        return dict(score_all(tasks, workers=1))
    finally:
        stop.set()
        killer.join()


def test_a_worker_killed_once_does_not_stop_the_run(db):
    slow = count_to(3_000_000)
    tasks = [EvalTask(i, db, "SELECT 3000000", (("a", slow), ("b", slow))) for i in range(2)]
    results = run_while_killing(tasks, once=True)
    assert [results[i][arm].ex for i in range(2) for arm in "ab"] == [1, 1, 1, 1]


def test_an_arm_that_always_kills_the_worker_scores_zero(db):
    task = EvalTask(1, db, "SELECT 1", (("a", SLOW.format("count(*)")),))
    result = run_while_killing([task], once=False)[1]["a"]
    assert (result.ex, result.outcome) == (0, "error")
    assert "died" in result.error


def test_memory_limit_then_the_next_task_still_scores(bird_dir):
    cards = database_path(bird_dir, "card_games")
    huge = "SELECT a.*, b.* FROM cards a, cards b ORDER BY a.name || b.uuid"
    tasks = [
        EvalTask(1, cards, "SELECT 1", (("huge", huge), ("fine", "SELECT 1"))),
        EvalTask(2, cards, "SELECT 1", (("fine", "SELECT 1"),)),
    ]
    results = dict(score_all(tasks, workers=1))
    assert results[1]["huge"].outcome == "error"
    assert results[1]["huge"].error.startswith("MemoryError")
    assert results[1]["fine"].ex == 1
    assert results[2]["fine"].ex == 1
    assert_no_side_files(bird_dir)


def assert_no_side_files(bird_dir: Path) -> None:
    assert [*bird_dir.rglob("*.sqlite-wal"), *bird_dir.rglob("*.sqlite-shm")] == []


@pytest.mark.skipif(not os.environ.get("WHICHVALUE_SLOW"), reason="set WHICHVALUE_SLOW=1")
def test_every_gold_query_scores_against_itself(bird_dir):
    tasks = [
        EvalTask(
            q.question_id,
            database_path(bird_dir, q.db_id),
            q.gold_sql,
            (("gold", q.gold_sql),),
        )
        for q in load_questions(bird_dir)
    ]
    results = dict(score_all(tasks))
    assert len(results) == 1534
    assert sorted(i for i, r in results.items() if r["gold"].ex != 1) == [518, 701]
    assert_no_side_files(bird_dir)
