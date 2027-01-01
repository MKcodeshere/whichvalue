"""The whole pipeline on the 11 BIRD dev databases, with no model calls."""

import re
from functools import cache
from pathlib import Path

import pytest

from whichvalue.bench.__main__ import main
from whichvalue.bench.client import Reply
from whichvalue.bench.runner import Prepared, Settings, build_report, plan, prepare
from whichvalue.prompt import check_literals


@pytest.fixture(scope="module")
def out(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("bird_bench")


@cache
def _prepare(data: Path, out: Path) -> Prepared:
    return prepare(Settings(data=data, out=out))


@pytest.fixture
def bird(bird_dir: Path, out: Path) -> Prepared:
    return _prepare(bird_dir, out)


def test_dry_run(bird_dir: Path, out: Path, capsys) -> None:
    assert main(["--dry-run", "--data", str(bird_dir), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "questions: 1534\n" in printed
    assert "value questions: 994\n" in printed
    assert "evidence: none\n" in printed
    tokens = re.search(r"input tokens without reuse \(estimated\): (\d+)", printed)
    assert 5_700_000 <= int(tokens[1]) <= 7_200_000


def test_link_recall_and_block_length(bird: Prepared) -> None:
    grounded = found = lines = 0
    for item in bird.items:
        resolver = bird.resolvers[item.question.db_id]
        # A gold literal counts only with the column that stores it.
        gold = {
            (check.column, check.value)
            for check in check_literals(item.question.gold_sql, resolver)
            if check.verdict == "ok"
        }
        links = resolver.link(item.question.question)
        grounded += len(gold)
        found += len(gold & {(column, link.value) for link in links for column in link.columns})
        lines += len(item.block.splitlines()[1:])  # without the header
    assert found / grounded >= 0.77, f"recall {found} of {grounded}"
    assert lines / len(bird.items) <= 1.1


def test_questions_with_a_block(bird: Prepared) -> None:
    assert abs(sum(bool(i.block) for i in bird.items) - 963) <= 3


def test_most_non_value_blocks_are_empty(bird: Prepared) -> None:
    assert sum(not i.block and not i.question.is_value for i in bird.items) >= 400


def test_hard_and_held_out_counts(bird: Prepared) -> None:
    assert abs(sum(i.is_hard for i in bird.items) - 493) <= 3
    assert sum(i.held_out for i in bird.items) == 1419


def test_report_has_changed_prompt_and_held_out_rows(bird: Prepared, bird_dir: Path, out) -> None:
    settings = Settings(data=bird_dir, out=out)
    cells = plan(settings, bird)
    replies = {c.request.key: Reply("", "STOP", 0, 0, 0.0) for c in cells}
    rows = [
        {
            "question_id": c.item.question.question_id,
            "arm": c.arm,
            "ex": 0,
            "outcome": "no_sql",
            "request_key": c.request.key,
        }
        for c in cells
    ]
    report = build_report(settings, bird, rows, replies)

    sizes = {(c["split"], c["group"]): c["n"] for c in report["comparisons"]}
    assert report["held_out_questions"] == 1419
    assert sizes["held out", "all"] == 1419
    assert sizes["held out", "value"] == 921
    assert sizes["held out", "non-value"] == 498
    assert sizes["all questions", "changed prompt: all"] == sum(bool(i.block) for i in bird.items)
    assert ("held out", "changed prompt: non-value") in sizes
    assert report["non_value_comparing_outside_where"] == 48


def test_gold_sql_literal_checks(bird: Prepared) -> None:
    suspects = [
        item.question.question_id
        for item in bird.items
        for check in check_literals(item.question.gold_sql, bird.resolvers[item.question.db_id])
        if check.verdict == "suspect"
    ]
    assert len(suspects) <= 6
    assert {271, 640, 1323} <= set(suspects)


def test_dataset_folder_is_left_clean(bird: Prepared, bird_dir: Path) -> None:
    assert not list(bird_dir.rglob("*.sqlite-wal"))
    assert not list(bird_dir.rglob("*.sqlite-shm"))
