import json
import sqlite3
import subprocess
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from whichvalue.bench import runner
from whichvalue.bench.__main__ import main
from whichvalue.bench.client import Reply
from whichvalue.bench.dataset import Question, question_tag
from whichvalue.bench.runner import (
    Item,
    Prepared,
    Settings,
    build_report,
    plan,
    prepare,
    render_markdown,
    run_folder,
    score,
)
from whichvalue.prompt import HEADER

WITH_BLOCK = "Which plan is called Basic?"
WITHOUT_BLOCK = "How many vendors are there?"
QUESTIONS = [
    (1, WITH_BLOCK, "SELECT name FROM plans WHERE name = 'Basic'"),
    (2, WITHOUT_BLOCK, "SELECT COUNT(*) FROM vendors"),
]


@pytest.fixture
def root(tmp_path: Path, shop_db: Path) -> Path:
    root = tmp_path / "data"
    folder = root / "dev_databases" / "shop"
    folder.mkdir(parents=True)
    (folder / "shop.sqlite").write_bytes(shop_db.read_bytes())
    rows = [
        {
            "question_id": qid,
            "db_id": "shop",
            "question": question,
            "evidence": "a hint",
            "SQL": sql,
            "difficulty": "simple",
        }
        for qid, question, sql in QUESTIONS
    ]
    (root / "dev.json").write_text(json.dumps(rows))
    return root


@pytest.fixture(autouse=True)
def key(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-123")


class Fake:
    """A Gemini endpoint. `respond` may return a response to use in place of the answer."""

    def __init__(self, respond=lambda number, user: None) -> None:
        self.users: list[str] = []
        self._respond = respond
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        gemini = "contents" in body
        user = (
            body["contents"][0]["parts"][0]["text"] if gemini else body["messages"][1]["content"]
        )
        self.users.append(user)
        response = self._respond(len(self.users), user)
        if response is not None:
            return response
        sql = next(sql for _, question, sql in QUESTIONS if question in user)
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": f"```sql\n{sql}\n```"}]}}]},
        )


def bench(root: Path, fake: Fake, *flags: str) -> int:
    out = root.parent / "out"
    argv = ["--data", str(root), "--out", str(out), "--allow-other-data", *flags]
    return main(argv, transport=fake.transport)


def run_dir(root: Path) -> Path:
    (folder,) = [p for p in (root.parent / "out").iterdir() if p.name != "index"]
    return folder


def rows(root: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir(root) / "results.jsonl").read_text().splitlines()]


def test_arms_share_a_request_only_while_the_block_is_empty(root: Path, tmp_path: Path) -> None:
    settings = Settings(
        data=root,
        out=tmp_path / "out",
        arms=("baseline", "whichvalue", "baseline_repeat"),
        allow_other_data=True,
    )
    prepared = prepare(settings)
    cells = {(c.item.question.question_id, c.arm): c for c in plan(settings, prepared)}

    def keys(qid: int) -> set[str]:
        return {cells[qid, arm].request.key for arm in settings.arms}

    assert len(keys(2)) == 1
    assert len(keys(1)) == 3

    def user(arm: str) -> str:
        return cells[1, arm].request.body["contents"][0]["parts"][0]["text"]

    block = cells[1, "whichvalue"].block
    assert "'Basic'" in block
    assert user("whichvalue").replace(block + "\n\n", "") == user("baseline")
    assert user("baseline_repeat") == user("baseline")
    assert "a hint" not in user("baseline")


def test_evidence_goes_into_both_arms_only_when_asked(root: Path) -> None:
    fake = Fake()
    assert bench(root, fake, "--use-evidence") == 0
    assert len(fake.users) == 3
    assert all("External knowledge: a hint" in user for user in fake.users)


def test_a_run_gains_an_arm_and_sends_only_the_new_requests(root: Path) -> None:
    fake = Fake()
    assert bench(root, fake) == 0
    assert len(fake.users) == 3
    folder = run_dir(root)

    again = Fake()
    flags = ["--arms", "baseline,whichvalue,baseline_repeat"]
    assert bench(root, again, *flags, "--max-cost", "5", "--concurrency", "2") == 0
    assert len(again.users) == 1
    assert run_dir(root) == folder
    assert [(r["question_id"], r["arm"], r["ex"]) for r in rows(root)] == [
        (qid, arm, 1) for qid in (1, 2) for arm in ("baseline", "whichvalue", "baseline_repeat")
    ]
    report = json.loads((folder / "report.json").read_text())
    assert {c["arm"] for c in report["comparisons"]} == {"whichvalue", "baseline_repeat"}
    assert report["prompts_that_differ"]["all"] == {"changed": 1, "of": 2}
    assert "## whichvalue against baseline, all questions" in (folder / "report.md").read_text()
    config = json.loads((folder / "config.json").read_text())
    assert config["provider"] == "gemini"
    assert config["index_snapshots"]["shop"]


def test_result_rows_hold_no_question_text_or_gold_sql(root: Path) -> None:
    assert bench(root, Fake()) == 0
    text = (run_dir(root) / "results.jsonl").read_text()
    assert WITH_BLOCK not in text
    assert set(rows(root)[0]) == {
        "question_id", "db_id", "difficulty", "tag", "is_value", "is_hard", "held_out", "arm",
        "request_key", "block", "sql", "ex", "outcome", "error", "exec_seconds", "literal_checks",
    }  # fmt: skip
    assert rows(root)[0]["literal_checks"][0]["verdict"] == "ok"


def test_a_reply_without_candidates_scores_0_and_is_not_sent_again(root: Path) -> None:
    fake = Fake(lambda number, user: httpx.Response(200, json={}))
    assert bench(root, fake) == 0
    assert {(r["ex"], r["outcome"]) for r in rows(root)} == {(0, "no_sql")}
    report = json.loads((run_dir(root) / "report.json").read_text())
    assert report["arms"]["baseline"]["replies_without_text"] == 2

    again = Fake()
    assert bench(root, again) == 0
    assert again.users == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(402, json={"error": {"status": "RESOURCE_EXHAUSTED"}}),
        httpx.Response(429, headers={"retry-after": "900"}, json={}),
        httpx.Response(
            429,
            json={"error": {"details": [{"violations": [{"quotaId": "AllPerDayFree"}]}]}},
        ),
    ],
)
def test_a_stop_exits_3_and_the_next_run_sends_the_rest(root: Path, response, capsys) -> None:
    fake = Fake(lambda number, user: response if number == 2 else None)
    assert bench(root, fake, "--concurrency", "1") == 3
    assert len(fake.users) == 2
    assert "Then continue with: uv run python -m whichvalue.bench --data" in capsys.readouterr().err
    assert not (run_dir(root) / "report.json").exists()

    again = Fake()
    assert bench(root, again) == 0
    assert len(again.users) == 2
    assert (run_dir(root) / "report.json").exists()


def test_a_half_written_line_is_ignored_and_sent_again(root: Path) -> None:
    assert bench(root, Fake()) == 0
    path = run_dir(root) / "responses.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-1]) + lines[-1][:20])

    again = Fake()
    assert bench(root, again) == 0
    assert len(again.users) == 1
    assert all(json.loads(line) for line in path.read_text().splitlines())
    assert len(path.read_text().splitlines()) == 3


def test_the_cap_counts_what_the_run_folder_already_cost(root: Path) -> None:
    def costly(number: int, user: str) -> httpx.Response:
        return httpx.Response(200, json={"usageMetadata": {"candidatesTokenCount": 2000}})

    flags = ["--model", "gemini-3.5-flash-lite", "--concurrency", "1"]
    first = Fake(costly)
    assert bench(root, first, *flags, "--max-cost", "0.011") == 3
    assert len(first.users) == 2  # $0.005 each, and $0.0052 reserved for the next

    again = Fake(costly)
    assert bench(root, again, *flags, "--max-cost", "0.011") == 3
    assert again.users == []


def test_a_missing_reply_blocks_the_report(root: Path, tmp_path: Path) -> None:
    settings = Settings(data=root, out=tmp_path / "out", allow_other_data=True)
    prepared = prepare(settings)
    with pytest.raises(Exception, match="3 replies are missing"):
        score(settings, prepared, plan(settings, prepared), {})


def test_the_gemini_key_is_never_replaced_by_another(root: Path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("GOOGLE_API_KEY", "other-key")
    fake = Fake()
    assert bench(root, fake) == 2
    assert fake.users == []
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_no_secret_reaches_a_file_or_the_output(root: Path, capsys) -> None:
    secret = "fake-key-123 org_fake_987"
    response = httpx.Response(
        403, json={"error": {"status": "PERMISSION_DENIED", "message": secret}}
    )
    assert bench(root, Fake(lambda number, user: response if number == 2 else None)) == 3
    output = capsys.readouterr()
    written = b"".join(p.read_bytes() for p in (root.parent / "out").rglob("*") if p.is_file())
    for word in ("fake-key-123", "org_fake_987"):
        assert word not in output.out + output.err
        assert word.encode() not in written


def test_dry_run_calls_nothing_and_writes_no_run_folder(root: Path, capsys) -> None:
    fake = Fake()
    assert bench(root, fake, "--dry-run") == 0
    assert fake.users == []
    output = capsys.readouterr().out
    assert "distinct requests: 3 of 4" in output
    assert "model: gemini-3.5-flash-lite" in output
    assert [p.name for p in (root.parent / "out").iterdir()] == ["index"]


@pytest.mark.parametrize(
    "flags",
    [["--arms", "whichvalue"], ["--model", "nope"], ["--limit", "3"], ["--concurrency", "0"]],
)
def test_bad_flags_exit_2(root: Path, flags) -> None:
    assert bench(root, Fake(), *flags) == 2


def test_a_wal_database_gets_no_side_files(root: Path) -> None:
    database = root / "dev_databases" / "shop" / "shop.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode = WAL")
    connection.close()
    assert bench(root, Fake()) == 0
    assert [p.name for p in database.parent.iterdir()] == ["shop.sqlite"]


def test_a_resumed_run_counts_the_cost_of_a_timeout(root: Path) -> None:
    def time_out(number: int, user: str) -> None:
        raise httpx.ReadTimeout("timed out")

    flags = ["--model", "gemini-3.5-flash-lite", "--concurrency", "1", "--max-cost", "0.006"]
    first = Fake(time_out)
    assert bench(root, first, *flags) == 3
    assert len(first.users) == 1

    again = Fake()
    assert bench(root, again, *flags) == 3
    assert again.users == []


@pytest.mark.parametrize("how", ["flag", "variable"])
def test_the_key_variable_can_be_named(root: Path, monkeypatch, how, capsys) -> None:
    monkeypatch.setenv("MY_GEMINI_KEY", "second-key-456")
    sent = []

    def record(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["x-goog-api-key"])
        return httpx.Response(200, json={})

    flags = []
    if how == "flag":
        monkeypatch.setenv("WHICHVALUE_GEMINI_KEY_ENV", "UNSET_KEY")  # the flag wins
        flags = ["--key-env", "MY_GEMINI_KEY"]
    else:
        monkeypatch.setenv("WHICHVALUE_GEMINI_KEY_ENV", "MY_GEMINI_KEY")
    fake = Fake()
    fake.transport = httpx.MockTransport(record)
    assert bench(root, fake, *flags) == 0

    assert set(sent) == {"second-key-456"}
    output = capsys.readouterr()
    written = b"".join(p.read_bytes() for p in (root.parent / "out").rglob("*") if p.is_file())
    assert "second-key-456" not in output.out + output.err
    assert b"second-key-456" not in written


def test_switching_keys_continues_the_same_run(root: Path, monkeypatch) -> None:
    refused = httpx.Response(402, json={})
    assert bench(root, Fake(lambda n, user: refused if n == 2 else None), "--concurrency", "1") == 3
    folder = run_dir(root)

    monkeypatch.setenv("MY_GEMINI_KEY", "second-key-456")
    again = Fake()
    assert bench(root, again, "--key-env", "MY_GEMINI_KEY") == 0
    assert len(again.users) == 2
    assert run_dir(root) == folder


def test_a_missing_named_key_is_not_replaced(root: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "other-key")
    fake = Fake()  # GEMINI_API_KEY is set by the autouse fixture
    assert bench(root, fake, "--key-env", "MY_GEMINI_KEY") == 2
    assert fake.users == []
    assert "set MY_GEMINI_KEY to call" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["AIzaSyFakeKey123", "A KEY", ""])
def test_a_key_in_place_of_a_name_is_not_printed(root: Path, name, capsys) -> None:
    assert bench(root, Fake(), "--key-env", name) == 2
    output = capsys.readouterr()
    assert "upper case" in output.err
    if name:
        assert name not in output.out + output.err


@pytest.mark.parametrize("value", ["fake-key-123\n", "fake-key-123 ", "fake key-123", "   "])
def test_an_unusable_key_is_not_quoted(root: Path, monkeypatch, capsys, value) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", value)
    fake = Fake()
    assert bench(root, fake) == 2
    assert fake.users == []
    error = capsys.readouterr().err
    assert "characters that an API key cannot have" in error
    assert "fake" not in error


def test_the_non_value_row_says_how_many_of_its_own_prompts_changed(tmp_path: Path) -> None:
    def item(qid: int, sql: str, block: str, held_out: bool) -> Item:
        question = Question(qid, "shop", "q", "", sql, "simple", question_tag(sql))
        return Item(question, block, False, held_out)

    value = "SELECT 1 FROM plans WHERE name = 'Basic'"
    other = "SELECT COUNT(*) FROM vendors"
    items = [
        item(1, value, "block", True),
        item(2, other, "block", False),
        item(3, other, "block", True),
        item(4, other, "", True),
    ]
    settings = Settings(data=tmp_path)
    rows_ = [
        {
            "question_id": i.question.question_id,
            "arm": arm,
            "ex": 1,
            "outcome": "ok",
            "request_key": "k",
        }
        for i in items
        for arm in settings.arms
    ]
    prepared = Prepared(items, {}, {}, {}, "hash")
    report = build_report(settings, prepared, rows_, {"k": Reply("x", "STOP", 0, 0, 0.0)})
    markdown = render_markdown(report)

    overall, held_out = markdown.split("## whichvalue against baseline, held out")
    assert "| non-value (2 of 3 changed) | 3 |" in overall
    assert "| non-value (1 of 2 changed) | 2 |" in held_out
    assert "| changed prompt: non-value | 2 |" in overall
    assert "| changed prompt: non-value | 1 |" in held_out


def test_without_a_data_folder_the_error_names_both_ways_to_give_one(monkeypatch, capsys) -> None:
    monkeypatch.delenv("WHICHVALUE_BIRD", raising=False)
    assert main(["--dry-run"]) == 2
    error = capsys.readouterr().err
    for word in ("--data", "WHICHVALUE_BIRD", "dev_20240627"):
        assert word in error


def test_other_data_is_refused_with_the_release_that_is_needed(root: Path, capsys) -> None:
    assert main(["--data", str(root), "--out", str(root.parent / "out")]) == 2
    error = capsys.readouterr().err
    assert "dev_20240627" in error
    assert "--allow-other-data" in error


def _stop_message(root: Path, capsys, *flags: str, status: httpx.Response | None = None) -> str:
    fake = Fake(lambda number, user: status)
    assert bench(root, fake, "--concurrency", "1", *flags) == 3
    return capsys.readouterr().err


def test_a_cap_stop_says_to_raise_the_cap_before_the_command(root: Path, capsys) -> None:
    error = _stop_message(root, capsys, "--model", "gemini-3.5-flash-lite", "--max-cost", "0.001")
    assert error.index("raise --max-cost") < error.index("uv run python -m whichvalue.bench")
    assert "unchanged, it stops at the cap again" in error
    assert "--key-env" not in error


@pytest.mark.parametrize(
    "response, advice",
    [
        (httpx.Response(402, json={}), "add credits or use another key"),
        (
            httpx.Response(429, headers={"retry-after": "900"}, json={}),
            "wait for the daily reset or use another key",
        ),
    ],
)
@pytest.mark.parametrize("model", ["gemini-3.5-flash-lite", "qwen/qwen3.8-27b"])
def test_a_provider_stop_says_what_to_change(
    root: Path, monkeypatch, capsys, response, advice, model
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "fake-key-123")
    error = _stop_message(root, capsys, "--model", model, status=response)
    assert error.index(advice) < error.index("uv run python -m whichvalue.bench")
    assert ("--key-env" in error) == model.startswith("gemini")
    assert "--max-cost" not in error.split("Then continue with")[0]


@pytest.mark.parametrize(
    "name, changed",
    [
        ("format_links", lambda links: "a new rule" if links else ""),
        ("schema_text", lambda root, db_id: "a new schema text"),
    ],
)
def test_a_changed_context_gets_a_new_folder(
    root: Path, tmp_path: Path, monkeypatch, name, changed
) -> None:
    settings = Settings(data=root, out=tmp_path / "out", allow_other_data=True)
    folder = run_folder(settings, prepare(settings))
    assert run_folder(settings, prepare(settings)) == folder
    same = replace(
        settings,
        arms=("baseline",),
        concurrency=1,
        max_cost=1.0,
        key_env="MY_GEMINI_KEY",
    )
    assert run_folder(same, prepare(same)) == folder

    monkeypatch.setattr(runner, name, changed)
    assert run_folder(settings, prepare(settings)) != folder


def test_the_cap_counts_the_replies_of_a_dropped_arm(root: Path) -> None:
    def costly(number: int, user: str) -> httpx.Response:
        return httpx.Response(200, json={"usageMetadata": {"candidatesTokenCount": 2000}})

    flags = ["--model", "gemini-3.5-flash-lite", "--concurrency", "1"]
    first = Fake(costly)
    assert bench(root, first, *flags, "--arms", "baseline,baseline_repeat") == 0
    assert len(first.users) == 3  # $0.005 each, one of them for the repeat alone

    # Room for one more request only if the repeat's $0.005 were forgotten.
    again = Fake(costly)
    assert bench(root, again, *flags, "--max-cost", "0.018") == 3
    assert again.users == []


def test_the_config_says_whether_the_package_was_edited(
    root: Path, tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    package = repo / "src" / "whichvalue"
    (package / "bench").mkdir(parents=True)
    (package / "bench" / "runner.py").write_text("")
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", *identity, *command], cwd=repo, check=True)
    monkeypatch.setattr(runner, "__file__", str(package / "bench" / "runner.py"))

    def config() -> dict:
        assert bench(root, Fake()) == 0
        return json.loads((run_dir(root) / "config.json").read_text())

    (repo / "notes.txt").write_text("outside the package")
    assert config()["git_dirty"] is False
    assert config()["prompts"]["block_header"] == HEADER
    (package / "new.py").write_text("")
    assert config()["git_dirty"] is True
    monkeypatch.setenv("PATH", "")
    assert config()["git_dirty"] is None


def test_the_report_shows_the_charges_without_a_reply(root: Path) -> None:
    def time_out_once(number: int, user: str) -> None:
        if number == 1:
            raise httpx.ReadTimeout("timed out")

    flags = ["--model", "gemini-3.5-flash-lite", "--concurrency", "1"]

    def check() -> None:
        folder = run_dir(root)
        lines = (folder / "timeouts.jsonl").read_text().splitlines()
        (charge,) = [json.loads(line)["cost"] for line in lines]
        report = json.loads((folder / "report.json").read_text())
        assert charge > 0
        assert report["unanswered_cost_dollars"] == charge
        assert report["cost_dollars"] == 0  # the scored replies report no tokens
        assert f"Up to ${charge:.4f} more" in (folder / "report.md").read_text()

    assert bench(root, Fake(time_out_once), *flags) == 0
    check()
    again = Fake()
    assert bench(root, again, *flags) == 0
    assert again.users == []
    check()


def test_a_report_without_such_charges_does_not_mention_them(root: Path) -> None:
    assert bench(root, Fake()) == 0
    report = json.loads((run_dir(root) / "report.json").read_text())
    assert report["unanswered_cost_dollars"] == 0
    assert "Up to $" not in (run_dir(root) / "report.md").read_text()
