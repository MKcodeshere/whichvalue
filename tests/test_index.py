import json
import os
import shutil
import sqlite3
from pathlib import Path

import pytest

from whichvalue.index import MANIFEST, build_index, classify_column, open_index
from whichvalue.types import Alias, ColumnRef, ColumnTarget, MetricTarget, ValueTarget

TIER = ColumnRef("customers", "tier")
COMPANY = ColumnRef("customers", "company")
VENDOR = ColumnRef("vendors", "name")
URL = ColumnRef("products", "url")
BOND = ColumnRef("bonds", "kind")


@pytest.fixture
def snapshot(shop_db: Path, shop_aliases: list[Alias], tmp_path: Path) -> Path:
    return build_index(
        shop_db,
        tmp_path / "indexes",
        aliases=shop_aliases,
        metrics=[MetricTarget("discount rate")],
    )


@pytest.fixture
def index(snapshot: Path):
    return open_index(snapshot)


def _manifest(folder: Path) -> dict:
    return json.loads((folder / MANIFEST).read_text())


def _database(path: Path, script: str) -> Path:
    connection = sqlite3.connect(path)
    connection.executescript(script)
    connection.close()
    return path


def _profile(index, ref: ColumnRef):
    return next(profile for profile in index.profiles if profile.ref == ref)


def test_exact_finds_a_value_in_every_column_that_holds_it(index):
    hits = index.exact("apple", kinds={"value"})
    assert len(hits.entries) == 3
    assert len({entry.target.column for entry in hits.entries}) == 3
    assert not hits.truncated


def test_empty_phrases_and_filters_match_nothing(index):
    assert index.exact("apple", columns=[]).entries == ()
    assert index.exact("apple", kinds=[]).entries == ()
    assert index.exact("#").entries == ()
    assert index.similar("nikn", columns=[]).entries == ()
    assert index.catalog("url", columns=[]).entries == ()
    assert index.catalog("apple", kinds={"value"}).entries == ()


def test_column_filter_applies_before_the_limit(index):
    filtered = index.exact("apple", columns=[VENDOR], limit=1)
    assert [entry.target for entry in filtered.entries] == [ValueTarget(VENDOR, "Apple")]
    assert not filtered.truncated
    assert index.exact("apple", limit=1).truncated


def test_alias_entries_keep_their_source(index):
    (entry,) = index.exact("enterprise tier 2").entries
    assert entry.target == ValueTarget(TIER, "ENT_TIER_2")
    assert entry.is_alias and entry.source == "dictionary:shop"


def test_similar_finds_a_typo(index):
    entries = index.similar("nikn").entries
    assert entries[0].target.value == "Nikon"


def test_similar_limit_and_column_filter(index):
    (entry,) = index.similar("aple", columns=[VENDOR], limit=1).entries
    assert entry.target == ValueTarget(VENDOR, "Apple")
    assert index.similar("aple", limit=1).truncated


@pytest.mark.parametrize("phrase", ["ENT_TIER_3", "triple bnd", "enterprise tier 3", "top tir"])
def test_similar_never_returns_a_code_like_column(index, phrase):
    assert {entry.target.column for entry in index.similar(phrase).entries}.isdisjoint({TIER, BOND})


def test_similar_handles_a_phrase_without_a_long_word(index):
    index.similar("al bo")
    assert index.similar("#").entries == ()


def test_catalog_returns_names_never_values(index):
    assert [entry.target for entry in index.catalog("discount").entries] == [
        MetricTarget("discount rate")
    ]
    assert [entry.target for entry in index.catalog("url").entries] == [ColumnTarget(URL)]


def test_contains(index):
    assert index.contains(BOND, "#") is True
    assert index.contains(TIER, "ENT_TIER_1") is True
    assert index.contains(TIER, "ent_tier_1") is False
    assert index.contains(URL, "https://example.com/apple") is None
    assert index.contains(ColumnRef("nope", "nope"), "x") is None
    assert index.contains(TIER, "  ") is None
    assert index.contains(TIER, "x" * 201) is None


def test_real_index_agrees_with_the_memory_index(index, shop_index):
    assert index.profiles == shop_index.profiles
    for phrase in ("apple", "nikon", "discount", "top tier", "name", "kind", "tier"):
        for method in ("exact", "catalog"):
            real = getattr(index, method)(phrase).entries
            fake = getattr(shop_index, method)(phrase).entries
            assert sorted(map(repr, real)) == sorted(map(repr, fake)), (method, phrase)


def test_aliases_without_a_target_are_dropped(shop_db, tmp_path):
    aliases = [
        Alias("gold", ValueTarget(TIER, "GOLD"), "dictionary:shop"),
        Alias("colour", ColumnTarget(ColumnRef("vendors", "colour")), "dictionary:shop"),
        Alias("churn", MetricTarget("churn rate"), "dictionary:shop"),
        Alias("seller", ColumnTarget(VENDOR), "dictionary:shop"),
        Alias("markdown", MetricTarget("discount rate"), "dictionary:shop"),
    ]
    folder = build_index(
        shop_db, tmp_path / "i", aliases=aliases, metrics=[MetricTarget("discount rate")]
    )
    assert _manifest(folder)["dropped_aliases"] == 3
    index = open_index(folder)
    assert index.exact("gold").entries == ()
    assert index.exact("seller").entries[0].target == ColumnTarget(VENDOR)
    assert index.exact("markdown").entries[0].target == MetricTarget("discount rate")


def test_blank_column_is_not_text_and_signs_are_indexed(tmp_path):
    database = _database(
        tmp_path / "odd.sqlite",
        """
        CREATE TABLE t (blank TEXT, sign TEXT, day TEXT, number INTEGER);
        INSERT INTO t VALUES (char(9), '+', '2020-01-01', 1), (' ', '-', '2021-12-31 10:00', 2);
        """,
    )
    index = open_index(build_index(database, tmp_path / "i"))
    assert _profile(index, ColumnRef("t", "blank")).skipped == "not_text"
    assert _profile(index, ColumnRef("t", "number")).skipped == "not_text"
    assert _profile(index, ColumnRef("t", "day")).skipped == "numeric_or_date"
    assert _profile(index, ColumnRef("t", "sign")).indexed_values == 2
    assert index.contains(ColumnRef("t", "sign"), "+") is True


def test_every_value_past_the_sample_is_indexed(tmp_path):
    database = _database(tmp_path / "big.sqlite", "CREATE TABLE t (v TEXT);")
    connection = sqlite3.connect(database)
    connection.executemany("INSERT INTO t VALUES (?)", ((f"item {i}",) for i in range(6000)))
    connection.commit()
    connection.close()
    index = open_index(build_index(database, tmp_path / "i"))
    assert _profile(index, ColumnRef("t", "v")).indexed_values == 6000
    assert index.contains(ColumnRef("t", "v"), "item 5999") is True


def test_invalid_utf8_and_quoted_names_are_read(tmp_path):
    database = _database(
        tmp_path / "raw.sqlite",
        """
        CREATE TABLE "odd ""table" ("the ""col" TEXT);
        INSERT INTO "odd ""table" VALUES (CAST(x'436166ff' AS TEXT));
        """,
    )
    index = open_index(build_index(database, tmp_path / "i"))
    assert index.contains(ColumnRef('odd "table', 'the "col'), "Caf\ufffd") is True


def test_disallowed_column_is_invisible(shop_db, tmp_path):
    folder = build_index(shop_db, tmp_path / "i", allow=lambda ref: ref != COMPANY)
    index = open_index(folder)
    assert _profile(index, COMPANY).skipped == "not_allowed"
    assert index.exact("O'Brien Ltd").entries == ()
    assert index.similar("O'Brien Ltd", columns=[COMPANY]).entries == ()
    assert index.catalog("company").entries == ()
    assert index.contains(COMPANY, "O'Brien Ltd") is None


def _state(root: Path) -> dict[str, int]:
    return {str(path): path.stat().st_mtime_ns for path in [root, *root.rglob("*")]}


def test_unchanged_database_is_reused_and_a_changed_one_rebuilt(shop_db, tmp_path):
    root = tmp_path / "i"
    first = build_index(shop_db, root)
    before = _state(root)
    assert build_index(shop_db, root) == first
    assert _state(root) == before

    _database(shop_db, "UPDATE vendors SET name = 'Canon' WHERE name = 'Nikon';")
    second = build_index(shop_db, root)
    assert second != first
    assert open_index(second).exact("canon").entries


def test_immutable_build_of_a_wal_database_creates_no_side_files(shop_db, tmp_path):
    folder = tmp_path / "wal"
    folder.mkdir()
    database = folder / "shop.sqlite"
    shutil.copy(shop_db, database)
    _database(database, "PRAGMA journal_mode = WAL;")
    assert [path.name for path in folder.iterdir()] == ["shop.sqlite"]
    build_index(database, tmp_path / "i", immutable=True)
    assert [path.name for path in folder.iterdir()] == ["shop.sqlite"]


def test_builds_in_different_roots_have_the_same_content(shop_db, shop_aliases, tmp_path):
    first, second = (
        _manifest(build_index(shop_db, tmp_path / name, aliases=aliases))
        for name, aliases in (("a", shop_aliases), ("b", iter(shop_aliases[::-1])))
    )
    assert first["content_sha256"] == second["content_sha256"]
    assert first["snapshot"] == second["snapshot"]


def test_leftover_folder_without_a_manifest_is_rebuilt(shop_db, tmp_path):
    root = tmp_path / "i"
    folder = build_index(shop_db, root)
    (folder / MANIFEST).unlink()
    assert build_index(shop_db, root) == folder
    assert open_index(folder).exact("nikon").entries
    assert list(root.iterdir()) == [folder]


def test_losing_a_race_keeps_the_winner(shop_db, tmp_path, monkeypatch):
    root = tmp_path / "i"
    winner = build_index(shop_db, tmp_path / "other")
    rename = os.rename

    def lose(source, destination):
        shutil.copytree(winner, destination)
        (Path(destination) / "winner").touch()
        rename(source, destination)

    monkeypatch.setattr(os, "rename", lose)
    folder = build_index(shop_db, root)
    assert (folder / "winner").exists()
    assert list(root.iterdir()) == [folder]


@pytest.mark.parametrize(
    "sample, expected",
    [
        ([], ("not_text", False)),
        (["123e4567-e89b-12d3-a456-426614174000"], ("uuid", False)),
        (["www.example.com", "http://a.b"], ("url", False)),
        (["2020-01-01", "12%"], ("numeric_or_date", False)),
        (["a long sentence " * 6], ("prose", False)),
        (["+", "-"], (None, True)),
        (["ab12", "ENT", "Fabrikam"], (None, True)),
        (["Apple", "Nikon", "X"], (None, False)),
    ],
)
def test_classify_column(sample, expected):
    assert classify_column(sample, allowed=True) == expected
    assert classify_column(sample, allowed=False) == ("not_allowed", False)
