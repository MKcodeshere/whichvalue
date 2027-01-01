"""Shared fixtures: the BIRD folder, a small shop database and an in-memory Lookup."""

import os
import sqlite3
from collections.abc import Collection, Iterable
from pathlib import Path

import pytest
from rapidfuzz import fuzz

from whichvalue.text import normalize, split_identifier
from whichvalue.types import (
    Alias,
    ColumnProfile,
    ColumnRef,
    ColumnTarget,
    Entry,
    Hits,
    Kind,
    MetricTarget,
    SkipReason,
    ValueTarget,
)

BIRD_DEFAULT = "/workspace/papers/bird-research/dev_20240627"
MAX_VALUE_CHARS = 200

SHOP_SQL = """
CREATE TABLE vendors (name TEXT);
INSERT INTO vendors VALUES ('Apple'), ('Nikon'), ('Contoso');
CREATE TABLE customers (company TEXT, tier TEXT);
INSERT INTO customers VALUES
    ('Apple', 'ENT_TIER_1'), ('Fabrikam', 'ENT_TIER_2'), ('O''Brien Ltd', 'SMB_TIER_1');
CREATE TABLE products (brand TEXT, url TEXT);
INSERT INTO products VALUES
    ('Apple', 'https://example.com/apple'),
    ('Nikon', 'https://example.com/nikon'),
    ('Northwind', 'https://example.com/northwind');
CREATE TABLE plans (name TEXT);
INSERT INTO plans VALUES ('Discount'), ('Basic'), ('Premium');
CREATE TABLE bonds (kind TEXT);
INSERT INTO bonds VALUES ('#'), ('='), ('-');
"""


class MemoryIndex:
    """Lookup over plain lists. Code-like and skipped columns are given, not detected."""

    snapshot = "memory"

    def __init__(
        self,
        database: Path,
        *,
        aliases: Iterable[Alias] = (),
        metrics: Iterable[MetricTarget] = (),
        code_like: Collection[ColumnRef] = (),
        skipped: dict[ColumnRef, SkipReason] | None = None,
    ) -> None:
        skipped = skipped or {}
        self._code_like = frozenset(code_like)
        self._values: dict[ColumnRef, set[str]] = {}
        self._entries: list[Entry] = []
        profiles = []

        connection = sqlite3.connect(database)
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        for (table,) in tables:
            for info in connection.execute(f'PRAGMA table_info("{table}")').fetchall():
                ref = ColumnRef(table, info[1])
                values = []
                if ref not in skipped:
                    rows = connection.execute(
                        f'SELECT DISTINCT "{ref.column}" COLLATE BINARY FROM "{table}" ORDER BY 1'
                    )
                    values = [
                        value
                        for (value,) in rows
                        if isinstance(value, str)
                        and value.strip()
                        and len(value) <= MAX_VALUE_CHARS
                    ]
                    self._values[ref] = set(values)
                profiles.append(
                    ColumnProfile(ref, len(values), ref in self._code_like, skipped.get(ref))
                )
                self._entries.append(
                    Entry(ColumnTarget(ref), split_identifier(ref.column), "schema")
                )
                self._entries.extend(
                    Entry(ValueTarget(ref, value), value, "database") for value in values
                )
        connection.close()
        self.profiles = tuple(profiles)

        metrics = sorted(metrics, key=lambda metric: metric.name)
        self._entries.extend(Entry(metric, metric.name, "metric") for metric in metrics)
        targets = {entry.target for entry in self._entries}
        self._entries.extend(
            Entry(alias.target, alias.phrase, alias.source)
            for alias in sorted(aliases, key=repr)
            if alias.target in targets
        )

    def exact(
        self,
        phrase: str,
        *,
        kinds: Collection[Kind] | None = None,
        columns: Collection[ColumnRef] | None = None,
        limit: int = 200,
    ) -> Hits:
        norm = normalize(phrase)
        if not norm:
            return Hits((), False)
        found = [e for e in self._filtered(kinds, columns) if normalize(e.surface) == norm]
        return _cut(found, limit)

    def similar(
        self, phrase: str, *, columns: Collection[ColumnRef] | None = None, limit: int = 50
    ) -> Hits:
        norm = normalize(phrase)
        scored = [
            (fuzz.ratio(norm, normalize(e.surface)), e)
            for e in self._filtered({"value"}, columns)
            if e.target.column not in self._code_like
        ]
        scored.sort(key=lambda pair: -pair[0])
        return _cut([e for score, e in scored if score > 0], limit)

    def catalog(
        self,
        phrase: str,
        *,
        kinds: Collection[Kind] | None = None,
        columns: Collection[ColumnRef] | None = None,
        limit: int = 20,
    ) -> Hits:
        words = set(normalize(phrase).split())
        if not words:
            return Hits((), False)
        named = {"column", "metric"} if kinds is None else {"column", "metric"} & set(kinds)
        found = [
            e
            for e in self._filtered(named, columns)
            if words <= set(normalize(e.surface).split())
        ]
        return _cut(found, limit)

    def contains(self, column: ColumnRef, value: str) -> bool | None:
        if column not in self._values or not value.strip() or len(value) > MAX_VALUE_CHARS:
            return None
        return value in self._values[column]

    def _filtered(
        self, kinds: Collection[Kind] | None, columns: Collection[ColumnRef] | None
    ) -> list[Entry]:
        return [
            e
            for e in self._entries
            if (kinds is None or e.target.kind in kinds)
            and (columns is None or getattr(e.target, "column", None) in columns)
        ]


def _cut(entries: list[Entry], limit: int) -> Hits:
    return Hits(tuple(entries[:limit]), len(entries) > limit)


@pytest.fixture(autouse=True)
def no_key_variable_from_the_shell(monkeypatch) -> None:
    monkeypatch.delenv("WHICHVALUE_GEMINI_KEY_ENV", raising=False)


@pytest.fixture
def bird_dir() -> Path:
    path = Path(os.environ.get("WHICHVALUE_BIRD") or BIRD_DEFAULT)
    if not path.is_dir():
        pytest.skip(f"BIRD folder not found: {path}")
    return path


@pytest.fixture
def shop_db(tmp_path: Path) -> Path:
    path = tmp_path / "shop.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript(SHOP_SQL)
    connection.close()
    return path


@pytest.fixture
def shop_aliases() -> list[Alias]:
    tier = ColumnRef("customers", "tier")
    pairs = [
        ("enterprise tier 2", ValueTarget(tier, "ENT_TIER_2")),
        ("top tier", ValueTarget(tier, "ENT_TIER_1")),
        ("top tier", ValueTarget(tier, "ENT_TIER_2")),
        ("triple bond", ValueTarget(ColumnRef("bonds", "kind"), "#")),
    ]
    return [Alias(phrase, target, "dictionary:shop") for phrase, target in pairs]


@pytest.fixture
def shop_index(shop_db: Path, shop_aliases: list[Alias]) -> MemoryIndex:
    return MemoryIndex(
        shop_db,
        aliases=shop_aliases,
        metrics=[MetricTarget("discount rate")],
        code_like=[ColumnRef("customers", "tier"), ColumnRef("bonds", "kind")],
        skipped={ColumnRef("products", "url"): "url"},
    )
