import random
import sqlite3
import string
from pathlib import Path

import pytest
from conftest import MemoryIndex

from whichvalue.resolver import Resolver
from whichvalue.types import (
    Alias,
    ColumnRef,
    MetricTarget,
    NeedsClarification,
    NoMatch,
    Resolved,
    Unchecked,
    ValueTarget,
)

APPLE_COLUMNS = (
    ColumnRef("customers", "company"),
    ColumnRef("products", "brand"),
    ColumnRef("vendors", "name"),
)
BOND_KIND = ColumnRef("bonds", "kind")
TIER_CODES = ("ENT_TIER_1", "ENT_TIER_2", "SMB_TIER_1")


@pytest.fixture
def resolver(shop_index: MemoryIndex) -> Resolver:
    return Resolver(shop_index)


def index_of(tmp_path: Path, script: str, **options) -> MemoryIndex:
    path = tmp_path / "other.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript(script)
    connection.close()
    return MemoryIndex(path, **options)


def resolved(result) -> tuple:
    assert isinstance(result, Resolved), result
    match = result.match
    return match.target, match.match_type, match.score


def test_alias_resolves(resolver):
    result = resolver.resolve("enterprise tier 2", role="filter_value")
    target = ValueTarget(ColumnRef("customers", "tier"), "ENT_TIER_2")
    assert resolved(result) == (target, "alias", 0.99)


def test_value_in_three_columns_asks(resolver):
    result = resolver.resolve("Apple", role="filter_value")
    assert isinstance(result, NeedsClarification)
    assert result.reason == "column_collision"
    assert {c.target.column for c in result.candidates} == set(APPLE_COLUMNS)
    assert "'products.brand'" in result.question


def test_question_words_break_the_tie(resolver):
    result = resolver.resolve(
        "Apple", role="filter_value", question="units sold by product brand Apple"
    )
    assert resolved(result)[0] == ValueTarget(ColumnRef("products", "brand"), "Apple")


def test_column_filter_breaks_the_tie(resolver):
    result = resolver.resolve("Apple", role="filter_value", columns=[ColumnRef("vendors", "name")])
    assert resolved(result)[0] == ValueTarget(ColumnRef("vendors", "name"), "Apple")


def test_two_values_of_one_column_ask(resolver):
    result = resolver.resolve("top tier", role="filter_value")
    assert isinstance(result, NeedsClarification)
    assert (result.reason, len(result.candidates)) == ("value_collision", 2)


def test_value_does_not_hide_a_metric(resolver):
    result = resolver.resolve("discount")
    assert isinstance(result, NeedsClarification)
    assert result.reason == "kind_collision"
    targets = {c.target for c in result.candidates}
    assert ValueTarget(ColumnRef("plans", "name"), "Discount") in targets
    assert MetricTarget("discount rate") in targets


def test_role_restricts_the_kind(resolver):
    result = resolver.resolve("Discount", role="filter_value")
    assert resolved(result)[0] == ValueTarget(ColumnRef("plans", "name"), "Discount")


def test_partial_metric_name(resolver):
    assert resolved(resolver.resolve("rate")) == (MetricTarget("discount rate"), "partial", 0.99)


def test_tied_metrics_ask(shop_db):
    index = MemoryIndex(shop_db, metrics=[MetricTarget("churn rate"), MetricTarget("win rate")])
    result = Resolver(index).resolve("rate", role="measure")
    assert isinstance(result, NeedsClarification)
    assert result.reason == "metric_collision"


def test_typo_of_a_name_resolves(resolver):
    result = resolver.resolve("Fabrikan", role="filter_value")
    target = ValueTarget(ColumnRef("customers", "company"), "Fabrikam")
    assert resolved(result) == (target, "fuzzy", 0.875)


def test_middling_score_asks_did_you_mean(resolver):
    result = resolver.resolve("Fabrixxm", role="filter_value")
    assert isinstance(result, NeedsClarification)
    assert result.reason == "low_confidence"
    assert result.question.startswith("Did you mean 'Fabrikam'")


def test_unseen_code_does_not_resolve(resolver):
    assert not isinstance(resolver.resolve("ENT_TIER_3", role="filter_value"), Resolved)


def test_absent_phrase_is_no_match(resolver):
    assert isinstance(resolver.resolve("Zyxwvut", role="filter_value"), NoMatch)


def test_wordless_value_is_found_by_contains(resolver):
    result = resolver.resolve("#", role="filter_value", columns=[BOND_KIND])
    assert resolved(result) == (ValueTarget(BOND_KIND, "#"), "exact", 1.0)


@pytest.mark.parametrize("columns", [[ColumnRef("products", "url")], []])
def test_unsearchable_columns_are_unchecked(resolver, columns):
    result = resolver.resolve("Apple", role="filter_value", columns=columns)
    assert isinstance(result, Unchecked)


def test_cut_lookup_says_too_many(tmp_path):
    columns = ", ".join(f"c{i} TEXT" for i in range(201))
    values = ", ".join(["'same'"] * 201)
    index = index_of(tmp_path, f"CREATE TABLE t ({columns}); INSERT INTO t VALUES ({values});")
    result = Resolver(index).resolve("same", role="filter_value")
    assert isinstance(result, NeedsClarification)
    assert result.reason == "too_many"


def typo(rng: random.Random, code: str) -> str:
    alphabet = string.ascii_uppercase + string.digits + "_"
    while True:
        i = rng.randrange(len(code))
        changed = rng.choice(
            [
                code[:i] + code[i + 1 :],
                code[:i] + rng.choice(alphabet) + code[i:],
                code[:i] + rng.choice(alphabet) + code[i + 1 :],
                code[:i] + code[i + 1 : i + 2] + code[i] + code[i + 2 :],
            ]
        )
        if changed != code:
            return changed


def test_code_typos_never_resolve_by_fuzzy_match(resolver):
    rng = random.Random(20270101)
    for _ in range(200):
        phrase = typo(rng, rng.choice(TIER_CODES))
        result = resolver.resolve(phrase, role="filter_value")
        assert not (isinstance(result, Resolved) and result.match.match_type == "fuzzy"), phrase


# link


def linked(resolver: Resolver, question: str) -> list[tuple]:
    return [(link.value, link.columns, link.is_alias) for link in resolver.link(question)]


def test_one_line_lists_every_column(resolver):
    [(value, columns, is_alias)] = linked(resolver, "How many customers does Apple have?")
    assert value == "Apple"
    assert columns[0] == ColumnRef("customers", "company")  # shares a word with the question
    assert set(columns) == set(APPLE_COLUMNS)
    assert not is_alias


def test_alias_link(resolver):
    assert linked(resolver, "Which molecules have a triple bond?") == [("#", (BOND_KIND,), True)]


def test_lower_case_word_of_a_small_column(resolver):
    assert linked(resolver, "Show the basic plan names") == [
        ("Basic", (ColumnRef("plans", "name"),), False)
    ]


def test_no_links(resolver):
    assert resolver.link("What is the average?") == ()


def test_capitalized_typo_links(resolver):
    assert linked(resolver, "Which orders came from Fabrikan?") == [
        ("Fabrikam", (ColumnRef("customers", "company"),), False)
    ]
    assert resolver.link("Which orders came from fabrikan?") == ()


def test_lone_word_in_a_large_column_needs_quotes(tmp_path):
    rows = ", ".join(f"('item{i}')" for i in range(100))
    index = index_of(
        tmp_path, f"CREATE TABLE t (label TEXT); INSERT INTO t VALUES ('gadget'), {rows};"
    )
    resolver = Resolver(index)
    assert resolver.link("price of a gadget") == ()
    for question in ["price of 'gadget'", "price of “gadget”", "price of `gadget`"]:
        assert [link.value for link in resolver.link(question)] == ["gadget"]


def test_rejected_word_stays_free_and_schema_words_need_a_cue(tmp_path):
    index = index_of(tmp_path, "CREATE TABLE user (name TEXT); INSERT INTO user VALUES ('user');")
    assert Resolver(index).link("how many users") == ()


def test_alias_that_repeats_the_stored_value_is_not_marked(shop_db):
    alias = Alias("basic", ValueTarget(ColumnRef("plans", "name"), "Basic"), "dictionary:shop")
    [link] = Resolver(MemoryIndex(shop_db, aliases=[alias])).link("Do we sell Basic?")
    assert link.is_alias is False


def test_link_limits(tmp_path):
    columns = ", ".join(f"c{i} TEXT" for i in range(8))
    values = ", ".join(["'Acme'"] * 8)
    index = index_of(tmp_path, f"CREATE TABLE t ({columns}); INSERT INTO t VALUES ({values});")
    [link] = Resolver(index).link("orders by Acme")
    assert len(link.columns) == 6
    assert Resolver(index).link("orders by Acme", limit=0) == ()


def test_a_possessive_does_not_skip_the_lone_word_rule(tmp_path):
    names = ", ".join(f"('user{i}')" for i in range(101))
    index = index_of(
        tmp_path,
        "CREATE TABLE users (name TEXT);"
        f"INSERT INTO users VALUES ('Administrator'), {names};",
    )
    assert Resolver(index).link("Show the administrator's posts") == ()
    assert Resolver(index).link("List the administrators") == ()
    assert Resolver(index).link("Show posts by Administrator's account") != ()
