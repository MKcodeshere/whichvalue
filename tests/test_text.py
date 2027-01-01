from whichvalue.text import fold_plural, normalize, split_identifier
from whichvalue.types import ColumnRef, MetricTarget


def test_normalize():
    assert normalize("ENT_TIER_2") == "ent tier 2"
    assert normalize("\uff2f'Brien  Ltd.") == "o brien ltd"
    assert normalize("#") == ""


def test_split_identifier():
    assert split_identifier("MailCity") == "Mail City"
    assert split_identifier("CDSCode") == "CDS Code"
    assert split_identifier("k_symbol") == "k_symbol"


def test_fold_plural():
    assert fold_plural("schools") == "school"
    assert fold_plural("is") == "is"
    assert fold_plural("class") == "class"


def test_exact_finds_a_value_in_three_columns(shop_index):
    hits = shop_index.exact("apple", kinds={"value"})
    assert len(hits.entries) == 3
    assert len({entry.target.column for entry in hits.entries}) == 3


def test_similar_skips_code_like_columns(shop_index):
    hits = shop_index.similar("ENT_TIER_3")
    assert ColumnRef("customers", "tier") not in {e.target.column for e in hits.entries}


def test_empty_column_filter_matches_nothing(shop_index):
    assert shop_index.exact("apple", columns=[]).entries == ()


def test_catalog_returns_the_metric_and_no_value(shop_index):
    hits = shop_index.catalog("discount")
    assert [entry.target for entry in hits.entries] == [MetricTarget("discount rate")]


def test_contains(shop_index):
    assert shop_index.contains(ColumnRef("bonds", "kind"), "#") is True
    assert shop_index.contains(ColumnRef("products", "url"), "https://example.com/apple") is None
