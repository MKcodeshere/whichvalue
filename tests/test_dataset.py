import hashlib
import json
import shutil

import pytest

from whichvalue.bench.dataset import (
    column_descriptions,
    database_path,
    dictionary_aliases,
    load_questions,
    question_tag,
    schema_text,
    stratified,
    value_literals,
)
from whichvalue.text import normalize
from whichvalue.types import ColumnRef, ValueTarget


@pytest.mark.parametrize(
    ("sql", "tag"),
    [
        ("SELECT 1 FROM t WHERE a = 'Alameda'", "value"),
        ("SELECT 1 FROM t WHERE LOWER(a) IN ('x', 'y')", "value"),
        ("SELECT 1 FROM t WHERE label = '+'", "value"),
        ("SELECT 1 FROM t WHERE d = '2020-03-24T12:00:00'", "date_or_format_only"),
        ("SELECT 1 FROM t WHERE STRFTIME('%Y', d) > '2012'", "date_or_format_only"),
        ("SELECT 1 FROM t WHERE amount > 1000", "numeric_only"),
        ("SELECT CASE WHEN a = 'x' THEN 1 END FROM t", "no_where_literal"),
    ],
)
def test_question_tag(sql, tag):
    assert question_tag(sql) == tag


def test_value_literals():
    sql = "SELECT 1 FROM t WHERE a = 'x' AND b LIKE 'y%' AND c > 'z' AND d = '12'"
    assert value_literals(sql) == {"x", "y%"}


def test_all_questions_and_tag_counts(bird_dir):
    questions = load_questions(bird_dir)
    tags = [q.tag for q in questions]
    assert len(questions) == 1534
    names = ("value", "numeric_only", "no_where_literal", "date_or_format_only")
    assert [tags.count(name) for name in names] == [994, 211, 188, 141]
    assert sum(q.is_value for q in questions) == 994


def test_stratified_sample(bird_dir):
    items = [(q.question_id, q.db_id, q.is_value) for q in load_questions(bird_dir)]
    ids = stratified(items, 100)
    values = {qid for qid, _, is_value in items if is_value}
    assert len(ids) == 100
    assert len(values & set(ids)) == 65
    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest().startswith("97fb8812410d0f6c")


def test_changed_dev_json_is_refused(bird_dir, tmp_path):
    shutil.copy(bird_dir / "dev.json", tmp_path / "dev.json")
    with (tmp_path / "dev.json").open("a") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="hash"):
        load_questions(tmp_path)
    assert len(load_questions(tmp_path, allow_other_data=True)) == 1534


@pytest.mark.parametrize(
    ("db_id", "count", "column", "value", "phrase"),
    [
        ("toxicology", 18, ColumnRef("bond", "bond_type"), "#", "triple bond"),
        ("financial", 26, ColumnRef("trans", "type"), "VYDAJ", "withdrawal"),
    ],
)
def test_dictionary_aliases(bird_dir, db_id, count, column, value, phrase):
    aliases = dictionary_aliases(bird_dir, db_id)
    assert abs(len(aliases) - count) <= 2
    assert (phrase, ValueTarget(column, value)) in [(a.phrase, a.target) for a in aliases]


def test_every_alias_label_is_in_the_schema_text(bird_dir):
    for folder in sorted(p for p in (bird_dir / "dev_databases").iterdir() if p.is_dir()):
        schema = normalize(schema_text(bird_dir, folder.name))
        for alias in dictionary_aliases(bird_dir, folder.name):
            assert normalize(alias.phrase) in schema, (folder.name, alias)


def test_schema_text(bird_dir):
    text = schema_text(bird_dir, "toxicology")
    assert text == schema_text(bird_dir, "toxicology")
    assert 'CREATE TABLE "bond" (' in text
    assert 'type of the bond | commonsense evidence: "-": single bond' in text
    assert "REFERENCES" in text


def test_descriptions_of_columns_with_padded_csv_names(bird_dir):
    descriptions = column_descriptions(bird_dir, "formula_1")
    schema = schema_text(bird_dir, "formula_1")
    for key in [("results", "time"), ("qualifying", "q1")]:
        texts = [" ".join(text.split()) for text in descriptions[key] if text]
        assert texts
        assert all(text in schema for text in texts)


def test_control_characters_and_cp1252(tmp_path):
    folder = database_path(tmp_path, "d").parent / "database_description"
    folder.mkdir(parents=True)
    header = "original_column_name,column_description,value_description\n"
    (folder / "T.csv").write_bytes((header + " Kind ,caf\xe9,\u201cx\u201d\n").encode("cp1252"))
    (folder / "u.csv").write_text(header + "a,\x95 b,\x91c\x92\n", encoding="utf-8-sig")
    assert column_descriptions(tmp_path, "d") == {
        ("t", "kind"): ("café", "\u201cx\u201d"),
        ("u", "a"): ("• b", "'c'"),
    }


def test_aliases_behind_middle_dots_and_dashes(bird_dir):
    aliases = dictionary_aliases(bird_dir, "california_schools")
    virtual = {a.target.value for a in aliases if a.target.column.column == "Virtual"}
    assert virtual == {"F", "N", "P"}


def test_a_verb_after_a_colon_is_not_part_of_the_label(bird_dir):
    aliases = dictionary_aliases(bird_dir, "financial")
    assert ("household", "SIPO") in [(a.phrase, a.target.value) for a in aliases]
