"""Load BIRD dev: questions, subset tags, schema text and data-dictionary aliases."""

import csv
import hashlib
import io
import json
import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp

from whichvalue.text import normalize, split_identifier
from whichvalue.types import Alias, ColumnRef, ValueTarget

DEV_JSON_SHA256 = "630272f2b1c44d8c"
MAX_ALIAS_VALUES = 5000

DATE_OR_NUMBER = re.compile(r"^(?=.*\d|\s*$)[\d\s\-:/.,%+TZ]*$")
PREDICATES = (exp.EQ, exp.NEQ, exp.In, exp.Like, exp.ILike, exp.Glob)
WRAPPERS = (exp.Paren, exp.Lower, exp.Upper, exp.Trim, exp.Tuple)

# Some UTF-8 description files hold control characters in place of quotes and bullets.
CONTROL_CHARS = str.maketrans("\x91\x92\x93\x94\x95", "''\"\"•")


@dataclass(frozen=True)
class Question:
    question_id: int
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: str
    tag: str

    @property
    def is_value(self) -> bool:
        return self.tag == "value"


def load_questions(root: Path, *, allow_other_data: bool = False) -> list[Question]:
    data = (root / "dev.json").read_bytes()
    digest = hashlib.sha256(data).hexdigest()[:16]
    if digest != DEV_JSON_SHA256 and not allow_other_data:
        raise ValueError(
            f"dev.json hash is {digest}, expected {DEV_JSON_SHA256}. The BIRD dev release "
            "dev_20240627 is needed. --allow-other-data skips this check."
        )
    return [
        Question(
            question_id=row["question_id"],
            db_id=row["db_id"],
            question=row["question"],
            evidence=row["evidence"],
            gold_sql=row["SQL"],
            difficulty=row["difficulty"],
            tag=question_tag(row["SQL"]),
        )
        for row in json.loads(data)
    ]


def _where_literals(sql: str) -> list[exp.Literal]:
    tree = sqlglot.parse_one(sql, read="sqlite")
    return [lit for where in tree.find_all(exp.Where) for lit in where.find_all(exp.Literal)]


def value_literals(sql: str) -> set[str]:
    found = set()
    for lit in _where_literals(sql):
        if not lit.is_string or DATE_OR_NUMBER.match(lit.this):
            continue
        node = lit.parent
        while isinstance(node, WRAPPERS):
            node = node.parent
        if isinstance(node, PREDICATES):
            found.add(lit.this)
    return found


def question_tag(sql: str) -> str:
    if value_literals(sql):
        return "value"
    literals = _where_literals(sql)
    if any(lit.is_string for lit in literals):
        return "date_or_format_only"
    return "numeric_only" if literals else "no_where_literal"


def stratified(items: list[tuple[int, str, bool]], n: int, seed: int = 20270101) -> list[int]:
    """items: (question_id, db_id, is_value). Largest-remainder quotas, then hash order."""
    strata = defaultdict(list)
    for qid, db, is_value in items:
        strata[db, is_value].append(qid)
    quota = {k: n * len(v) / len(items) for k, v in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    by_remainder = sorted(strata, key=lambda k: (-(quota[k] - take[k]), k))
    for k in by_remainder[: n - sum(take.values())]:
        take[k] += 1

    def order(qid: int) -> str:
        return hashlib.sha256(f"{seed}:{qid}".encode()).hexdigest()

    return sorted(q for k, v in strata.items() for q in sorted(v, key=order)[: take[k]])


def database_path(root: Path, db_id: str) -> Path:
    return root / "dev_databases" / db_id / f"{db_id}.sqlite"


def _connect(root: Path, db_id: str) -> sqlite3.Connection:
    uri = database_path(root, db_id).resolve().as_uri()
    return sqlite3.connect(f"{uri}?mode=ro&immutable=1", uri=True)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _tables(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )
    return [name for (name,) in rows]


def _columns(connection: sqlite3.Connection, table: str) -> list[tuple]:
    return connection.execute(f"PRAGMA table_info({_quote(table)})").fetchall()


def column_descriptions(root: Path, db_id: str) -> dict[tuple[str, str], tuple[str, str]]:
    """Case-folded (table, column) to (column description, value description), never cut."""
    folder = database_path(root, db_id).parent / "database_description"
    found = {}
    for path in sorted(folder.glob("*.csv")):
        data = path.read_bytes()
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252")
        for row in csv.DictReader(io.StringIO(text, newline="")):
            # Map control characters after parsing: a quote mapped earlier would split cells.
            cells = {
                key: (row.get(key) or "").translate(CONTROL_CHARS).strip()
                for key in ("original_column_name", "column_description", "value_description")
            }
            if cells["original_column_name"]:
                found[path.stem.casefold(), cells["original_column_name"].casefold()] = (
                    cells["column_description"],
                    cells["value_description"],
                )
    return found


def _comment(column: str, descriptions: tuple[str, str]) -> str:
    names = {normalize(column), normalize(split_identifier(column))}
    kept = [" ".join(text.split()) for text in descriptions if normalize(text) not in names]
    return " | ".join(text for text in kept if text)


def _create_table(
    connection: sqlite3.Connection,
    table: str,
    descriptions: dict[tuple[str, str], tuple[str, str]],
) -> str:
    columns = _columns(connection, table)
    lines = []  # (SQL, comment)
    for _, name, kind, *_ in columns:
        described = descriptions.get((table.casefold(), name.casefold()), ("", ""))
        lines.append((f"{_quote(name)} {kind}".rstrip(), _comment(name, described)))

    primary = [c[1] for c in sorted(columns, key=lambda c: c[5]) if c[5]]
    if primary:
        lines.append((f"PRIMARY KEY ({', '.join(map(_quote, primary))})", ""))

    foreign = defaultdict(list)
    rows = connection.execute(f"PRAGMA foreign_key_list({_quote(table)})")
    for key, _, parent, source, target, *_ in sorted(rows, key=lambda r: (r[0], r[1])):
        foreign[key, parent].append((source, target))
    for (_, parent), pairs in foreign.items():
        sources = ", ".join(_quote(source) for source, _ in pairs)
        line = f"FOREIGN KEY ({sources}) REFERENCES {_quote(parent)}"
        if all(target for _, target in pairs):  # None means the parent's primary key
            line += f" ({', '.join(_quote(target) for _, target in pairs)})"
        lines.append((line, ""))

    body = []
    for i, (sql, comment) in enumerate(lines):
        comma = "," if i < len(lines) - 1 else ""
        body.append(f"  {sql}{comma}" + (f" -- {comment}" if comment else ""))
    return "\n".join([f"CREATE TABLE {_quote(table)} (", *body, ");"])


def schema_text(root: Path, db_id: str) -> str:
    descriptions = column_descriptions(root, db_id)
    with closing(_connect(root, db_id)) as connection:
        return "\n\n".join(
            _create_table(connection, table, descriptions) for table in _tables(connection)
        )


def _labels(text: str, values: list[str]) -> Iterator[tuple[str, str]]:
    """(value, label) pairs such as "'#': triple bond". Values must come longest first."""
    claimed: list[tuple[int, int]] = []
    for value in values:
        if value not in text:
            continue
        blank = r"[^\S\r\n]"  # any space but a line break, such as a no-break space
        verb = r"(?:means|refers to|stands for)\b"
        pattern = (
            rf"(?:^|[•·,;]){blank}*(?:[-*•·]{blank}+)?"
            rf"[\"']?(?P<value>{re.escape(value)})[\"']?{blank}*"
            rf"(?:(?::|：|=|-->)(?:{blank}*{verb})?|{verb})"
            # A lookahead, since the label may hold the next pair. A spaced dash ends it.
            rf"(?=(?P<label>(?:(?!{blank}+[–—-]{blank})[^\r\n,;.(])*))"
        )
        for match in re.finditer(pattern, text, re.M):
            start, end = match.span("value")
            if any(start < stop and begin < end for begin, stop in claimed):
                continue
            claimed.append((start, end))
            label = match["label"].strip()
            if (
                len(label.split()) <= 5
                and any(char.isalpha() for char in label)
                and '"' not in label
                and label.casefold() != value.casefold()
            ):
                yield value, label


def dictionary_aliases(root: Path, db_id: str) -> list[Alias]:
    descriptions = column_descriptions(root, db_id)
    aliases: dict[Alias, None] = {}  # ordered and without duplicates
    with closing(_connect(root, db_id)) as connection:
        for table in _tables(connection):
            for _, column, *_ in _columns(connection, table):
                texts = descriptions.get((table.casefold(), column.casefold()), ())
                if not any(texts):
                    continue
                name = _quote(column)
                rows = connection.execute(
                    f"SELECT DISTINCT {name} COLLATE BINARY FROM {_quote(table)} "
                    f"WHERE typeof({name}) = 'text' ORDER BY 1 LIMIT {MAX_ALIAS_VALUES}"
                )
                values = sorted((v for (v,) in rows if v.strip()), key=lambda v: (-len(v), v))
                for text in texts:
                    for value, label in _labels(text, values):
                        target = ValueTarget(ColumnRef(table, column), value)
                        source = f"dictionary:{db_id}/{table}.csv"
                        aliases[Alias(label, target, source)] = None
    return list(aliases)
