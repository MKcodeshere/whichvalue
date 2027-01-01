"""Profile a SQLite file and keep its values in one Tantivy index on disk."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import uuid
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import tantivy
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
    Target,
    ValueTarget,
)

BUILD_VERSION = 1
MANIFEST = "whichvalue.json"  # Tantivy owns meta.json in the same folder
SAMPLE_SIZE = 5000
MAX_VALUE_CHARS = 200
PROSE_MEAN_CHARS = 80
WRITER_HEAP = 128_000_000

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
# The lookahead keeps columns that store only "+" and "-".
_NUMERIC_OR_DATE = re.compile(r"^(?=.*\d)[\d\s\-:/.,%+TZ]+$")

_WORDS = tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.whitespace()).build()
_TRIGRAMS = tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.ngram(3, 3)).build()


def classify_column(sample: Sequence[str], *, allowed: bool) -> tuple[SkipReason | None, bool]:
    """Return (skip reason, code-like) for a sample of distinct non-blank values."""
    if not allowed:
        return "not_allowed", False
    if not sample:
        return "not_text", False

    def mostly(test: Callable[[str], object]) -> bool:
        return sum(1 for value in sample if test(value)) >= 0.9 * len(sample)

    if mostly(_UUID.fullmatch):
        return "uuid", False
    if mostly(lambda value: value.startswith(("http://", "https://", "www."))):
        return "url", False
    if mostly(_NUMERIC_OR_DATE.match):
        return "numeric_or_date", False
    if sum(map(len, sample)) / len(sample) > PROSE_MEAN_CHARS:
        return "prose", False
    codes = sum(1 for value in sample if _is_code(value))
    return None, 2 * codes >= len(sample)


def _is_code(value: str) -> bool:
    return (
        len(value) <= 3
        or not any(char.islower() for char in value)
        or (" " not in value and any(char.isdigit() for char in value))
    )


def build_index(
    database: Path,
    index_root: Path,
    *,
    aliases: Iterable[Alias] = (),
    metrics: Iterable[MetricTarget] = (),
    allow: Callable[[ColumnRef], bool] | None = None,
    immutable: bool = False,
) -> Path:
    """Index a database, or return the existing snapshot folder for the same inputs.

    `immutable` is only safe when nothing can write to the file.
    """
    database, index_root = Path(database), Path(index_root)
    aliases = sorted(set(aliases), key=repr)
    metrics = sorted(set(metrics), key=lambda metric: metric.name)

    with closing(_connect(database, immutable)) as connection:
        columns = list(_columns(connection))
        allowed = {ref for ref in columns if allow is None or allow(ref)}
        snapshot = _snapshot_id(database, aliases, metrics, allowed)
        final = index_root / f"{database.stem}-{snapshot}"
        if (final / MANIFEST).is_file():
            return final

        index_root.mkdir(parents=True, exist_ok=True)
        temporary = index_root / f".building-{uuid.uuid4().hex}"
        temporary.mkdir()
        try:
            _write(temporary, snapshot, connection, columns, allowed, aliases, metrics)
            _publish(temporary, final)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
    return final


def _connect(database: Path, immutable: bool) -> sqlite3.Connection:
    uri = f"{database.resolve().as_uri()}?mode=ro" + ("&immutable=1" if immutable else "")
    connection = sqlite3.connect(uri, uri=True)
    connection.text_factory = lambda raw: raw.decode("utf-8", "replace")
    return connection


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _columns(connection: sqlite3.Connection) -> Iterator[ColumnRef]:
    tables = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    for (table,) in tables:
        for info in connection.execute(f"PRAGMA table_info({_quote(table)})").fetchall():
            yield ColumnRef(table, info[1])


def _texts(connection: sqlite3.Connection, ref: ColumnRef, *, ordered: bool) -> Iterator[str]:
    """Stream the distinct non-blank text values of a column.

    Unordered reads follow row order, so a sample is stable and stops early.
    """
    table, column = _quote(ref.table), _quote(ref.column)
    sql = f"SELECT DISTINCT {column} COLLATE BINARY FROM {table}"
    sql += "" if ordered else " NOT INDEXED"
    sql += f" WHERE typeof({column}) = 'text'"
    sql += " ORDER BY 1" if ordered else ""
    with closing(connection.execute(sql)) as rows:
        for (value,) in rows:
            if value.strip():
                yield value


def _sample(connection: sqlite3.Connection, ref: ColumnRef) -> list[str]:
    with closing(_texts(connection, ref, ordered=False)) as values:
        return [value for value, _ in zip(values, range(SAMPLE_SIZE), strict=False)]


def _snapshot_id(
    database: Path,
    aliases: list[Alias],
    metrics: list[MetricTarget],
    allowed: set[ColumnRef],
) -> str:
    with database.open("rb") as file:
        database_sha = hashlib.file_digest(file, "sha256").hexdigest()
    inputs = [
        database_sha,
        [asdict(alias) for alias in aliases],
        [metric.name for metric in metrics],
        [[ref.table, ref.column] for ref in sorted(allowed)],
        BUILD_VERSION,
    ]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]


def _publish(temporary: Path, final: Path) -> None:
    try:
        os.rename(temporary, final)
    except OSError:
        if (final / MANIFEST).is_file():
            return  # another process won the race
        # A finished snapshot always has a manifest, so this folder is a leftover.
        shutil.rmtree(final)
        os.rename(temporary, final)


def _schema() -> tantivy.Schema:
    builder = tantivy.SchemaBuilder()
    builder.add_text_field("record", stored=True, tokenizer_name="raw", index_option="basic")
    for name in ("norm", "key", "kind", "column", "code"):
        builder.add_text_field(name, tokenizer_name="raw", index_option="basic")
    builder.add_text_field("word", tokenizer_name="words", index_option="basic")
    builder.add_text_field("tri", tokenizer_name="trigrams", index_option="freq")
    return builder.build()


def _register_tokenizers(index: tantivy.Index) -> None:
    index.register_tokenizer("words", _WORDS)
    index.register_tokenizer("trigrams", _TRIGRAMS)


def _column_term(ref: ColumnRef) -> str:
    return f"{ref.table}\t{ref.column}"


def _key_term(ref: ColumnRef, value: str) -> str:
    return f"{_column_term(ref)}\t{value}"


def _padded(norm: str) -> str:
    return f"  {norm} " if norm else ""


def _encode(entry: Entry) -> str:
    target = entry.target
    if target.kind == "metric":
        named = [None, None, target.name]
    else:
        value = target.value if target.kind == "value" else None
        named = [target.column.table, target.column.column, value]
    return json.dumps([target.kind, *named, entry.surface, entry.source], ensure_ascii=False)


def _decode(record: str) -> Entry:
    kind, table, column, value, surface, source = json.loads(record)
    target: Target
    if kind == "value":
        target = ValueTarget(ColumnRef(table, column), value)
    elif kind == "column":
        target = ColumnTarget(ColumnRef(table, column))
    else:
        target = MetricTarget(value)
    return Entry(target, surface, source)


class _Documents:
    """Adds one document per entry and hashes the records in the order written."""

    def __init__(self, writer: tantivy.IndexWriter) -> None:
        self._writer = writer
        self.count = 0
        self.sha = hashlib.sha256()

    def add(self, entry: Entry, *, code_like: bool) -> None:
        target = entry.target
        record = _encode(entry)
        norm = normalize(entry.surface)
        column = "" if target.kind == "metric" else _column_term(target.column)
        fields = {
            "record": record,
            "norm": norm,
            "kind": target.kind,
            "column": column,
            "code": "y" if code_like else "n",
            "word": norm,
            "tri": _padded(norm),
        }
        if target.kind == "value" and not entry.is_alias:
            fields["key"] = _key_term(target.column, target.value)
        self._writer.add_document(tantivy.Document(**fields))
        self.sha.update(record.encode() + b"\n")
        self.count += 1


def _write(
    folder: Path,
    snapshot: str,
    connection: sqlite3.Connection,
    columns: list[ColumnRef],
    allowed: set[ColumnRef],
    aliases: list[Alias],
    metrics: list[MetricTarget],
) -> None:
    index = tantivy.Index(_schema(), path=str(folder))
    _register_tokenizers(index)
    writer = index.writer(heap_size=WRITER_HEAP, num_threads=1)
    documents = _Documents(writer)

    wanted: dict[ColumnRef, set[str]] = {}
    for alias in aliases:
        if alias.target.kind == "value":
            wanted.setdefault(alias.target.column, set()).add(alias.target.value)
    stored: set[Target] = set(metrics)  # the targets an alias may point to
    profiles: dict[ColumnRef, ColumnProfile] = {}

    for ref in columns:
        sample = _sample(connection, ref) if ref in allowed else []
        skipped, code_like = classify_column(sample, allowed=ref in allowed)
        if ref in allowed:
            documents.add(
                Entry(ColumnTarget(ref), split_identifier(ref.column), "schema"),
                code_like=code_like,
            )
            stored.add(ColumnTarget(ref))
        count = 0
        if skipped is None:
            aliased = wanted.get(ref, set())
            for value in _texts(connection, ref, ordered=True):
                if len(value) > MAX_VALUE_CHARS:
                    continue
                target = ValueTarget(ref, value)
                documents.add(Entry(target, value, "database"), code_like=code_like)
                count += 1
                if value in aliased:
                    stored.add(target)
        profiles[ref] = ColumnProfile(ref, count, code_like, skipped)

    dropped = 0
    for alias in aliases:
        if alias.target not in stored:
            dropped += 1
            continue
        profile = None if alias.target.kind == "metric" else profiles[alias.target.column]
        documents.add(
            Entry(alias.target, alias.phrase, alias.source),
            code_like=profile is not None and profile.code_like,
        )
    for metric in metrics:
        documents.add(Entry(metric, metric.name, "metric"), code_like=False)

    writer.commit()
    writer.wait_merging_threads()
    manifest = {
        "snapshot": snapshot,
        "content_sha256": documents.sha.hexdigest(),
        "documents": documents.count,
        "dropped_aliases": dropped,
        "profiles": [asdict(profile) for profile in profiles.values()],
    }
    (folder / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


def open_index(snapshot_dir: Path) -> TantivyIndex:
    """Open a folder that `build_index` returned."""
    return TantivyIndex(Path(snapshot_dir))


class TantivyIndex:
    """`Lookup` over one snapshot folder."""

    def __init__(self, folder: Path) -> None:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        self.snapshot: str = manifest["snapshot"]
        self.profiles: tuple[ColumnProfile, ...] = tuple(
            ColumnProfile(**{**profile, "ref": ColumnRef(**profile["ref"])})
            for profile in manifest["profiles"]
        )
        self._skipped = {profile.ref: profile.skipped for profile in self.profiles}
        index = tantivy.Index.open(str(folder))
        _register_tokenizers(index)
        self._schema = index.schema
        self._searcher = index.searcher()

    def exact(
        self,
        phrase: str,
        *,
        kinds: Collection[Kind] | None = None,
        columns: Collection[ColumnRef] | None = None,
        limit: int = 200,
    ) -> Hits:
        norm = normalize(phrase)
        filters = self._filters(kinds, columns)
        if not norm or filters is None:
            return Hits((), False)
        return self._hits([self._term("norm", norm), *filters], limit)

    def similar(
        self, phrase: str, *, columns: Collection[ColumnRef] | None = None, limit: int = 50
    ) -> Hits:
        """Fuzzy search over values of columns that are not code-like, best ratio first."""
        norm = normalize(phrase)
        filters = self._filters(("value",), columns)
        if not norm or filters is None:
            return Hits((), False)
        filters.append(self._filter("code", ["n"]))
        trigrams = [
            (tantivy.Occur.Should, self._term("tri", gram, "freq"))
            for gram in dict.fromkeys(_TRIGRAMS.analyze(_padded(norm)))
        ]

        found: dict[tuple[int, int], tuple[float, Entry]] = {}
        truncated = False

        def collect(clauses: list) -> None:
            nonlocal truncated
            addresses = self._search(clauses, limit + 1)
            truncated = truncated or len(addresses) > limit
            for address in addresses:
                entry = self._entry(address)
                ratio = fuzz.ratio(norm, normalize(entry.surface))
                found[(address.segment_ord, address.doc)] = (ratio, entry)

        words = [word for word in norm.split() if len(word) > 2]
        if words:
            fuzzy = [
                (
                    tantivy.Occur.Must,
                    tantivy.Query.fuzzy_term_query(
                        self._schema, "word", word, distance=1 if len(word) < 8 else 2
                    ),
                )
                for word in words
            ]
            collect([*fuzzy, *trigrams, *filters])
        if not any(ratio >= 90 for ratio, _ in found.values()):
            any_trigram = tantivy.Query.boolean_query(trigrams)
            collect([(tantivy.Occur.Must, any_trigram), *filters])

        ranked = sorted(found.values(), key=lambda pair: -pair[0])
        return Hits(tuple(entry for _, entry in ranked[:limit]), truncated or len(ranked) > limit)

    def catalog(
        self,
        phrase: str,
        *,
        kinds: Collection[Kind] | None = None,
        columns: Collection[ColumnRef] | None = None,
        limit: int = 20,
    ) -> Hits:
        words = normalize(phrase).split()
        named = [kind for kind in ("column", "metric") if kinds is None or kind in kinds]
        filters = self._filters(named, columns)
        if not words or filters is None:
            return Hits((), False)
        return self._hits([*(self._term("word", word) for word in words), *filters], limit)

    def contains(self, column: ColumnRef, value: str) -> bool | None:
        if column not in self._skipped or self._skipped[column] is not None:
            return None
        if not value.strip() or len(value) > MAX_VALUE_CHARS:
            return None
        return bool(self._search([self._term("key", _key_term(column, value))], 1))

    def _term(self, field: str, text: str, index_option: str = "basic") -> tantivy.Query:
        return tantivy.Query.term_query(self._schema, field, text, index_option=index_option)

    def _filter(self, field: str, terms: list[str]) -> tuple[tantivy.Occur, tantivy.Query]:
        """A required clause that does not change the ranking."""
        query = tantivy.Query.term_set_query(self._schema, field, terms)
        return tantivy.Occur.Must, tantivy.Query.const_score_query(query, 0.0)

    def _filters(
        self, kinds: Collection[Kind] | None, columns: Collection[ColumnRef] | None
    ) -> list[tuple[tantivy.Occur, tantivy.Query]] | None:
        """None when a filter is empty, which matches nothing."""
        filters = []
        if kinds is not None:
            if not kinds:
                return None
            filters.append(self._filter("kind", list(kinds)))
        if columns is not None:
            if not columns:
                return None
            filters.append(self._filter("column", [_column_term(ref) for ref in columns]))
        return filters

    def _search(self, clauses: list, limit: int) -> list[tantivy.DocAddress]:
        """Best addresses first. A bare query in `clauses` is required."""
        occurring = [
            clause if isinstance(clause, tuple) else (tantivy.Occur.Must, clause)
            for clause in clauses
        ]
        query = tantivy.Query.boolean_query(occurring)
        return [hit for _, hit in self._searcher.search(query, limit=limit, count=False).hits]

    def _entry(self, address: tantivy.DocAddress) -> Entry:
        return _decode(self._searcher.doc(address).get_first("record"))

    def _hits(self, clauses: list, limit: int) -> Hits:
        addresses = self._search(clauses, limit + 1)
        entries = tuple(self._entry(address) for address in addresses[:limit])
        return Hits(entries, len(addresses) > limit)
