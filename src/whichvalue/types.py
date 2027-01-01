"""types.py"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal, Protocol

Kind = Literal["value", "column", "metric"]
Role = Literal["filter_value", "group_by", "measure"]
MatchType = Literal["exact", "alias", "partial", "fuzzy"]
Reason = Literal[
    "kind_collision",
    "metric_collision",
    "column_collision",
    "value_collision",
    "low_confidence",
    "too_many",
]
SkipReason = Literal["not_text", "uuid", "url", "numeric_or_date", "prose", "not_allowed"]
Verdict = Literal["ok", "suspect", "unchecked"]


@dataclass(frozen=True, order=True)
class ColumnRef:
    table: str
    column: str


@dataclass(frozen=True)
class ValueTarget:
    column: ColumnRef
    value: str  # the stored value, unchanged
    kind: Literal["value"] = "value"


@dataclass(frozen=True)
class ColumnTarget:
    column: ColumnRef
    kind: Literal["column"] = "column"


@dataclass(frozen=True)
class MetricTarget:
    name: str  # a metric may have no physical column
    kind: Literal["metric"] = "metric"


Target = ValueTarget | ColumnTarget | MetricTarget


@dataclass(frozen=True)
class Alias:
    phrase: str
    target: Target
    source: str  # for example "dictionary:financial/account.csv"


@dataclass(frozen=True)
class Entry:
    """One searchable surface form of a target."""

    target: Target
    surface: str  # the text before normalization
    source: str  # "database", "schema", "metric" or the alias source

    @property
    def is_alias(self) -> bool:
        return self.source not in ("database", "schema", "metric")


@dataclass(frozen=True)
class Hits:
    entries: tuple[Entry, ...]
    truncated: bool  # True when the limit cut the list


@dataclass(frozen=True)
class ColumnProfile:
    ref: ColumnRef
    indexed_values: int  # distinct values written to the index, 0 for a skipped column
    code_like: bool
    skipped: SkipReason | None


class Lookup(Protocol):
    """What the resolver needs from an index. Ticket W2 implements it on Tantivy.

    A filter of None means no filter. An empty filter matches nothing.
    """

    snapshot: str
    profiles: tuple[ColumnProfile, ...]

    def exact(
        self,
        phrase: str,
        *,
        kinds: Collection[Kind] | None = None,
        columns: Collection[ColumnRef] | None = None,
        limit: int = 200,
    ) -> Hits: ...

    def similar(
        self, phrase: str, *, columns: Collection[ColumnRef] | None = None, limit: int = 50
    ) -> Hits: ...

    def catalog(
        self,
        phrase: str,
        *,
        kinds: Collection[Kind] | None = None,
        columns: Collection[ColumnRef] | None = None,
        limit: int = 20,
    ) -> Hits: ...

    def contains(self, column: ColumnRef, value: str) -> bool | None: ...


@dataclass(frozen=True)
class Candidate:
    target: Target
    matched: str  # the surface that matched
    score: float  # 0 to 1, for ranking. Not a probability.
    match_type: MatchType
    source: str


@dataclass(frozen=True)
class Resolved:
    match: Candidate
    status: Literal["resolved"] = "resolved"


@dataclass(frozen=True)
class NeedsClarification:
    reason: Reason
    candidates: tuple[Candidate, ...]
    question: str  # ready to show to the user
    status: Literal["needs_clarification"] = "needs_clarification"


@dataclass(frozen=True)
class NoMatch:
    nearest: tuple[Candidate, ...]
    status: Literal["no_match"] = "no_match"


@dataclass(frozen=True)
class Unchecked:
    why: str
    status: Literal["unchecked"] = "unchecked"


Resolution = Resolved | NeedsClarification | NoMatch | Unchecked


@dataclass(frozen=True)
class Link:
    """One line of the prompt block: a phrase, one stored value, every column that holds it."""

    phrase: str
    value: str
    columns: tuple[ColumnRef, ...]
    is_alias: bool


@dataclass(frozen=True)
class LiteralCheck:
    value: str
    verdict: Verdict
    column: ColumnRef | None  # None when the column does not trace to one table
    why: str  # empty for "ok"
    suggestions: tuple[str, ...] = ()
