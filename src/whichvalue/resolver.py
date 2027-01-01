"""resolver.py: Path A `resolve` (typed phrase) and Path B `link` (free-text question)."""

import re
from collections.abc import Collection, Iterable

from rapidfuzz import fuzz

from whichvalue.text import STOPWORDS, fold_plural, normalize, split_identifier
from whichvalue.types import (
    Candidate,
    ColumnRef,
    Entry,
    Kind,
    Link,
    Lookup,
    MetricTarget,
    NeedsClarification,
    NoMatch,
    Reason,
    Resolution,
    Resolved,
    Role,
    Target,
    Unchecked,
    ValueTarget,
)

RESOLVE_AT = 0.85
REJECT_BELOW = 0.70
TIE_MARGIN = 0.02
ALIAS_SCORE = 0.99
PARTIAL_SCORE = 0.99  # a column or metric name that contains the phrase

ROLE_KINDS: dict[Role | None, frozenset[Kind]] = {
    "filter_value": frozenset({"value"}),
    "group_by": frozenset({"column"}),
    "measure": frozenset({"metric"}),
    None: frozenset({"value", "column", "metric"}),
}

MAX_SHOWN = 5  # candidates named in a question or kept for "did you mean" and "nearest"

MAX_SPAN_WORDS = 8
MAX_FUZZY_RUNS = 5
MIN_FUZZY_CHARS = 5
LINK_RATIO = 0.85
SMALL_COLUMN = 100  # a lone plain word counts in a column with at most this many values
MAX_COLUMNS_PER_VALUE = 6
MAX_VALUES_PER_PHRASE = 3
QUOTES = frozenset("'\"`‘’“”")

# One hit of `link`: score and whether it came from an alias, per (phrase, value) and column.
_Hits = dict[tuple[str, str], dict[ColumnRef, tuple[float, bool]]]


class Resolver:
    def __init__(self, index: Lookup) -> None:
        self.index = index
        self._profiles = {profile.ref: profile for profile in index.profiles}
        self._schema_names = frozenset(
            fold_plural(normalize(name))
            for ref in self._profiles
            for name in (ref.table, ref.column)
        )

    # Path A

    def resolve(
        self,
        phrase: str,
        *,
        role: Role | None = None,
        columns: Collection[ColumnRef] | None = None,
        question: str = "",
    ) -> Resolution:
        kinds = ROLE_KINDS[role]
        if role == "filter_value" and columns is not None and not any(map(self._indexed, columns)):
            return Unchecked("none of the given columns is indexed")

        found, truncated = self._names(phrase, kinds, columns)
        if truncated:
            return _ask("too_many", phrase, found)
        if not found and "value" in kinds:
            found = self._fuzzy(phrase, columns)

        if not found or found[0].score < REJECT_BELOW:
            return NoMatch(tuple(found[:MAX_SHOWN]))
        best = found[0].score
        if best < RESOLVE_AT:
            close = [c for c in found if c.score >= REJECT_BELOW]
            return _ask("low_confidence", phrase, close[:MAX_SHOWN])

        tied = [c for c in found if best - c.score <= TIE_MARGIN + 1e-9]
        if len(tied) == 1:
            return Resolved(tied[0])
        asked = _content_words(question) - _content_words(phrase)
        overlaps = [len(asked & _target_words(c.target)) for c in tied]
        most = max(overlaps)
        if overlaps.count(most) == 1:
            return Resolved(tied[overlaps.index(most)])
        return _ask(_tie_reason([c.target for c in tied]), phrase, tied)

    def _indexed(self, column: ColumnRef) -> bool:
        profile = self._profiles.get(column)
        return profile is not None and profile.skipped is None

    def _names(
        self,
        phrase: str,
        kinds: frozenset[Kind],
        columns: Collection[ColumnRef] | None,
    ) -> tuple[list[Candidate], bool]:
        """Exact, alias and catalog candidates, best first, and whether a lookup was cut."""
        hits = self.index.exact(phrase, kinds=kinds, columns=columns)
        truncated = hits.truncated
        found = [
            Candidate(e.target, e.surface, ALIAS_SCORE, "alias", e.source)
            if e.is_alias
            else Candidate(e.target, e.surface, 1.0, "exact", e.source)
            for e in hits.entries
        ]
        if not normalize(phrase) and "value" in kinds:
            # Values such as "#" have no words, so only a literal test can find them.
            found += [
                Candidate(ValueTarget(column, phrase), phrase, 1.0, "exact", "database")
                for column in columns or ()
                if self.index.contains(column, phrase)
            ]
        named = kinds - {"value"}
        if named:
            hits = self.index.catalog(phrase, kinds=named, columns=columns)
            truncated = truncated or hits.truncated
            found += [
                Candidate(e.target, e.surface, PARTIAL_SCORE, "partial", e.source)
                for e in hits.entries
            ]
        return _best_per_target(found), truncated

    def _fuzzy(self, phrase: str, columns: Collection[ColumnRef] | None) -> list[Candidate]:
        norm = normalize(phrase)
        return _best_per_target(
            Candidate(e.target, e.surface, _ratio(norm, e), "fuzzy", e.source)
            for e in self.index.similar(phrase, columns=columns).entries
        )

    # Path B

    def link(self, question: str, *, limit: int = 10) -> tuple[Link, ...]:
        words = list(re.finditer(r"[^\W_]+", question))
        hits: _Hits = {}
        used = self._exact_pass(question, words, hits)
        self._similar_pass(words, used, hits)
        return tuple(self._rank(question, hits)[:limit])

    def _exact_pass(self, question: str, words: list[re.Match], hits: _Hits) -> set[int]:
        used: set[int] = set()
        for size in range(min(MAX_SPAN_WORDS, len(words)), 0, -1):
            for start in range(len(words) - size + 1):
                span = range(start, start + size)
                if used.issuperset(span):
                    continue
                parts = [normalize(words[i].group()) for i in span]
                if STOPWORDS.issuperset(parts):
                    continue
                phrase = normalize(" ".join(parts))
                entries = self.index.exact(phrase, kinds={"value"}).entries
                # " s" is the rest of a possessive. Trimming it would skip the lone-word rule.
                plural = phrase.endswith("s") and not phrase.endswith(" s")
                if not entries and len(phrase) > 4 and plural:
                    entries = self.index.exact(phrase[:-1], kinds={"value"}).entries
                if size == 1:
                    entries = self._cued(question, words[start], start == 0, entries)
                for entry in entries:
                    score = ALIAS_SCORE if entry.is_alias else 1.0
                    _add(hits, phrase, entry, score)
                if entries:
                    used.update(span)
        return used

    def _cued(
        self, question: str, match: re.Match, first: bool, entries: Iterable[Entry]
    ) -> list[Entry]:
        """The hits of a lone word that something besides the match itself supports."""
        word = match.group()
        before = question[match.start() - 1 : match.start()]
        after = question[match.end() : match.end() + 1]
        if before in QUOTES and after in QUOTES:
            return list(entries)
        if len(word) < 2:
            return []
        marked = (not first and any(c.isupper() for c in word)) or (
            any(c.isalpha() for c in word) and any(c.isdigit() for c in word)
        )
        schema_word = fold_plural(normalize(word)) in self._schema_names
        return [
            e
            for e in entries
            if marked
            or e.is_alias
            or (not schema_word and self._size(e.target.column) <= SMALL_COLUMN)
        ]

    def _similar_pass(self, words: list[re.Match], used: set[int], hits: _Hits) -> None:
        runs: list[list[int]] = []
        previous = None
        for i, match in enumerate(words):
            word = match.group()
            if i in used or not word[0].isupper() or normalize(word) in STOPWORDS:
                continue
            if previous == i - 1:
                runs[-1].append(i)
            else:
                runs.append([i])
            previous = i

        phrases = [
            normalize(" ".join(words[i].group() for i in run)) for run in runs if run != [0]
        ]
        for phrase in [p for p in phrases if len(p) >= MIN_FUZZY_CHARS][:MAX_FUZZY_RUNS]:
            for entry in self.index.similar(phrase).entries:
                score = _ratio(phrase, entry)
                if score >= LINK_RATIO:
                    _add(hits, phrase, entry, score)

    def _rank(self, question: str, hits: _Hits) -> list[Link]:
        asked = _content_words(question)

        def column_key(item: tuple[ColumnRef, tuple[float, bool]]) -> tuple:
            column, (score, _) = item
            overlap = len(asked & _target_words(ValueTarget(column, "")))
            return (-score, -overlap, self._size(column), column)

        phrases: dict[str, list[tuple[tuple, Link]]] = {}
        for (phrase, value), found in hits.items():
            ranked = sorted(found.items(), key=column_key)[:MAX_COLUMNS_PER_VALUE]
            score, overlap, size, _ = column_key(ranked[0])
            link = Link(
                phrase,
                value,
                tuple(column for column, _ in ranked),
                all(is_alias for _, (_, is_alias) in ranked),
            )
            key = (score, overlap, -len(phrase.split()), size, phrase, value)
            phrases.setdefault(phrase, []).append((key, link))

        kept = [
            pair
            for pairs in phrases.values()
            for pair in sorted(pairs, key=lambda pair: pair[0])[:MAX_VALUES_PER_PHRASE]
        ]
        return [link for _, link in sorted(kept, key=lambda pair: pair[0])]

    def _size(self, column: ColumnRef) -> int:
        return self._profiles[column].indexed_values


def _add(hits: _Hits, phrase: str, entry: Entry, score: float) -> None:
    columns = hits.setdefault((phrase, entry.target.value), {})
    previous = columns.get(entry.target.column)
    if previous is None or score > previous[0]:
        columns[entry.target.column] = (score, entry.is_alias)


def _ratio(norm: str, entry: Entry) -> float:
    return fuzz.ratio(norm, normalize(entry.surface)) / 100


def _best_per_target(candidates: Iterable[Candidate]) -> list[Candidate]:
    best: dict[Target, Candidate] = {}
    for candidate in candidates:
        held = best.get(candidate.target)
        if held is None or candidate.score > held.score:
            best[candidate.target] = candidate
    return sorted(best.values(), key=lambda c: -c.score)


def _content_words(text: str) -> set[str]:
    return {fold_plural(word) for word in normalize(text).split() if word not in STOPWORDS}


def _target_words(target: Target) -> set[str]:
    if isinstance(target, MetricTarget):
        return _content_words(target.name)
    names = (target.column.table, target.column.column)
    return _content_words(" ".join(map(split_identifier, names)))


def _tie_reason(targets: list[Target]) -> Reason:
    if len({target.kind for target in targets}) > 1:
        return "kind_collision"
    if all(isinstance(target, MetricTarget) for target in targets):
        return "metric_collision"
    if len({target.column for target in targets}) > 1:
        return "column_collision"
    return "value_collision"


def _describe(target: Target) -> str:
    # repr escapes line breaks and control characters in stored text.
    if isinstance(target, MetricTarget):
        return f"the metric {target.name!r}"
    column = f"{target.column.table}.{target.column.column}"
    if isinstance(target, ValueTarget):
        return f"{target.value!r} in {column!r}"
    return f"the column {column!r}"


def _ask(reason: Reason, phrase: str, candidates: list[Candidate]) -> NeedsClarification:
    options = [_describe(c.target) for c in candidates[:MAX_SHOWN]]
    if len(candidates) > MAX_SHOWN:
        options.append(f"one of {len(candidates) - MAX_SHOWN} others")
    listed = " or ".join(options)
    if reason == "too_many":
        question = f"{phrase!r} matches too many things. Which table or column do you mean?"
    elif reason == "low_confidence":
        question = f"Did you mean {listed}?"
    else:
        question = f"Which do you mean by {phrase!r}: {listed}?"
    return NeedsClarification(reason, tuple(candidates), question)
