"""Prosodic/CMUdict-backed symbolic form analyzer."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from importlib.metadata import version
from typing import Any

from form_model.models import (
    FormRecord,
    LineRecord,
    ParseRecord,
    PoemStructureRecord,
    RhymeLink,
    StanzaRecord,
    SyllableRecord,
    WordRecord,
)
from form_model.poem import Poem, PoemLine
from form_model.pronunciation import CMUDictionary, normalize_word
from form_model.rhyme import (
    complete_link_groups,
    groups_to_scheme,
    hybrid_rhyme_groups,
    rhyme_groups,
)

_REPEATED_CARET_BETWEEN_LETTERS = re.compile(r"(?<=[^\W\d_])\^{2,}(?=[^\W\d_])")
_FOOT_TYPES = {
    "ws": "iambic",
    "sw": "trochaic",
    "wws": "anapestic",
    "sww": "dactylic",
}


def _finite(value: float | None) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


def _foot_type(parse: Any) -> str | None:
    """Use dominant complete feet, falling back to Prosodic's classification."""
    feet = [str(foot) for foot in (parse.feet or [])]
    counts = Counter(_FOOT_TYPES[foot] for foot in feet if foot in _FOOT_TYPES)
    if not counts:
        return parse.foot_type
    first_seen = {
        _FOOT_TYPES[foot]: index
        for index, foot in reversed(list(enumerate(feet)))
        if foot in _FOOT_TYPES
    }
    return min(counts, key=lambda label: (-counts[label], first_seen[label]))


def _normalized_line(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split()).strip(" \t\n\r.,;:!?\"'“”‘’")


class FormAnalyzer:
    """Produce deterministic, JSON-serializable form records for English poems."""

    def __init__(
        self,
        *,
        dictionary: CMUDictionary | None = None,
        rhyme_types: tuple[str, ...] = ("perfect", "slant"),
        max_alternatives: int = 32,
        include_repetition: bool = True,
        slant_nucleus_max: float | None = 0.5,
        rhyme_grouping: str = "hybrid",
        rhyme_merge_min_support: float = 1.0,
        poem_meter: bool = False,
        poem_meter_max_delta: float | None = 1.0,
        poem_structure: bool = True,
        max_global_rhyme_lines: int = 80,
        near_repetition_threshold: float = 0.9,
        named_forms: tuple[str, ...] = (),
    ):
        if not rhyme_types or not set(rhyme_types) <= {"perfect", "slant", "assonance"}:
            raise ValueError(
                "rhyme_types must contain perfect, slant, and/or assonance"
            )
        if max_alternatives < 1:
            raise ValueError("max_alternatives must be positive")
        if slant_nucleus_max is not None and not 0 <= slant_nucleus_max <= 1:
            raise ValueError("slant_nucleus_max must be between zero and one")
        if rhyme_grouping not in {"complete", "hybrid", "transitive"}:
            raise ValueError("rhyme_grouping must be complete, hybrid, or transitive")
        if poem_meter_max_delta is not None and poem_meter_max_delta < 0:
            raise ValueError("poem_meter_max_delta must be non-negative or None")
        if not 0 < rhyme_merge_min_support <= 1:
            raise ValueError("rhyme_merge_min_support must be in (0, 1]")
        if max_global_rhyme_lines < 2:
            raise ValueError("max_global_rhyme_lines must be at least two")
        if not 0 < near_repetition_threshold <= 1:
            raise ValueError("near_repetition_threshold must be in (0, 1]")
        self.dictionary = dictionary or CMUDictionary()
        self.rhyme_types = rhyme_types
        self.max_alternatives = max_alternatives
        self.include_repetition = include_repetition
        self.slant_nucleus_max = slant_nucleus_max
        self.rhyme_grouping = rhyme_grouping
        self.rhyme_merge_min_support = rhyme_merge_min_support
        self.poem_meter = poem_meter
        self.poem_meter_max_delta = poem_meter_max_delta
        self.poem_structure = poem_structure
        self.max_global_rhyme_lines = max_global_rhyme_lines
        self.near_repetition_threshold = near_repetition_threshold
        self.named_forms = named_forms
        self._prosodic: Any = None

    @property
    def prosodic(self) -> Any:
        if self._prosodic is None:
            import prosodic

            self._prosodic = prosodic
        return self._prosodic

    @staticmethod
    def _parse_record(parse: Any, *, weight: float | None = None) -> ParseRecord:
        beat_count = getattr(parse, "num_peaks", None)
        return ParseRecord(
            pattern=str(parse.meter_str or ""),
            stress=str(parse.stress_str or ""),
            scansion=str(parse.scansion or ""),
            feet=[str(foot) for foot in (parse.feet or [])],
            foot_type=_foot_type(parse),
            score=float(parse.score),
            weight=weight,
            beat_count=int(beat_count) if beat_count is not None else None,
        )

    def _words(self, line: Any) -> list[WordRecord]:
        words: list[WordRecord] = []
        for token in line.wordtokens:
            wordform = token.wordform
            if wordform is None:
                continue
            text = token.txt.strip()
            words.append(
                WordRecord(
                    text=text,
                    pronunciation_source=wordform.ipa_origin or "unavailable",
                    syllables=[
                        SyllableRecord(
                            ipa=str(syllable.ipa),
                            stressed=bool(syllable.is_stressed),
                            heavy=bool(syllable.is_heavy),
                        )
                        for syllable in wordform.syllables
                    ],
                    cmu_variants=[
                        list(variant) for variant in self.dictionary.lookup(text)
                    ],
                )
            )
        return words

    @staticmethod
    def _unique_parses(line: Any) -> list[Any]:
        """Keep the best-scoring first occurrence of each meter pattern."""
        by_pattern: dict[str, Any] = {}
        for parse in line.parses.unbounded:
            pattern = str(parse.meter_str or "")
            if pattern not in by_pattern or float(parse.score) < float(
                by_pattern[pattern].score
            ):
                by_pattern[pattern] = parse
        return list(by_pattern.values())

    def _alternatives(self, line: Any) -> tuple[list[ParseRecord], int]:
        unique = self._unique_parses(line)
        if not unique:
            return [], 0

        # Keep the best parse, then representatives of every foot family and
        # pattern length, then fill by the original score ordering.
        retained = unique[:1]
        for key in (_foot_type, lambda parse: len(str(parse.meter_str or ""))):
            seen = {key(parse) for parse in retained}
            for parse in unique:
                value = key(parse)
                if value not in seen:
                    retained.append(parse)
                    seen.add(value)
                if len(retained) >= self.max_alternatives:
                    break
            if len(retained) >= self.max_alternatives:
                break
        retained_ids = {id(parse) for parse in retained}
        retained.extend(parse for parse in unique if id(parse) not in retained_ids)
        retained = retained[: self.max_alternatives]

        best_score = min(float(parse.score) for parse in retained)
        raw_weights = [
            math.exp(-(float(parse.score) - best_score)) for parse in retained
        ]
        total = sum(raw_weights)
        return [
            self._parse_record(parse, weight=weight / total)
            for parse, weight in zip(retained, raw_weights, strict=True)
        ], len(unique)

    def _select_meter(
        self,
        prosodic_text: Any,
    ) -> tuple[list[Any], list[str], dict[str, Any] | None]:
        candidates = [self._unique_parses(line) for line in prosodic_text.lines]
        best = [line.best_parse for line in prosodic_text.lines]
        if not self.poem_meter or len(best) < 3:
            return best, ["line"] * len(best), None

        def support(
            key: Any, candidates_subset: list[list[Any]] | None = None
        ) -> tuple[Any, float, float]:
            subsets = candidates_subset if candidates_subset is not None else candidates
            values = sorted(
                {
                    value
                    for line_candidates in subsets
                    for parse in line_candidates
                    if (value := key(parse)) is not None
                },
                key=str,
            )
            if not values:
                return None, 0.0, 0.0
            scored = []
            for value in values:
                total = 0.0
                present = 0
                for line_candidates in subsets:
                    if not line_candidates:
                        continue
                    line_best = min(float(parse.score) for parse in line_candidates)
                    matching = [
                        float(parse.score)
                        for parse in line_candidates
                        if key(parse) == value
                    ]
                    if matching:
                        present += 1
                        total += math.exp(-(min(matching) - line_best))
                scored.append((total / len(subsets), present / len(subsets), value))
            best_support, coverage, value = max(
                scored, key=lambda item: (item[0], item[1])
            )
            return value, best_support, coverage

        family, family_support, family_coverage = support(_foot_type)
        if family is None or family_support < 0.6 or family_coverage < 0.5:
            return best, ["line"] * len(best), None

        family_candidates = [
            [parse for parse in line_candidates if _foot_type(parse) == family]
            for line_candidates in candidates
        ]
        length, length_support, length_coverage = support(
            lambda parse: len(str(parse.meter_str or "")),
            family_candidates,
        )
        use_length = length_support >= 0.75 and length_coverage >= 0.5

        selected: list[Any] = []
        selections: list[str] = []
        for fallback, line_candidates in zip(best, candidates, strict=True):
            choices = [
                parse for parse in line_candidates if _foot_type(parse) == family
            ]
            if use_length:
                length_choices = [
                    parse
                    for parse in choices
                    if len(str(parse.meter_str or "")) == length
                ]
                if length_choices:
                    choices = length_choices
            if not choices:
                selected.append(fallback)
                selections.append("line")
                continue
            chosen = min(choices, key=lambda parse: float(parse.score))
            if (
                fallback is not None
                and self.poem_meter_max_delta is not None
                and float(chosen.score) - float(fallback.score)
                > self.poem_meter_max_delta
            ):
                selected.append(fallback)
                selections.append("line")
                continue
            selected.append(chosen)
            selections.append(
                "line"
                if fallback is not None
                and str(fallback.meter_str) == str(chosen.meter_str)
                else "poem_consensus"
            )
        consensus = {
            "foot_type": family,
            "support": family_support,
            "coverage": family_coverage,
            "pattern_length": length if use_length else None,
            "pattern_length_support": length_support if use_length else None,
            "pattern_length_coverage": length_coverage if use_length else None,
        }
        return selected, selections, consensus

    def _rhyme_link(
        self,
        first: int,
        second: int,
        poem: Poem,
        prosodic_text: Any,
        cache: dict[tuple[int, int], RhymeLink | None],
    ) -> RhymeLink | None:
        key = (first, second)
        if key in cache:
            return cache[key]
        first_word = poem.lines[first].end_word
        second_word = poem.lines[second].end_word
        link = None
        if (
            self.include_repetition
            and first_word
            and second_word
            and normalize_word(first_word) == normalize_word(second_word)
        ):
            link = RhymeLink(first + 1, second + 1, "repetition", 0.0, 0.0, 0.0)
            cache[key] = link
            return link

        first_line = prosodic_text.lines[first]
        second_line = prosodic_text.lines[second]
        relation = first_line.rime_type(second_line)
        if relation not in self.rhyme_types:
            cache[key] = None
            return None

        nucleus = coda = None
        if first_line.wordforms_nopunc and second_line.wordforms_nopunc:
            nucleus, coda = first_line.wordforms_nopunc[-1].rime_distance_nc(
                second_line.wordforms_nopunc[-1]
            )
        if (
            relation == "slant"
            and self.slant_nucleus_max is not None
            and (
                nucleus is None
                or not math.isfinite(nucleus)
                or nucleus > self.slant_nucleus_max
            )
        ):
            cache[key] = None
            return None
        link = RhymeLink(
            first_line=first + 1,
            second_line=second + 1,
            type=str(relation),
            distance=_finite(float(first_line.rime_distance(second_line))),
            nucleus_distance=_finite(nucleus),
            coda_distance=_finite(coda),
        )
        cache[key] = link
        return link

    def _group_stanza_rhymes(
        self,
        stanza_lines: list[PoemLine],
        links: list[RhymeLink],
    ) -> tuple[list[int], list[dict[str, Any]]]:
        indices = [line.number - 1 for line in stanza_lines]
        local_links = [
            (indices.index(link.first_line - 1), indices.index(link.second_line - 1))
            for link in links
        ]
        if self.rhyme_grouping == "transitive":
            return rhyme_groups(len(indices), local_links), []
        if self.rhyme_grouping == "hybrid":
            strong = [
                (
                    indices.index(link.first_line - 1),
                    indices.index(link.second_line - 1),
                )
                for link in links
                if link.type in {"perfect", "repetition"}
            ]
            weak = [
                (
                    indices.index(link.first_line - 1),
                    indices.index(link.second_line - 1),
                )
                for link in links
                if link.type not in {"perfect", "repetition"}
            ]
            groups, conflicts = hybrid_rhyme_groups(
                len(indices), strong, weak, self.rhyme_merge_min_support
            )
        else:
            groups, conflicts = complete_link_groups(len(indices), local_links)
        for conflict in conflicts:
            conflict["line"] = indices[conflict["line"] - 1] + 1
        return groups, conflicts

    def _poem_structure(
        self,
        poem: Poem,
        prosodic_text: Any,
        lines: list[LineRecord],
        rhyme_cache: dict[tuple[int, int], RhymeLink | None],
        warnings: list[dict[str, Any]],
        rhyme: bool,
    ) -> PoemStructureRecord:
        line_groups: dict[str, list[int]] = {}
        end_groups: dict[str, list[int]] = {}
        for line in poem.lines:
            line_groups.setdefault(_normalized_line(line.text), []).append(line.number)
            if line.end_word:
                end_groups.setdefault(normalize_word(line.end_word), []).append(
                    line.number
                )

        repeated_lines = [
            {
                "text": poem.lines[numbers[0] - 1].text,
                "lines": numbers,
                "stanzas": sorted(
                    {poem.lines[number - 1].stanza for number in numbers}
                ),
                "cross_stanza": len(
                    {poem.lines[number - 1].stanza for number in numbers}
                )
                > 1,
            }
            for _, numbers in sorted(line_groups.items(), key=lambda item: item[1])
            if len(numbers) > 1
        ]
        repeated_end_words = [
            {
                "word": poem.lines[numbers[0] - 1].end_word,
                "lines": numbers,
                "stanzas": sorted(
                    {poem.lines[number - 1].stanza for number in numbers}
                ),
                "cross_stanza": len(
                    {poem.lines[number - 1].stanza for number in numbers}
                )
                > 1,
            }
            for _, numbers in sorted(end_groups.items(), key=lambda item: item[1])
            if len(numbers) > 1
        ]
        final_stanza = poem.lines[-1].stanza
        closing_repetitions = [
            {
                "line": number,
                "matches": [
                    other
                    for other in item["lines"]
                    if other != number and poem.lines[other - 1].stanza < final_stanza
                ],
            }
            for item in repeated_lines
            for number in item["lines"]
            if poem.lines[number - 1].stanza == final_stanza
            and any(
                poem.lines[other - 1].stanza < final_stanza for other in item["lines"]
            )
        ]

        near_repeated: list[dict[str, Any]] = []
        if len(poem.lines) <= self.max_global_rhyme_lines:
            for first in range(len(poem.lines)):
                for second in range(first + 1, len(poem.lines)):
                    first_line, second_line = poem.lines[first], poem.lines[second]
                    if first_line.stanza == second_line.stanza:
                        continue
                    first_normalized = _normalized_line(first_line.text)
                    second_normalized = _normalized_line(second_line.text)
                    if first_normalized == second_normalized:
                        continue
                    similarity = SequenceMatcher(
                        None, first_normalized, second_normalized
                    ).ratio()
                    if similarity >= self.near_repetition_threshold:
                        near_repeated.append(
                            {
                                "first_line": first + 1,
                                "second_line": second + 1,
                                "similarity": similarity,
                            }
                        )

        global_scheme = None
        global_groups: list[int] = []
        global_links: list[RhymeLink] = []
        if not rhyme:
            pass
        elif self.max_global_rhyme_lines < len(poem.lines):
            warnings.append(
                {
                    "code": "global_rhyme_skipped",
                    "line_count": len(poem.lines),
                    "maximum": self.max_global_rhyme_lines,
                }
            )
        else:
            for first in range(len(poem.lines)):
                for second in range(first + 1, len(poem.lines)):
                    link = self._rhyme_link(
                        first, second, poem, prosodic_text, rhyme_cache
                    )
                    if link is not None:
                        global_links.append(link)
            if self.rhyme_grouping == "complete":
                global_groups, _ = complete_link_groups(
                    len(poem.lines),
                    [
                        (link.first_line - 1, link.second_line - 1)
                        for link in global_links
                    ],
                )
            elif self.rhyme_grouping == "hybrid":
                global_groups, _ = hybrid_rhyme_groups(
                    len(poem.lines),
                    [
                        (link.first_line - 1, link.second_line - 1)
                        for link in global_links
                        if link.type in {"perfect", "repetition"}
                    ],
                    [
                        (link.first_line - 1, link.second_line - 1)
                        for link in global_links
                        if link.type not in {"perfect", "repetition"}
                    ],
                    self.rhyme_merge_min_support,
                )
            else:
                global_groups = rhyme_groups(
                    len(poem.lines),
                    [
                        (link.first_line - 1, link.second_line - 1)
                        for link in global_links
                    ],
                )
            global_scheme = groups_to_scheme(global_groups)
        return PoemStructureRecord(
            stanza_lengths=[len(stanza) for stanza in poem.stanzas],
            syllable_pattern=[line.syllable_count for line in lines],
            meter_pattern=[
                line.meter.pattern if line.meter else None for line in lines
            ],
            global_rhyme_scheme=global_scheme,
            global_rhyme_groups=global_groups,
            global_rhyme_links=global_links,
            repeated_lines=repeated_lines,
            near_repeated_lines=near_repeated,
            repeated_end_words=repeated_end_words,
            closing_repetitions=closing_repetitions,
        )

    def analyze(
        self,
        text: str,
        *,
        source: dict[str, Any] | None = None,
        meter: bool = True,
        rhyme: bool = True,
        poem_structure: bool | None = None,
    ) -> FormRecord:
        poem = Poem.from_text(text)
        if not poem.lines:
            raise ValueError("A form record requires at least one non-empty line")

        warnings: list[dict[str, Any]] = []
        try:
            prosodic_text = self.prosodic.Text(text)
            prosodic_line_count = len(prosodic_text.lines)
        except ValueError:
            sanitized = _REPEATED_CARET_BETWEEN_LETTERS.sub("", text)
            if sanitized == text:
                raise
            warning_lines = [
                line.number
                for line in poem.lines
                if _REPEATED_CARET_BETWEEN_LETTERS.search(line.text)
            ]
            warnings.append(
                {
                    "code": "prosodic_input_sanitized",
                    "reason": "repeated_caret_between_letters",
                    "replacement": "",
                    "lines": warning_lines,
                    "original_text_preserved": True,
                }
            )
            prosodic_text = self.prosodic.Text(sanitized)
            prosodic_line_count = len(prosodic_text.lines)
        if prosodic_line_count != len(poem.lines):
            raise RuntimeError(
                f"Line alignment failed: input has {len(poem.lines)}, "
                f"Prosodic has {prosodic_line_count}"
            )
        selected_parses: list[Any] = [None] * len(poem.lines)
        selections = ["not_analyzed"] * len(poem.lines)
        consensus = None
        if meter:
            prosodic_text.parse()
            selected_parses, selections, consensus = self._select_meter(prosodic_text)

        lines: list[LineRecord] = []
        for index, (original, prosodic_line) in enumerate(
            zip(poem.lines, prosodic_text.lines, strict=True)
        ):
            words = self._words(prosodic_line)
            best_parse = selected_parses[index]
            alternatives: list[ParseRecord] = []
            if meter:
                alternatives, alternative_count = self._alternatives(prosodic_line)
                if alternative_count > len(alternatives):
                    warnings.append(
                        {
                            "code": "alternatives_truncated",
                            "line": original.number,
                            "retained": len(alternatives),
                            "total": alternative_count,
                        }
                    )
                if best_parse is None:
                    warnings.append(
                        {"code": "no_metrical_parse", "line": original.number}
                    )
            parse_record = (
                self._parse_record(best_parse) if best_parse is not None else None
            )
            syllable_count = (
                len(parse_record.stress)
                if parse_record is not None
                else sum(len(word.syllables) for word in words)
            )
            lines.append(
                LineRecord(
                    number=original.number,
                    stanza=original.stanza,
                    text=original.text,
                    end_word=original.end_word,
                    syllable_count=syllable_count,
                    words=words,
                    meter=parse_record,
                    alternatives=alternatives,
                    rhyme_group=0,
                    meter_selection=selections[index],
                )
            )

        stanzas: list[StanzaRecord] = []
        rhyme_cache: dict[tuple[int, int], RhymeLink | None] = {}
        conflicted_lines: set[int] = set()
        for stanza_lines in poem.stanzas:
            indices = [line.number - 1 for line in stanza_lines]
            rhyme_links: list[RhymeLink] = []
            if rhyme:
                for local_first, first in enumerate(indices):
                    for second in indices[local_first + 1 :]:
                        link = self._rhyme_link(
                            first, second, poem, prosodic_text, rhyme_cache
                        )
                        if link is not None:
                            rhyme_links.append(link)
                groups, conflicts = self._group_stanza_rhymes(stanza_lines, rhyme_links)
                scheme = groups_to_scheme(groups)
                conflicted_lines.update(conflict["line"] for conflict in conflicts)
            else:
                groups, conflicts, scheme = [0] * len(indices), [], ""
            for conflict in conflicts:
                warnings.append(
                    {
                        "code": "rhyme_group_conflict",
                        "stanza": stanza_lines[0].stanza,
                        "details": conflict,
                    }
                )
            for index, group in zip(indices, groups, strict=True):
                lines[index].rhyme_group = group
            stanzas.append(
                StanzaRecord(
                    number=stanza_lines[0].stanza,
                    lines=[line.number for line in stanza_lines],
                    rhyme_scheme=scheme,
                    rhyme_groups=groups,
                    rhyme_links=rhyme_links,
                    conflicts=conflicts,
                )
            )

        for line in lines:
            if not meter:
                meter_status = "not_analyzed"
            elif line.meter is None:
                meter_status = "abstain"
            elif line.meter_selection == "poem_consensus":
                meter_status = "soft"
            else:
                distinct_scores = {parse.score for parse in line.alternatives}
                meter_status = (
                    "soft" if len(distinct_scores) < len(line.alternatives) else "hard"
                )
            if not rhyme:
                rhyme_status = "not_analyzed"
            elif line.number in conflicted_lines:
                rhyme_status = "abstain"
            else:
                stanza = stanzas[line.stanza - 1]
                relations = {
                    link.type
                    for link in stanza.rhyme_links
                    if line.number in {link.first_line, link.second_line}
                }
                if relations & {"slant", "assonance"}:
                    rhyme_status = "soft"
                elif relations & {"perfect", "repetition"}:
                    rhyme_status = "hard"
                else:
                    rhyme_status = "soft"
            line.label_status = {"meter": meter_status, "rhyme": rhyme_status}
        for stanza in stanzas:
            statuses = [
                lines[number - 1].label_status["rhyme"] for number in stanza.lines
            ]
            stanza.label_status = (
                "abstain"
                if "abstain" in statuses
                else "soft"
                if "soft" in statuses
                else "hard"
            )

        structure = None
        include_structure = (
            self.poem_structure if poem_structure is None else poem_structure
        )
        if include_structure:
            structure = self._poem_structure(
                poem, prosodic_text, lines, rhyme_cache, warnings, rhyme
            )

        meter_patterns = Counter(
            line.meter.pattern
            for line in lines
            if line.meter is not None and line.meter.pattern
        )
        foot_types = Counter(
            line.meter.foot_type
            for line in lines
            if line.meter is not None and line.meter.foot_type is not None
        )
        syllable_counts = Counter(line.syllable_count for line in lines)
        pronunciation_sources = Counter(
            word.pronunciation_source for line in lines for word in line.words
        )
        word_count = sum(len(line.words) for line in lines)
        cmu_count = sum(
            bool(word.cmu_variants) for line in lines for word in line.words
        )
        summary: dict[str, Any] = {
            "line_count": len(lines),
            "stanza_count": len(stanzas),
            "word_count": word_count,
            "syllable_counts": {
                str(count): frequency
                for count, frequency in sorted(syllable_counts.items())
            },
            "dominant_meter_pattern": meter_patterns.most_common(1)[0][0]
            if meter_patterns
            else None,
            "dominant_foot_type": foot_types.most_common(1)[0][0]
            if foot_types
            else None,
            "rhyme_scheme": "/".join(stanza.rhyme_scheme for stanza in stanzas)
            if rhyme
            else None,
            "meter_consensus": consensus,
            "coverage": {
                "meter_lines": sum(line.meter is not None for line in lines),
                "cmu_words": cmu_count,
                "pronunciation_sources": dict(sorted(pronunciation_sources.items())),
            },
            "label_status_counts": {
                dimension: dict(
                    sorted(
                        Counter(line.label_status[dimension] for line in lines).items()
                    )
                )
                for dimension in ("meter", "rhyme")
            },
            "alternative_parse_weighting": (
                "softmax(-score) over retained, pattern-deduplicated Prosodic parses; "
                "heuristic analyzer ambiguity, not calibrated probability"
            ),
        }
        record = FormRecord(
            analyzer={
                "name": "form-model",
                "version": "0.6.0",
                "prosodic_version": version("prosodic"),
                "rhyme_types": list(self.rhyme_types),
                "include_repetition": self.include_repetition,
                "slant_nucleus_max": self.slant_nucleus_max,
                "rhyme_grouping": self.rhyme_grouping,
                "rhyme_merge_min_support": self.rhyme_merge_min_support,
                "poem_meter": self.poem_meter,
                "poem_meter_max_delta": self.poem_meter_max_delta,
                "poem_structure": include_structure,
            },
            text=text,
            lines=lines,
            stanzas=stanzas,
            summary=summary,
            source=source or {},
            warnings=warnings,
            poem_structure=structure,
        )
        if self.named_forms:
            from form_model.form_specs import evaluate_named_forms

            record.form_matches = [
                match.to_dict()
                for match in evaluate_named_forms(record, self.named_forms)
            ]
        return record
