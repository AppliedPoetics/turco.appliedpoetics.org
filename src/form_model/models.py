"""Serializable form-record types."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class SyllableRecord:
    ipa: str
    stressed: bool
    heavy: bool


@dataclass(slots=True)
class WordRecord:
    text: str
    pronunciation_source: str
    syllables: list[SyllableRecord]
    cmu_variants: list[list[str]] = field(default_factory=list)


@dataclass(slots=True)
class ParseRecord:
    pattern: str
    stress: str
    scansion: str
    feet: list[str]
    foot_type: str | None
    score: float
    weight: float | None = None
    beat_count: int | None = None


@dataclass(slots=True)
class LineRecord:
    number: int
    stanza: int
    text: str
    end_word: str | None
    syllable_count: int
    words: list[WordRecord]
    meter: ParseRecord | None
    alternatives: list[ParseRecord]
    rhyme_group: int
    meter_selection: str = "line"
    label_status: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class RhymeLink:
    first_line: int
    second_line: int
    type: str
    distance: float | None
    nucleus_distance: float | None = None
    coda_distance: float | None = None


@dataclass(slots=True)
class StanzaRecord:
    number: int
    lines: list[int]
    rhyme_scheme: str
    rhyme_groups: list[int]
    rhyme_links: list[RhymeLink]
    label_status: str = "hard"
    conflicts: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class PoemStructureRecord:
    stanza_lengths: list[int]
    syllable_pattern: list[int]
    meter_pattern: list[str | None]
    global_rhyme_scheme: str | None
    global_rhyme_groups: list[int]
    global_rhyme_links: list[RhymeLink]
    repeated_lines: list[dict[str, Any]] = field(default_factory=list)
    near_repeated_lines: list[dict[str, Any]] = field(default_factory=list)
    repeated_end_words: list[dict[str, Any]] = field(default_factory=list)
    closing_repetitions: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class FormRecord:
    analyzer: dict[str, Any]
    text: str
    lines: list[LineRecord]
    stanzas: list[StanzaRecord]
    summary: dict[str, Any]
    source: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    poem_structure: PoemStructureRecord | None = None
    form_matches: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = "0.2.0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
