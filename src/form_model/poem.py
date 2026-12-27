"""Plain-text poem parsing that preserves stanza breaks and line numbers."""

from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", re.UNICODE)


@dataclass(frozen=True, slots=True)
class PoemLine:
    number: int
    stanza: int
    text: str

    @property
    def end_word(self) -> str | None:
        words = _WORD.findall(self.text)
        return words[-1] if words else None


@dataclass(frozen=True, slots=True)
class Poem:
    lines: tuple[PoemLine, ...]

    @classmethod
    def from_text(cls, text: str) -> "Poem":
        lines: list[PoemLine] = []
        stanza = 1
        pending_break = False
        for raw_line in text.splitlines():
            if not raw_line.strip():
                pending_break = bool(lines)
                continue
            if pending_break:
                stanza += 1
                pending_break = False
            lines.append(PoemLine(len(lines) + 1, stanza, raw_line.strip()))
        return cls(tuple(lines))

    @property
    def stanzas(self) -> list[list[PoemLine]]:
        grouped: list[list[PoemLine]] = []
        for line in self.lines:
            while len(grouped) < line.stanza:
                grouped.append([])
            grouped[line.stanza - 1].append(line)
        return grouped


def last_word(text: str) -> str | None:
    """Return the final lexical token, ignoring trailing punctuation."""
    return PoemLine(1, 1, text).end_word
