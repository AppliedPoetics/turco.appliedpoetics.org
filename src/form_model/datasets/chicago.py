"""Reader for the Chicago Rhyming Poetry Corpus raw English files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from form_model.rhyme import canonical_groups, groups_to_scheme


@dataclass(frozen=True, slots=True)
class ChicagoStanza:
    number: int
    lines: tuple[str, ...]
    rhyme: tuple[str, ...]
    poem_rhyme: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def scheme(self) -> str:
        return groups_to_scheme(canonical_groups(self.rhyme))


@dataclass(frozen=True, slots=True)
class ChicagoPoem:
    identifier: str
    title: str
    author: str
    source_path: Path
    stanzas: tuple[ChicagoStanza, ...]


def resolve_chicago_raw_dir(path: str | Path) -> Path:
    root = Path(path)
    for candidate in (root / "english_raw", root):
        if candidate.is_dir() and any(candidate.glob("*.txt")):
            return candidate
    raise FileNotFoundError(f"No Chicago raw text files found beneath {root}")


def expand_rhyme_scheme(tokens: tuple[str, ...], line_count: int) -> tuple[str, ...]:
    """Expand Chicago's starred shorthand to one label per line.

    Each repeated block preserves internal recurrences but receives fresh group
    names: ``a a *`` becomes ``a a b b ...`` and ``a b a b *`` becomes
    ``a b a b c d c d ...``.
    """
    if "*" not in tokens:
        return tokens
    if tokens[-1] != "*" or tokens.count("*") != 1:
        raise ValueError(f"Unsupported starred rhyme scheme: {' '.join(tokens)}")
    block = tokens[:-1]
    if not block:
        raise ValueError("A starred rhyme scheme requires an initial block")
    groups = canonical_groups(block)
    group_count = max(groups)
    expanded: list[str] = []
    repetition = 0
    while len(expanded) < line_count:
        expanded.extend(str(group + repetition * group_count) for group in groups)
        repetition += 1
    return tuple(expanded[:line_count])


def read_chicago_poems(path: str | Path) -> list[ChicagoPoem]:
    source_path = Path(path)
    raw_lines = source_path.read_text(encoding="cp1252", errors="replace").splitlines()
    poems: list[ChicagoPoem] = []
    author = source_path.stem
    title = "Untitled"
    stanzas: list[ChicagoStanza] = []
    stanza_lines: list[str] = []
    local_labels: tuple[str, ...] = ()
    poem_labels: tuple[str, ...] = ()

    def flush_stanza() -> None:
        nonlocal stanza_lines, local_labels, poem_labels
        if stanza_lines:
            stanzas.append(
                ChicagoStanza(
                    number=len(stanzas) + 1,
                    lines=tuple(stanza_lines),
                    rhyme=expand_rhyme_scheme(local_labels, len(stanza_lines)),
                    poem_rhyme=expand_rhyme_scheme(poem_labels, len(stanza_lines)),
                )
            )
        stanza_lines = []
        local_labels = ()
        poem_labels = ()

    def flush_poem() -> None:
        nonlocal stanzas, title
        flush_stanza()
        if stanzas:
            poems.append(
                ChicagoPoem(
                    identifier=f"{source_path.stem}:{len(poems)}",
                    title=title,
                    author=author,
                    source_path=source_path,
                    stanzas=tuple(stanzas),
                )
            )
        stanzas = []
        title = "Untitled"

    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if stripped.startswith("TITLE"):
            flush_poem()
            title = stripped.removeprefix("TITLE").strip() or "Untitled"
        elif stripped.startswith("AUTHOR "):
            author = stripped.removeprefix("AUTHOR ").strip()
        elif stripped.startswith("RHYME-POEM"):
            if stanza_lines:
                flush_stanza()
            poem_labels = tuple(stripped.removeprefix("RHYME-POEM").split())
        elif stripped.startswith("RHYME ") or stripped == "RHYME":
            if stanza_lines:
                flush_stanza()
            local_labels = tuple(stripped.removeprefix("RHYME").split())
        elif not stripped:
            if stanza_lines:
                flush_stanza()
        else:
            stanza_lines.append(stripped)
    flush_poem()
    return poems


def iter_chicago_poems(path: str | Path) -> Iterator[ChicagoPoem]:
    raw_dir = resolve_chicago_raw_dir(path)
    for source_path in sorted(raw_dir.glob("*.txt")):
        yield from read_chicago_poems(source_path)
