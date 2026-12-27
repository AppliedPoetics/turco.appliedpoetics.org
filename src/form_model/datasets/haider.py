"""Reader for the Haider EPG64 SmallGold TEI meter annotations."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True, slots=True)
class HaiderLine:
    number: int
    text: str
    meter: str


@dataclass(frozen=True, slots=True)
class HaiderPoem:
    identifier: str
    title: str
    author: str
    source_path: Path
    lines: tuple[HaiderLine, ...]

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


def resolve_haider_meter_dir(path: str | Path) -> Path:
    root = Path(path)
    candidates = (
        root,
        root / "meter",
        root / "repo_EPG64" / "meter",
        root / "data" / "English" / "SmallGold" / "repo_EPG64" / "meter",
    )
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.xml")):
            return candidate
    raise FileNotFoundError(f"No Haider meter XML files found beneath {root}")


def read_haider_poem(path: str | Path, *, poem_offset: int = 0) -> list[HaiderPoem]:
    source_path = Path(path)
    root = ET.parse(source_path).getroot()
    author_node = root.find(".//{*}titleStmt/{*}author")
    author = (
        "".join(author_node.itertext()).strip()
        if author_node is not None
        else source_path.stem
    )
    poems: list[HaiderPoem] = []
    for index, poem_node in enumerate(root.findall(".//{*}lg[@type='poem']"), start=1):
        head = poem_node.find("./{*}head")
        title = (
            "".join(head.itertext()).strip() if head is not None else f"Poem {index}"
        )
        lines = tuple(
            HaiderLine(
                number=line_number,
                text="".join(line_node.itertext()).strip(),
                meter=line_node.attrib.get("met", ""),
            )
            for line_number, line_node in enumerate(
                poem_node.findall(".//{*}l"), start=1
            )
        )
        if lines:
            poems.append(
                HaiderPoem(
                    identifier=f"{source_path.stem}:{poem_offset + index}",
                    title=title,
                    author=author,
                    source_path=source_path,
                    lines=lines,
                )
            )
    return poems


def iter_haider_poems(path: str | Path) -> Iterator[HaiderPoem]:
    meter_dir = resolve_haider_meter_dir(path)
    for source_path in sorted(meter_dir.glob("*.xml")):
        yield from read_haider_poem(source_path)
