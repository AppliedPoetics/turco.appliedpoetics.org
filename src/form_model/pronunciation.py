"""CMUdict lookup and ARPABET rhyme primitives."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from importlib.resources import files

_VOWELS = frozenset(
    {
        "AA",
        "AE",
        "AH",
        "AO",
        "AW",
        "AY",
        "EH",
        "ER",
        "EY",
        "IH",
        "IY",
        "OW",
        "OY",
        "UH",
        "UW",
    }
)


def base_phone(phone: str) -> str:
    return phone.rstrip("012")


def normalize_word(word: str) -> str:
    normalized = unicodedata.normalize("NFKC", word).strip().lower()
    return normalized.replace("’", "'").replace("‘", "'")


class CMUDictionary:
    """Read the vendored upstream CMUdict data, not the GPLv3 PyPI wrapper."""

    def __init__(self, entries: Mapping[str, Sequence[Sequence[str]]] | None = None):
        self._entries = entries

    @staticmethod
    def _load_entries() -> dict[str, list[tuple[str, ...]]]:
        entries: dict[str, list[tuple[str, ...]]] = {}
        resource = files("form_model").joinpath("resources/cmudict/cmudict.dict")
        with resource.open("r", encoding="utf-8") as source:
            for raw_line in source:
                line = raw_line.strip()
                if not line or line.startswith(";;;"):
                    continue
                word, *phones = line.split()
                word = re.sub(r"\(\d+\)$", "", word).lower()
                entries.setdefault(word, []).append(tuple(phones))
        return entries

    @property
    def entries(self) -> Mapping[str, Sequence[Sequence[str]]]:
        if self._entries is None:
            self._entries = self._load_entries()
        return self._entries

    def lookup(self, word: str) -> list[tuple[str, ...]]:
        normalized = normalize_word(word)
        variants = self.entries.get(normalized)
        if variants is None and "-" in normalized:
            variants = self.entries.get(normalized.replace("-", ""))
        if variants is None:
            return []
        return [tuple(variant) for variant in variants]


def rime(phones: Sequence[str]) -> tuple[str, ...]:
    """Extract a rime from the primary-stressed vowel through the word end.

    If no primary stress is marked, secondary stress and finally the last vowel
    are used. Stress markers are removed so equivalent vowels compare equally.
    """
    vowel_indices = [
        index for index, phone in enumerate(phones) if base_phone(phone) in _VOWELS
    ]
    if not vowel_indices:
        return ()
    start = next(
        (index for index in vowel_indices if phones[index].endswith("1")), None
    )
    if start is None:
        start = next(
            (index for index in vowel_indices if phones[index].endswith("2")), None
        )
    if start is None:
        start = vowel_indices[-1]
    return tuple(base_phone(phone) for phone in phones[start:])


def _vowel_sequence(phones: Sequence[str]) -> tuple[str, ...]:
    return tuple(phone for phone in phones if phone in _VOWELS)


def _coda(phones: Sequence[str]) -> tuple[str, ...]:
    if not phones:
        return ()
    vowels = [index for index, phone in enumerate(phones) if phone in _VOWELS]
    if not vowels:
        return ()
    return tuple(phone for phone in phones[vowels[-1] + 1 :] if phone not in _VOWELS)


def classify_cmu_rhyme(
    first: Sequence[Sequence[str]],
    second: Sequence[Sequence[str]],
) -> str | None:
    """Return the strongest ARPABET rhyme relation across pronunciation variants."""
    best: str | None = None
    rank = {None: 0, "assonance": 1, "slant": 2, "perfect": 3}
    for first_variant in first:
        first_rime = rime(first_variant)
        if not first_rime:
            continue
        for second_variant in second:
            second_rime = rime(second_variant)
            if not second_rime:
                continue
            if first_rime == second_rime:
                return "perfect"
            relation = None
            if _coda(first_rime) and _coda(first_rime) == _coda(second_rime):
                relation = "slant"
            elif _vowel_sequence(first_rime) == _vowel_sequence(second_rime):
                relation = "assonance"
            if rank[relation] > rank[best]:
                best = relation
    return best
