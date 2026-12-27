"""Deterministic dictionary-word realizer and single-constraint mutations."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from form_model.grammar import GenerativeFormSpec, LineSpec
from form_model.pronunciation import CMUDictionary, normalize_word, rime


@dataclass(frozen=True, slots=True)
class WordCandidate:
    word: str
    phones: tuple[str, ...]
    stress: str
    rime: tuple[str, ...]


class PronunciationIndex:
    """Index one-syllable CMUdict candidates for constrained realization."""

    def __init__(self, dictionary: CMUDictionary | None = None):
        dictionary = dictionary or CMUDictionary()
        self.by_stress: dict[str, list[WordCandidate]] = defaultdict(list)
        self.by_rime: dict[tuple[str, ...], list[WordCandidate]] = defaultdict(list)
        self.by_word: dict[str, list[WordCandidate]] = defaultdict(list)
        seen = set()
        for word, variants in dictionary.entries.items():
            if not word.isascii() or not word.isalpha():
                continue
            for phones in variants:
                phones = tuple(phones)
                stresses = [int(phone[-1]) for phone in phones if phone[-1].isdigit()]
                if not stresses:
                    continue
                stress = "".join("+" if value else "-" for value in stresses)
                if len(stress) != 1:
                    continue
                candidate = WordCandidate(word, phones, stress, rime(phones))
                key = (word, phones)
                if key in seen:
                    continue
                seen.add(key)
                self.by_stress[stress].append(candidate)
                self.by_rime[candidate.rime].append(candidate)
                self.by_word[word].append(candidate)
        for candidates in (self.by_stress, self.by_rime, self.by_word):
            for key in candidates:
                candidates[key].sort(
                    key=lambda candidate: (candidate.word, candidate.phones)
                )
        if not self.by_stress or not self.by_rime:
            raise RuntimeError("No one-syllable pronunciation candidates are available")


@dataclass(frozen=True, slots=True)
class RealizedLine:
    number: int
    text: str
    spec: LineSpec


@dataclass(frozen=True, slots=True)
class RealizedPoem:
    spec: GenerativeFormSpec
    lines: tuple[RealizedLine, ...]
    seed: int

    @property
    def text(self) -> str:
        stanza_text = []
        offset = 0
        for stanza in self.spec.stanzas:
            stanza_text.append(
                "\n".join(
                    self.lines[offset + index].text
                    for index in range(len(stanza.lines))
                )
            )
            offset += len(stanza.lines)
        return "\n\n".join(stanza_text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "seed": self.seed,
            "text": self.text,
            "lines": [
                {
                    "number": line.number,
                    "text": line.text,
                    "syllables": line.spec.syllables,
                    "stress": line.spec.stress,
                    "rhyme": line.spec.rhyme,
                    "repeat_of": line.spec.repeat_of,
                }
                for line in self.lines
            ],
        }


@dataclass(frozen=True, slots=True)
class NearMiss:
    spec: GenerativeFormSpec
    text: str
    mutation: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "text": self.text,
            "mutation": self.mutation,
        }


class TemplatedRealizer:
    _word_lines: dict[str, Any] = {}
    _candidate_results: dict[tuple[str, tuple[str, ...], str], bool] = {}
    _parsed_lines: dict[str, Any] = {}
    _default_index: PronunciationIndex | None = None

    def __init__(self, index: PronunciationIndex | None = None):
        if index is None and self._default_index is None:
            self._default_index = PronunciationIndex()
        self.index = index or self._default_index
        self._prosodic: Any = None

    @property
    def prosodic(self) -> Any:
        if self._prosodic is None:
            import prosodic

            self._prosodic = prosodic
        return self._prosodic

    def _word_line(self, word: str) -> Any:
        if word not in self._word_lines:
            if len(self._word_lines) >= 4096:
                self._word_lines.pop(next(iter(self._word_lines)))
            self._word_lines[word] = self.prosodic.Text(word).line1
        return self._word_lines[word]

    def _candidate_matches(self, candidate: WordCandidate) -> bool:
        key = (candidate.word, candidate.phones, candidate.stress)
        if key not in self._candidate_results:
            if len(self._candidate_results) >= 8192:
                self._candidate_results.pop(next(iter(self._candidate_results)))
            line = self._word_line(candidate.word)
            forms = [
                token.wordform
                for token in line.wordtokens
                if token.wordform is not None
            ]
            self._candidate_results[key] = bool(
                len(forms) == 1
                and len(forms[0].syllables) == 1
                and (forms[0].syllables[0].is_stressed == (candidate.stress == "+"))
            )
        return self._candidate_results[key]

    def _filler_candidate(self, rng: random.Random, stress: str) -> WordCandidate:
        for _ in range(100):
            candidate = rng.choice(self.index.by_stress[stress])
            if self._candidate_matches(candidate):
                return candidate
        raise RuntimeError(f"No Prosodic-compatible filler for stress {stress}")

    def _line_matches(self, text: str, spec: LineSpec) -> bool:
        if text not in self._parsed_lines:
            if len(self._parsed_lines) >= 4096:
                self._parsed_lines.pop(next(iter(self._parsed_lines)))
            line = self.prosodic.Text(text).line1
            line.parse()
            self._parsed_lines[text] = line
        parse = self._parsed_lines[text].best_parse
        return bool(
            parse is not None
            and len(parse.stress_str) == spec.syllables
            and (spec.stress is None or parse.stress_str == spec.stress)
        )

    def _perfect_family(self, candidates: list[WordCandidate]) -> bool:
        if len({candidate.word for candidate in candidates}) != len(candidates):
            return False
        if not all(self._candidate_matches(candidate) for candidate in candidates):
            return False
        lines = [self._word_line(candidate.word) for candidate in candidates]
        return all(
            first.rime_type(second) == "perfect"
            for index, first in enumerate(lines)
            for second in lines[index + 1 :]
        )

    def _distinct_family(
        self,
        candidates: list[WordCandidate],
        others: list[WordCandidate],
    ) -> bool:
        if not others:
            return True
        first_lines = [self._word_line(candidate.word) for candidate in candidates]
        other_lines = [self._word_line(candidate.word) for candidate in others]
        return all(
            first.rime_type(second) is None
            for first in first_lines
            for second in other_lines
        )

    @staticmethod
    def _final_stress(line: LineSpec) -> str:
        return line.stress[-1] if line.stress else "+"

    def realize(self, spec: GenerativeFormSpec, *, seed: int = 0) -> RealizedPoem:
        rng = random.Random(seed)
        end_words: dict[int, WordCandidate] = {}
        selected_rhyme_candidates: list[WordCandidate] = []
        for label in sorted(spec.rhyme_groups):
            occurrences = [
                (number, line)
                for number, line in spec.numbered_lines
                if line.rhyme == label and line.repeat_of is None
            ]
            stresses = {
                self._final_stress(line)
                for number, line in spec.numbered_lines
                if line.rhyme == label
            }
            if len(stresses) != 1:
                raise ValueError(
                    f"Rhyme group {label!r} has incompatible final stresses"
                )
            stress = stresses.pop()
            families = [
                candidates
                for candidates in self.index.by_rime.values()
                if len({candidate.word for candidate in candidates}) >= len(occurrences)
                and all(candidate.stress == stress for candidate in candidates)
            ]
            if not families:
                raise ValueError(f"No rhyme family can realize group {label!r}")
            rng.shuffle(families)
            chosen = None
            for family in families[:200]:
                attempt = rng.sample(family, len(occurrences))
                if self._perfect_family(attempt) and self._distinct_family(
                    attempt, selected_rhyme_candidates
                ):
                    chosen = attempt
                    break
            if chosen is None:
                raise ValueError(
                    f"No Prosodic-compatible rhyme family can realize group {label!r}"
                )
            for (number, _), candidate in zip(occurrences, chosen, strict=True):
                end_words[number] = candidate
            selected_rhyme_candidates.extend(chosen)

        lines: list[RealizedLine] = []
        for number, line_spec in spec.numbered_lines:
            if line_spec.repeat_of is not None:
                text = lines[line_spec.repeat_of - 1].text
            else:
                for _ in range(100):
                    words = []
                    for position in range(line_spec.syllables):
                        if position == line_spec.syllables - 1 and line_spec.rhyme:
                            candidate = end_words[number]
                        else:
                            stress = (
                                line_spec.stress[position]
                                if line_spec.stress is not None
                                else "-"
                            )
                            candidate = self._filler_candidate(rng, stress)
                        words.append(candidate.word)
                    text = " ".join(words)
                    if self._line_matches(text, line_spec):
                        break
                else:
                    raise ValueError(
                        f"Could not realize line {number} within "
                        "pronunciation constraints"
                    )
            lines.append(RealizedLine(number, text, line_spec))
        return RealizedPoem(spec, tuple(lines), seed)

    def _rimes_for_word(self, word: str) -> set[tuple[str, ...]]:
        return {
            candidate.rime
            for candidate in self.index.by_word.get(normalize_word(word), [])
        }

    def _distinct_from_end_words(
        self,
        candidate: WordCandidate,
        words: list[str],
    ) -> bool:
        candidate_line = self._word_line(candidate.word)
        return all(
            candidate_line.rime_type(self._word_line(word)) is None for word in words
        )

    def mutate(
        self,
        poem: RealizedPoem,
        constraint: str,
        *,
        line_number: int | None = None,
    ) -> NearMiss:
        rng = random.Random(poem.seed + sum(ord(char) for char in constraint))
        repeated = {
            number
            for number, line in poem.spec.numbered_lines
            if line.repeat_of is not None
        }
        repeat_sources = {
            line.repeat_of
            for _, line in poem.spec.numbered_lines
            if line.repeat_of is not None
        }
        protected = repeated | repeat_sources
        candidates = [
            line
            for line in poem.lines
            if line_number is None or line.number == line_number
        ]
        if line_number is not None and not candidates:
            raise ValueError(f"Unknown poem line: {line_number}")

        def replace(line: RealizedLine, index: int, candidate: WordCandidate) -> str:
            words = line.text.split()
            words[index] = candidate.word
            return " ".join(words)

        if constraint == "rhyme":
            eligible = [
                line
                for line in candidates
                if line.spec.rhyme and line.number not in protected
            ]
            if not eligible:
                raise ValueError("No unprotected rhymed line can be mutated")
            line = rng.choice(eligible)
            poem_rimes = set().union(
                *(self._rimes_for_word(other.text.split()[-1]) for other in poem.lines)
            )
            stress = self._final_stress(line.spec)
            other_end_words = [
                other.text.split()[-1]
                for other in poem.lines
                if other.number != line.number
            ]
            replacements = [
                candidate
                for candidate in self.index.by_stress[stress]
                if candidate.rime not in poem_rimes
                and self._candidate_matches(candidate)
                and self._distinct_from_end_words(candidate, other_end_words)
            ]
            if not replacements:
                raise RuntimeError("No non-rhyming replacement is available")
            after = replace(line, -1, rng.choice(replacements))
            description = "Replace an end word without changing stress or syllables"
        elif constraint == "syllable_count":
            eligible = [
                line
                for line in candidates
                if line.spec.stress is None
                and line.number not in protected
                and len(line.text.split()) > 1
            ]
            if not eligible:
                raise ValueError("No stress-unconstrained line can lose a syllable")
            line = rng.choice(eligible)
            after = " ".join(line.text.split()[1:])
            description = (
                "Drop one non-final word, preserving rhyme and other constraints"
            )
        elif constraint == "stress":
            eligible = [
                line
                for line in candidates
                if line.spec.stress is not None
                and line.number not in protected
                and len(line.text.split()) > 1
            ]
            if not eligible:
                raise ValueError("No stress-constrained line can be mutated")
            line = rng.choice(eligible)
            position = rng.randrange(len(line.text.split()) - 1)
            old_stress = line.spec.stress[position]
            new_stress = "+" if old_stress == "-" else "-"
            replacement = self._filler_candidate(rng, new_stress)
            after = replace(line, position, replacement)
            description = (
                "Flip one non-final syllable stress, preserving rhyme and length"
            )
        elif constraint == "repetition":
            eligible = [
                line
                for line in candidates
                if line.spec.repeat_of is not None and len(line.text.split()) > 1
            ]
            if not eligible:
                raise ValueError("No repeated line can be mutated")
            line = rng.choice(eligible)
            stress = line.spec.stress[0] if line.spec.stress else "-"
            current = line.text.split()[0]
            replacements = [
                candidate
                for candidate in self.index.by_stress[stress]
                if candidate.word != current and self._candidate_matches(candidate)
            ]
            after = replace(line, 0, rng.choice(replacements))
            description = (
                "Change one non-final word to break only whole-line repetition"
            )
        else:
            raise ValueError(f"Unknown mutation constraint: {constraint}")

        before = line.text
        if after == before:
            raise RuntimeError("Mutation did not change the poem")
        updated = [
            after if item.number == line.number else item.text for item in poem.lines
        ]
        stanza_text = []
        offset = 0
        for stanza in poem.spec.stanzas:
            stanza_text.append("\n".join(updated[offset : offset + len(stanza.lines)]))
            offset += len(stanza.lines)
        return NearMiss(
            spec=poem.spec,
            text="\n\n".join(stanza_text),
            mutation={
                "constraint": constraint,
                "line": line.number,
                "before": before,
                "after": after,
                "description": description,
            },
        )

    def near_misses(
        self,
        poem: RealizedPoem,
        constraints: Iterable[str] = (
            "rhyme",
            "syllable_count",
            "repetition",
            "stress",
        ),
    ) -> list[NearMiss]:
        misses = []
        for constraint in constraints:
            try:
                misses.append(self.mutate(poem, constraint))
            except ValueError:
                continue
        return misses
