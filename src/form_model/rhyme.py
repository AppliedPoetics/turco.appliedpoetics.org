"""Rhyme grouping, schemes, and pairwise comparison helpers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def canonical_groups(labels: Sequence[object]) -> list[int]:
    """Rename arbitrary labels in first-occurrence order, starting at one."""
    names: dict[object, int] = {}
    groups: list[int] = []
    for label in labels:
        if label not in names:
            names[label] = len(names) + 1
        groups.append(names[label])
    return groups


def rhyme_groups(line_count: int, links: Iterable[tuple[int, int]]) -> list[int]:
    """Union zero-based rhyming line pairs and return one-based group IDs."""
    parents = list(range(line_count))

    def find(item: int) -> int:
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    def union(first: int, second: int) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    for first, second in links:
        if (
            not 0 <= first < line_count
            or not 0 <= second < line_count
            or first == second
        ):
            raise ValueError(f"Invalid rhyme link: {(first, second)}")
        union(first, second)
    return canonical_groups([find(index) for index in range(line_count)])


def complete_link_groups(
    line_count: int,
    links: Iterable[tuple[int, int]],
) -> tuple[list[int], list[dict[str, object]]]:
    """Group lines only when every within-group pair has direct evidence.

    Unlike transitive union-find, this never infers A--C merely from A--B and
    B--C. Incomplete or competing attachments are returned as conflicts so the
    caller can mark the affected line as ambiguous instead of hiding the issue.
    """
    accepted = {tuple(sorted((first, second))) for first, second in links}
    memberships: list[list[int]] = []
    groups = [0] * line_count
    conflicts: list[dict[str, object]] = []

    for line in range(line_count):
        candidates = [
            index
            for index, members in enumerate(memberships)
            if all(tuple(sorted((line, member))) in accepted for member in members)
        ]
        linked_groups = sorted(
            {
                groups[member] - 1
                for member in range(line)
                if tuple(sorted((line, member))) in accepted
            }
        )
        if candidates:
            chosen = candidates[0]
            memberships[chosen].append(line)
            groups[line] = chosen + 1
            if len(candidates) > 1:
                conflicts.append(
                    {
                        "line": line + 1,
                        "reason": "competing_complete_groups",
                        "candidate_groups": [index + 1 for index in candidates],
                        "resolution": "earliest_group",
                    }
                )
            continue

        if linked_groups:
            conflicts.append(
                {
                    "line": line + 1,
                    "reason": "incomplete_group_links",
                    "candidate_groups": [index + 1 for index in linked_groups],
                    "resolution": "new_singleton_group",
                }
            )
        groups[line] = len(memberships) + 1
        memberships.append([line])

    return groups, conflicts


def hybrid_rhyme_groups(
    line_count: int,
    strong_links: Iterable[tuple[int, int]],
    weak_links: Iterable[tuple[int, int]],
    min_support: float = 1.0,
) -> tuple[list[int], list[dict[str, object]]]:
    """Keep strong groups intact and constrain weak group merges.

    Perfect/repetition links receive ordinary transitive grouping. Slant or
    assonance links merge two groups only when every cross-group line pair has
    direct evidence. This limits weak-link chaining without splitting strong
    groups when one optional weak link is missing.
    """
    if not 0 < min_support <= 1:
        raise ValueError("min_support must be in (0, 1]")
    strong = {tuple(sorted(link)) for link in strong_links}
    weak = {tuple(sorted(link)) for link in weak_links}
    accepted = strong | weak
    strong_groups = rhyme_groups(line_count, strong)
    memberships = [
        [line for line, group in enumerate(strong_groups) if group == group_id]
        for group_id in sorted(set(strong_groups))
    ]
    conflicts: list[dict[str, object]] = []
    conflict_keys = set()

    while True:
        line_groups = {
            line: index for index, members in enumerate(memberships) for line in members
        }
        candidates = sorted(
            {
                (line_groups[first], line_groups[second])
                for first, second in weak
                if line_groups[first] != line_groups[second]
            }
        )
        merged = False
        for first_index, second_index in candidates:
            first_group = memberships[first_index]
            second_group = memberships[second_index]
            cross_weak = [
                (first, second)
                for first in first_group
                for second in second_group
                if tuple(sorted((first, second))) in weak
            ]
            cross_pairs = [
                (first, second) for first in first_group for second in second_group
            ]
            support = sum(
                tuple(sorted((first, second))) in accepted
                for first, second in cross_pairs
            ) / len(cross_pairs)
            if support >= min_support:
                first_group.extend(second_group)
                del memberships[second_index]
                merged = True
                break
            first, second = min(cross_weak)
            key = (first, second, first_index, second_index)
            if key not in conflict_keys:
                conflict_keys.add(key)
                conflicts.append(
                    {
                        "line": second + 1,
                        "reason": "incomplete_group_links",
                        "candidate_groups": [first_index + 1, second_index + 1],
                        "resolution": "keep_strong_groups_separate",
                        "support": support,
                    }
                )
        if not merged:
            break

    groups = [0] * line_count
    for group_id, members in enumerate(memberships, 1):
        for line in members:
            groups[line] = group_id
    return groups, conflicts


def _scheme_label(index: int) -> str:
    """Spreadsheet-style letters: a..z, aa..az, ba..., for arbitrary stanzas."""
    label = ""
    value = index
    while value:
        value, remainder = divmod(value - 1, 26)
        label = chr(ord("a") + remainder) + label
    return label


def scheme_labels(groups: Sequence[int]) -> list[str]:
    return [_scheme_label(group) for group in canonical_groups(groups)]


def groups_to_scheme(groups: Sequence[int]) -> str:
    labels = scheme_labels(groups)
    separator = "|" if any(len(label) > 1 for label in labels) else ""
    return separator.join(labels)


def rhyme_pairs(groups: Sequence[int]) -> set[tuple[int, int]]:
    """Return every zero-based line pair sharing a rhyme group."""
    return {
        (first, second)
        for first in range(len(groups))
        for second in range(first + 1, len(groups))
        if groups[first] == groups[second]
    }
