from form_model.datasets.chicago import (
    expand_rhyme_scheme,
    read_chicago_poems,
    resolve_chicago_raw_dir,
)


def test_starred_scheme_expansion():
    assert expand_rhyme_scheme(("a", "a", "*"), 6) == ("1", "1", "2", "2", "3", "3")
    assert expand_rhyme_scheme(("a", "b", "a", "b", "*"), 8) == (
        "1",
        "2",
        "1",
        "2",
        "3",
        "4",
        "3",
        "4",
    )
    assert expand_rhyme_scheme(("a", "b", "c", "b", "*"), 8) == (
        "1",
        "2",
        "3",
        "2",
        "4",
        "5",
        "6",
        "5",
    )


def test_raw_reader_preserves_pending_labels_across_blank_lines(tmp_path):
    source = tmp_path / "example.txt"
    source.write_text(
        """AUTHOR Example Poet

TITLE First

RHYME a a *
RHYME-POEM a a *

One line
Two line
Three line
Four line

TITLE Second

RHYME a b a b

One line
Two line
Three line
Four line
""",
        encoding="cp1252",
    )
    poems = read_chicago_poems(source)
    assert len(poems) == 2
    assert poems[0].author == "Example Poet"
    assert poems[0].stanzas[0].scheme == "aabb"
    assert poems[0].stanzas[0].poem_rhyme == ("1", "1", "2", "2")
    assert poems[1].stanzas[0].scheme == "abab"


def test_resolver_prefers_raw_corpus_over_repository_readme(tmp_path):
    raw = tmp_path / "english_raw"
    raw.mkdir()
    (tmp_path / "README.txt").write_text("not corpus data", encoding="utf-8")
    (raw / "poet.txt").write_text("AUTHOR Poet\n", encoding="utf-8")
    assert resolve_chicago_raw_dir(tmp_path) == raw
