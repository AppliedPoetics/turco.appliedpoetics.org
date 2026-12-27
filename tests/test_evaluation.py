import json

from form_model.evaluation import evaluate_chicago
from form_model.models import FormRecord, LineRecord, RhymeLink, StanzaRecord
from form_model.poem import Poem


class FakeAnalyzer:
    rhyme_types = ("perfect",)

    def __init__(self):
        self.calls = []

    def analyze(self, text, **kwargs):
        self.calls.append(text)
        poem = Poem.from_text(text)
        lines = [
            LineRecord(
                number=line.number,
                stanza=line.stanza,
                text=line.text,
                end_word=None,
                syllable_count=0,
                words=[],
                meter=None,
                alternatives=[],
                rhyme_group=0,
            )
            for line in poem.lines
        ]
        stanzas = []
        for stanza in poem.stanzas:
            indices = [line.number - 1 for line in stanza]
            if stanza[0].stanza == 1:
                groups = [1, 2, 1, 2]
                local_links = [(0, 2), (1, 3)]
            else:
                groups = [1, 1, 2, 2]
                local_links = [(0, 1), (2, 3)]
            links = [
                RhymeLink(
                    first_line=indices[first] + 1,
                    second_line=indices[second] + 1,
                    type="perfect",
                    distance=0.0,
                )
                for first, second in local_links
            ]
            for index, group in zip(indices, groups, strict=True):
                lines[index].rhyme_group = group
            stanzas.append(
                StanzaRecord(
                    number=stanza[0].stanza,
                    lines=[line.number for line in stanza],
                    rhyme_scheme="abab" if stanza[0].stanza == 1 else "aabb",
                    rhyme_groups=groups,
                    rhyme_links=links,
                )
            )
        return FormRecord(
            analyzer={"name": "fake"},
            text=text,
            lines=lines,
            stanzas=stanzas,
            summary={},
        )


def test_chicago_batches_by_poem_and_keeps_disagreement_lines_local(tmp_path):
    raw = tmp_path / "english_raw"
    raw.mkdir()
    (raw / "poet.txt").write_text(
        """AUTHOR Poet
TITLE Two stanzas
RHYME a b a b

One
Two
Three
Four

RHYME a b a b

Five
Six
Seven
Eight
""",
        encoding="utf-8",
    )
    analyzer = FakeAnalyzer()
    output = tmp_path / "report"
    summary = evaluate_chicago(tmp_path, analyzer=analyzer, output_dir=output)

    assert len(analyzer.calls) == 1
    assert analyzer.calls[0].count("\n\n") == 1
    assert summary["stanzas_evaluated"] == 2
    assert summary["exact_scheme_matches"] == 1
    disagreements = [
        json.loads(line)
        for line in (output / "disagreements.jsonl").read_text().splitlines()
    ]
    assert len(disagreements) == 1
    assert disagreements[0]["stanza"] == 2
    assert [
        (link["first_line"], link["second_line"])
        for link in disagreements[0]["predicted_links"]
    ] == [(1, 2), (3, 4)]
