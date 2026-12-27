import json
import math

import pytest

from form_model import FormAnalyzer

QUATRAIN = """When in the chronicle of wasted time
I see descriptions of the fairest wights,
And beauty making beautiful old rhyme
In praise of ladies dead and lovely knights,"""


def test_analyzer_produces_aligned_serializable_form_record():
    record = FormAnalyzer().analyze(QUATRAIN, source={"test": True})
    assert record.summary["line_count"] == 4
    assert record.summary["stanza_count"] == 1
    assert record.summary["dominant_foot_type"] == "iambic"
    assert record.summary["dominant_meter_pattern"] == "-+-+-+-+-+"
    assert record.stanzas[0].rhyme_scheme == "abab"
    assert [line.rhyme_group for line in record.lines] == [1, 2, 1, 2]
    assert all(line.syllable_count == 10 for line in record.lines)
    assert record.lines[0].words[-1].text == "time"
    assert record.lines[0].words[-1].cmu_variants == [["T", "AY1", "M"]]
    assert record.source == {"test": True}
    for line in record.lines:
        assert line.alternatives
        assert sum(parse.weight for parse in line.alternatives) == pytest.approx(1.0)
        assert all(math.isfinite(parse.score) for parse in line.alternatives)
    json.dumps(record.to_dict(), allow_nan=False)


def test_analysis_can_skip_meter_and_rhyme():
    record = FormAnalyzer().analyze(QUATRAIN, meter=False, rhyme=False)
    assert all(line.meter is None for line in record.lines)
    assert record.stanzas[0].rhyme_scheme == ""
    assert record.stanzas[0].rhyme_groups == [0, 0, 0, 0]
    assert record.summary["rhyme_scheme"] is None


def test_named_form_evaluation_is_embedded_in_record():
    record = FormAnalyzer(named_forms=("villanelle",)).analyze(
        QUATRAIN,
        meter=False,
    )
    assert len(record.form_matches) == 1
    match = record.form_matches[0]
    assert match["name"] == "villanelle"
    assert match["status"] == "not_match"
    assert match["constraints"][0]["name"] == "line_count"
    assert match["constraints"][0]["status"] == "fail"


def test_repeated_caret_fallback_preserves_original_and_warns():
    text = "As Tour^^lle did upon the main."
    record = FormAnalyzer().analyze(text, meter=False, rhyme=False)
    assert record.text == text
    assert record.lines[0].text == text
    assert len(record.lines) == 1
    assert record.warnings == [
        {
            "code": "prosodic_input_sanitized",
            "reason": "repeated_caret_between_letters",
            "replacement": "",
            "lines": [1],
            "original_text_preserved": True,
        }
    ]
