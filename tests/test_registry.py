import pytest

from form_model.registry import (
    FORM_REGISTRY,
    generative_form_spec,
    named_form_names,
    named_form_spec,
    realizer_form_names,
)


def test_registry_distinguishes_analyzer_and_realizer_capabilities():
    assert set(named_form_names()) == {
        "villanelle",
        "pantoum",
        "sestina",
        "shakespearean_sonnet",
    }
    assert set(realizer_form_names()) == {
        "rhymed_quatrain",
        "iambic_quatrain",
        "refrain_octave",
    }
    pantoum = FORM_REGISTRY["pantoum"]
    assert pantoum.can_analyze_named_form
    assert not pantoum.can_realize
    assert named_form_spec("pantoum") is pantoum.structural_spec
    fixture = FORM_REGISTRY["iambic_quatrain"]
    assert fixture.can_realize
    assert not fixture.can_analyze_named_form
    assert generative_form_spec("iambic_quatrain") is fixture.generative_spec


def test_registry_rejects_capability_mismatch():
    with pytest.raises(ValueError, match="realizer"):
        generative_form_spec("pantoum")
    with pytest.raises(ValueError, match="analyzer"):
        named_form_spec("iambic_quatrain")
