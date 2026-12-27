import pytest

from form_model.splits import poem_in_split


def test_poem_splits_are_deterministic_and_disjoint():
    identifier = "author:42"
    development = poem_in_split(identifier, "development")
    validation = poem_in_split(identifier, "validation")
    assert development != validation
    assert poem_in_split(identifier, "development") == development
    assert poem_in_split(identifier, "validation") == validation
    assert poem_in_split(identifier, "all")


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        poem_in_split("author:42", "test")
