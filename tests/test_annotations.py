import json

import pytest

from form_model.annotations import (
    ANNOTATION_SCHEMA_VERSION,
    AnnotationBundle,
    AnnotationError,
    evaluate_annotation_bundle,
)


def write_bundle(root, records, name="test-bundle"):
    root.mkdir(exist_ok=True)
    (root / "metadata.json").write_text(
        json.dumps({"annotation_version": ANNOTATION_SCHEMA_VERSION, "name": name})
    )
    (root / "records.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )


def record(identifier="example", status="not_match"):
    return {
        "schema_version": ANNOTATION_SCHEMA_VERSION,
        "id": identifier,
        "text": (
            "When in the chronicle of wasted time\n"
            "I see descriptions of the fairest wights\n"
            "And beauty making beautiful old rhyme\n"
            "In praise of ladies dead and lovely knights"
        ),
        "source": {"origin": "unit fixture", "license": "CC0-1.0"},
        "review": {"status": "synthetic-test-fixture"},
        "annotations": {
            "named_forms": [{"name": "shakespearean_sonnet", "status": status}]
        },
    }


def test_bundle_loads_and_evaluates_expected_form(tmp_path):
    write_bundle(tmp_path, [record()])
    bundle = AnnotationBundle.load(tmp_path)
    report = evaluate_annotation_bundle(bundle)
    assert report["records"] == 1
    assert report["evaluated"] == 1
    assert report["agreements"] == 1
    assert report["analyzer_errors"] == 0


def test_duplicate_ids_are_rejected(tmp_path):
    write_bundle(tmp_path, [record("same"), record("same")])
    with pytest.raises(AnnotationError, match="duplicate id"):
        AnnotationBundle.load(tmp_path)


def test_license_provenance_is_required(tmp_path):
    value = record()
    del value["source"]["license"]
    write_bundle(tmp_path, [value])
    with pytest.raises(AnnotationError, match="source.license"):
        AnnotationBundle.load(tmp_path)
