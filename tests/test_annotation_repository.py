from pathlib import Path

import pytest

from form_model.annotations import AnnotationBundle, evaluate_annotation_bundle

BUNDLES = sorted(
    path.parent for path in Path("data").glob("annotations*/metadata.json")
)


@pytest.mark.parametrize("directory", BUNDLES)
def test_repository_annotation_bundle_is_valid_and_executable(directory):
    bundle = AnnotationBundle.load(directory)
    assert bundle.metadata.get("records", len(bundle.records)) == len(bundle.records)
    report = evaluate_annotation_bundle(bundle)
    assert report["analyzer_errors"] == 0
    assert (
        report["evaluated"]
        + sum(result["status"] == "no_expectations" for result in report["results"])
        + report["analyzer_errors"]
        == report["records"]
    )
