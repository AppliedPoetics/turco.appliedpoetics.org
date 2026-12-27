"""Export the public OpenAPI schema without loading model weights."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

from form_model.inference_app import create_app

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261227T001807Z-448e9a050397"


class SchemaPredictor:
    device = "cpu"
    temperatures: ClassVar[dict[str, float]] = {
        "choice": 1.1,
        "noul": 1.35,
        "score": 1.25,
    }
    collator = SimpleNamespace(max_options=16)


def main() -> None:
    app = create_app(SchemaPredictor(), {"run_id": RUN_ID})
    schema = app.openapi()
    schema["servers"] = [
        {
            "url": "https://turco-applied-poetics-dqzu3.ondigitalocean.app",
            "description": "Production API",
        },
        {
            "url": "http://localhost:8000",
            "description": "Local inference container",
        },
    ]
    output = ROOT / "docs" / "openapi.json"
    output.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)} with {len(schema['paths'])} paths")


if __name__ == "__main__":
    main()
