"""Minimal production inference service for M4 checkpoints."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from form_model.m3_predict import OptionDebertaPredictor
from form_model.questions import Question, QuestionOption, QuestionTriple

logger = logging.getLogger(__name__)

_SYLLABLE_COUNT_QUESTIONS = (
    re.compile(
        r"Does line (?P<line>[1-9]\d*) contain exactly "
        r"(?P<count>\d+) syllables\?"
    ),
    re.compile(
        r"Is the syllable count of line (?P<line>[1-9]\d*) "
        r"equal to (?P<count>\d+)\?"
    ),
    re.compile(
        r"Does line (?P<line>[1-9]\d*) have (?P<count>\d+) syllables\?"
    ),
)
_OPEN_SYLLABLE_COUNT_QUESTIONS = (
    re.compile(r"How many syllables does line (?P<line>[1-9]\d*) contain\?"),
    re.compile(r"How many syllables are in line (?P<line>[1-9]\d*)\?"),
    re.compile(r"How many syllables are there in line (?P<line>[1-9]\d*)\?"),
    re.compile(r"What is the syllable count of line (?P<line>[1-9]\d*)\?"),
)


class OptionPayload(BaseModel):
    id: str = Field(min_length=1)
    text: str
    criteria: str = ""


class QuestionPayload(BaseModel):
    key: str = Field(min_length=1)
    type: Literal["noul", "choice", "score"]
    text: str = Field(min_length=1)
    options: list[OptionPayload] = Field(min_length=1)
    criteria: dict[str, Any] = Field(default_factory=dict)


def _syllable_count_statement(question: QuestionPayload) -> tuple[int, int] | None:
    """Recognize objective binary syllable statements without interpreting prose."""
    identifiers = [option.id for option in question.options]
    if (
        question.type != "noul"
        or len(identifiers) != 2
        or set(identifiers) != {"true", "false"}
    ):
        return None
    for pattern in _SYLLABLE_COUNT_QUESTIONS:
        match = pattern.fullmatch(question.text)
        if match is not None:
            return int(match.group("line")), int(match.group("count"))
    return None


def _open_syllable_count_question(question: QuestionPayload) -> int | None:
    """Recognize a numeric-choice request for a line's observed syllable count."""
    identifiers = [option.id for option in question.options]
    if (
        question.type != "choice"
        or len(identifiers) < 2
        or any(re.fullmatch(r"0|[1-9]\d*", identifier) is None for identifier in identifiers)
    ):
        return None
    for pattern in _OPEN_SYLLABLE_COUNT_QUESTIONS:
        match = pattern.fullmatch(question.text)
        if match is not None:
            return int(match.group("line"))
    return None


class PredictRequest(BaseModel):
    poem: str = Field(min_length=1)
    questions: list[QuestionPayload] = Field(min_length=1, max_length=128)


class TagRequest(BaseModel):
    poem: str = Field(min_length=1)
    request: str | None = None
    tags: list[str] | None = Field(default=None, min_length=1, max_length=135)


class PredictionPayload(BaseModel):
    question_key: str
    question_type: Literal["noul", "choice", "score"]
    predicted: str
    probabilities: dict[str, float]
    answer_source: Literal["model", "analyzer"] = "model"
    evidence: dict[str, Any] | None = None


class PredictResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "run_id": "20261230T140554Z-3a20b9148ba3",
                    "predictions": [
                        {
                            "question_key": "line_1_syllables",
                            "question_type": "noul",
                            "predicted": "true",
                            "probabilities": {"true": 0.62, "false": 0.38},
                        }
                    ],
                }
            ]
        }
    )

    run_id: str
    predictions: list[PredictionPayload]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    run_id: str
    device: str
    temperatures: dict[str, float]
    routes: dict[str, Any] | None = None


PREDICT_REQUEST_EXAMPLE = {
    "poem": "The wind moves through the trees",
    "questions": [
        {
            "key": "line_1_syllables",
            "type": "noul",
            "text": "Does line 1 contain exactly 6 syllables?",
            "options": [
                {
                    "id": "true",
                    "text": "True",
                    "criteria": "The statement is correct.",
                },
                {
                    "id": "false",
                    "text": "False",
                    "criteria": "The statement is not correct.",
                },
            ],
        }
    ],
}

PROPOSAL_REQUEST_EXAMPLE = {
    "poems": [{"id": "example", "text": "same line\nsame line"}],
    "proposer": {
        "seed": 5,
        "generations": 2,
        "population_size": 8,
        "shortlist_size": 3,
    },
    "max_questions_per_candidate": 128,
}


class PoemPayload(BaseModel):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class ProposalRequest(BaseModel):
    poems: list[PoemPayload] = Field(min_length=1, max_length=32)
    parents: list[dict[str, Any]] | None = Field(default=None, max_length=32)
    proposer: dict[str, Any] = Field(default_factory=dict)
    max_questions_per_candidate: int = Field(default=512, gt=0, le=4096)


def create_app(
    predictor: Any,
    manifest: dict[str, Any] | None = None,
    proposal_service: Any | None = None,
    analyzer: Any | None = None,
    tag_engine: Any | None = None,
    tag_manifest: dict[str, Any] | None = None,
) -> FastAPI:
    manifest = manifest or {}
    app = FastAPI(
        title="Turco Formalism Inference API",
        summary="Auditable structural analysis of poetry and poetic forms.",
        description=(
            "Answer typed questions with calibrated model probabilities or explicit "
            "analyzer evidence, inspect immutable model provenance, and propose "
            "poetic forms with structural evidence. The service does not generate "
            "poems and does not accept evaluation targets as inference inputs."
        ),
        version=str(manifest.get("run_id", "unknown")),
        contact={
            "name": "Applied Poetics",
            "url": "https://appliedpoetics.org",
        },
        openapi_tags=[
            {
                "name": "Operations",
                "description": "Readiness and immutable model artifact metadata.",
            },
            {
                "name": "Inference",
                "description": "Typed noul, choice, and ordered-score questions.",
            },
            {
                "name": "Proposals",
                "description": "M5 form specifications with feasibility evidence.",
            },
        ],
    )
    allowed_origins = os.environ.get(
        "FORM_MODEL_CORS_ORIGINS",
        "https://appliedpoetics.org,https://www.appliedpoetics.org,"
        "http://localhost:4321,http://127.0.0.1:4321",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin.strip() for origin in allowed_origins.split(",") if origin.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["Accept", "Content-Type"],
        allow_credentials=False,
        max_age=600,
    )
    app.state.predictor = predictor
    app.state.manifest = manifest
    app.state.proposal_service = proposal_service
    app.state.analyzer = analyzer
    app.state.tag_engine = tag_engine
    app.state.tag_manifest = tag_manifest or {}

    static_directory = Path(__file__).resolve().parent / "static"
    app.mount(
        "/assets",
        StaticFiles(directory=static_directory / "assets"),
        name="explainer-assets",
    )

    @app.get("/", include_in_schema=False)
    def explainer() -> FileResponse:
        return FileResponse(static_directory / "index.html", media_type="text/html")

    @app.get(
        "/health",
        tags=["Operations"],
        summary="Check API and model readiness",
        response_model=HealthResponse,
        response_description="The model is loaded and ready to answer requests.",
    )
    def health() -> dict[str, Any]:
        routes = {
            "structural": {
                "run_id": manifest.get("run_id", "unknown"),
                "device": str(predictor.device),
            }
        }
        if tag_engine is not None:
            routes["tags"] = {
                "run_id": app.state.tag_manifest.get("run_id", "unknown"),
                "device": str(tag_engine.predictor.device),
            }
        return {
            "status": "ok",
            "run_id": manifest.get("run_id", "unknown"),
            "device": str(predictor.device),
            "temperatures": predictor.temperatures,
            "routes": routes,
        }

    @app.get(
        "/version",
        tags=["Operations"],
        summary="Get immutable model provenance",
        response_description=(
            "The model run, architecture, runtime limits, calibration temperatures, "
            "and SHA-256 hashes for every model artifact."
        ),
    )
    def version() -> dict[str, Any]:
        if tag_engine is None:
            return manifest
        return {
            **manifest,
            "routes": {
                "structural": manifest,
                "tags": app.state.tag_manifest,
            },
        }

    @app.post(
        "/v1/propose",
        tags=["Proposals"],
        summary="Propose poetic form specifications",
        response_description=(
            "A shortlist of form specifications with feasibility, detectability, "
            "lineage, novelty, and diversity evidence."
        ),
        responses={
            400: {"description": "Invalid proposal configuration."},
            503: {"description": "The M5 proposal service is unavailable."},
        },
    )
    def propose(
        request: Annotated[
            ProposalRequest,
            Body(
                openapi_examples={
                    "basic": {
                        "summary": "Propose forms from a small poem corpus",
                        "value": PROPOSAL_REQUEST_EXAMPLE,
                    }
                }
            ),
        ],
    ) -> dict[str, Any]:
        if proposal_service is None:
            raise HTTPException(503, "M5 proposal service is unavailable")
        try:
            return proposal_service.propose(
                poems=[poem.model_dump() for poem in request.poems],
                parents=request.parents,
                proposer=request.proposer,
                max_questions_per_candidate=request.max_questions_per_candidate,
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    @app.post(
        "/v1/tags",
        tags=["Inference"],
        summary="Classify a poem with canonical source-form tags",
        response_description=(
            "Accepted source tags with raw probabilities, calibrated thresholds, "
            "and deterministic structural vetoes."
        ),
        responses={
            400: {"description": "Unknown source tag or invalid inference input."},
            503: {"description": "The form-tag model is unavailable."},
        },
    )
    def classify_tags(request: TagRequest) -> dict[str, Any]:
        if tag_engine is None:
            raise HTTPException(503, "Form-tag model is unavailable")
        try:
            result = tag_engine.classify(
                request.poem,
                request=request.request,
                tags=request.tags,
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        return {
            "run_id": app.state.tag_manifest.get("run_id", "unknown"),
            "route": "m7-form-tags-v3",
            **result,
        }

    @app.post(
        "/v1/predict",
        tags=["Inference"],
        summary="Answer typed questions about a poem",
        response_model=PredictResponse,
        response_description=(
            "One option distribution per input question, with model or analyzer provenance."
        ),
        responses={
            400: {
                "description": (
                    "Duplicate option IDs, too many options, or invalid inference input."
                )
            }
        },
    )
    def predict(
        request: Annotated[
            PredictRequest,
            Body(
                openapi_examples={
                    "noul": {
                        "summary": "Ask a true/false structural question",
                        "value": PREDICT_REQUEST_EXAMPLE,
                    }
                }
            ),
        ],
    ) -> PredictResponse:
        triples = []
        for question in request.questions:
            identifiers = [option.id for option in question.options]
            if len(identifiers) != len(set(identifiers)):
                raise HTTPException(400, "Option IDs must be unique per question")
            if len(identifiers) > predictor.collator.max_options:
                raise HTTPException(
                    400,
                    f"Question has {len(identifiers)} options; "
                    f"maximum is {predictor.collator.max_options}",
                )
            triples.append(
                QuestionTriple(
                    poem_text=request.poem,
                    question=Question(
                        key=question.key,
                        type=question.type,
                        text=question.text,
                        options=tuple(
                            QuestionOption(option.id, option.text, option.criteria)
                            for option in question.options
                        ),
                        criteria=question.criteria,
                    ),
                    # The dataclass requires a distribution for evaluation. It is
                    # not consulted by the inference model or returned by this API.
                    target={identifiers[0]: 1.0},
                    source={"interface": "inference_api"},
                )
            )
        try:
            predictions = predictor.predict(triples)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

        statements = [
            _syllable_count_statement(question) for question in request.questions
        ]
        open_count_lines = [
            _open_syllable_count_question(question) for question in request.questions
        ]
        observed_counts: dict[int, int] = {}
        if analyzer is not None and (
            any(statement is not None for statement in statements)
            or any(line is not None for line in open_count_lines)
        ):
            try:
                record = analyzer.analyze(
                    request.poem,
                    meter=False,
                    rhyme=False,
                    poem_structure=False,
                )
                observed_counts = {
                    line.number: line.syllable_count for line in record.lines
                }
            except Exception:
                logger.exception("Syllable analysis failed; using model predictions")

        response_predictions = []
        for item, statement, open_count_line in zip(
            predictions, statements, open_count_lines, strict=True
        ):
            response = {
                "question_key": item["question_key"],
                "question_type": item["question_type"],
                "predicted": item["predicted"],
                "probabilities": item["probabilities"],
                "answer_source": "model",
                "evidence": None,
            }
            if statement is not None and statement[0] in observed_counts:
                line, stated = statement
                observed = observed_counts[line]
                answer = "true" if observed == stated else "false"
                response.update(
                    predicted=answer,
                    probabilities={
                        "true": float(answer == "true"),
                        "false": float(answer == "false"),
                    },
                    answer_source="analyzer",
                    evidence={
                        "rule": "syllable_count",
                        "line": line,
                        "observed_syllables": observed,
                        "stated_syllables": stated,
                    },
                )
            elif open_count_line is not None and open_count_line in observed_counts:
                observed = observed_counts[open_count_line]
                answer = str(observed)
                if answer in item["probabilities"]:
                    response.update(
                        predicted=answer,
                        probabilities={
                            identifier: float(identifier == answer)
                            for identifier in item["probabilities"]
                        },
                        answer_source="analyzer",
                        evidence={
                            "rule": "syllable_count",
                            "line": open_count_line,
                            "observed_syllables": observed,
                        },
                    )
            response_predictions.append(response)
        return {
            "run_id": manifest.get("run_id", "unknown"),
            "predictions": response_predictions,
        }

    return app


def _model_configuration(
    model_home: Path, prefix: str
) -> tuple[Path, Path, dict[str, Any]]:
    default_checkpoint = model_home / "best_model"
    if not default_checkpoint.is_dir() and (model_home / "model.safetensors").is_file():
        default_checkpoint = model_home
    checkpoint = Path(
        os.environ.get(f"{prefix}_CHECKPOINT", str(default_checkpoint))
    )
    artifact_home = model_home if checkpoint == default_checkpoint else checkpoint.parent
    temperature = Path(
        os.environ.get(f"{prefix}_TEMPERATURE", str(artifact_home / "temperature.json"))
    )
    manifest_path = Path(
        os.environ.get(
            f"{prefix}_MANIFEST", str(artifact_home / "model-manifest.json")
        )
    )
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    runtime = dict(manifest.get("runtime", {}))
    for key in ("max_length", "max_options", "phonetic"):
        if key in manifest:
            runtime.setdefault(key, manifest[key])
    if runtime:
        manifest["runtime"] = runtime
    if "run_id" not in manifest and manifest.get("checkpoint"):
        source_checkpoint = Path(manifest["checkpoint"])
        if source_checkpoint.name == "best_model":
            manifest["run_id"] = source_checkpoint.parent.name
    return checkpoint, temperature, manifest


def _load_predictor(
    checkpoint: Path,
    temperature: Path,
    manifest: dict[str, Any],
    prefix: str,
) -> Any:
    runtime = manifest.get("runtime", {})
    phonetic_default = "1" if runtime.get("phonetic", True) else "0"
    return OptionDebertaPredictor.from_pretrained(
        checkpoint,
        temperature_path=temperature,
        device=os.environ.get(
            f"{prefix}_DEVICE", os.environ.get("FORM_MODEL_DEVICE", "auto")
        ),
        max_length=int(
            os.environ.get(f"{prefix}_MAX_LENGTH", runtime.get("max_length", 384))
        ),
        max_options=int(
            os.environ.get(f"{prefix}_MAX_OPTIONS", runtime.get("max_options", 16))
        ),
        batch_size=int(
            os.environ.get(
                f"{prefix}_BATCH_SIZE", os.environ.get("FORM_MODEL_BATCH_SIZE", "16")
            )
        ),
        phonetic=os.environ.get(
            f"{prefix}_PHONETIC",
            os.environ.get("FORM_MODEL_PHONETIC", phonetic_default),
        )
        not in {"0", "false", "no"},
    )


def create_app_from_env() -> FastAPI:
    model_home = Path(os.environ.get("FORM_MODEL_HOME", "/opt/form-model"))
    checkpoint, temperature, manifest = _model_configuration(model_home, "FORM_MODEL")
    predictor = _load_predictor(checkpoint, temperature, manifest, "FORM_MODEL")

    tag_home = Path(os.environ.get("FORM_TAG_MODEL_HOME", "/opt/form-tag-model"))
    tag_engine = None
    tag_manifest = None
    if "FORM_TAG_MODEL_HOME" in os.environ or (
        tag_home / "model-manifest.json"
    ).is_file():
        from form_model.tag_inference import TagInferenceEngine

        tag_checkpoint, tag_temperature, tag_manifest = _model_configuration(
            tag_home, "FORM_TAG_MODEL"
        )
        tag_predictor = _load_predictor(
            tag_checkpoint, tag_temperature, tag_manifest, "FORM_TAG_MODEL"
        )
        tag_engine = TagInferenceEngine(tag_home, predictor=tag_predictor)

    from form_model.analyzer import FormAnalyzer
    from form_model.m5_service import M5ProposalService

    analyzer = FormAnalyzer()
    proposal_service = M5ProposalService(predictor, analyzer)
    return create_app(
        predictor,
        manifest,
        proposal_service,
        analyzer=analyzer,
        tag_engine=tag_engine,
        tag_manifest=tag_manifest,
    )


def main() -> None:
    uvicorn.run(
        create_app_from_env(),
        host=os.environ.get("FORM_MODEL_HOST", "127.0.0.1"),
        port=int(os.environ.get("FORM_MODEL_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
