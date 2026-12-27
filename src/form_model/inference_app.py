"""Minimal production inference service for M4 checkpoints."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from form_model.m3_predict import OptionDebertaPredictor
from form_model.questions import Question, QuestionOption, QuestionTriple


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


class PredictRequest(BaseModel):
    poem: str = Field(min_length=1)
    questions: list[QuestionPayload] = Field(min_length=1, max_length=128)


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
) -> FastAPI:
    manifest = manifest or {}
    app = FastAPI(
        title="Form Model Inference",
        version=str(manifest.get("run_id", "unknown")),
    )
    app.state.predictor = predictor
    app.state.manifest = manifest
    app.state.proposal_service = proposal_service

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "run_id": manifest.get("run_id", "unknown"),
            "device": str(predictor.device),
            "temperatures": predictor.temperatures,
        }

    @app.get("/version")
    def version() -> dict[str, Any]:
        return manifest

    @app.post("/v1/propose")
    def propose(request: ProposalRequest) -> dict[str, Any]:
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

    @app.post("/v1/predict")
    def predict(request: PredictRequest) -> dict[str, Any]:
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
        return {
            "run_id": manifest.get("run_id", "unknown"),
            "predictions": [
                {
                    "question_key": item["question_key"],
                    "question_type": item["question_type"],
                    "predicted": item["predicted"],
                    "probabilities": item["probabilities"],
                }
                for item in predictions
            ],
        }

    return app


def create_app_from_env() -> FastAPI:
    checkpoint = Path(os.environ.get("FORM_MODEL_CHECKPOINT", "/opt/form-model/best_model"))
    temperature = Path(
        os.environ.get(
            "FORM_MODEL_TEMPERATURE", str(checkpoint.parent / "temperature.json")
        )
    )
    manifest_path = Path(
        os.environ.get(
            "FORM_MODEL_MANIFEST", str(checkpoint.parent / "model-manifest.json")
        )
    )
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    predictor = OptionDebertaPredictor.from_pretrained(
        checkpoint,
        temperature_path=temperature,
        device=os.environ.get("FORM_MODEL_DEVICE", "auto"),
        max_length=int(os.environ.get("FORM_MODEL_MAX_LENGTH", "384")),
        max_options=int(os.environ.get("FORM_MODEL_MAX_OPTIONS", "16")),
        batch_size=int(os.environ.get("FORM_MODEL_BATCH_SIZE", "16")),
        phonetic=os.environ.get("FORM_MODEL_PHONETIC", "1") not in {"0", "false", "no"},
    )
    from form_model.analyzer import FormAnalyzer
    from form_model.m5_service import M5ProposalService

    proposal_service = M5ProposalService(predictor, FormAnalyzer())
    return create_app(predictor, manifest, proposal_service)


def main() -> None:
    uvicorn.run(
        create_app_from_env(),
        host=os.environ.get("FORM_MODEL_HOST", "127.0.0.1"),
        port=int(os.environ.get("FORM_MODEL_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
