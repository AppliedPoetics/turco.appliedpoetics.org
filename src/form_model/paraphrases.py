"""LLM question paraphrasing that preserves analyzer-controlled labels."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from form_model.questions import QuestionTriple

_PROMPT_VERSION = 1
_DEFAULT_CACHE = Path(".cache/form_model/paraphrases.json")


class ParaphraseError(RuntimeError):
    """Raised when an LLM paraphrase cannot be generated or validated."""


class QuestionParaphraser(Protocol):
    def paraphrase(self, triples: list[QuestionTriple]) -> list[QuestionTriple]: ...


def _request_key(triple: QuestionTriple) -> str:
    return triple.source.get("example_id", triple.question.key)


class OpenAICompatibleParaphraser:
    """Rewrite question text through an OpenAI-compatible chat endpoint.

    Only question text is accepted from the LLM. Poem text, options, criteria,
    targets, and source identity are copied from the original triples.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120,
        temperature: float = 0.7,
        variants: int = 2,
        batch_size: int = 16,
        cache_path: str | Path | None = _DEFAULT_CACHE,
    ):
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        if variants < 1:
            raise ValueError("variants must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.variants = variants
        self.batch_size = batch_size
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._cache = self._load_cache()

    @classmethod
    def from_environment(
        cls, *, variants: int = 2, cache_path: str | Path | None = _DEFAULT_CACHE
    ) -> OpenAICompatibleParaphraser:
        base_url = os.environ.get("FORM_MODEL_LLM_BASE_URL")
        model = os.environ.get("FORM_MODEL_LLM_MODEL")
        if not base_url or not model:
            raise ParaphraseError(
                "Set FORM_MODEL_LLM_BASE_URL and FORM_MODEL_LLM_MODEL "
                "to generate LLM paraphrases, or disable LLM paraphrasing"
            )
        configured_cache: str | Path | None = cache_path
        if "FORM_MODEL_PARAPHRASE_CACHE" in os.environ:
            configured_cache = os.environ["FORM_MODEL_PARAPHRASE_CACHE"] or None
        return cls(
            base_url=base_url,
            model=model,
            api_key=os.environ.get("FORM_MODEL_LLM_API_KEY"),
            variants=variants,
            cache_path=configured_cache,
        )

    def _load_cache(self) -> dict[str, dict[str, list[str]]]:
        if self.cache_path is None or not self.cache_path.exists():
            return {}
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ParaphraseError(f"Cannot read paraphrase cache: {error}") from error
        if not isinstance(payload, dict):
            raise ParaphraseError("Paraphrase cache must contain a JSON object")
        return payload

    def _write_cache(self) -> None:
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(self._cache, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.cache_path)
        except OSError as error:
            raise ParaphraseError(f"Cannot write paraphrase cache: {error}") from error

    def _prompt(self, triples: list[QuestionTriple]) -> str:
        questions = [
            {"key": _request_key(triple), "text": triple.question.text}
            for triple in triples
        ]
        return (
            "Rewrite each poetry-form question as natural, conversational English. "
            f"Return exactly {self.variants} distinct paraphrases per question. "
            "Preserve every form name, number, line reference, rhyme scheme, "
            "negation, and the original meaning. Do not answer the questions, "
            "change their specificity, or add information. Return JSON only in "
            'the form {"paraphrases":[{"key":"question_key",'
            '"variants":["first rewrite","second rewrite"]}]}. '
            "Include every supplied key exactly once.\n"
            + json.dumps({"questions": questions}, ensure_ascii=False)
        )

    def _request(self, prompt: str) -> str:
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You rewrite questions without changing their meaning.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read())
            return payload["choices"][0]["message"]["content"]
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            raise ParaphraseError(f"Paraphrase request failed: {error}") from error

    @staticmethod
    def _decode(content: str) -> dict[str, Any]:
        content = content.strip()
        if content.startswith("```"):
            content = content.removeprefix("```json").removeprefix("```")
            content = content.removesuffix("```").strip()
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as error:
            raise ParaphraseError("Paraphrase response was not valid JSON") from error
        if not isinstance(payload, dict):
            raise ParaphraseError("Paraphrase response must be a JSON object")
        return payload

    def _validate(
        self, payload: dict[str, Any], triples: list[QuestionTriple]
    ) -> dict[str, list[str]]:
        entries = payload.get("paraphrases")
        if not isinstance(entries, list):
            raise ParaphraseError("Paraphrase response requires a paraphrases list")
        expected = [_request_key(triple) for triple in triples]
        output: dict[str, list[str]] = {}
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("key"), str):
                raise ParaphraseError("Each paraphrase entry requires a string key")
            key = entry["key"]
            if key in output:
                raise ParaphraseError(f"Duplicate paraphrase key: {key}")
            variants = entry.get("variants")
            if not isinstance(variants, list) or len(variants) != self.variants:
                raise ParaphraseError(
                    f"Question {key} must have exactly {self.variants} variants"
                )
            cleaned = []
            for variant in variants:
                if not isinstance(variant, str) or not variant.strip():
                    raise ParaphraseError(f"Question {key} has an empty paraphrase")
                text = variant.strip()
                if "\n" in text or "\r" in text:
                    raise ParaphraseError(f"Question {key} has a multiline paraphrase")
                cleaned.append(text)
            if len({text.casefold() for text in cleaned}) != len(cleaned):
                raise ParaphraseError(f"Question {key} has duplicate paraphrases")
            output[key] = cleaned
        if set(output) != set(expected) or len(output) != len(expected):
            missing = sorted(set(expected) - set(output))
            unknown = sorted(set(output) - set(expected))
            raise ParaphraseError(
                f"Paraphrase keys do not match request; missing={missing}, "
                f"unknown={unknown}"
            )
        return output

    def _batch_paraphrases(self, triples: list[QuestionTriple]) -> dict[str, list[str]]:
        keys = [_request_key(triple) for triple in triples]
        if len(keys) != len(set(keys)):
            raise ParaphraseError("A paraphrase batch contains duplicate example IDs")
        prompt = self._prompt(triples)
        digest = hashlib.sha256(
            json.dumps(
                {
                    "prompt_version": _PROMPT_VERSION,
                    "model": self.model,
                    "temperature": self.temperature,
                    "variants": self.variants,
                    "prompt": prompt,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        if digest not in self._cache:
            payload = self._decode(self._request(prompt))
            self._cache[digest] = self._validate(payload, triples)
            self._write_cache()
        cached = self._cache[digest]
        # Cache files are external inputs too; validate their shape before use.
        if not isinstance(cached, dict):
            raise ParaphraseError("Cached paraphrases must be keyed by question ID")
        entries = [{"key": key, "variants": cached.get(key)} for key in keys]
        return self._validate({"paraphrases": entries}, triples)

    def paraphrase(self, triples: list[QuestionTriple]) -> list[QuestionTriple]:
        output = []
        for start in range(0, len(triples), self.batch_size):
            batch = triples[start : start + self.batch_size]
            variants = self._batch_paraphrases(batch)
            for triple in batch:
                for index, text in enumerate(variants[_request_key(triple)], 1):
                    parent_id = triple.source.get("example_id")
                    paraphrase = {"model": self.model, "variant": index}
                    if parent_id:
                        paraphrase["parent_example_id"] = parent_id
                    source = {**triple.source, "paraphrase": paraphrase}
                    if parent_id:
                        source["example_id"] = f"{parent_id}:p{index}"
                    output.append(
                        replace(
                            triple,
                            question=replace(triple.question, text=text),
                            source=source,
                        )
                    )
        return output
