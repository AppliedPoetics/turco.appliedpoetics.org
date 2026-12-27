"""One registry with explicit analyzer and realizer capabilities."""

from __future__ import annotations

from dataclasses import dataclass

from form_model.form_specs import NAMED_SPECS, FormSpec
from form_model.grammar import GENERATIVE_SPECS, GenerativeFormSpec


@dataclass(frozen=True, slots=True)
class FormRegistration:
    name: str
    display_name: str
    structural_spec: FormSpec | None = None
    generative_spec: GenerativeFormSpec | None = None

    @property
    def can_analyze_named_form(self) -> bool:
        return self.structural_spec is not None

    @property
    def can_realize(self) -> bool:
        return self.generative_spec is not None


FORM_REGISTRY = {
    **{
        name: FormRegistration(
            name=name,
            display_name=name.replace("_", " "),
            structural_spec=spec,
        )
        for name, spec in NAMED_SPECS.items()
    },
    **{
        name: FormRegistration(
            name=name,
            display_name=name.replace("_", " "),
            generative_spec=spec,
        )
        for name, spec in GENERATIVE_SPECS.items()
    },
}


def named_form_names() -> tuple[str, ...]:
    return tuple(
        name for name, form in FORM_REGISTRY.items() if form.can_analyze_named_form
    )


def realizer_form_names() -> tuple[str, ...]:
    return tuple(name for name, form in FORM_REGISTRY.items() if form.can_realize)


def named_form_spec(name: str) -> FormSpec:
    form = FORM_REGISTRY.get(name)
    if form is None or form.structural_spec is None:
        raise ValueError(f"Unknown analyzer form specification: {name}")
    return form.structural_spec


def generative_form_spec(name: str) -> GenerativeFormSpec:
    form = FORM_REGISTRY.get(name)
    if form is None or form.generative_spec is None:
        raise ValueError(f"Unknown realizer form specification: {name}")
    return form.generative_spec
