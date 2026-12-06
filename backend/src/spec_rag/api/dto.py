"""HTTP shapes of the API, kept apart from the domain contracts in `schemas.py`."""

import types
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, Field, StringConstraints
from pydantic.fields import FieldInfo

from spec_rag.schemas import PipelineConfig, Spec, SpecInfo

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]


class AskRequest(BaseModel):
    """A question plus an optional, partial config: omitted fields take their defaults."""

    question: Question
    config: PipelineConfig = Field(default_factory=PipelineConfig)


class FieldOptions(BaseModel):
    """What the settings panel may set for one `PipelineConfig` field."""

    kind: Literal["choice", "bool", "int"]
    choices: list[str] | None = None  # kind "choice": the allowed values, in Literal order
    min: int | None = None  # kind "int": inclusive bounds; None means unbounded
    max: int | None = None
    nullable: bool = False  # null is allowed (max_per_section: null = no cap)


class ConfigInfo(BaseModel):
    """Default config and, per field, its allowed values (derived from `PipelineConfig`)."""

    defaults: PipelineConfig
    options: dict[str, FieldOptions]


class SpecSummary(BaseModel):
    """One indexed specification."""

    spec: Spec
    version: str
    release: str
    title: str


class HealthInfo(BaseModel):
    """Readiness: the corpus size and specs, or why the pipeline is not built."""

    status: Literal["ok", "not_ready"]
    chunks: int
    specs: list[SpecSummary]
    detail: str | None = None


class ErrorInfo(BaseModel):
    """Body of the 502 / 503 error responses."""

    detail: str


def spec_summaries(corpus: tuple[SpecInfo, ...]) -> list[SpecSummary]:
    """The public fields of each corpus entry."""
    return [SpecSummary.model_validate(info, from_attributes=True) for info in corpus]


def config_info() -> ConfigInfo:
    """Describe every `PipelineConfig` field, so a new field shows up without API changes."""
    options = {name: field_options(field) for name, field in PipelineConfig.model_fields.items()}
    return ConfigInfo(defaults=PipelineConfig(), options=options)


def field_options(field: FieldInfo) -> FieldOptions:
    """Map a field's annotation and bounds to its options; TypeError for unsupported types."""
    annotation, nullable = _strip_none(field.annotation)
    if get_origin(annotation) is Literal:
        return FieldOptions(kind="choice", choices=list(get_args(annotation)), nullable=nullable)
    if annotation is bool:
        return FieldOptions(kind="bool", nullable=nullable)
    if annotation is int:
        return FieldOptions(
            kind="int", min=_bound(field, "ge"), max=_bound(field, "le"), nullable=nullable
        )
    raise TypeError(f"unsupported config field type: {field.annotation!r}")


def _strip_none(annotation: Any) -> tuple[Any, bool]:
    """`X | None` → (X, True); anything else → (annotation, False)."""
    if get_origin(annotation) in (Union, types.UnionType):
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(args) == 1:
            return args[0], len(args) < len(get_args(annotation))
    return annotation, False


def _bound(field: FieldInfo, name: str) -> int | None:
    return next((getattr(m, name) for m in field.metadata if hasattr(m, name)), None)
