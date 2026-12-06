import pytest
from pydantic import ValidationError

from spec_rag.schemas import Chunk, PipelineConfig, section_matches


def make_chunk() -> Chunk:
    return Chunk(
        chunk_id="24.501:5.5.1.2.4:0",
        section_id="24.501:5.5.1.2.4",
        spec="24.501",
        version="18.14.0",
        release="Rel-18",
        section="5.5.1.2.4",
        title="Initial registration initiation",
        path=["5 Elementary procedures", "5.5 5GMM", "5.5.1.2.4 Initial registration initiation"],
        parent="5.5.1.2",
        text="The UE initiates the registration procedure.",
    )


def test_chunk_label() -> None:
    assert make_chunk().label == "[TS 24.501 §5.5.1.2.4]"


def test_chunk_embed_text() -> None:
    chunk = make_chunk()
    text = chunk.embed_text
    assert chunk.label in text
    assert chunk.title in text
    assert " > ".join(chunk.path) in text
    assert chunk.text in text


@pytest.mark.parametrize(
    ("retrieved", "gold", "expected"),
    [
        ("24.501:5.5.1.2.4", "24.501:5.5.1.2.4", True),
        ("24.501:5.5.1.2.4", "24.501:5.5.1", True),
        ("24.501:A.2", "24.501:A", True),
        ("24.501:5.5.10", "24.501:5.5.1", False),
        ("23.501:5.5.1", "24.501:5.5.1", False),
        ("24.501:5.5", "24.501:5.5.1", False),
    ],
)
def test_section_matches(retrieved: str, gold: str, expected: bool) -> None:
    assert section_matches(retrieved, gold) is expected


def test_pipeline_config_defaults() -> None:
    config = PipelineConfig()
    assert config.search == "hybrid"
    assert config.rerank is True
    assert config.router == "keyword"
    assert config.decompose is False
    assert config.expand_parents is False
    assert config.prompt == "strict"
    assert config.k == 6
    assert config.candidates == 30
    assert config.max_per_section is None


def test_pipeline_config_rejects_k_zero() -> None:
    with pytest.raises(ValidationError):
        PipelineConfig(k=0)
