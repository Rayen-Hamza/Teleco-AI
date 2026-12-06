"""Formats the retrieved passages into the context block the LLM reads."""

from collections.abc import Sequence

from spec_rag.schemas import Hit

SEPARATOR = "\n\n---\n\n"


def build_context(hits: Sequence[Hit]) -> str:
    """'{label} {title}\n{path}\n\n{text}' blocks joined by '\n\n---\n\n', in rank order.

    Each block starts with the chunk's citation label, so the label the model copies is
    exactly the one `invalid_citations` checks against.
    """
    return SEPARATOR.join(hit.chunk.embed_text for hit in hits)
