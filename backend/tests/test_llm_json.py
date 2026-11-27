import pytest

from spec_rag.llm_json import parse_json_reply


@pytest.mark.parametrize(
    "text",
    [
        '{"specs": ["24.501"]}',
        '```json\n{"specs": ["24.501"]}\n```',
        '  ```\n{"specs": ["24.501"]}```  ',
        'Here is the JSON:\n```json\n{"specs": ["24.501"]}\n```\nHope this helps.',
    ],
)
def test_parses_plain_and_fenced_objects(text: str) -> None:
    assert parse_json_reply(text) == {"specs": ["24.501"]}


def test_parses_arrays() -> None:
    assert parse_json_reply('```json\n["a", "b"]\n```') == ["a", "b"]


@pytest.mark.parametrize("text", ["not json", '"just a string"', "42", "```json\n{oops}\n```"])
def test_rejects_invalid_or_scalar_replies(text: str) -> None:
    with pytest.raises(ValueError):
        parse_json_reply(text)
