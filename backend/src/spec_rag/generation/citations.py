"""Pure functions: parse the citations of an answer, validate them, detect the refusal."""

import re
from collections.abc import Sequence

from spec_rag.schemas import REFUSAL, Hit

_SECTION = r"(?:[A-Z]|\d+[A-Za-z]?)(?:\.\d+[A-Za-z]?)*(?!\w)"  # "5.5.1.2.4", "A.1", "5.35A.3.1"
_NUMBERED = r"\d+[A-Za-z]?(?:\.\d+[A-Za-z]?)*(?!\w)"
_MARK = r"(?i:§|clauses?|sections?)"
# "TS 24.501 §5.5.1.2.4", "TS 24.501, clause A.1", "TS 23.501 §5.3.2, §5.3.3 and 5.3.4": one spec,
# then one or more sections (an annex after the first needs its own mark, so "and A UE" is
# prose). Any spec number is captured, so a citation of a foreign spec is flagged invalid.
CITATION_RE = re.compile(
    rf"\bTS\s*(?P<spec>\d{{2}}\.\d{{3}})\s*,?\s*{_MARK}\s*(?P<sections>{_SECTION}"
    rf"(?:\s*(?:,|and|&)\s*(?:{_MARK}\s*{_SECTION}|{_NUMBERED}))*)"
)
_SECTION_RE = re.compile(rf"(?<![\w.]){_SECTION}")
_MARK_RE = re.compile(_MARK)


def parse_citations(text: str) -> list[str]:
    """Normalised section ids ("24.501:A.1") cited in `text`, first-appearance order, deduped."""
    cited: list[str] = []
    for match in CITATION_RE.finditer(text):
        sections = _MARK_RE.sub(" ", match["sections"])
        for section in _SECTION_RE.findall(sections):
            section_id = f"{match['spec']}:{section}"
            if section_id not in cited:
                cited.append(section_id)
    return cited


def invalid_citations(cited: Sequence[str], hits: Sequence[Hit]) -> list[str]:
    """Cited ids not equal to the section_id of any provided hit (exact match only)."""
    provided = {hit.chunk.section_id for hit in hits}
    return [section_id for section_id in cited if section_id not in provided]


def _normalise(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def is_refusal(answer: str) -> bool:
    """True if the answer contains the refusal sentence (case and punctuation ignored)."""
    return _normalise(REFUSAL) in _normalise(answer)
