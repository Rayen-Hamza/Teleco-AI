"""Evaluation test set: the item format, loading, and validation rules.

`testset.jsonl` holds 30 items: 10 simple questions per spec, 7 cross-spec questions and
3 out-of-corpus questions. Gold sections and reference answers were taken from the parsed corpus
(`data/processed/sections.jsonl`) after reading each section's text. Out-of-corpus items expect
the exact refusal sentence. The method is described in `context/tickets/T11-testset.md`.

Drafted by Claude from the section text; reviewed by the user, 2026-12-06 (batches S23 and S24
item by item; batch X/O approved by the user before it was shown). Frozen: later fixes go in the
README limitations.

Run `uv run python -m evaluation.testset` to load the file, validate it against the corpus and
print a summary.
"""

from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from spec_rag.jsonl import read_jsonl
from spec_rag.schemas import REFUSAL, SPECS, Spec

DEFAULT_PATH = Path(__file__).with_name("testset.jsonl")

ItemType = Literal["simple", "cross", "ooc"]

# Composition required by the brief ("Jeu de test (28 à 33 questions)").
SIMPLE_PER_SPEC = 10
CROSS_RANGE = (5, 10)
OOC_COUNT = 3


class TestItem(BaseModel):
    """One evaluation question with its gold sections and reference answer."""

    __test__ = False  # not a pytest test class, despite the name

    id: str  # "S23-01", "S24-01", "X-01", "O-01"
    type: ItemType
    specs: list[Spec]  # [] for ooc
    question: str
    gold_sections: list[str]  # section ids such as "24.501:A.1"; [] for ooc
    reference_answer: str  # REFUSAL for ooc


class TestsetError(ValueError):
    """The test set breaks one or more validation rules."""

    __test__ = False  # not a pytest test class, despite the name

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = list(violations)
        super().__init__("Invalid test set:\n" + "\n".join(f"- {v}" for v in self.violations))


def load_testset(path: Path = DEFAULT_PATH) -> list[TestItem]:
    """Read every item of the JSONL test set (no validation beyond the item schema)."""
    return read_jsonl(path, TestItem)


def _gold_spec(section_id: str) -> str:
    return section_id.split(":", 1)[0]


# --- Rules: each returns the list of violations it finds (empty = rule satisfied) -------------

Rule = Callable[[Sequence[TestItem], set[str]], list[str]]


def _check_counts(items: Sequence[TestItem], section_ids: set[str]) -> list[str]:
    """10 simple items per spec, 5-10 cross items, 3 out-of-corpus items."""
    violations = []
    simple = Counter(item.specs[0] for item in items if item.type == "simple" and item.specs)
    for spec in SPECS:
        if simple[spec] != SIMPLE_PER_SPEC:
            violations.append(
                f"expected {SIMPLE_PER_SPEC} simple items for {spec}, got {simple[spec]}"
            )
    n_cross = sum(item.type == "cross" for item in items)
    low, high = CROSS_RANGE
    if not low <= n_cross <= high:
        violations.append(f"expected {low}-{high} cross items, got {n_cross}")
    n_ooc = sum(item.type == "ooc" for item in items)
    if n_ooc != OOC_COUNT:
        violations.append(f"expected {OOC_COUNT} ooc items, got {n_ooc}")
    return violations


def _check_unique_ids(items: Sequence[TestItem], section_ids: set[str]) -> list[str]:
    """Item ids are unique."""
    counts = Counter(item.id for item in items)
    return [f"duplicate id {item_id} ({n} times)" for item_id, n in counts.items() if n > 1]


def _check_gold_exists(items: Sequence[TestItem], section_ids: set[str]) -> list[str]:
    """Every gold section id exists in the corpus."""
    return [
        f"{item.id}: gold section {gold} not in the corpus"
        for item in items
        for gold in item.gold_sections
        if gold not in section_ids
    ]


def _check_cross_has_both_specs(items: Sequence[TestItem], section_ids: set[str]) -> list[str]:
    """Cross items name both specs and have at least one gold section in each."""
    violations = []
    for item in items:
        if item.type != "cross":
            continue
        if sorted(item.specs) != sorted(SPECS):
            violations.append(f"{item.id}: cross item must list both specs, got {item.specs}")
        gold_specs = {_gold_spec(gold) for gold in item.gold_sections}
        for spec in SPECS:
            if spec not in gold_specs:
                violations.append(f"{item.id}: cross item has no gold section in {spec}")
    return violations


def _check_ooc_has_no_gold(items: Sequence[TestItem], section_ids: set[str]) -> list[str]:
    """Out-of-corpus items have no specs, no gold and the refusal; in-corpus items do not."""
    violations = []
    for item in items:
        if item.type == "ooc":
            if item.specs or item.gold_sections:
                violations.append(f"{item.id}: ooc item must have no specs and no gold sections")
            if item.reference_answer != REFUSAL:
                violations.append(f"{item.id}: ooc reference answer must be the refusal sentence")
        elif item.reference_answer == REFUSAL:
            violations.append(f"{item.id}: in-corpus item has the refusal as reference answer")
    return violations


def _check_simple_spec_consistency(items: Sequence[TestItem], section_ids: set[str]) -> list[str]:
    """Simple items name exactly one spec and all their gold sections belong to it."""
    violations = []
    for item in items:
        if item.type != "simple":
            continue
        if len(item.specs) != 1:
            violations.append(
                f"{item.id}: simple item must list exactly one spec, got {item.specs}"
            )
            continue
        if not item.gold_sections:
            violations.append(f"{item.id}: simple item has no gold section")
        wrong = [gold for gold in item.gold_sections if _gold_spec(gold) != item.specs[0]]
        if wrong:
            violations.append(f"{item.id}: gold sections {wrong} are not in {item.specs[0]}")
    return violations


RULES: tuple[Rule, ...] = (
    _check_counts,
    _check_unique_ids,
    _check_gold_exists,
    _check_cross_has_both_specs,
    _check_ooc_has_no_gold,
    _check_simple_spec_consistency,
)


def validate_testset(items: Sequence[TestItem], section_ids: set[str]) -> None:
    """Raise TestsetError listing every violated rule."""
    violations = [violation for rule in RULES for violation in rule(items, section_ids)]
    if violations:
        raise TestsetError(violations)


def summarize(items: Sequence[TestItem]) -> str:
    """One line per item plus the per-type counts."""
    lines = [f"{'id':<7} {'type':<7} {'specs':<14} {'gold':<40} question"]
    for item in items:
        specs = ",".join(item.specs) or "-"
        gold = ",".join(item.gold_sections) or "-"
        lines.append(f"{item.id:<7} {item.type:<7} {specs:<14} {gold:<40} {item.question}")
    kinds = Counter(
        f"simple {item.specs[0]}" if item.type == "simple" else item.type for item in items
    )
    counts = " / ".join(f"{kind}: {n}" for kind, n in sorted(kinds.items()))
    lines.append(f"\n{len(items)} items ({counts})")
    return "\n".join(lines)


def main() -> None:
    """Load the test set, validate it against the processed corpus and print a summary."""
    from spec_rag.ingestion.repository import CorpusRepository
    from spec_rag.settings import get_settings

    items = load_testset()
    sections = CorpusRepository(get_settings().processed_dir).load_sections()
    print(summarize(items))
    validate_testset(items, {section.section_id for section in sections})
    print("Validation passed.")


if __name__ == "__main__":
    main()
