"""Routers: decide which spec(s) a question targets (Strategy; picked by key in container.py)."""

import re
from typing import Protocol

from spec_rag.llm_json import parse_json_reply
from spec_rag.ports import ChatModel
from spec_rag.prompts import ROUTER_PROMPT
from spec_rag.schemas import SPECS, Spec


class Router(Protocol):
    """Maps a question to the specs to search."""

    def route(self, question: str) -> list[Spec] | None:
        """Return a non-empty list of specs in SPECS order, or None for an unfiltered search."""
        ...


def _compile(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)


# --- Routing rules (data; KeywordRouter only scores and decides) ------------------------------

# Explicit mentions of a spec win over every other signal.
EXPLICIT: dict[Spec, re.Pattern[str]] = {
    "23.501": re.compile(r"(?<!\d)23\.?501(?!\d)|\bstage[- ]?2\b", re.IGNORECASE),
    "24.501": re.compile(
        r"(?<!\d)24\.?501(?!\d)|\bstage[- ]?3\b|\bnas\s+protocol\b", re.IGNORECASE
    ),
}

# TS 24.501 (Stage 3, NAS): protocol entities, causes, timers, IEs and NAS message names.
_NAS = _compile(
    r"\b5gmm\b",
    r"\b5gsm\b",
    r"\bnas\b",
    r"\bcause\s*#?\s*\d+",
    r"\bcause values?\b",
    r"\bt3\d{3}\b",
    r"\biei?s?\b",  # IE, IEI, IEs
    r"\binformation elements?\b",
    r"\bmessage types?\b",
    # NAS message names
    r"\bregistration (request|accept|reject|complete)s?\b",
    r"\bderegistration (request|accept)s?\b",
    r"\bservice (request|accept|reject)\b",
    r"\bsecurity mode (command|complete|reject)\b",
    r"\bauthentication (request|response|reject|failure)\b",
    r"\bpdu session (establishment|modification|release) "
    r"(request|accept|reject|command|complete)\b",
    r"\bconfiguration update command\b",
    r"\b(dl|ul) nas transport\b",
)

# TS 23.501 (Stage 2, architecture): network functions, reference points, QoS, slicing.
_ARCHITECTURE = _compile(
    r"\barchitecture\b",
    r"\bnetwork functions?\b",
    r"\breference points?\b",
    r"\bn\d{1,2}\b",
    r"\bservice[- ]based\b",
    r"\b(upf|pcf|nrf|nssf|udm|udr|nef|scp)s?\b",
    r"\bqos flows?\b",
    r"\b5qi\b",
    r"\bqos model\b",
    r"\bnetwork slic",
    r"\bssc modes?\b",
    r"\bladn\b",
    r"\bedge computing\b",
    r"\broaming\b",
    r"\b(rm|cm)-(idle|connected|(de)?registered)\b",  # RM/CM states
)

# Concepts central to both specs: they count for both sides. AMF and SMF are the NAS peers of
# the UE (24.501) and core network functions (23.501), so a question naming them alongside a
# NAS term is usually cross-spec. Registration is specified at both stages (flow and network
# functions in 23.501, NAS messages and states in 24.501), so it counts for both too.
_AMBIGUOUS = _compile(
    r"\bs-nssai\b",
    r"\bmico\b",
    r"\bamf\b",
    r"\bsmf\b",
    # ...but not the NAS message names (REGISTRATION REQUEST/ACCEPT/...), which stay 24.501-only,
    # nor the state names 5GMM-(DE)REGISTERED (24.501) and RM-(DE)REGISTERED (23.501).
    r"(?<!5gmm-)(?<!rm-)\b(de-?)?regist(er|ers|ered|ering|ration)\b"
    r"(?!\s+(request|accept|reject|complete)s?\b)",
)

SIGNALS: dict[Spec, tuple[re.Pattern[str], ...]] = {
    "23.501": _ARCHITECTURE + _AMBIGUOUS,
    "24.501": _NAS + _AMBIGUOUS,
}


# --- Strategies -------------------------------------------------------------------------------


class KeywordRouter:
    """Rule-based router: explicit mentions win; else the only side with signals; else both."""

    def route(self, question: str) -> list[Spec]:
        """Return the explicitly named specs, else the single spec with signals, else both."""
        named = [spec for spec in SPECS if EXPLICIT[spec].search(question)]
        if named:
            return named
        scores = signal_scores(question)
        hit = [spec for spec in SPECS if scores[spec] > 0]
        return hit if len(hit) == 1 else list(SPECS)


def signal_scores(question: str) -> dict[Spec, int]:
    """Number of matching signal patterns per spec (also handy to debug the rules)."""
    return {spec: sum(1 for pattern in SIGNALS[spec] if pattern.search(question)) for spec in SPECS}


class LLMRouter:
    """Asks the chat model which specs apply; delegates to `fallback` on an unusable reply."""

    def __init__(self, chat: ChatModel, fallback: Router | None = None) -> None:
        self._chat = chat
        self._fallback: Router = fallback if fallback is not None else KeywordRouter()

    def route(self, question: str) -> list[Spec] | None:
        """Return the specs the model picked (SPECS order), or the fallback's route."""
        reply = self._chat.complete(
            [
                {"role": "system", "content": ROUTER_PROMPT},
                {"role": "user", "content": question},
            ]
        )
        try:
            return _parse_specs(reply)
        except ValueError:
            return self._fallback.route(question)


def _parse_specs(reply: str) -> list[Spec]:
    """Parse `{"specs": [...]}` into a non-empty subset of SPECS; ValueError otherwise."""
    data = parse_json_reply(reply)
    specs = data.get("specs") if isinstance(data, dict) else None
    if not isinstance(specs, list) or not specs:
        raise ValueError(f"expected a non-empty 'specs' list, got {reply!r}")
    picked = {str(spec).strip() for spec in specs}
    if not picked <= set(SPECS):
        raise ValueError(f"unknown specs {sorted(picked - set(SPECS))}")
    return [spec for spec in SPECS if spec in picked]


class NoRouter:
    """No routing: search every spec (unfiltered)."""

    def route(self, question: str) -> None:
        """Always None."""
        return None
