"""Routers: keyword rules, LLM router with fallback, and the Router contract."""

from collections.abc import Callable

import pytest
from fakes import FakeChatModel

from spec_rag.prompts import ROUTER_PROMPT
from spec_rag.retrieval.routers import KeywordRouter, LLMRouter, NoRouter, Router, signal_scores
from spec_rag.schemas import SPECS

BOTH = ["23.501", "24.501"]
REGISTRATION_Q = (
    "Describe the registration procedure and the NAS messages exchanged between the UE and the AMF."
)


# --- KeywordRouter -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        # acceptance criteria
        ("What does cause #9 mean in 5GMM?", ["24.501"]),
        ("What are the functions of the UPF?", ["23.501"]),
        (REGISTRATION_Q, BOTH),
        # NAS (24.501)
        ("What does 5GMM cause #9 mean?", ["24.501"]),
        ("When is timer T3512 started?", ["24.501"]),
        ("Which IEs are in the REGISTRATION REJECT message?", ["24.501"]),
        ("What does the UE do when it receives a SECURITY MODE COMMAND?", ["24.501"]),
        ("What is the 5GSM cause value for insufficient resources?", ["24.501"]),
        ("What is the message type of the DL NAS TRANSPORT message?", ["24.501"]),
        # Architecture (23.501)
        ("What is the role of the NSSF?", ["23.501"]),
        ("What is the 5QI and how is it used in the QoS model?", ["23.501"]),
        ("Which network functions use the N4 reference point?", ["23.501"]),
        ("Explain the SSC modes for PDU sessions.", ["23.501"]),
        ("How does network slicing work in home-routed roaming?", ["23.501"]),
        # Explicit mentions win
        ("According to TS 23.501, what does 5GMM cause #9 mean?", ["23.501"]),
        ("In 24.501, what is the role of the NSSF?", ["24.501"]),
        ("What does TS23501 say about the AMF?", ["23.501"]),
        ("What does the stage 3 spec say about the UPF?", ["24.501"]),
        ("Compare TS 23.501 and TS 24.501 on registration.", BOTH),
        # Ambiguous or no signal -> both
        ("How is the S-NSSAI handled?", BOTH),
        ("What is MICO mode?", BOTH),
        ("What is the role of the AMF?", BOTH),
        (
            "How does the UE register to the 5G network and which network functions are involved?",
            BOTH,
        ),
        ("What is the registration procedure?", BOTH),
        # Registration: message names and state names are not the ambiguous "registration"
        ("How many registration requests can the UE send?", ["24.501"]),
        ("Which IEs are in the DEREGISTRATION ACCEPT message?", ["24.501"]),
        ("When does the UE enter 5GMM-DEREGISTERED?", ["24.501"]),
        ("What does the UE do in the 5GMM-REGISTERED.NORMAL-SERVICE substate?", ["24.501"]),
        ("What is the difference between RM-REGISTERED and RM-DEREGISTERED?", ["23.501"]),
        ("What are CM-IDLE and CM-CONNECTED?", ["23.501"]),
        ("How does the 5G system protect user privacy?", BOTH),
        ("", BOTH),
    ],
)
def test_keyword_router(question: str, expected: list[str]) -> None:
    assert KeywordRouter().route(question) == expected


def test_keyword_router_is_case_insensitive() -> None:
    assert KeywordRouter().route("what is the role of the nssf?") == ["23.501"]
    assert KeywordRouter().route("WHAT DOES 5GMM CAUSE #9 MEAN?") == ["24.501"]


def test_signal_scores_count_per_spec() -> None:
    scores = signal_scores(REGISTRATION_Q)
    assert scores["24.501"] >= 1 and scores["23.501"] >= 1
    assert signal_scores("What are the functions of the UPF?") == {"23.501": 1, "24.501": 0}


def test_spec_numbers_inside_longer_numbers_are_not_explicit() -> None:
    # "123.5012" must not count as an explicit 23.501 mention.
    assert KeywordRouter().route("Value 123.5012 in 5GMM cause #9?") == ["24.501"]


# --- LLMRouter ---------------------------------------------------------------------------------


def test_llm_router_uses_model_answer() -> None:
    chat = FakeChatModel(default='```json\n{"specs": ["24.501"]}\n```')
    assert LLMRouter(chat).route("What is the role of the NSSF?") == ["24.501"]
    messages = chat.calls[0]
    assert messages[0] == {"role": "system", "content": ROUTER_PROMPT}
    assert messages[1] == {"role": "user", "content": "What is the role of the NSSF?"}


def test_llm_router_sorts_and_dedupes() -> None:
    chat = FakeChatModel(default='{"specs": ["24.501", "23.501", "24.501"]}')
    assert LLMRouter(chat).route("anything") == BOTH


@pytest.mark.parametrize(
    "reply",
    [
        "not json at all",
        '{"specs": []}',
        '{"specs": ["38.331"]}',
        '{"specs": ["23.501", "38.331"]}',
        '{"spec": "23.501"}',
        '["23.501"]',
        '{"specs": "23.501"}',
    ],
)
def test_llm_router_falls_back_to_keyword_router(reply: str) -> None:
    router = LLMRouter(FakeChatModel(default=reply))
    assert router.route("What does 5GMM cause #9 mean?") == ["24.501"]
    assert router.route("What is the role of the NSSF?") == ["23.501"]


def test_llm_router_uses_injected_fallback() -> None:
    class Fixed:
        def route(self, question: str) -> list[str]:
            return ["23.501"]

    router = LLMRouter(FakeChatModel(default="garbage"), fallback=Fixed())
    assert router.route("What does 5GMM cause #9 mean?") == ["23.501"]


# --- NoRouter ----------------------------------------------------------------------------------


def test_no_router_returns_none() -> None:
    assert NoRouter().route(REGISTRATION_Q) is None


# --- Contract: every Router --------------------------------------------------------------------

ROUTERS: dict[str, Callable[[], Router]] = {
    "keyword": KeywordRouter,
    "llm": lambda: LLMRouter(FakeChatModel(default='{"specs": ["24.501", "23.501"]}')),
    "llm-garbage": lambda: LLMRouter(FakeChatModel(default="garbage")),
    "none": NoRouter,
}
QUESTIONS = [
    "What does 5GMM cause #9 mean?",
    "What is the role of the NSSF?",
    REGISTRATION_Q,
    "Hello?",
    "",
]


@pytest.mark.parametrize("name", ROUTERS)
@pytest.mark.parametrize("question", QUESTIONS)
def test_router_contract(name: str, question: str) -> None:
    route = ROUTERS[name]().route(question)
    if route is None:
        assert name == "none"  # only NoRouter may return None
        return
    assert route, "route must be non-empty"
    assert set(route) <= set(SPECS)
    assert route == sorted(set(route), key=SPECS.index)  # SPECS order, no duplicates
