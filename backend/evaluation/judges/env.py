"""Judge LLM presets from the repo-root `.env` (python-dotenv only, no `spec_rag`).

Every judge is an OpenAI-compatible chat model. The preset name is part of every output and cache
path, so scores from different judge models never mix.
- `gemini-*`: the generator's endpoint and key (`LLM_BASE_URL` / `LLM_API_KEY`). Free-tier limits
  are per model (e.g. gemini-3.1-flash-lite: 15 requests/min, 500/day; gemini-3-flash and
  gemini-3.6-flash: 20/day), so requests are paced 4.2 s apart. `gemini-3.5-flash-lite` is the
  generator itself (self-evaluation): used only to fill items no other judge could score.
  `gemini-3.1-flash-lite` answers without hidden thinking when no `reasoning_effort` is sent;
  the 3.x Flash models think, so they get the lowest effort the endpoint accepts ("low";
  "minimal" is refused by gemini-3.8-flash).
- `groq`: `JUDGE_BASE_URL` / `JUDGE_API_KEY` / `JUDGE_MODEL` (same defaults as
  `spec_rag.settings`), `openai/gpt-oss-120b`, a reasoning model run with "low".

gemini-2.5-flash and gemini-2.5-flash-lite are not presets: the endpoint answers 404 "no longer
available to new users" (checked 6 Dec 2026).
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from evaluation.judges.base import REPO_ROOT

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_INTERVAL = 4.2  # 15 requests/min


@dataclass(frozen=True)
class _Gemini:
    model: str
    reasoning_effort: str | None


# preset name -> Gemini model; the first preset is the default judge.
GEMINI_PRESETS = {
    "gemini-3.1-flash-lite": _Gemini("gemini-3.1-flash-lite", None),
    "gemini-3.8-flash": _Gemini("gemini-3.8-flash", "low"),
    "gemini-3.6-flash": _Gemini("gemini-3.6-flash", "low"),
    "gemini-3-flash": _Gemini("gemini-3-flash-preview", "low"),
    # The generator itself: self-evaluation, used only to fill items no other judge could score
    # within quota (the user's decision, 6 Dec). Last, so it never overrides another judge.
    "gemini-3.5-flash-lite": _Gemini("gemini-3.5-flash-lite", None),
}
GENERATOR_JUDGES = ("gemini-3.5-flash-lite",)
PRESETS = (*GEMINI_PRESETS, "groq")


@dataclass(frozen=True)
class JudgeEnv:
    name: str  # preset name (part of every output and cache path)
    base_url: str
    api_key: str
    model: str
    reasoning_effort: str | None = None  # sent only when set
    min_interval: float = 0.0  # seconds between two requests (the provider's per-minute limit)

    def __repr__(self) -> str:  # never print the key
        return f"JudgeEnv(name={self.name!r}, base_url={self.base_url!r}, model={self.model!r})"


def judge_env(preset: str = PRESETS[0]) -> JudgeEnv:
    """The judge LLM settings of `preset`; exits when its API key is missing."""
    load_dotenv(REPO_ROOT / ".env")
    get = os.environ.get
    if preset == "groq":
        env = JudgeEnv(
            "groq",
            get("JUDGE_BASE_URL") or GROQ_BASE_URL,
            get("JUDGE_API_KEY", ""),
            get("JUDGE_MODEL") or GROQ_MODEL,
            reasoning_effort="low",
            min_interval=2.1,  # 30 requests/min
        )
    elif preset in GEMINI_PRESETS:
        gemini = GEMINI_PRESETS[preset]
        env = JudgeEnv(
            preset,
            get("LLM_BASE_URL") or GEMINI_BASE_URL,
            get("LLM_API_KEY", ""),
            gemini.model,
            gemini.reasoning_effort,
            GEMINI_INTERVAL,
        )
    else:
        raise SystemExit(f"unknown judge {preset!r}; known: {list(PRESETS)}")
    if not env.api_key:
        raise SystemExit(f"no API key for the {preset} judge (repo-root .env)")
    return env
