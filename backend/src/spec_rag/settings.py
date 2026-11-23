"""Settings from the repo-root .env, derived data paths and the corpus registry."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from spec_rag.schemas import SpecInfo

REPO_ROOT = Path(__file__).resolve().parents[3]

CORPUS: tuple[SpecInfo, ...] = (
    SpecInfo(
        spec="23.501",
        title="System architecture for the 5G System (5GS); Stage 2",
        version="18.12.0",
        release="Rel-18",
        code="23501-ic0",
        url="https://www.3gpp.org/ftp/Specs/archive/23_series/23.501/23501-ic0.zip",
    ),
    SpecInfo(
        spec="24.501",
        title="Non-Access-Stratum (NAS) protocol for 5G System (5GS); Stage 3",
        version="18.14.0",
        release="Rel-18",
        code="24501-ie0",
        url="https://www.3gpp.org/ftp/Specs/archive/24_series/24.501/24501-ie0.zip",
    ),
)


class Settings(BaseSettings):
    """Runtime configuration; every field can be overridden by the matching env var."""

    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    cf_account_id: str = ""
    cf_api_token: str = ""
    embed_model: str = "@cf/baai/bge-m3"
    rerank_model: str = "@cf/baai/bge-reranker-base"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"
    judge_base_url: str = "https://api.groq.com/openai/v1"
    judge_api_key: str = ""
    judge_model: str = "openai/gpt-oss-120b"
    data_dir: Path = REPO_ROOT / "data"

    @property
    def raw_dir(self) -> Path:
        """Downloaded zips and extracted docx files."""
        return self.data_dir / "raw"

    @property
    def md_dir(self) -> Path:
        """Pandoc markdown, one file per spec."""
        return self.data_dir / "md"

    @property
    def processed_dir(self) -> Path:
        """sections.jsonl / chunks.jsonl (file names owned by CorpusRepository)."""
        return self.data_dir / "processed"

    @property
    def index_dir(self) -> Path:
        """Persistent Chroma index."""
        return self.data_dir / "index"

    @property
    def cache_dir(self) -> Path:
        """Disk cache of every remote call."""
        return self.data_dir / "cache"

    @property
    def results_dir(self) -> Path:
        """Committed evaluation outputs."""
        return REPO_ROOT / "results"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, read once from the environment."""
    return Settings()
