from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Tenant that owns SEED_PDFS. With PUBLIC_MODE on, every visitor can read (not delete) its documents.
SHARED_OWNER = "default"


def _split_csv(value: object) -> object:
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("["):
            import json

            return json.loads(value)
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "DocuMind"
    environment: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    log_json: bool = True
    data_dir: Path = PROJECT_ROOT / "data"
    static_dir: Path = PROJECT_ROOT / "static"
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["*"])
    api_keys: Annotated[list[SecretStr], NoDecode] = Field(default_factory=list)
    # Comma-separated PDF paths ingested at startup if missing: keeps a public demo usable on hosts
    # without persistent disk (Render free tier), where a restart empties data/.
    seed_pdfs: Annotated[list[str], NoDecode] = Field(default_factory=list)
    query_rate_limit_per_min: int = 60

    # Public multi-user mode (a hosted demo anyone can open)
    # Each browser sends a random X-Session-ID and gets its own private space: visitors never see,
    # query or delete each other's PDFs. SEED_PDFS stay visible to everyone as read-only demo documents.
    public_mode: bool = False
    trust_proxy_headers: bool = False  # client IP from X-Forwarded-For (set true behind Render, Fly, Railway)
    daily_queries_per_user: int = 0  # questions per visitor per UTC day (0 = unlimited)
    daily_queries_per_ip: int = 0  # also cap per IP, so clearing storage does not reset the limit (0 = off)
    max_documents_per_user: int = 0  # PDFs a visitor can keep at once (0 = unlimited)
    visitor_document_ttl_hours: float = 0  # delete visitors' PDFs after this long (0 = keep; demo docs are never deleted)
    cleanup_interval_s: int = 900
    max_upload_mb: int = 50
    max_pdf_pages: int = 500  # larger PDFs are rejected before parsing (CPU and memory guard)
    pdf_extract_tables: bool = True  # detect tables and index them as Markdown tables
    # OCR for scanned pages: auto = Tesseract if installed, else RapidOCR (pip install rapidocr_onnxruntime), else none
    ocr_backend: Literal["auto", "tesseract", "rapidocr", "off"] = "auto"
    ocr_language: str = "eng"  # Tesseract language code(s), e.g. "eng+hin"
    ocr_dpi: int = 300
    ingest_workers: int = 1  # background ingestion workers (POST /documents?background=true)
    ingest_queue_size: int = 20  # uploads waiting beyond this get 503
    warmup_models: bool = False

    # LLM (Groq)
    groq_api_key: SecretStr | None = None
    llm_model: str = "llama-3.3-70b-versatile"
    # comma-separated models tried in order when LLM_MODEL is rate-limited, out of quota or failing
    llm_fallback_models: str = ""
    vision_model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 2048  # includes gpt-oss's hidden reasoning tokens; a cut-off answer is retried at 2x
    llm_reasoning_effort: str = ""  # gpt-oss only: low | medium | high (empty = provider default)
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    llm_retry_base_delay_s: float = 1.0
    llm_max_concurrency: int = 5
    llm_requests_per_minute: int = 30
    circuit_failure_threshold: int = 5
    circuit_recovery_s: float = 30.0

    # Vector store
    vector_backend: Literal["auto", "pinecone", "local"] = "auto"
    pinecone_api_key: SecretStr | None = None
    pinecone_index: str = "deeplearningproject1"
    # A fresh namespace keeps v2 vectors (with document_id metadata) separate
    # from the vectors the v1 code wrote into the default namespace.
    pinecone_namespace: str = "documind-v2"

    # Models
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    # BGE v1.5 recommends this instruction for short query -> passage retrieval.
    embedding_query_instruction: str = "Represent this sentence for searching relevant passages: "
    embedding_batch_size: int = 32
    reranker_model: str = "BAAI/bge-reranker-base"
    model_device: str = "cpu"
    # local = run the models above on this machine (needs torch, ~3 GB RAM)
    # jina  = call the Jina AI API instead (no torch; fits a 512 MB free host such as Render)
    # auto  = jina when JINA_API_KEY is set, otherwise local
    model_provider: Literal["auto", "local", "jina"] = "auto"
    jina_api_key: SecretStr | None = None
    jina_embedding_model: str = "jina-embeddings-v3"
    jina_embedding_dimension: int = 1024
    jina_reranker_model: str = "jina-reranker-v2-base-multilingual"

    # Chunking
    chunk_strategy: Literal["recursive", "structure", "parent_child"] = "structure"
    chunk_size: int = 800
    chunk_overlap: int = 100
    parent_chunk_size: int = 2000
    min_chunk_chars: int = 40

    # Retrieval
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    fusion_mode: Literal["rrf", "append"] = "rrf"
    rerank_enabled: bool = True
    dense_top_k: int = 20
    bm25_top_k: int = 20
    rrf_k: int = 60
    rerank_candidates: int = 15
    final_top_k: int = 5
    summary_top_k: int = 8
    retrieval_good_score: float = 0.5
    retrieval_min_score: float = 0.1
    max_context_chars: int = 12000

    # Orchestration / verification
    max_query_rewrites: int = 1
    max_generations: int = 2
    enable_llm_query_rewrite: bool = False
    # LLM step that splits complex questions the rules miss into sub-questions (one extra small LLM call)
    enable_llm_decomposition: bool = False
    decomposition_min_words: int = 12  # only questions at least this long are sent to the LLM decomposer
    verification_mode: Literal["annotate", "remove"] = "annotate"
    verify_with_embeddings: bool = True
    evidence_semantic_threshold: float = 0.65
    evidence_lexical_threshold: float = 0.5
    min_citation_coverage: float = 0.6
    max_unsupported_ratio: float = 0.25

    # Memory / cache
    redis_url: str = "redis://localhost:6379/0"
    redis_required: bool = False
    conversation_ttl_s: int = 86400
    conversation_max_turns: int = 10
    prompt_history_turns: int = 3
    cache_enabled: bool = True
    cache_ttl_s: int = 3600

    # Multimodal
    vision_page_mode: Literal["auto", "all", "none"] = "auto"
    vision_max_concurrency: int = 3
    vision_dpi: int = 150
    vision_max_side: int = 1568
    vision_min_drawings: int = 25
    vision_max_pages: int = 40

    prompt_version: str = "v2.0"

    @field_validator("cors_origins", "api_keys", "seed_pdfs", mode="before")
    @classmethod
    def _parse_lists(cls, value: object) -> object:
        return _split_csv(value)

    @field_validator("data_dir", "static_dir", mode="after")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    # Derived paths
    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def images_dir(self) -> Path:
        return self.processed_dir / "images"

    @property
    def resolved_model_provider(self) -> str:
        if self.model_provider == "auto":
            return "jina" if self.jina_api_key else "local"
        return self.model_provider

    @property
    def resolved_vector_backend(self) -> str:
        if self.vector_backend == "auto":
            return "pinecone" if self.pinecone_api_key else "local"
        return self.vector_backend

    def ensure_dirs(self) -> None:
        for path in (self.uploads_dir, self.processed_dir, self.images_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
