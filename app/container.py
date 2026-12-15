from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from app.config import Settings
from app.generation.answer_generator import AnswerGenerator
from app.generation.llm_client import ChatProvider, GroqProvider, ResilientLLMClient, UnconfiguredProvider
from app.generation.vision import VisionService
from app.infrastructure.circuit_breaker import CircuitBreaker
from app.infrastructure.concurrency import TrackedSemaphore
from app.infrastructure.rate_limiter import AsyncTokenBucket, DailyQuota, KeyedRateLimiter
from app.infrastructure.retry import RetryPolicy
from app.ingestion.pipeline import IngestionService
from app.memory.cache import AnswerCache
from app.memory.conversation import ConversationMemory
from app.memory.store import KeyValueStore, create_kv_store
from app.observability.logger import get_logger
from app.orchestration.graph import RAGPipeline
from app.orchestration.nodes import RAGNodes
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.embeddings import Embedder, SentenceTransformerEmbedder
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.query_router import QueryRouter
from app.retrieval.reranker import CrossEncoderReranker, Reranker
from app.retrieval.vector_store import LocalVectorStore, PineconeVectorStore, VectorStore
from app.services.jobs import IngestJobs
from app.services.query_service import QueryService
from app.storage.document_store import DocumentStore
from app.verification.answer_validator import AnswerValidator
from app.verification.faithfulness_checker import EvidenceScorer

log = get_logger(__name__)


def build_vector_store(settings: Settings) -> VectorStore:
    backend = settings.resolved_vector_backend
    if backend == "pinecone":
        if not settings.pinecone_api_key:
            raise RuntimeError("VECTOR_BACKEND=pinecone but PINECONE_API_KEY is not set")
        return PineconeVectorStore(
            settings.pinecone_api_key.get_secret_value(), settings.pinecone_index, settings.pinecone_namespace
        )
    log.warning("using_local_vector_store", extra={"fields": {"path": str(settings.processed_dir / "vectors")}})
    return LocalVectorStore(settings.processed_dir / "vectors")


def build_llm(settings: Settings, provider: ChatProvider, *, model: str, name: str, concurrency: int,
              fallback_models: list[str] | None = None) -> ResilientLLMClient:
    return ResilientLLMClient(
        provider,
        model=model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout_s=settings.llm_timeout_s,
        retry_policy=RetryPolicy(max_retries=settings.llm_max_retries, base_delay_s=settings.llm_retry_base_delay_s),
        breaker=CircuitBreaker(name, settings.circuit_failure_threshold, settings.circuit_recovery_s),
        limiter=AsyncTokenBucket(settings.llm_requests_per_minute),
        semaphore=TrackedSemaphore(concurrency),
        name=name,
        fallback_models=fallback_models,
        breaker_factory=lambda n: CircuitBreaker(n, settings.circuit_failure_threshold, settings.circuit_recovery_s),
    )


@dataclass
class Container:
    settings: Settings
    documents: DocumentStore
    embedder: Embedder
    reranker: Reranker | None
    vector_store: VectorStore
    retriever: HybridRetriever
    router: QueryRouter
    llm: ResilientLLMClient
    vision_llm: ResilientLLMClient
    pipeline: RAGPipeline
    kv: KeyValueStore
    memory: ConversationMemory
    cache: AnswerCache
    ingestion: IngestionService
    query_service: QueryService
    api_limiter: KeyedRateLimiter
    jobs: IngestJobs
    # Per-IP limiter (looser than the per-visitor one: several people can share one IP) and daily counters.
    ip_limiter: KeyedRateLimiter | None = None
    quota: DailyQuota = field(default_factory=DailyQuota)

    @classmethod
    async def create(
        cls,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        vector_store: VectorStore | None = None,
        chat_provider: ChatProvider | None = None,
        kv: KeyValueStore | None = None,
    ) -> "Container":
        settings.ensure_dirs()
        documents = DocumentStore(settings.processed_dir)
        if settings.resolved_model_provider == "jina":
            if not settings.jina_api_key:
                raise RuntimeError("MODEL_PROVIDER=jina needs JINA_API_KEY (free key at https://jina.ai/embeddings)")
            from app.retrieval.jina import JinaEmbedder, JinaReranker

            key = settings.jina_api_key.get_secret_value()
            embedder = embedder or JinaEmbedder(key, settings.jina_embedding_model, settings.jina_embedding_dimension)
            if reranker is None and settings.rerank_enabled:
                reranker = JinaReranker(key, settings.jina_reranker_model)
        embedder = embedder or SentenceTransformerEmbedder(
            settings.embedding_model,
            settings.model_device,
            settings.embedding_batch_size,
            settings.embedding_query_instruction,
        )
        if reranker is None and settings.rerank_enabled:
            reranker = CrossEncoderReranker(settings.reranker_model, settings.model_device)
        vector_store = vector_store or build_vector_store(settings)

        if chat_provider is None:
            if settings.groq_api_key:
                chat_provider = GroqProvider(settings.groq_api_key.get_secret_value(), settings.llm_timeout_s,
                                             reasoning_effort=settings.llm_reasoning_effort)
            else:
                log.warning("groq_api_key_missing", extra={"fields": {"effect": "answers use extractive fallback"}})
                chat_provider = UnconfiguredProvider()
        llm = build_llm(settings, chat_provider, model=settings.llm_model, name="llm", concurrency=settings.llm_max_concurrency,
                        fallback_models=[m.strip() for m in settings.llm_fallback_models.split(",") if m.strip()])
        vision_llm = build_llm(
            settings, chat_provider, model=settings.vision_model, name="vision", concurrency=settings.vision_max_concurrency
        )

        router = QueryRouter()
        retriever = HybridRetriever(
            DenseRetriever(embedder, vector_store, documents), BM25Retriever(documents), reranker, documents, settings
        )
        validator = AnswerValidator(
            EvidenceScorer(
                embedder if settings.verify_with_embeddings else None,
                settings.evidence_semantic_threshold,
                settings.evidence_lexical_threshold,
            ),
            settings.min_citation_coverage,
            settings.max_unsupported_ratio,
        )
        nodes = RAGNodes(
            router, retriever, AnswerGenerator(llm, settings.prompt_history_turns), validator, settings, rewrite_llm=llm
        )
        pipeline = RAGPipeline(nodes)

        kv = kv or await create_kv_store(settings.redis_url, settings.redis_required)
        memory = ConversationMemory(kv, settings.conversation_ttl_s, settings.conversation_max_turns)
        cache = AnswerCache(kv, settings.cache_ttl_s, settings.cache_enabled)
        ingestion = IngestionService(documents, embedder, vector_store, settings, VisionService(vision_llm, settings.vision_model))
        query_service = QueryService(pipeline, memory, cache, documents, router, settings)

        return cls(
            settings=settings,
            documents=documents,
            embedder=embedder,
            reranker=reranker,
            vector_store=vector_store,
            retriever=retriever,
            router=router,
            llm=llm,
            vision_llm=vision_llm,
            pipeline=pipeline,
            kv=kv,
            memory=memory,
            cache=cache,
            ingestion=ingestion,
            query_service=query_service,
            api_limiter=KeyedRateLimiter(settings.query_rate_limit_per_min),
            jobs=IngestJobs(ingestion, documents, kv, settings.ingest_workers, settings.ingest_queue_size),
            ip_limiter=KeyedRateLimiter(settings.query_rate_limit_per_min * 5),
        )

    async def warmup(self) -> None:
        for model in (self.embedder, self.reranker):
            warm = getattr(model, "warmup", None)
            if warm:
                await asyncio.to_thread(warm)

    async def aclose(self) -> None:
        await self.jobs.stop()
        await self.kv.close()
