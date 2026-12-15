# Shared fixtures. Fakes replace every network/heavy dependency so the suite
# runs offline in seconds: no Groq, Pinecone, Redis, torch or model downloads.

from __future__ import annotations

import hashlib
import re
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # pragma: no cover - older PyMuPDF
    import fitz
import numpy as np
import pytest

from app.config import Settings
from app.generation.llm_client import LLMResponse, LLMUsage
from app.memory.store import InMemoryKeyValueStore
from app.retrieval.bm25_retriever import tokenize


class FakeEmbedder:
    # Deterministic hashed bag-of-words embeddings (cosine ≈ word overlap).

    model_name = "fake-embedder"
    dimension = 256

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for tok in tokenize(text):
            idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dimension
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dimension), np.float32)

    def embed_query(self, text):
        return self._vec(text)


class FakeReranker:
    # Score = share of query content words present in the passage.

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query, texts):
        self.calls += 1
        q = set(tokenize(query))
        return [len(q & set(tokenize(t))) / len(q) if q else 0.0 for t in texts]


_SOURCE = re.compile(r"\[(S\d+)\][^\n]*\n<<<\n(.*?)\n>>>", re.S)


class FakeChatProvider:
    # Answers with the first sentence of the first source, cited. Scriptable.

    def __init__(self, script: list | None = None) -> None:
        self.script = list(script or [])
        self.calls: list[list[dict]] = []

    def _default(self, messages) -> str:
        content = messages[-1]["content"]
        if isinstance(content, list):  # vision request
            return "A bar chart showing sample means by group."
        sources = _SOURCE.findall(content)
        if not sources:
            return "I don't have that information in the provided documents."
        sid, text = sources[0]
        first = re.split(r"(?<=[.!?])\s", " ".join(text.split()))[0]
        return f"{first} [{sid}]"

    async def complete(self, messages, *, model, temperature, max_tokens):
        self.calls.append(messages)
        item = self.script.pop(0) if self.script else None
        if isinstance(item, BaseException):
            raise item
        text = item if isinstance(item, str) else self._default(messages)
        return LLMResponse(text=text, model=model, usage=LLMUsage(prompt_tokens=100, completion_tokens=20))

    async def stream(self, messages, *, model, temperature, max_tokens, usage):
        response = await self.complete(messages, model=model, temperature=temperature, max_tokens=max_tokens)
        usage.prompt_tokens, usage.completion_tokens = 100, 20
        for word in response.text.split(" "):
            yield word + " "


class TransientError(Exception):
    status_code = 503


class AuthError(Exception):
    status_code = 401


PAGES = [
    [
        ("heading", "1. Measures of Spread"),
        ("body", "Variance is the average of the squared differences from the mean. "
                 "A small variance indicates that data points are close to the mean."),
        ("heading", "Standard Deviation"),
        ("body", "Standard deviation is the square root of variance and measures the spread of data around "
                 "the mean. For a normal distribution about 68 percent of values lie within one standard deviation."),
    ],
    [
        ("heading", "2. Sampling"),
        ("body", "The Central Limit Theorem states that the distribution of the sample mean approaches a normal "
                 "distribution as the sample size grows, regardless of the population distribution."),
        ("heading", "Hypothesis Testing"),
        ("body", "A p-value is the probability of observing data at least as extreme as the sample, assuming the "
                 "null hypothesis is true. A Type I error is rejecting a true null hypothesis. A Type II error is "
                 "failing to reject a false null hypothesis."),
    ],
    [
        ("heading", "3. Figures"),
        ("body", "Figure 1 shows the sample means for three groups of patients in the clinical study."),
    ],
]


def make_pdf(path: Path, pages=PAGES, with_image: bool = True) -> Path:
    doc = fitz.open()
    for index, blocks in enumerate(pages):
        page = doc.new_page(width=595, height=842)
        y = 72
        for kind, text in blocks:
            if kind == "heading":
                page.insert_text((72, y), text, fontsize=16, fontname="hebo")
                y += 30
            else:
                rect = fitz.Rect(72, y, 523, y + 120)
                page.insert_textbox(rect, text, fontsize=11, fontname="helv")
                y += 130
        page.insert_text((290, 820), str(index + 1), fontsize=9, fontname="helv")  # page number footer
        if with_image and index == len(pages) - 1:
            pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 40, 40), False)
            pix.set_rect(pix.irect, (200, 30, 30))
            page.insert_image(fitz.Rect(72, 400, 272, 600), pixmap=pix)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def pdf_path(tmp_path) -> Path:
    return make_pdf(tmp_path / "statistics.pdf")


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        data_dir=tmp_path / "data",
        vector_backend="local",
        groq_api_key=None,
        pinecone_api_key=None,
        log_json=False,
        log_level="WARNING",
        llm_requests_per_minute=60000,
        llm_retry_base_delay_s=0.001,
        circuit_recovery_s=0.05,
        retrieval_good_score=0.5,
        retrieval_min_score=0.2,
        query_rate_limit_per_min=1000,
        api_keys=[],
    )


@pytest.fixture
def fake_llm() -> FakeChatProvider:
    return FakeChatProvider()


@pytest.fixture
async def container(settings, fake_llm):
    from app.container import Container

    c = await Container.create(
        settings,
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        chat_provider=fake_llm,
        kv=InMemoryKeyValueStore(),
    )
    yield c
    await c.aclose()
