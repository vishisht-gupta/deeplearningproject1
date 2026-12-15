# Claim ↔ evidence support scoring (deterministic, no LLM judge).
#
# A claim is *supported* by its cited sources when
#   * every number in the claim appears in a cited source (hard check), and
#   * it shares enough content words with a cited source (lexical), or its
#     embedding is close to some sentence of a cited source (semantic).
#
# These thresholds are heuristics: calibrate them on ``evaluation/dataset.json``
# before trusting the numbers. An optional LLM judge for evaluation lives in
# ``evaluation/evaluate.py`` – it is deliberately not in the request path.

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from app.retrieval.bm25_retriever import tokenize
from app.retrieval.embeddings import Embedder

_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?%?")
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def _norm_tokens(text: str) -> set[str]:
    return {tok[:-1] if len(tok) > 3 and tok.endswith("s") else tok for tok in tokenize(text)}


# LaTeX subscripts (X_1, X_{i-1}) are index names, not facts to check: the sources usually write them as
# Unicode subscripts (X\u2081) or not at all, so their digits made true claims look unsupported
_MATH_INDEX = re.compile(r"_\{[^{}]*\}|_[A-Za-z0-9]")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip("%") for n in _NUMBER.findall(_MATH_INDEX.sub(" ", text))}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if len(s.strip()) > 15] or [text.strip()]


@dataclass
class SupportScore:
    supported: bool
    lexical: float
    semantic: float | None
    numbers_ok: bool
    evidence: str
    evidence_source: str | None


class EvidenceScorer:
    def __init__(
        self,
        embedder: Embedder | None = None,
        semantic_threshold: float = 0.65,
        lexical_threshold: float = 0.5,
    ) -> None:
        self.embedder = embedder
        self.semantic_threshold = semantic_threshold
        self.lexical_threshold = lexical_threshold

    def score_many(self, claims: Sequence[str], sources: Sequence[dict[str, str]]) -> list[SupportScore]:
        # ``sources[i]`` maps source_id -> text for the sources claim i cites.
        # Embed every claim and every distinct source sentence once.
        sentence_index: dict[str, list[str]] = {}
        for mapping in sources:
            for sid, text in mapping.items():
                sentence_index.setdefault(sid, split_sentences(text))
        claim_vecs = sent_vecs = None
        flat: list[tuple[str, str]] = [(sid, s) for sid, sents in sentence_index.items() for s in sents]
        if self.embedder is not None and claims and flat:
            claim_vecs = self.embedder.embed_documents(list(claims))
            sent_vecs = self.embedder.embed_documents([s for _, s in flat])

        results = []
        for i, (claim, mapping) in enumerate(zip(claims, sources)):
            claim_tokens = _norm_tokens(claim)
            claim_numbers = _numbers(claim)
            all_text = " ".join(mapping.values())
            numbers_ok = all(n in _numbers(all_text) or n in all_text for n in claim_numbers)

            best_lex, best_sem, evidence, evidence_sid = 0.0, None, "", None
            for sid, text in mapping.items():
                source_tokens = _norm_tokens(text)
                lexical = len(claim_tokens & source_tokens) / len(claim_tokens) if claim_tokens else 0.0
                if lexical > best_lex:
                    best_lex = lexical
                for j, (fsid, sentence) in enumerate(flat):
                    if fsid != sid:
                        continue
                    if claim_vecs is not None:
                        sim = float(np.dot(claim_vecs[i], sent_vecs[j]))
                        if best_sem is None or sim > best_sem:
                            best_sem, evidence, evidence_sid = sim, sentence, sid
                    elif not evidence or len(claim_tokens & _norm_tokens(sentence)) > len(
                        claim_tokens & _norm_tokens(evidence)
                    ):
                        evidence, evidence_sid = sentence, sid
            supported = bool(mapping) and numbers_ok and (
                best_lex >= self.lexical_threshold
                or (best_sem is not None and best_sem >= self.semantic_threshold)
            )
            results.append(
                SupportScore(
                    supported=supported,
                    lexical=round(best_lex, 3),
                    semantic=None if best_sem is None else round(best_sem, 3),
                    numbers_ok=numbers_ok,
                    evidence=evidence,
                    evidence_source=evidence_sid,
                )
            )
        return results
