# Three-level answer verification.
#
# 1. Structural – every cited id refers to a source the model was actually given.
# 2. Evidence   – each cited claim is supported by the text of its cited source(s).
# 3. Coverage   – the share of factual claims that carry a citation.
#
# The orchestrator uses ``report.passed`` to decide between keep / regenerate
# (once) / annotate-or-remove.

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

from app.generation.answer_generator import is_refusal
from app.retrieval.types import ContextItem
from app.verification.citation_checker import _CITATION, _CITATION_ID, extract_claims, structural_check
from app.verification.faithfulness_checker import EvidenceScorer


@dataclass
class ClaimCheck:
    text: str
    citations: list[str]
    supported: bool | None  # None = factual claim without citation
    lexical: float = 0.0
    semantic: float | None = None
    numbers_ok: bool = True
    evidence: str | None = None
    evidence_source: str | None = None


@dataclass
class VerificationReport:
    passed: bool
    is_refusal: bool = False
    structural_ok: bool = True
    invalid_citations: list[str] = field(default_factory=list)
    coverage: float = 1.0
    supported_ratio: float = 1.0
    claims: list[ClaimCheck] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    uncited_claims: list[str] = field(default_factory=list)
    cited_source_ids: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def feedback(self) -> str:
        lines = []
        if self.invalid_citations:
            lines.append(f"- You cited sources that do not exist: {', '.join(self.invalid_citations)}.")
        for claim in self.unsupported_claims[:5]:
            lines.append(f'- Not supported by the cited source: "{claim}". Fix the citation or remove the claim.')
        for claim in self.uncited_claims[:5]:
            lines.append(f'- Missing citation: "{claim}".')
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)


class AnswerValidator:
    def __init__(self, scorer: EvidenceScorer, min_coverage: float = 0.6, max_unsupported_ratio: float = 0.25):
        self.scorer = scorer
        self.min_coverage = min_coverage
        self.max_unsupported_ratio = max_unsupported_ratio

    def validate(self, answer: str, contexts: Sequence[ContextItem]) -> VerificationReport:
        if is_refusal(answer):
            return VerificationReport(passed=True, is_refusal=True)

        by_id = {ctx.source_id: ctx for ctx in contexts}
        claims = extract_claims(answer)
        invalid = structural_check(claims, set(by_id))
        factual = [c for c in claims if c.factual]
        cited = [c for c in factual if any(sid in by_id for sid in c.citations)]

        scores = self.scorer.score_many(
            [c.text for c in cited],
            [{sid: by_id[sid].text for sid in c.citations if sid in by_id} for c in cited],
        )
        checks: list[ClaimCheck] = []
        score_iter = iter(scores)
        cited_ids = {id(c) for c in cited}
        for claim in factual:
            if id(claim) in cited_ids:
                s = next(score_iter)
                checks.append(
                    ClaimCheck(claim.text, claim.citations, s.supported, s.lexical, s.semantic, s.numbers_ok, s.evidence, s.evidence_source)
                )
            else:
                checks.append(ClaimCheck(claim.text, claim.citations, None))

        unsupported = [c.text for c in checks if c.supported is False]
        uncited = [c.text for c in checks if c.supported is None]
        coverage = len(cited) / len(factual) if factual else 1.0
        supported_ratio = (len(cited) - len(unsupported)) / len(cited) if cited else (1.0 if not factual else 0.0)
        unsupported_ratio = len(unsupported) / len(cited) if cited else 0.0

        reasons = []
        if invalid:
            reasons.append("invalid_citations")
        if coverage < self.min_coverage:
            reasons.append("low_citation_coverage")
        if unsupported_ratio > self.max_unsupported_ratio:
            reasons.append("unsupported_claims")

        cited_source_ids: list[str] = []
        for claim in claims:
            for sid in claim.citations:
                if sid in by_id and sid not in cited_source_ids:
                    cited_source_ids.append(sid)

        return VerificationReport(
            passed=not reasons,
            structural_ok=not invalid,
            invalid_citations=invalid,
            coverage=round(coverage, 3),
            supported_ratio=round(supported_ratio, 3),
            claims=checks,
            unsupported_claims=unsupported,
            uncited_claims=uncited,
            cited_source_ids=cited_source_ids,
            reasons=reasons,
        )


def clean_answer(answer: str, report: VerificationReport, mode: str = "annotate") -> str:
    # Drop citations to non-existent sources; in ``remove`` mode also drop unsupported sentences.
    invalid = set(report.invalid_citations)

    def fix(match):
        kept = [f"S{n}" for n in _CITATION_ID.findall(match.group(1)) if f"S{n}" not in invalid]
        return "".join(f"[{sid}]" for sid in kept)

    cleaned = _CITATION.sub(fix, answer) if invalid else answer
    if mode == "remove" and report.unsupported_claims:
        drop = set(report.unsupported_claims)
        for claim in extract_claims(cleaned):
            if claim.text in drop:
                cleaned = cleaned.replace(claim.raw, "")
        cleaned = "\n".join(line.rstrip() for line in cleaned.splitlines() if line.strip() not in {"", "-", "*", "•"})
    return cleaned.strip()


def build_citations(report: VerificationReport, contexts: Sequence[ContextItem]) -> list[dict]:
    by_id = {ctx.source_id: ctx for ctx in contexts}
    evidence: dict[str, str] = {}
    support: dict[str, bool] = {}
    for check in report.claims:
        for sid in check.citations:
            if sid in by_id:
                support[sid] = support.get(sid, True) and bool(check.supported)
                if check.evidence and check.evidence_source == sid and sid not in evidence:
                    evidence[sid] = check.evidence
    citations = []
    for sid in report.cited_source_ids:
        ctx = by_id[sid]
        chunk = ctx.chunk
        quote = evidence.get(sid) or " ".join(chunk.text.split())[:300]
        citations.append(
            {
                "source_id": sid,
                "document_id": chunk.document_id,
                "document_name": chunk.document_name,
                "page": chunk.page,
                "section": chunk.section,
                "chunk_id": chunk.chunk_id,
                "modality": chunk.modality,
                "quoted_evidence": quote,
                "supported": support.get(sid, True),
                "score": None if ctx.score is None else round(float(ctx.score), 4),
                "image_url": f"/api/documents/{chunk.document_id}/pages/{chunk.page}/image"
                if chunk.modality == "image"
                else None,
            }
        )
    return citations
