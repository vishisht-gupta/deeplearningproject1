# Claim + citation extraction and structural verification.
#
# Replaces v1's ``parser.py``, which crashed on every cited answer
# (``unique_sources = seen = set()`` followed by ``unique_sources.append``) and
# only matched citations by file name + page.

from __future__ import annotations

import re
from dataclasses import dataclass, field

_CITATION = re.compile(r"[\[\u3010]\s*(S\d+(?:\s*[,;\u3001]\s*S?\d+)*)\s*[\]\u3011]")
_FULLWIDTH = re.compile(r"\u3010\s*(S\d+(?:\s*[,;\u3001]\s*S?\d+)*)\s*\u3011")


_BOLD_INSIDE = re.compile(r"\[\s*[*_]{1,2}\s*(S\d+(?:\s*[,;]\s*S?\d+)*)\s*[*_]{1,2}\s*\]")  # [**S1**]
_BOLD_AROUND = re.compile(r"[*_]{1,2}(\[S\d+(?:\s*[,;]\s*S?\d+)*\])[*_]{1,2}")  # **[S1]**
# gpt-oss writes "S\u2011attributed" (non-breaking hyphen) where the sources say "S-attributed": the words then
# no longer match the evidence and true claims look unsupported
_HYPHENS = re.compile(r"[\u2010\u2011\u2012\u2013\u2212]")


def normalize_citations(text: str) -> str:
    # Make model output comparable with the sources before verification.
    #
    # * cite markers: 【S1】 (gpt-oss), [**S1**] and **[S1]** become [S1]
    # * Unicode hyphens and minus signs become "-"
    text = _FULLWIDTH.sub(lambda m: "[" + re.sub(r"\s*[,;\u3001]\s*", ", ", m.group(1)) + "]", text)
    text = _BOLD_INSIDE.sub(r"[\1]", text)
    text = _BOLD_AROUND.sub(r"\1", text)
    return _HYPHENS.sub("-", text)
_CITATION_ID = re.compile(r"S?(\d+)")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*])")
_LIST_MARKER = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_HEADING = re.compile(r"^\s*#{1,6}\s")


@dataclass
class Claim:
    text: str  # sentence with citation markers removed
    raw: str  # sentence as written
    citations: list[str] = field(default_factory=list)  # e.g. ["S1", "S3"]
    factual: bool = True


def citation_ids(text: str) -> list[str]:
    ids: list[str] = []
    for group in _CITATION.findall(text):
        for number in _CITATION_ID.findall(group):
            sid = f"S{number}"
            if sid not in ids:
                ids.append(sid)
    return ids


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;:!?])", r"\1", _CITATION.sub("", text)).strip()


def _is_factual(text: str) -> bool:
    words = text.split()
    bare = text.rstrip("*_`\"' ")  # "**Semantic rule:**" is a label, not a claim
    if len(words) < 4 or bare.endswith("?") or bare.endswith(":"):
        return False
    lowered = text.lower()
    if lowered.startswith(("i don't have", "i do not have", "the provided documents do not", "the sources do not")):
        return False
    return any(ch.isalpha() for ch in text)


# Spaces some models emit inside sentences (gpt-oss uses U+202F and U+00A0 a lot).
_UNICODE_SPACES = re.compile(r"[\u00a0\u2007\u2009\u200a\u202f]")
# A line "ends a unit" when it ends with sentence punctuation or a citation,
# optionally followed by closing markdown/quotes.
_ENDS_UNIT = re.compile(r"(?:[.!?:]|[\]\u3011])[*_`\"')\u201d]*\s*$")


def _logical_lines(answer: str) -> list[str]:
    # Re-join sentences that the model wrapped onto several lines.
    #
    # Models often break one long sentence over two lines, with the citation
    # only at the end. Treating each physical line as a claim made the first
    # fragment look uncited and triggered needless regenerations. List items,
    # headings, table rows and code blocks still start a new unit.
    lines: list[str] = []
    in_code = False
    for raw in answer.splitlines():
        line = _UNICODE_SPACES.sub(" ", raw).rstrip()
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            lines.append(line)
            continue
        if not stripped:
            lines.append("")
            continue
        starts_block = (
            in_code or _LIST_MARKER.match(line) or _HEADING.match(line) or stripped.startswith(("|", ">"))
        )
        # A sentence that stops mid-way ("... the postfix string") and continues after a blank
        # line (a formula set as its own paragraph) is still one sentence.
        if (
            not starts_block
            and len(lines) >= 2
            and lines[-1] == ""
            and lines[-2].strip()
            and not _LIST_MARKER.match(lines[-2])
            and not _HEADING.match(lines[-2])
            and not lines[-2].strip().startswith(("|", "```", ">"))
            and not _ENDS_UNIT.search(lines[-2])
        ):
            lines.pop()
        previous = lines[-1] if lines else ""
        if (
            previous.strip()
            and not starts_block
            and not previous.strip().startswith(("|", "```"))
            and not _ENDS_UNIT.search(previous)
        ):
            lines[-1] = previous + " " + stripped
        else:
            lines.append(line)
    return lines


_ABBREVIATION_END = re.compile(r"(?:\b(?:i\.e|e\.g|etc|vs|cf|viz|approx|resp|fig|eq|no)\.)$", re.I)


def _sentences(line: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(line.strip()) if p.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and _ABBREVIATION_END.search(merged[-1]):  # "i.e. M -> ..." is one sentence
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def extract_claims(answer: str) -> list[Claim]:
    claims: list[Claim] = []
    for line in _logical_lines(answer):
        if not line.strip() or _HEADING.match(line) or line.strip().startswith("```"):
            continue
        line = _LIST_MARKER.sub("", line)
        paragraph: list[Claim] = []
        for sentence in _sentences(line):
            ids = citation_ids(sentence)
            text = strip_citations(sentence)
            if not text and ids and (paragraph or claims):  # a lone citation belongs to the previous claim
                target = (paragraph or claims)[-1]
                target.citations += [i for i in ids if i not in target.citations]
                continue
            paragraph.append(Claim(text=text, raw=sentence, citations=ids, factual=_is_factual(text)))
        # A citation at the end of a paragraph covers the uncited sentences before it in that
        # paragraph (a common way to cite). They are still checked against those sources.
        pending: list[Claim] = []
        for claim in paragraph:
            if claim.citations:
                for earlier in pending:
                    earlier.citations = list(claim.citations)
                pending = []
            elif claim.factual:
                pending.append(claim)
        claims.extend(paragraph)
    return claims


def structural_check(claims: list[Claim], valid_ids: set[str]) -> list[str]:
    # Citation ids that do not correspond to any source the model was given.
    invalid: list[str] = []
    for claim in claims:
        for sid in claim.citations:
            if sid not in valid_ids and sid not in invalid:
                invalid.append(sid)
    return invalid
