# The CI retrieval gate passes on the current code and fails if the glued-words parser bug comes back.

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.ingestion import pdf_parser
from evaluation import experiments, gate

_ROOT = Path(__file__).resolve().parent.parent
_PDFS = [_ROOT / p for p in json.loads((_ROOT / "evaluation" / "gate.json").read_text())["pdfs"]]
# The evaluation PDF is not in the public repo: put it in evaluation/docs/ to run the gate.
pytestmark = pytest.mark.skipif(not all(p.is_file() for p in _PDFS), reason="evaluation PDF not present")


async def test_gate_passes_on_current_code(settings, monkeypatch):
    monkeypatch.setattr(experiments, "get_settings", lambda: settings)
    passed, report = await gate.run_gate()
    assert passed and report["questions"] == 43


async def test_gate_fails_when_words_get_glued_together(settings, monkeypatch):
    monkeypatch.setattr(experiments, "get_settings", lambda: settings)
    original = pdf_parser._clean
    monkeypatch.setattr(pdf_parser, "_clean", lambda text: original(text).replace(" ", ""))  # the old bug's effect
    passed, report = await gate.run_gate()
    assert not passed and report["recall@5"]["value"] < report["recall@5"]["floor"]
