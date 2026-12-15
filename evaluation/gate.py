# Retrieval regression gate for CI.
#
# Runs BM25-only retrieval (no model downloads, a few seconds) over the
# committed evaluation PDF and the labelled questions, and fails when Recall@5
# or MRR drops below the floors in evaluation/gate.json. It catches regressions
# in parsing, chunking and keyword search, like the glued-words bug that took
# Recall@5 from 0.89 to 0.62. Dense retrieval and the reranker need the models
# and stay in the full evaluation (evaluate.py / experiments.py).
#
#     python -m evaluation.gate                # exit code 1 if below the floor
#
# Raise the floors when a change genuinely improves retrieval; lowering them
# needs a reason in the commit message.

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


class HashEmbedder:
    # Stand-in embedder: only fills the vector index, which BM25-only retrieval never queries.

    model_name = "hash-embedder"
    dimension = 64

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for word in text.lower().split():
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dimension), np.float32)

    def embed_query(self, text):
        return self._vec(text)


async def run_gate(config_path: Path = ROOT / "gate.json") -> tuple[bool, dict]:
    from evaluation import experiments
    from evaluation.data import load_dataset

    gate = json.loads(config_path.read_text(encoding="utf-8"))
    dataset = load_dataset(ROOT.parent / gate["dataset"])
    pdfs = [ROOT.parent / p for p in gate["pdfs"]]
    result = await experiments.run_config(gate["config"], experiments.CONFIGS[gate["config"]], pdfs, dataset,
                                          HashEmbedder(), None, 5)
    checks = {
        "recall@5": (result["recall@5"], gate["min_recall@5"]),
        "mrr": (result["mrr"], gate["min_mrr"]),
    }
    passed = all(value is not None and value >= floor for value, floor in checks.values())
    report = {"config": gate["config"], "questions": result["questions"], "passed": passed,
              **{name: {"value": value, "floor": floor} for name, (value, floor) in checks.items()}}
    return passed, report


def main() -> None:
    passed, report = asyncio.run(run_gate())
    print(json.dumps(report, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
