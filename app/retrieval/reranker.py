# Cross-encoder reranking with calibrated [0, 1] scores.
#
# v1 compared ``CrossEncoder.predict`` output against 0.5 without knowing
# whether it was a logit or a probability (it depends on the
# sentence-transformers version). Here we always request raw logits and apply
# the sigmoid ourselves, so thresholds mean the same thing everywhere.

from __future__ import annotations

import inspect
import threading
from typing import Protocol, Sequence

import numpy as np


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cpu", max_length: int = 512, batch_size: int = 16):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.model_name, device=self.device, max_length=self.max_length)
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        import torch

        model = self._load()
        params = inspect.signature(model.predict).parameters
        kwargs = {}
        if "activation_fn" in params:
            kwargs["activation_fn"] = torch.nn.Identity()
        elif "activation_fct" in params:
            kwargs["activation_fct"] = torch.nn.Identity()
        logits = model.predict(
            [[query, text] for text in texts],
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            **kwargs,
        )
        logits = np.asarray(logits, dtype=np.float64).reshape(-1)
        return (1.0 / (1.0 + np.exp(-logits))).tolist()

    def warmup(self) -> None:
        self._load()
