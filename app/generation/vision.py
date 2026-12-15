# Multimodal page understanding (Llama 4 Scout on Groq), as a separate service.

from __future__ import annotations

import base64

from app.generation.llm_client import ResilientLLMClient

VISION_PROMPT = (
    "You are indexing a page of a PDF for search. Describe its visual content precisely:\n"
    "- For charts: chart type, axes and units, series, notable values and the trend.\n"
    "- For tables: reproduce the table in Markdown.\n"
    "- For diagrams/figures: components and how they connect; transcribe every label.\n"
    "- Transcribe any other visible text that is part of a figure.\n"
    "Do not speculate beyond what is visible. If the page has no meaningful visual content, reply \"NO_VISUAL_CONTENT\"."
)


class VisionService:
    def __init__(self, llm: ResilientLLMClient, model: str) -> None:
        self.llm = llm
        self.model = model

    async def describe_page(self, jpeg_bytes: bytes, ocr_text: str | None = None) -> tuple[str, int]:
        # Returns (description, total_tokens).
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        prompt = VISION_PROMPT
        if ocr_text:
            prompt += f"\n\nOCR text detected on the page (may contain errors):\n{ocr_text[:3000]}"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ]
        response = await self.llm.complete(messages, model=self.model)
        return response.text.strip(), response.usage.total_tokens
