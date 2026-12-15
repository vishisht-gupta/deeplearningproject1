# Check whether Groq will accept requests again, and when the limits reset.
#
#     python -m scripts.groq_limits                         # LLM_MODEL from .env and the qwen judge
#     python -m scripts.groq_limits --models openai/gpt-oss-120b
#
# Sends one tiny request per model (a few tokens) and prints Groq's rate-limit
# headers, or, if the request is refused, Groq's own message, which says which
# limit was hit (per minute or per day) and how long to wait. The API key is
# never printed.

from __future__ import annotations

import argparse

import httpx

from app.config import get_settings

_DESCRIPTION = (
    "Check whether Groq will accept requests again, and when the limits reset.\n"
    "\n"
    "    python -m scripts.groq_limits                         # LLM_MODEL from .env and the qwen judge\n"
    "    python -m scripts.groq_limits --models openai/gpt-oss-120b\n"
    "\n"
    "Sends one tiny request per model (a few tokens) and prints Groq's rate-limit\n"
    "headers, or, if the request is refused, Groq's own message, which says which\n"
    "limit was hit (per minute or per day) and how long to wait. The API key is\n"
    "never printed.\n"
)


URL = "https://api.groq.com/openai/v1/chat/completions"
HEADERS = [
    ("x-ratelimit-remaining-requests", "requests left today"),
    ("x-ratelimit-reset-requests", "requests reset in"),
    ("x-ratelimit-remaining-tokens", "tokens left this minute"),
    ("x-ratelimit-reset-tokens", "tokens reset in"),
]


def check(client: httpx.Client, key: str, model: str) -> None:
    body = {"model": model, "messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 5}
    response = client.post(URL, json=body, headers={"Authorization": f"Bearer {key}"})
    print(f"\n{model}: HTTP {response.status_code}")
    if response.status_code == 200:
        print("  available now")
        for header, label in HEADERS:
            if header in response.headers:
                print(f"  {label:24s} {response.headers[header]}")
        return
    try:
        message = response.json().get("error", {}).get("message", response.text)
    except ValueError:
        message = response.text
    print(f"  {message[:400]}")
    if "retry-after" in response.headers:
        print(f"  retry after {response.headers['retry-after']} s")


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=[settings.llm_model, "qwen/qwen3.8-27b"])
    args = parser.parse_args()
    if settings.groq_api_key is None:
        raise SystemExit("GROQ_API_KEY is not set in .env")
    with httpx.Client(timeout=30) as client:
        for model in dict.fromkeys(args.models):
            check(client, settings.groq_api_key.get_secret_value(), model)


if __name__ == "__main__":
    main()
