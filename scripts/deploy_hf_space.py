# Deploy the DocuMind backend to a free Hugging Face Docker Space, set up for public use.
#
#     pip install huggingface_hub
#     huggingface-cli login                       # a token with "write" access
#     python scripts/deploy_hf_space.py --space <hf-user>/documind --cors https://<your-app>.vercel.app
#
# What it does:
#   1. Creates the Space (Docker SDK) if it does not exist.
#   2. Sets settings from your .env: names containing KEY / TOKEN / SECRET become Space *secrets*
#      (encrypted, never shown); the rest become plain *variables*. Secret values are never printed.
#   3. Adds the public multi-user settings (PUBLIC_MODE, daily limits, auto-delete), which override .env.
#   4. Uploads the code (no .env, data, tests, results, models or zips) with a README that carries the
#      Space header (sdk: docker, app_port: 8005). Your GitHub README is not changed.
#
# Re-run it after every change you want live. Only the changed files are uploaded.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_DESCRIPTION = (
    "Deploy the DocuMind backend to a free Hugging Face Docker Space, set up for public use.\n"
    "\n"
    "    pip install huggingface_hub\n"
    "    huggingface-cli login                       # a token with \"write\" access\n"
    "    python scripts/deploy_hf_space.py --space <hf-user>/documind --cors https://<your-app>.vercel.app\n"
    "\n"
    "What it does:\n"
    "  1. Creates the Space (Docker SDK) if it does not exist.\n"
    "  2. Sets settings from your .env: names containing KEY / TOKEN / SECRET become Space *secrets*\n"
    "     (encrypted, never shown); the rest become plain *variables*. Secret values are never printed.\n"
    "  3. Adds the public multi-user settings (PUBLIC_MODE, daily limits, auto-delete), which override .env.\n"
    "  4. Uploads the code (no .env, data, tests, results, models or zips) with a README that carries the\n"
    "     Space header (sdk: docker, app_port: 8005). Your GitHub README is not changed.\n"
    "\n"
    "Re-run it after every change you want live. Only the changed files are uploaded.\n"
)


ROOT = Path(__file__).resolve().parent.parent

# Public defaults sized for the Groq free tier (≈ 85 questions/day for the whole Space).
PUBLIC_SETTINGS = {
    "ENVIRONMENT": "production",
    "PUBLIC_MODE": "true",
    "TRUST_PROXY_HEADERS": "true",
    "DAILY_QUERIES_PER_USER": "10",
    "DAILY_QUERIES_PER_IP": "30",
    "MAX_DOCUMENTS_PER_USER": "3",
    "VISITOR_DOCUMENT_TTL_HOURS": "24",
    "MAX_UPLOAD_MB": "20",
    "MAX_PDF_PAGES": "150",
    "QUERY_RATE_LIMIT_PER_MIN": "6",
    "VISION_MAX_PAGES": "10",
    # Space disk is wiped on restart, so keep vectors next to the document metadata (both rebuilt from SEED_PDFS).
    "VECTOR_BACKEND": "local",
    "WARMUP_MODELS": "true",
    "PRELOAD_MODELS": "true",  # Docker build arg: bake the models into the image for faster restarts
    "LOG_JSON": "true",
}
# Local-only values that would break on the Space.
SKIP = {"REDIS_URL", "DATA_DIR", "STATIC_DIR", "MODEL_DEVICE", "API_KEYS", "REDIS_REQUIRED",
        "PINECONE_API_KEY", "PINECONE_INDEX", "PINECONE_NAMESPACE", "VECTOR_BACKEND"}  # Space uses the local store
IGNORE = [
    ".env", ".env.*", ".git/*", ".venv/*", "venv/*", "**/__pycache__/*", "*.pyc", ".pytest_cache/*",
    "data/uploads/*", "data/processed/*", "evaluation/results/*", "evaluation/docs/*", "training/models/*",
    "tests/*", "*.zip", "*.log", ".vercel/*", "README.md", "vercel.json", "fix_citations.py",
]

SPACE_README = (
    "---\n"
    "title: DocuMind\n"
    "emoji: 📄\n"
    "colorFrom: indigo\n"
    "colorTo: purple\n"
    "sdk: docker\n"
    "app_port: 8005\n"
    "pinned: false\n"
    "short_description: Verified, cited answers from your PDFs (hybrid RAG)\n"
    "---\n"
    "\n"
    "# DocuMind API\n"
    "\n"
    "Hybrid-retrieval RAG over PDFs: BM25 + BGE dense search, reciprocal rank fusion, cross-encoder reranking,\n"
    "LangGraph orchestration and citation verification. Every visitor gets a private space; uploaded PDFs are\n"
    "deleted after {ttl} hours.\n"
    "\n"
    "API docs: `/docs` · health: `/api/health` · limits: `/api/limits`\n"
)


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            values[name.strip().upper()] = value
    return values


def is_secret(name: str) -> bool:
    return any(word in name for word in ("KEY", "TOKEN", "SECRET", "PASSWORD"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", required=True, help="<hf-username>/<space-name>, e.g. adi/documind")
    parser.add_argument("--cors", default="*", help="frontend origin(s), comma-separated, e.g. https://x.vercel.app")
    parser.add_argument("--env-file", default=str(ROOT / ".env"))
    parser.add_argument("--seed", action="append", default=[],
                        help="PDF in demo/ that every visitor can ask about (repeatable), e.g. demo/sample.pdf")
    parser.add_argument("--private", action="store_true", help="create the Space as private")
    parser.add_argument("--dry-run", action="store_true", help="show what would be set and uploaded, change nothing")
    args = parser.parse_args(argv)

    env = {k: v for k, v in read_env(Path(args.env_file)).items() if k not in SKIP}
    if "GROQ_API_KEY" not in env:
        print("GROQ_API_KEY is missing from", args.env_file, "- the Space could not answer questions.", file=sys.stderr)
        return 2
    for seed in args.seed:
        if not (ROOT / seed).is_file() or not seed.replace("\\", "/").startswith("demo/"):
            print(f"--seed {seed}: put the PDF in the demo/ folder and pass it as demo/<file>.pdf", file=sys.stderr)
            return 2

    settings = {**env, **PUBLIC_SETTINGS, "CORS_ORIGINS": args.cors}
    if args.seed:
        settings["SEED_PDFS"] = ",".join(s.replace("\\", "/") for s in args.seed)
    secrets = {k: v for k, v in settings.items() if is_secret(k)}
    variables = {k: v for k, v in settings.items() if not is_secret(k)}

    print(f"Space: https://huggingface.co/spaces/{args.space}")
    print("Secrets (values hidden):", ", ".join(sorted(secrets)) or "none")
    for name in sorted(variables):
        print(f"  {name}={variables[name]}")
    if args.cors == "*":
        print("Note: CORS_ORIGINS=* lets any website call your API. Pass --cors https://<your-app>.vercel.app.")
    if args.dry_run:
        return 0

    try:
        from huggingface_hub import CommitOperationAdd, HfApi
    except ImportError:
        print("Run: pip install huggingface_hub   (then huggingface-cli login)", file=sys.stderr)
        return 2

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    for name, value in secrets.items():
        api.add_space_secret(args.space, name, value)
    for name, value in variables.items():
        api.add_space_variable(args.space, name, value)

    readme = SPACE_README.format(ttl=PUBLIC_SETTINGS["VISITOR_DOCUMENT_TTL_HOURS"]).encode()
    api.upload_folder(
        repo_id=args.space, repo_type="space", folder_path=str(ROOT), ignore_patterns=IGNORE,
        commit_message="Deploy DocuMind",
    )
    api.create_commit(
        repo_id=args.space, repo_type="space", commit_message="Space README",
        operations=[CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme)],
    )
    user, name = args.space.split("/", 1)
    host = f"https://{user.lower()}-{name.lower().replace('_', '-').replace('.', '-')}.hf.space"
    print("\nUploaded. The first build takes ~10 minutes (it downloads the models).")
    print(f"Backend URL (put this in Vercel as DOCUMIND_API_URL): {host}")
    print(f"Check it: {host}/api/health   then   {host}/api/ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
