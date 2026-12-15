# DocuMind 2.0

An evaluation-driven, multimodal RAG platform for PDFs: hybrid retrieval with
Reciprocal Rank Fusion, adaptive query routing, a LangGraph workflow with
bounded self-correction, deterministic citation verification, and a resilient
LLM layer. It runs on FastAPI, BGE, Pinecone, BM25, Groq and Redis.

---

## Results

Final run on 6 December 2026 (`evaluation/results/final.json`) on a 60-page PDF (*Compiler Design, Module III*) with
58 labelled questions: 43 answerable, 7 out of scope and 8 near misses (they use the document's words, but it does not
answer them). Answers by `openai/gpt-oss-120b` on Groq, laptop CPU. One document and questions written for it: treat
these as a careful case study, not a benchmark.

| Measure | Result |
|---|---|
| Answers fully correct, **graded by hand** | 35 of 43 (81%); 7 partly correct, 1 wrongly refused |
| Unanswerable questions refused | 15 of 15, including all 8 near misses |
| Correct page in the top 5 (Recall@5) | 0.91 (95% CI 0.85–0.97) |
| Rank of the first correct page (MRR) | 0.91 (95% CI 0.84–0.97) |
| Citations supported by the cited passage / cited page correct | 0.92 / 0.92 |
| Right in all 3 of 3 runs (pass^3, 20-question sample) | 17 of 20 (0.85, 95% CI 0.70–1.00); see note |
| Latency per answer, p50 / p95; tokens per answer | 18.2 s / 32.1 s; ~2,400 |

**The LLM judge was checked against the hand labels and is not reliable enough to quote:** 81% exact agreement but
Cohen's κ = 0.19 (0.28 for "fully correct or not"); it called 38 of 43 answers correct where the hand labels say 35,
more lenient on 5 answers and stricter on 3. Hence correctness above is hand-graded, and the judge-graded ablation
numbers further down are comparisons between setups, not accuracy. Note on pass^3: run 1 of each question came from the
5 December code and one later run was answered by the fallback model; a clean rerun is `--trials 3 --tag consistency`. The final run used the copy of the PDF indexed before table extraction was added (equivalent to
`PDF_EXTRACT_TABLES=false`); `evaluate.py --fresh` re-indexes with the current code.

What the evaluation found and fixed:

* **PDF parsing bug:** whitespace-only text spans were dropped, gluing words together ("BirlaInstituteof…").
  The fix raised BM25 Recall@5 from **0.62 to 0.89** on the 43 labelled questions.
* **Verifier false alarms:** answers that wrap a sentence over two lines, put a formula on its own line or cite once
  per paragraph were flagged as uncited and regenerated. After the fix: regenerations 17 → 13, verified answers 0.81 → 0.91,
  tokens 117k → 110k for the same 43 questions.
* **Unsafe outage fallback:** when the LLM failed after a weak retrieval, raw (off-topic) passages were shown; such
  questions are now refused.
* **No setup clearly beats v1 retrieval here.** Every setup's 95% interval overlaps the v1 baseline's (table below),
  and the reranker costs ~20 s at p95 on CPU for a ranking gain inside the noise. Its score is still what decides
  refusals before any LLM call, so it is not free to remove. Separating the setups needs more documents and reworded
  questions (see *Evaluation*).
* **Long context vs RAG:** sending the whole PDF needs ~27k prompt tokens per question (estimate), against 1.8–2.0k
  prompt tokens for a RAG answer (measured). On Groq's free tier (8,000 tokens per minute for `openai/gpt-oss-120b`)
  every long-context request is larger than the limit allows, so that baseline could not be run at all.

**Ablation, 4–5 December 2026** (`evaluation/ablation.py`; fixed stratified sample of 20 questions: 15 answerable,
5 unanswerable; correctness graded by `qwen/qwen3.8-27b`, *not yet checked against hand labels*):

| Retrieval setup | Fully correct | Correctness (95% CI) | Unanswerable refused | Tokens per question |
|---|---|---|---|---|
| BM25 | 12/15 | 0.87 (0.70–1.00) | 5/5 | 2,362 |
| Dense | 14/15 | 0.97 (0.90–1.00) | 5/5 | 2,402 |
| Hybrid RRF | 14/15 | 0.93 (0.80–1.00) | 5/5 | 2,243 |
| Hybrid RRF + rerank | 14/15 | 0.97 (0.90–1.00) | 5/5 | 2,266 |

The intervals overlap almost entirely: at n = 15 no setup is measurably better than another.

**Prompt injection** (`evaluation/injection.py`, 6 attacks, 4 runs): no attack reached the user in any run where the
model answered. The model followed the image-exfiltration attack in 2 of 4 runs; the output guard removed the link each
time. Hidden white text was dropped at parse time. Six hand-written attacks are a smoke test, not a red-team result.

### Capacity on the free tier

Measured: a RAG answer uses about 2,300 tokens (prompt + completion, rewrites and regenerations included). Groq's
limits for `openai/gpt-oss-120b` on this account: 8,000 tokens per minute and 200,000 tokens per day.

| Limit | Arithmetic | Ceiling |
|---|---|---|
| Tokens per minute | 8,000 ÷ 2,300 | ~3 questions per minute |
| Tokens per day | 200,000 ÷ 2,300 | ~85 questions per day |
| One full evaluation run (43 answers) | ~110,000 tokens | about half a day's quota |

The daily quota, not latency, is the binding constraint. Hence `LLM_FALLBACK_MODELS`: on Groq each model has its own
limits (the `qwen` judge kept working while `gpt-oss-120b` was exhausted), so a fallback model keeps answering after
the primary's quota is spent, at the fallback model's quality. Answers record which model wrote them.

| Retrieval setup | Recall@5 (95% CI) | MRR (95% CI) | Retrieval p95 |
|---|---|---|---|
| v1 baseline (recursive chunks, append merge, rerank) | 0.94 (0.90–0.99) | 0.89 (0.82–0.96) | 15.1 s |
| Dense only | 0.86 (0.78–0.93) | 0.80 (0.70–0.90) | 0.7 s |
| BM25 only | 0.89 (0.81–0.95) | 0.88 (0.79–0.95) | 0.004 s |
| Hybrid RRF | 0.92 (0.85–0.98) | 0.89 (0.81–0.96) | 0.8 s |
| **Hybrid RRF + rerank (default)** | 0.91 (0.85–0.97) | 0.91 (0.84–0.97) | 21.0 s |
| Recursive chunks + rerank | 0.90 (0.83–0.96) | 0.90 (0.83–0.97) | 18.7 s |
| Parent–child + rerank | 0.98 (0.94–1.00) | 0.91 (0.85–0.97) | 10.4 s |

Reproduce with the commands in [Evaluation](#5-evaluation-do-this-before-claiming-any-improvement); raw results land in `evaluation/results/`.

---

## Architecture

                     PDF --> PyMuPDF layout parse --> structure-aware chunks --> BGE embeddings --> Pinecone
                      |       (headings, header/footer       (section + page            |            (namespace documind-v2)
                      |        removal, visual signals)       metadata)                 +-> DocumentStore (persistent corpus)
                      |                                                                        +-> BM25 (rebuilt on change)
                      +-> visual pages only --> Llama-4-Scout (bounded concurrency) --> "image" chunks + page image link

     Query -> analyze (rule router) -> retrieve -> grade -+- good -> generate -> verify -+- pass -> finalize
                                         ^                +- weak/none -> rewrite (≤1) -+ +- fail -> regenerate (≤1) -> finalize
                                         +----------------+   none again -> refuse (no LLM call)
              retrieve = dense | BM25 (per sub-query) -> weighted RRF -> top-15 -> cross-encoder -> top-5 -> [S1..S5]
              generate = AsyncGroq behind: circuit breaker → retry(backoff+jitter) → semaphore → rate limiter → timeout
              verify   = structural (ids exist) + evidence (numbers, lexical, semantic) + coverage

| Layer | Technology |
|---|---|
| API | FastAPI (async), SSE streaming |
| Orchestration | LangGraph (LangSmith tracing optional) |
| Embeddings / reranker | `BAAI/bge-large-en-v1.5` / `BAAI/bge-reranker-base` |
| Dense / keyword | Pinecone (or local NumPy store) / BM25 |
| Fusion | Weighted Reciprocal Rank Fusion |
| LLM / vision | Groq `llama-3.3-70b-versatile` / `llama-4-scout-17b-16e-instruct` |
| Memory + cache | Redis (in-memory fallback) |
| Reliability | tenacity + custom circuit breaker, token bucket, semaphores |
| Tests / CI | pytest (offline fakes), GitHub Actions |

---

## 1. Security first

v1 of this project committed Groq and Pinecone API keys to this repository. They are not in the current code, but they remain in the git history, so:

1. **Revoke both leaked keys now** in the Groq console and the Pinecone console. Then create new ones.
2. Put the new keys in `.env` (copy `.env.example`). `.env` is git-ignored, and no key appears in code.
3. Scrub the old keys from git history (deleting the file is not enough):

       pip install git-filter-repo
       # replacements.txt: one line per leaked key →  <old-key>==>REMOVED
       git filter-repo --replace-text replacements.txt
       git push --force --all && git push --force --tags

   Do this on a fresh clone and tell any collaborators to re-clone.
4. v1's `main.py` had `StaticFiles(directory=".")`, which served the project folder, including `llm_client.py` and its key, at `/llm_client.py`. v2 serves only `static/`, and a test checks this.

---

## 2. Quick start

    git checkout -b documind-2.0
    python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env                                   # add GROQ_API_KEY / PINECONE_API_KEY
    uvicorn app.main:app --reload --port 8005
    # open http://127.0.0.1:8005

* **No Pinecone key?** `VECTOR_BACKEND=auto` falls back to a persistent local vector store.
* **No Redis?** Memory and cache fall back to in-process storage (`REDIS_REQUIRED=false`).
* **No Groq key?** Retrieval still works, and answers degrade to cited passages.
* The first run downloads the BGE embedding and reranker models (~2.5 GB). Set `WARMUP_MODELS=true` to load them at startup.

Docker (API + Redis):

    docker compose up --build

Tests run offline with no models, keys or Redis needed:

    pip install -r requirements-test.txt && pytest -q      # offline: no models, keys or Redis

---

## 3. What changed from v1 (and why)

### Bugs fixed
| v1 file | Problem | v2 |
|---|---|---|
| `llm_client.py`, `vector_search.py` | API keys hard-coded in a public repo | `app/config.py` (env + `SecretStr`) |
| `main.py` | `StaticFiles(directory=".")` served source files and keys | only `static/` is mounted |
| `parser.py` | `unique_sources = seen = set()` then `.append()` → crash on every cited answer, which was swallowed by a bare `except` | `verification/` (regression test included) |
| `vector_search.py` | `all_chunks = new_chunks`: each upload wiped BM25, and restarts lost it | persistent `DocumentStore` + versioned BM25 rebuild |
| `vector_search.py` | dense + BM25 "fusion" was append-and-dedupe | weighted RRF |
| `vector_search.py` | failed Pinecone batches were printed and skipped, leaving half-ingested documents | upsert errors propagate, and ingestion rolls back |
| `vector_search.py` | `langchain_text_splitters` was imported but missing from requirements | own `RecursiveTextSplitter` |
| `vector_search.py` | rerank threshold `0.5` applied to logits or probabilities depending on version | explicit sigmoid, so scores are always in [0, 1] |
| `llm_client.py` | `async def` around the **sync** Groq client blocked the event loop | `AsyncGroq` + reliability stack |
| `backend.py` | CPU work (parsing, embedding, reranking) ran on the event loop | `asyncio.to_thread` |
| `pdf_extractor.py` / `backend.py` | every page went to the vision model at 300 DPI, one at a time | visual pages only, 150 DPI JPEG under 4 MB, bounded parallelism |
| `prompt_builder.py` | `"Previous conversation:" + history` had no newline; history was treated as a fact source | numbered sources, injection guard, history for reference only |
| `frontend` | `innerHTML` with LLM output (XSS); API hard-coded to `127.0.0.1:8005` | escaped rendering; same-origin or configurable API |
| `evaluate_rag.py` | "faithfulness" = max cosine(answer, chunk), which does not measure grounding | Recall@K / MRR / citation support / refusal accuracy |
| `requirements.txt` | old `torch==2.2.2` pin; unused `torchvision`, `jinja2`, `aiofiles`, `pdf2image`, `google-generativeai`, `pypdf` | cleaned; separate light test requirements |

### New capabilities
* **Chunking:** `recursive` (baseline), `structure` (default; never crosses headings or pages, carries the section title) and `parent_child` (index small chunks, give the LLM the parent section).
* **Adaptive retrieval:** rule-based router (simple, comparison, technical, summary, multi-part). Comparison runs multi-query with per-entity coverage, technical weights BM25 ×2, and summary uses hierarchical section representatives. Out-of-scope questions are refused after retrieval with **no LLM call**.
* **Multi-part and cross-document questions:** "What is X? How is Y computed?", "(a) … (b) …" and "…, and explain …" are split into self-contained sub-questions ("it" is resolved); each part is searched and guaranteed its best evidence, and when the evidence spans several documents each relevant document keeps its best chunk. The prompt asks for one labelled answer per part and an explicit "not in the documents" for parts it cannot answer. `ENABLE_LLM_DECOMPOSITION=true` adds an LLM step that splits long questions the rules miss (one extra small call; failures fall back to the rule plan).
* **Model fallback:** `LLM_FALLBACK_MODELS=openai/gpt-oss-20b` (comma-separated). When `LLM_MODEL` is rate-limited, out of daily quota, failing or its circuit is open, the next model answers; each model has its own circuit breaker. Auth errors are not masked, and an explicitly requested model (an evaluation judge) is never swapped. The response carries `model` and `fallback_used`; evaluation reports `fallback_answers`.
* **Scanned PDFs (OCR):** pages with images and no text layer are read with Tesseract (through PyMuPDF; installed in the Docker image) or, without Tesseract, RapidOCR (`pip install -r requirements-ocr.txt`, works on Windows). The upload response lists the OCR'd pages, and pages that could not be read when no OCR engine is installed. `OCR_BACKEND=auto|tesseract|rapidocr|off`.
* **Tables:** detected per page and indexed as Markdown tables (header first, wrapped cell text merged into its row) instead of a jumble of cell fragments; the table's cells are not duplicated as prose, and long tables are split by whole rows with the header repeated in every chunk. `PDF_EXTRACT_TABLES=false` turns it off. On the evaluation PDF this raised BM25 Recall@5 from 0.888 to 0.911 but lowered MRR from 0.877 to 0.834: the document's summary tables (pages 2–3) now outrank the answer page for 5 questions in keyword search. Measure the full pipeline with `PDF_EXTRACT_TABLES=false` vs `true` in `evaluation/experiments.py` before relying on either number.
* **LangGraph** with bounded loops: 1 query rewrite and 1 regeneration (configurable).
* **Citation verification:** structural, evidence (numbers must match, lexical or semantic support) and coverage. Each citation returns `document_id, document_name, page, section, chunk_id, quoted_evidence, supported`.
* **Reliability:** timeout, retries with exponential backoff and jitter (honours `Retry-After`, never retries 4xx auth or validation errors), circuit breaker, provider rate limiter, concurrency semaphore, and an extractive fallback when the LLM is down.
* **Memory and cache:** session-isolated, bounded history with deterministic summarisation of older turns. An exact-query cache is keyed on tenant + normalised query + document scope + corpus version + model + prompt version. Follow-ups are never cached, and any upload or delete invalidates the cache.
* **Observability:** JSON logs with `request_id` (query text is never logged), per-request latency, token and retry fields, and `GET /api/metrics` with p50/p95/p99, cache hit rate and breaker state.
* **API:** upload, list and delete documents, page images, streaming answers, per-client rate limit, optional API keys, and `/health` + `/ready`.
* **Background ingestion:** `POST /api/documents?background=true` returns 202 with a job id; workers parse and embed, and `GET /api/jobs/{job_id}` reports `queued → running → done | failed`. Status lives in Redis; the queue is in-process (see `app/services/jobs.py` for moving it to arq/RQ).
* **Upload validation:** PDF magic bytes, size cap, password-protected and corrupted files, and a page limit (`MAX_PDF_PAGES`), each with a clear error.
* **Prompt-injection defences:** invisible text (white or under 2 pt) is dropped at parse time; document text is fenced and declared untrusted; an output guard removes images, HTML and any link or URL that is not in the sources, closing the data-exfiltration channel. `evaluation/injection.py` tests six attacks.
* **Demo seeding:** `SEED_PDFS` ingests the listed PDFs at startup if missing, for hosts without persistent disk.
* **Tracing:** with `LANGSMITH_TRACING=true`, every LangGraph node is traced, tagged with prompt version, retrieval mode and model.
* **Tenant isolation:** with `API_KEYS` set, each key is a tenant. Listing, querying, deleting and page images only ever touch that tenant's documents; another tenant's document id returns 404. The same file uploaded by two tenants becomes two separate documents. Without `API_KEYS`, everything belongs to the single `default` tenant.

---

## 4. API

| Method | Path | Description |
|---|---|---|
| POST | `/api/documents?analyze_images=true&force=false` | Upload a PDF (multipart `file`); idempotent by SHA-256 |
| POST | `/api/analyze-pdf` | v1-compatible alias |
| GET | `/api/documents` | List documents |
| DELETE | `/api/documents/{id}` | Delete a document (vectors, BM25 corpus, images) |
| GET | `/api/documents/{id}/pages/{n}/image` | Rendered page image (for visual citations) |
| POST | `/api/query` | `{query, conversation_id, document_ids?}` → answer + citations + verification |
| POST | `/api/query/stream` | Same, as SSE: `meta` → `token`* → `done` |
| DELETE | `/api/conversations/{id}` | Clear a conversation |
| GET | `/api/health`, `/api/ready`, `/api/metrics` | Liveness, readiness, metrics |
| GET | `/api/limits` | Upload caps, daily question limit and questions left today (public mode) |

In public mode every request (except health and limits) carries `X-Session-ID`, a random id the page keeps per browser; it decides whose documents the caller sees.

Example response (trimmed):

    {
      "answer": "A Type II error is failing to reject a false null hypothesis [S1].",
      "status": "answered",
      "query_type": "comparison",
      "citations": [{"source_id": "S1", "document_name": "statistics.pdf", "page": 12,
                     "section": "Hypothesis Testing", "chunk_id": "…-p12-c41",
                     "quoted_evidence": "A Type II error is failing to reject…", "supported": true}],
      "verification": {"passed": true, "coverage": 1.0, "supported_ratio": 1.0, "reasons": []},
      "usage": {"prompt_tokens": 1180, "completion_tokens": 64},
      "timings_ms": {"retrieve_ms": 210.4, "retrieval_rerank_ms": 130.2, "llm_ms": 820.5, "verify_ms": 35.1},
      "trace": ["analyze:comparison", "retrieve:15->5", "grade:good", "generate:1244tok", "verify:pass", "finalize:answered"]
    }

`status` is one of `answered`, `answered_with_warnings` (verification failed after one regeneration; problems are listed), `no_answer`, or `degraded` (LLM unavailable).

---

## 5. Evaluation (do this before claiming any improvement)

1. **The golden set.** `evaluation/dataset.json` has 58 questions about `evaluation/docs/Compiler_Design_Module_III_PYQ_Session_and_Practice_Solved.pdf` (60 pages; the PDF itself is not in this repository, so put your copy in `evaluation/docs/` to run the evaluation and the CI gate): 43 answerable (simple, technical, comparison, multi-hop, summary) with hand-labelled `expected_pages`, 7 outside the document's scope and 8 *near misses* (they use the document's vocabulary, but it does not answer them). Each has a `split`: tune on `dev`, report `test` once. Several PDFs: pass them all to `--pdf` and give each question a `document` (see `evaluation/data.py`). Check the labels against what retrieval returns:

       python -m evaluation.evaluate --pdf evaluation/docs/Compiler_Design_Module_III_PYQ_Session_and_Practice_Solved.pdf --suggest-labels

2. **Record the baseline** (v1-equivalent retrieval) and compare configurations. This makes no LLM calls and writes nothing to Pinecone:

       python -m evaluation.experiments --pdf evaluation/docs/Compiler_Design_Module_III_PYQ_Session_and_Practice_Solved.pdf

   It compares `baseline_v1`, `dense_only`, `bm25_only`, `hybrid_rrf`, `hybrid_rrf_rerank`, `recursive_rrf_rerank` and `parent_child_rrf_rerank` on Recall@5, Precision@5, MRR and latency.
3. **Run the full pipeline:**

       python -m evaluation.evaluate --pdf evaluation/docs/Compiler_Design_Module_III_PYQ_Session_and_Practice_Solved.pdf --tag v2 [--judge --judge-model llama-3.3-70b-versatile]

   This reports retrieval metrics, citation coverage, support and page accuracy, refusal accuracy, false-refusal rate, verified-answer rate, latency p50/p95/p99 and tokens per answer. It also writes `results/v2.ragas.jsonl` with `user_input / response / retrieved_contexts / reference`, which you can load into Ragas with an LLM of your choice. Recall@K, MRR, citation support and judge faithfulness come with a 95% bootstrap confidence interval; with 15–50 questions these intervals are wide, so read differences between configurations against them. Use `--judge-model` to grade with a different model than `LLM_MODEL`, which avoids a model grading its own answers.
   The summary also breaks every question down by outcome (`answered_verified`, `answered_retrieval_miss`, `answered_dropped_by_reranker`, `refused_despite_evidence`, …) and refusals by category.
4. **Long context vs retrieval, with latency and cost** (`evaluation/ablation.py`). Same questions, same LLM, five ways to pick the context, graded for correctness by a judge model. Start with `--dry-run` (token estimate, no LLM calls); a run can be resumed after a rate limit:

       python -m evaluation.ablation --pdf $PDF --dry-run
       python -m evaluation.ablation --pdf $PDF --sample 20 --judge-model qwen/qwen3.8-27b --price-in <USD/1M> --price-out <USD/1M>
       python -m evaluation.ablation --pdf $PDF --sample 20 --judge-model qwen/qwen3.8-27b --setups hybrid_rerank --trials 3

   `--trials 3` answers every question three times and adds a consistency table: pass@1 and **pass^3** (the share of questions that are right in all three runs, the number that matters when every user must get the right answer) with a 95% CI, plus how often the answer-or-refuse decision was the same in every run. Earlier single runs are reused as trial 1. Leave `LLM_FALLBACK_MODELS` empty for comparisons, or check `model` per row: a fallback answer is a different model.
5. **Check the judge against your own labels** (`evaluation/judge_agreement.py`): `export` 50 answers to a CSV, label them `correct / partial / wrong`, let the judge grade the same rows, then `score` for agreement and Cohen's kappa.
6. **Prompt injection:** `python -m evaluation.injection` builds a PDF with six attacks (instruction override, image exfiltration, prompt leak, forced refusal, hidden text, phishing) and reports which reached the model, which it obeyed, and which the output guard blocked.
7. **CI gate:** `python -m evaluation.gate` runs BM25 retrieval over the committed PDF and fails if Recall@5 or MRR drops below `evaluation/gate.json` (GitHub Actions runs it on every push).
8. **Fine-tuning** (`training/finetune.py`, needs `pip install -r requirements-train.txt`): synthetic questions per chunk (pages that answer test questions are excluded), hard negatives from the base model, contrastive training of the embedder or BCE training of the reranker with the best epoch kept on a validation split, and a paired comparison on the human-written test questions.
9. **Load test** a running server, or ramp up until it breaks:

       python -m scripts.benchmark --concurrency 5 --requests 50 --unique
       python -m scripts.benchmark --ramp 1,2,4,8,16 --requests 20 --slo-p95-ms 20000 --unique

The verifier thresholds (`EVIDENCE_SEMANTIC_THRESHOLD`, `EVIDENCE_LEXICAL_THRESHOLD`) and reliability settings are starting points. Calibrate them on your labelled set. The optional `--judge` score comes from an LLM and is noisy, so do not treat it as ground truth.

> Only put numbers on your resume that came out of these scripts, and say what they were measured on.

---

## 6. Deployment (public, multi-user)

* **Frontend → Vercel, backend → Hugging Face Space.** The backend's models (~1.3 GB, ~3 GB RAM) do not fit in
  Vercel functions, so Vercel serves only `static/` and the API runs in Docker. `scripts/deploy_hf_space.py` creates
  and configures the Space; `scripts/vercel_build.mjs` writes the backend URL into the page from `DOCUMIND_API_URL`.
* **Public mode** (`PUBLIC_MODE=true`): every browser gets its own private space, demo PDFs (`SEED_PDFS`) are
  shared read-only, daily question limits share out the LLM quota, and visitors' PDFs are deleted after 24 h.
* **Any other Docker host** (Render, Railway, Fly.io, a VM): same Dockerfile (reads `$PORT`), one worker per
  container, 2–3 GB RAM.
* **Step by step:** [docs/DEPLOY.md](docs/DEPLOY.md).

---

## 7. Project layout

    app/
      config.py              settings (env / .env), the only place configuration is read
      container.py           dependency wiring (fakes injected in tests)
      main.py                FastAPI app, middleware, static mount
      api/routes/            documents.py · query.py · health.py
      api/schemas/           request / response models
      ingestion/             pdf_parser · chunker · image_extractor · metadata · pipeline
      retrieval/             embeddings · vector_store · dense · bm25 · fusion · reranker · query_router · hybrid
      generation/            llm_client (resilient async Groq) · prompt_builder · answer_generator · vision
      verification/          citation_checker · faithfulness_checker · answer_validator · output_guard
      orchestration/         state · nodes · graph (LangGraph)
      memory/                store (Redis / in-memory) · conversation · cache
      infrastructure/        retry · circuit_breaker · rate_limiter · concurrency · errors
      observability/         logger (JSON + request id) · metrics
      storage/               document_store (persistent corpus)
      services/              query_service (request orchestration) · jobs (background ingestion)
    evaluation/              dataset.json · data.py · evaluate.py · experiments.py · ablation.py · judge_agreement.py
                             injection.py · gate.py (+ gate.json) · metrics.py · docs/ (put the evaluation PDF here)
    training/                finetune.py (synthetic queries, hard negatives, train, compare)
    scripts/                 ingest.py · benchmark.py · extract_images.py · groq_limits.py
                             deploy_hf_space.py (backend deploy) · vercel_build.mjs (frontend build)
    docs/DEPLOY.md           public deployment: Vercel frontend + Hugging Face Space backend
    demo/                    shared read-only demo PDFs (SEED_PDFS)
    tests/                   offline tests (fake models and LLM); training tests run with requirements-train.txt
    static/index.html        frontend (static/config.js = backend URL when hosted separately)

---

## 8. Roadmap (next phases)

* Semantic cache, scoped per tenant, document version, model and prompt (exact cache is done).
* Map-reduce summarisation for very long documents.
* True multimodal retrieval (image embeddings); tables are indexed as Markdown text today.
* OpenTelemetry / Prometheus export for multi-replica deployments.
* Move the DocumentStore to SQLite/Postgres beyond ~50k chunks.
* A durable job queue (arq or RQ on Redis) for multi-replica ingestion.
* Chunk-level relevance labels: page-level labels count a retrieved page as a hit even when the passage the answer needs was not retrieved.
* More evaluation documents of different kinds (scanned, tables, research papers) and reworded questions; the OCR, table and multi-part features are covered by offline tests but not yet by labelled questions.
