# Deploying DocuMind so anyone can use it

    visitor's browser --> Vercel (static page: static/)  --HTTPS-->  Render (Docker: FastAPI API)
                                                                       |-- Jina AI API: embeddings + reranking
                                                                       +-- Groq API: answers

**Why this split.** Vercel serves only the web page. The API runs in Docker on Render's free plan. Running the
BGE models locally needs ~3 GB of RAM, more than any free host offers, so the deployed API calls the Jina AI API
for embeddings and reranking (`MODEL_PROVIDER=jina`). That image has no PyTorch and fits Render's 512 MB free instance.
The evaluation numbers in the README were measured with the local BGE models (`MODEL_PROVIDER=local`).

## What "public mode" does

| Setting | Value in `render.yaml` | Effect |
|---|---|---|
| `PUBLIC_MODE` | `true` | Each browser keeps a random id (`X-Session-ID`, localStorage). Visitors never see, query or delete each other's PDFs. |
| `DAILY_QUERIES_PER_USER` | `10` | Questions per browser per UTC day. Protects the shared Groq and Jina quotas. |
| `DAILY_QUERIES_PER_IP` | `30` | Same, per IP, so clearing storage does not reset it. |
| `MAX_DOCUMENTS_PER_USER` | `3` | PDFs a visitor can keep at once. |
| `MAX_UPLOAD_MB` / `MAX_PDF_PAGES` | `20` / `150` | Upload size and page caps. |
| `QUERY_RATE_LIMIT_PER_MIN` | `6` | Per browser (and 5x that per IP). |
| `SEED_PDFS` | not set | PDFs in `demo/` that every visitor can ask about, read-only. |

Change any of these later in Render under **documind-api -> Environment**.

## 1. Keys you need

* **Groq:** your existing `GROQ_API_KEY` (console.groq.com).
* **Jina AI:** open https://jina.ai/embeddings. A free key with 1M tokens is generated on the page (no card).
  Each question uses roughly 4-6k tokens (query embedding, reranking 15 passages, answer verification), each
  PDF page roughly 300-600, so the free key lasts about 150-200 questions. Then top up the same key.

## 2. Backend: Render (free)

1. Sign up at https://render.com with GitHub and allow access to `deeplearningproject1`.
2. **New -> Blueprint**, pick the repo. Render reads `render.yaml` and asks for the two secrets:
   `GROQ_API_KEY` and `JINA_API_KEY`. Paste them there, never in a file in the repo.
3. **Apply.** The first build takes about 5 minutes. Then open
   `https://documind-api.onrender.com/api/health` (use the URL Render shows if the name was taken).
   It should say `{"status":"ok"}`.

## 3. Frontend: Vercel

1. **Settings -> Environment Variables:** `DOCUMIND_API_URL` = the Render URL, e.g. `https://documind-api.onrender.com`.
2. **Settings -> Deployment Protection:** Vercel Authentication must be **Standard Protection** (previews only),
   not *All Deployments*. Otherwise visitors get a Vercel login page instead of the app.
3. **Deployments -> Redeploy.** The build log ends with `config.js -> https://...onrender.com/api`.
4. If your Vercel address is not `https://deeplearningproject1.vercel.app`, put the real one in Render's
   `CORS_ORIGINS`.

## 4. Check it as a stranger would

* Open the Vercel URL in a private window and on your phone. Each shows its own empty document list.
* Upload in one window. The other window must not see it.
* Ask a question. "Questions left today" drops by one.

## Free-tier facts to say out loud

* **Sleeping:** Render stops a free service after 15 minutes without traffic. The next visitor waits about a
  minute while it starts, and uploads from before are gone (the free disk is not kept). `SEED_PDFS` brings demo
  PDFs back on every start.
* **0.1 CPU:** parsing a large PDF is slow on the free instance; small PDFs index in under a minute.
* **Quotas are the real ceiling:** Groq's free tier gives about 85 answers a day in total, and the Jina free key
  about 150-200 questions before a top-up. The daily limits share these out; `LLM_FALLBACK_MODELS` keeps answering
  on a smaller model when the main one runs out.
* **Re-check the refusal thresholds** if you rely on them: `RETRIEVAL_GOOD_SCORE` / `RETRIEVAL_MIN_SCORE` were
  calibrated on the local `bge-reranker-base`; Jina's reranker scores on a different scale.

## Other hosts

Any Docker host works with the same image and the variables in `render.yaml`. With 3 GB+ RAM you can run the local
models instead: build with `--build-arg LOCAL_MODELS=true` and leave `JINA_API_KEY` unset.
