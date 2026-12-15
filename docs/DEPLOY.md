# Deploying DocuMind so anyone can use it

     visitor's browser --> Vercel (static page: static/)  --HTTPS-->  Hugging Face Space (Docker: FastAPI + models)
                             config.js = backend URL                    PUBLIC_MODE: one private space per browser

**Why two hosts.** The backend needs PyTorch, BGE-large and the reranker (~1.3 GB of models, ~3 GB RAM) and
up to a few minutes per upload. Vercel functions are capped far below that (bundle size, 4.5 MB request body,
execution time), so Vercel serves only the web page and the API runs on a free Hugging Face Docker Space
(2 vCPU, 16 GB RAM). `vercel.json` makes Vercel skip the Python code entirely.

## What "public mode" does

| Setting (Space variable) | Default from the deploy script | Effect |
|---|---|---|
| `PUBLIC_MODE` | `true` | Each browser keeps a random id (`X-Session-ID`, localStorage). Visitors never see, query or delete each other's PDFs. |
| `SEED_PDFS` | none | PDFs in `demo/` every visitor can ask about, read-only (tagged **demo**). |
| `DAILY_QUERIES_PER_USER` | `10` | Questions per browser per UTC day. Protects the shared Groq quota (~85 answers/day on the free tier). |
| `DAILY_QUERIES_PER_IP` | `30` | Same, per IP, so clearing storage does not reset it. |
| `MAX_DOCUMENTS_PER_USER` | `3` | PDFs a visitor can keep at once. |
| `VISITOR_DOCUMENT_TTL_HOURS` | `24` | Visitors' PDFs are deleted after this; demo PDFs never are. |
| `MAX_UPLOAD_MB` / `MAX_PDF_PAGES` | `20` / `150` | Upload size and page caps. |
| `QUERY_RATE_LIMIT_PER_MIN` | `6` | Per browser (and 5× that per IP). |
| `TRUST_PROXY_HEADERS` | `true` | Uses the real client IP behind the Space's proxy. |
| `API_KEYS` | unset | Optional: keys for you or a team; a key gets its own tenant and no daily limit. |

Change any of these later in the Space's **Settings → Variables and secrets**. The Space restarts with the new values.

Uploads go through the background job API (`?background=true`, then poll `/api/jobs/{id}`), so a large PDF
never hits a proxy timeout. The page shows the limits and how many questions are left today.

## 1. Push the code to GitHub

On your laptop, in `deeplearningproject1`:

    git status                       # .env must NOT be listed
    git add -A
    git commit -m "Public multi-user mode, Vercel frontend, HF Space deploy"
    git push

## 2. Backend: Hugging Face Space (free)

1. Make an account at huggingface.co → **Settings → Access Tokens** → new token with **Write** access.
2. In the project folder:

       pip install huggingface_hub
       huggingface-cli login            # paste the token
       python scripts/deploy_hf_space.py --space <hf-username>/documind --cors https://<your-app>.vercel.app --dry-run
       python scripts/deploy_hf_space.py --space <hf-username>/documind --cors https://<your-app>.vercel.app

   * `--dry-run` prints every setting first; secret values (`GROQ_API_KEY`) are never printed.
   * Your Vercel address is on the Vercel project's **Domains** page. Several are allowed, comma-separated.
   * Optional demo PDF: copy a PDF you may share publicly into `demo/` and add `--seed demo/<file>.pdf`.
3. Wait for the build (~10 minutes the first time; it bakes the models into the image). Then open
   `https://<hf-username>-documind.hf.space/api/ready`. It should say `"status": "ready"`.

## 3. Frontend: Vercel

In the Vercel project (`deeplearningproject1`):

1. **Settings → Environment Variables:** `DOCUMIND_API_URL` = `https://<hf-username>-documind.hf.space`
   (Production and Preview).
2. **Settings → Build and Deployment:** Framework Preset **Other**. Root Directory **empty** (the repo root, where `vercel.json` is). Leave the
   build, output and install commands on their defaults; `vercel.json` sets them.
3. **Settings → Deployment Protection:** Vercel Authentication must be **Standard Protection** (previews only),
   not *All Deployments*. Otherwise visitors get a Vercel login page instead of the app.
4. **Deployments → Redeploy.** The build log ends with `config.js → https://…hf.space/api`. If
   `DOCUMIND_API_URL` is missing, the build fails on purpose with a message saying so.

## 4. Check it as a stranger would

* Open the Vercel URL in a private window and on your phone. Each should show its own empty list (plus any demo PDF).
* Upload in one window. The other window must not see it.
* Ask a question. The "Questions left today" count drops by one.

## Free-tier facts to say out loud

* **Sleeping:** a Space with no visitors for a while sleeps. The next visitor waits about a minute for a cold start.
* **No persistent disk:** a restart clears visitors' uploads (they expire after 24 h anyway). `SEED_PDFS` brings the demo PDF back on every start.
* **One worker:** the models live in process memory. Questions run up to `LLM_MAX_CONCURRENCY` at a time, and uploads queue (`INGEST_QUEUE_SIZE`).
* **Groq quota is the real ceiling:** about 85 answers a day for everyone together on the free tier. The daily limits share it out, and `LLM_FALLBACK_MODELS` keeps answering on a smaller model when the main one runs out.

## Other hosts

Render, Railway, Fly.io or a VM: use the same Dockerfile (it reads `$PORT`) with at least 2–3 GB RAM, and set the
variables in the table above yourself. Then point Vercel's `DOCUMIND_API_URL` at that host.
