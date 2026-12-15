// Vercel build step for the static frontend (no npm packages needed).
//
// Vercel hosts only the web page (static/). The FastAPI backend runs in Docker on Render (render.yaml),
// so the page needs the backend's address.
// This script writes static/config.js so the page knows where that backend is.
//
// Set in Vercel → Project → Settings → Environment Variables:
//   DOCUMIND_API_URL = https://documind-api.onrender.com   (with or without a trailing /api)
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const staticDir = join(dirname(fileURLToPath(import.meta.url)), "..", "static");
const raw = (process.env.DOCUMIND_API_URL || "").trim();

if (!raw) {
  console.error(
    "\nDOCUMIND_API_URL is not set.\n" +
      "Add it in Vercel → Settings → Environment Variables (e.g. https://documind-api.onrender.com),\n" +
      "then redeploy. Without it the page has no backend to talk to.\n"
  );
  process.exit(1);
}

let url;
try {
  url = new URL(raw);
} catch {
  console.error(`DOCUMIND_API_URL is not a valid URL: ${raw}`);
  process.exit(1);
}
if (url.protocol !== "https:" && url.hostname !== "localhost") {
  console.error("DOCUMIND_API_URL must use https:// (browsers block http calls from an https page).");
  process.exit(1);
}

const base = url.origin + (url.pathname.replace(/\/+$/, "").replace(/\/api$/, "") || "") + "/api";
writeFileSync(
  join(staticDir, "config.js"),
  `// Written by scripts/vercel_build.mjs at build time.\nwindow.DOCUMIND_API_BASE = ${JSON.stringify(base)};\n`
);
console.log(`config.js → ${base}`);
