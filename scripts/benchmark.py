# Load test a running DocuMind API, and find where it breaks.
#
#     # one fixed level
#     python -m scripts.benchmark --url http://127.0.0.1:8005/api --concurrency 5 --requests 50
#
#     # ramp: 1, 2, 4, 8, 16 concurrent users, 20 requests each; stop at the first
#     # level whose p95 latency exceeds the SLO or whose error rate exceeds 1%
#     python -m scripts.benchmark --ramp 1,2,4,8,16 --requests 20 --slo-p95-ms 20000 --unique
#
# Reports per level: success rate, HTTP and answer-status breakdown, p50/p95/p99
# latency, throughput, and the server's cache hit rate. "degraded" answers count
# as failures: the LLM was unavailable (often the provider's rate limit), so the
# user did not get a real answer. Results are saved to evaluation/results/.
# Questions come from evaluation/dataset.json; --unique defeats the answer cache.

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
import uuid
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

_DESCRIPTION = (
    "Load test a running DocuMind API, and find where it breaks.\n"
    "\n"
    "    # one fixed level\n"
    "    python -m scripts.benchmark --url http://127.0.0.1:8005/api --concurrency 5 --requests 50\n"
    "\n"
    "    # ramp: 1, 2, 4, 8, 16 concurrent users, 20 requests each; stop at the first\n"
    "    # level whose p95 latency exceeds the SLO or whose error rate exceeds 1%\n"
    "    python -m scripts.benchmark --ramp 1,2,4,8,16 --requests 20 --slo-p95-ms 20000 --unique\n"
    "\n"
    "Reports per level: success rate, HTTP and answer-status breakdown, p50/p95/p99\n"
    "latency, throughput, and the server's cache hit rate. \"degraded\" answers count\n"
    "as failures: the LLM was unavailable (often the provider's rate limit), so the\n"
    "user did not get a real answer. Results are saved to evaluation/results/.\n"
    "Questions come from evaluation/dataset.json; --unique defeats the answer cache.\n"
)


ROOT = Path(__file__).resolve().parent.parent
FAILED_ANSWERS = {"degraded"}


async def worker(client, url, questions, queue, results, unique, api_key):
    headers = {"X-API-Key": api_key} if api_key else {}
    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        question = random.choice(questions)
        if unique:
            question = f"{question} ({uuid.uuid4().hex[:6]})"
        start = time.perf_counter()
        try:
            response = await client.post(
                f"{url}/query",
                json={"query": question, "conversation_id": f"bench_{uuid.uuid4().hex[:8]}"},
                headers=headers,
            )
            elapsed = (time.perf_counter() - start) * 1000
            body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
            results.append((response.status_code, elapsed, body.get("status"), body.get("cached")))
        except Exception as exc:
            results.append((0, (time.perf_counter() - start) * 1000, type(exc).__name__, None))


async def run_level(client, url, questions, concurrency: int, requests: int, unique: bool, api_key: str | None) -> dict:
    queue: asyncio.Queue = asyncio.Queue()
    for _ in range(requests):
        queue.put_nowait(1)
    results: list = []
    start = time.perf_counter()
    await asyncio.gather(*(worker(client, url, questions, queue, results, unique, api_key) for _ in range(concurrency)))
    wall = time.perf_counter() - start
    ok = [r for r in results if r[0] == 200 and r[2] not in FAILED_ANSWERS]
    latencies = np.array([r[1] for r in results]) if results else np.array([0.0])
    p50, p95, p99 = (float(round(v)) for v in np.percentile(latencies, [50, 95, 99]))
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "wall_s": round(wall, 1),
        "throughput_rps": round(len(results) / wall, 2) if wall else None,
        "success_rate": round(len(ok) / len(results), 4) if results else None,
        "http": dict(Counter(str(r[0]) for r in results)),
        "answer_status": dict(Counter(str(r[2]) for r in results if r[0] == 200)),
        "cached": sum(1 for r in results if r[3]),
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
    }


def breaks(level: dict, slo_p95_ms: float | None, max_error_rate: float) -> str | None:
    # Why this level counts as broken, or None.
    if level["success_rate"] is not None and 1 - level["success_rate"] > max_error_rate:
        return f"error rate {1 - level['success_rate']:.0%} > {max_error_rate:.0%}"
    if slo_p95_ms and level["p95_ms"] > slo_p95_ms:
        return f"p95 {level['p95_ms'] / 1000:.1f}s > SLO {slo_p95_ms / 1000:.1f}s"
    return None


async def ramp(client, url, questions, levels: list[int], requests: int, unique: bool, api_key: str | None,
               slo_p95_ms: float | None, max_error_rate: float, keep_going: bool = False) -> dict:
    results, broke_at = [], None
    for concurrency in levels:
        level = await run_level(client, url, questions, concurrency, requests, unique, api_key)
        level["breaks"] = breaks(level, slo_p95_ms, max_error_rate)
        results.append(level)
        print(f"concurrency={concurrency:>3}  p50={level['p50_ms'] / 1000:5.1f}s  p95={level['p95_ms'] / 1000:5.1f}s  "
              f"rps={level['throughput_rps']}  success={level['success_rate']:.0%}  {level['breaks'] or 'ok'}")
        if level["breaks"] and broke_at is None:
            broke_at = concurrency
            if not keep_going:
                break
    sustained = [lv for lv in results if not lv["breaks"]]
    return {
        "levels": results,
        "breaking_concurrency": broke_at,
        "max_ok_concurrency": max((lv["concurrency"] for lv in sustained), default=None),
        "max_ok_throughput_rps": max((lv["throughput_rps"] for lv in sustained), default=None),
        "slo_p95_ms": slo_p95_ms,
        "max_error_rate": max_error_rate,
    }


async def main_async(args) -> None:
    items = json.loads((ROOT / "evaluation" / "dataset.json").read_text(encoding="utf-8"))["items"]
    questions = [i["question"] for i in items]
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        if args.ramp:
            levels = [int(x) for x in args.ramp.split(",") if x.strip()]
            report = await ramp(client, args.url, questions, levels, args.requests, args.unique, args.api_key,
                                args.slo_p95_ms, args.max_error_rate, args.keep_going)
        else:
            report = {"levels": [await run_level(client, args.url, questions, args.concurrency, args.requests,
                                                 args.unique, args.api_key)]}
            print(json.dumps(report["levels"][0], indent=2))
        metrics = (await client.get(f"{args.url}/metrics")).json() if not args.api_key else {}
    report["server_cache_hit_rate"] = metrics.get("derived", {}).get("cache_hit_rate") if metrics else None
    if args.ramp:
        print(f"\nbreaks at concurrency {report['breaking_concurrency']}; sustained up to "
              f"{report['max_ok_concurrency']} concurrent users at {report['max_ok_throughput_rps']} req/s")
    out = ROOT / "evaluation" / "results" / f"load-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8005/api")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--requests", type=int, default=50, help="requests per level")
    parser.add_argument("--ramp", help="comma-separated concurrency levels, e.g. 1,2,4,8,16")
    parser.add_argument("--slo-p95-ms", type=float, help="a level breaks when p95 latency exceeds this")
    parser.add_argument("--max-error-rate", type=float, default=0.01)
    parser.add_argument("--keep-going", action="store_true", help="run every level even after one breaks")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--unique", action="store_true", help="make every question unique (no cache hits)")
    parser.add_argument("--api-key")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
