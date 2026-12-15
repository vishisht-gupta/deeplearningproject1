# Check the LLM judge against your own labels.
#
# An LLM judge is only worth quoting if it agrees with a careful human. Three steps:
#
# 1. export   answers to a CSV for hand labelling (judge verdicts are NOT shown,
#             so they cannot anchor you):
#               python -m evaluation.judge_agreement export --results evaluation/results/v2.json evaluation/results/v2b.json --n 50
# 2. label    one answer at a time in the terminal, one key each (saved after every answer;
#             quit and come back any time; the judge's verdicts are never shown):
#               python -m evaluation.judge_agreement label --labels evaluation/results/labels_final.csv
#             Or open the CSV in Excel and fill human_verdict with correct, partial or wrong.
#             Then let the judge grade the same rows:
#               python -m evaluation.judge_agreement judge --judge-model qwen/qwen3.8-27b
# 3. score    agreement between you and the judge:
#               python -m evaluation.judge_agreement score
#
# Reported: exact agreement, Cohen's kappa (agreement corrected for chance), the
# confusion matrix, and agreement on the binary question "fully correct or not".
# Rough reading of kappa: < 0.4 poor, 0.4-0.6 moderate, 0.6-0.8 substantial, > 0.8 strong.

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import shutil
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ("correct", "partial", "wrong")
FIELDS = ["key", "id", "question", "pdf_pages", "reference_answer", "answer", "human_verdict", "human_note",
          "judge_verdict", "judge_reason"]


def export_rows(results_files: list[Path], dataset: dict[str, dict], n: int, seed: int = 0) -> list[dict]:
    # Answered, answerable questions from one or more evaluate.py result files (one row per run x question).
    pool = []
    for path in results_files:
        for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            item = dataset.get(row["id"])
            if not item or not item["answerable"] or row["status"] not in ("answered", "answered_with_warnings"):
                continue
            pool.append({
                "key": f"{path.stem}:{row['id']}", "id": row["id"], "question": item["question"],
                "pdf_pages": " ".join(map(str, item.get("expected_pages") or [])),
                "reference_answer": item.get("expected_answer", ""), "answer": row["answer"],
                "human_verdict": "", "human_note": "", "judge_verdict": "", "judge_reason": "",
            })
    random.Random(seed).shuffle(pool)
    return sorted(pool[:n], key=lambda r: r["key"])


def read_labels(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_labels(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:  # utf-8-sig: Excel opens it correctly
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def cohen_kappa(a: list[str], b: list[str], labels=LABELS) -> float | None:
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return round((observed - expected) / (1 - expected), 3)


def agreement(rows: list[dict]) -> dict:
    pairs = [(r["human_verdict"].strip().lower(), r["judge_verdict"].strip().lower()) for r in rows]
    pairs = [(h, j) for h, j in pairs if h in LABELS and j in LABELS]
    human, judge = [h for h, _ in pairs], [j for _, j in pairs]
    binary_h = ["correct" if h == "correct" else "wrong" for h in human]
    binary_j = ["correct" if j == "correct" else "wrong" for j in judge]
    n = len(pairs)
    return {
        "pairs": n,
        "exact_agreement": round(sum(h == j for h, j in pairs) / n, 3) if n else None,
        "kappa": cohen_kappa(human, judge),
        "binary_agreement": round(sum(h == j for h, j in zip(binary_h, binary_j)) / n, 3) if n else None,
        "binary_kappa": cohen_kappa(binary_h, binary_j, labels=("correct", "wrong")),
        "confusion": {h: {j: sum(1 for x, y in pairs if x == h and y == j) for j in LABELS} for h in LABELS},
        "human_fully_correct": human.count("correct"),
        "judge_fully_correct": judge.count("correct"),
        "judge_more_lenient": sum(1 for h, j in pairs if LABELS.index(j) < LABELS.index(h)),
        "judge_stricter": sum(1 for h, j in pairs if LABELS.index(j) > LABELS.index(h)),
    }


_KEYS = {"c": "correct", "p": "partial", "w": "wrong"}


def _show(title: str, text: str, width: int) -> None:
    print(f"\n{title}")
    for paragraph in (text or "").splitlines() or [""]:
        print(textwrap.fill(paragraph, width=width, initial_indent="  ", subsequent_indent="  ") or "")


def label_rows(rows: list[dict], path: Path, ask=input) -> int:
    # Label rows in the terminal, one at a time, saving after each. Returns how many were labelled.
    width = max(60, min(110, shutil.get_terminal_size((100, 30)).columns - 2))
    todo = [r for r in rows if r.get("human_verdict", "").strip() not in LABELS]
    done_before = len(rows) - len(todo)
    labelled = 0
    for position, row in enumerate(todo, start=done_before + 1):
        print("\n" + "=" * width)
        print(f"[{position}/{len(rows)}] {row['id']}   PDF pages: {row.get('pdf_pages') or '-'}")
        _show("QUESTION", row["question"], width)
        _show("REFERENCE ANSWER (what a correct answer must contain)", row["reference_answer"], width)
        _show("SYSTEM ANSWER", row["answer"], width)
        while True:
            reply = ask("\nc = correct, p = partial, w = wrong (optionally a note after a space), "
                        "s = skip, q = quit > ").strip()
            key, _, note = reply.partition(" ")
            key = key.lower()
            if key in _KEYS:
                row["human_verdict"], row["human_note"] = _KEYS[key], note.strip()
                write_labels(path, rows)  # saved at once: quitting never loses a label
                labelled += 1
                break
            if key in ("s", "q"):
                break
            print("Type c, p, w, s or q.")
        if key == "q":
            break
    remaining = sum(1 for r in rows if r.get("human_verdict", "").strip() not in LABELS)
    print(f"\nLabelled {labelled} now; {len(rows) - remaining}/{len(rows)} done in total."
          + ("" if remaining else " Next: python -m evaluation.judge_agreement score --labels " + str(path)))
    return labelled


async def judge_rows(rows: list[dict], judge_model: str, delay: float) -> None:
    from app.config import get_settings
    from app.container import Container
    from evaluation.ablation import grade

    container = await Container.create(get_settings().model_copy(update={"vector_backend": "local"}))
    try:
        for row in rows:
            if row.get("judge_verdict"):
                continue  # resume: keep verdicts already collected
            item = {"answerable": True, "question": row["question"], "expected_answer": row["reference_answer"]}
            verdict, reason = await grade(container, item, row["answer"], judge_model)
            row["judge_verdict"], row["judge_reason"] = verdict or "", reason or ""
            print(f"{row['key']:24s} {verdict or 'failed':8s} {reason or ''}")
            await asyncio.sleep(delay)
    finally:
        await container.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Agreement between the LLM judge and your labels")
    sub = parser.add_subparsers(dest="cmd", required=True)
    labels_default = ROOT / "results" / "labels.csv"
    exp = sub.add_parser("export")
    exp.add_argument("--results", nargs="+", required=True, help="evaluate.py result JSON files")
    exp.add_argument("--dataset", default=str(ROOT / "dataset.json"))
    exp.add_argument("--n", type=int, default=50)
    exp.add_argument("--labels", default=str(labels_default))
    jud = sub.add_parser("judge")
    jud.add_argument("--judge-model", required=True)
    jud.add_argument("--labels", default=str(labels_default))
    jud.add_argument("--delay", type=float, default=2.0)
    lab = sub.add_parser("label", help="label answers one at a time in the terminal")
    lab.add_argument("--labels", default=str(labels_default))
    sco = sub.add_parser("score")
    sco.add_argument("--labels", default=str(labels_default))
    args = parser.parse_args()

    path = Path(args.labels)
    if args.cmd == "export":
        dataset = {i["id"]: i for i in json.loads(Path(args.dataset).read_text(encoding="utf-8"))["items"]}
        rows = export_rows([Path(p) for p in args.results], dataset, args.n)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise SystemExit(f"{path} exists; delete it or pass --labels to avoid overwriting your labels")
        write_labels(path, rows)
        print(f"Wrote {len(rows)} answers to {path}. Fill human_verdict with correct / partial / wrong.")
    elif args.cmd == "label":
        try:  # Windows terminals: never crash on symbols the console font cannot show
            sys.stdout.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
        label_rows(read_labels(path), path)
    elif args.cmd == "judge":
        rows = read_labels(path)
        asyncio.run(judge_rows(rows, args.judge_model, args.delay))
        write_labels(path, rows)
    else:
        result = agreement(read_labels(path))
        print(json.dumps(result, indent=2))
        path.with_suffix(".agreement.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
