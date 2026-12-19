"""Score the RAG system on the test questions in eval/questions.jsonl.

Usage:
    python run_eval.py --mode vector --retrieval-only    # search only: cheap, no Gemini answers
    python run_eval.py --mode vector                     # search + answers + citation checks

What it measures:
    search hit@5   the expected doc page is among the top 5 chunks
    found correct  found_in_sources matches what we expect (true, or false for out-of-scope)
    facts          share of must_include words that appear in the answer
    citations ok   share of quotes that really appear in their source
"""

import argparse
import json
import time
from pathlib import Path

from google.genai._interactions_errors import APIConnectionError, InternalServerError, RateLimitError
from pydantic import ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from rag_demo import TOP_K, CitedAnswer, build_prompt, normalize
from search import client, search

QUESTIONS_FILE = Path("eval/questions.jsonl")
RESULTS_DIR = Path("eval/results")
ANSWER_MODEL = "gemini-3.5-flash-lite"
PAUSE_SECONDS = 4.5  # stay under the free tier's requests-per-minute limit


@retry(retry=retry_if_exception_type((APIConnectionError, RateLimitError, InternalServerError)),
       stop=stop_after_attempt(5), wait=wait_exponential(min=5, max=60), reraise=True)
def generate(prompt: str):
    return client.interactions.create(
        model=ANSWER_MODEL,
        input=prompt,
        response_format={"type": "text", "mime_type": "application/json", "schema": CitedAnswer.model_json_schema()},
        timeout=60,
    )


def score_one(q: dict, mode: str, retrieval_only: bool) -> dict:
    results = search(q["question"], top_k=TOP_K, mode=mode)
    chunks = [chunk for _, chunk in results]
    urls = [c["url"] for c in chunks]
    row = {"id": q["id"], "type": q["type"], "question": q["question"], "top_urls": urls}
    if q["expected_url"]:
        row["hit"] = q["expected_url"] in urls
        row["rank"] = urls.index(q["expected_url"]) + 1 if row["hit"] else None
    if retrieval_only:
        return row

    interaction = generate(build_prompt(q["question"], chunks))
    row["input_tokens"] = interaction.usage.total_input_tokens
    row["output_tokens"] = interaction.usage.total_output_tokens
    try:
        answer = CitedAnswer.model_validate_json(interaction.output_text)
    except ValidationError:
        row["error"] = "bad JSON"
        return row

    expect_found = q.get("expect_found", True)
    row["found"] = answer.found_in_sources
    row["found_correct"] = answer.found_in_sources == expect_found
    text = normalize(answer.answer).lower()
    words = q["must_include"]
    row["facts_found"] = [w for w in words if normalize(w).lower() in text]
    row["facts"] = len(row["facts_found"]) / len(words) if words else None
    verified = [
        1 <= c.source <= len(chunks) and normalize(c.quote) in normalize(chunks[c.source - 1]["text"])
        for c in answer.citations
    ]
    row["citations"] = len(verified)
    row["citations_ok"] = sum(verified) / len(verified) if verified else None
    row["answer"] = answer.answer
    return row


def average(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def pct(value: float | None) -> str:
    return "  -  " if value is None else f"{value * 100:4.0f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="vector", help="vector, chroma, hybrid or rerank")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the Gemini answers")
    parser.add_argument("--ids", help="only these question ids, for example 1,2,3")
    args = parser.parse_args()

    questions = [json.loads(line) for line in QUESTIONS_FILE.open()]
    if args.ids:
        wanted = {int(i) for i in args.ids.split(",")}
        questions = [q for q in questions if q["id"] in wanted]

    rows = []
    for q in questions:
        row = score_one(q, args.mode, args.retrieval_only)
        rows.append(row)
        hit = {True: "hit ", False: "MISS", None: "  - "}[row.get("hit")]
        line = f"{q['id']:>2} {hit} rank={row.get('rank') or '-'}"
        if not args.retrieval_only:
            line += f"  found_ok={row.get('found_correct')}  facts={pct(row.get('facts'))}  cites_ok={pct(row.get('citations_ok'))}"
        print(line, " ", q["question"][:60])
        if not args.retrieval_only or args.mode == "rerank":
            time.sleep(PAUSE_SECONDS)

    summary = {
        "mode": args.mode,
        "questions": len(rows),
        "search_hit_at_5": average([float(r["hit"]) for r in rows if "hit" in r]),
        "mrr": average([1 / r["rank"] if r.get("rank") else 0.0 for r in rows if "hit" in r]),
    }
    if not args.retrieval_only:
        summary.update({
            "found_correct": average([float(r["found_correct"]) for r in rows if "found_correct" in r]),
            "facts": average([r.get("facts") for r in rows]),
            "citations_ok": average([r.get("citations_ok") for r in rows]),
            "avg_input_tokens": average([r.get("input_tokens") for r in rows]),
            "avg_output_tokens": average([r.get("output_tokens") for r in rows]),
        })

    print()
    for key, value in summary.items():
        shown = pct(value) if isinstance(value, float) and value <= 1 and key not in ("mrr",) else value
        if key == "mrr":
            shown = f"{value:.2f}"
        elif key.startswith("avg_"):
            shown = f"{value:.0f}"
        print(f"{key:>18}: {shown}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{args.mode}{'-retrieval' if args.retrieval_only else ''}.json"
    (RESULTS_DIR / name).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(f"\nSaved eval/results/{name}")


if __name__ == "__main__":
    main()
