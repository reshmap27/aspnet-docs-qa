# =============================================================================
# run_eval.py - the 30-question exam for the whole system
# =============================================================================
# What it does:
#   Reads the test questions in eval/questions.jsonl, runs search (and, unless you
#   say --retrieval-only, the Gemini answer) for each one, and scores the results.
#   Prints one line per question, a summary, and saves everything to eval/results/.
#
# Project stage: Stage 2, Part E (measure, so we know if a change really helps).
#   The --mode option picks the search to test: vector, chroma, hybrid or rerank.
#
# Where it sits in the flow: it is NOT part of "answer a question, every time".
#   It runs the same steps as main.py (search -> Gemini -> answer) on every test
#   question and checks the results, like a test run.
#
# How to run it:
#   python run_eval.py --mode rerank --retrieval-only   # search only, cheap
#   python run_eval.py --mode rerank                    # search + answers + checks
#   python run_eval.py --mode hybrid --ids 1,2,3        # only some questions
#
# In C# terms: an xUnit-style test runner that scores answers instead of pass/fail,
#   with command-line options parsed like System.CommandLine.
#
# The two search scores:
#   hit@5 = how often the right doc page is somewhere in the top 5 results (0% to 100%).
#   MRR (Mean Reciprocal Rank) = average of 1 / (position of the right page).
#     Right page at #1 -> 1.0, at #2 -> 0.5, at #3 -> 0.33, not found -> 0.
#     So MRR rewards putting the right page near the TOP, not just in the top 5.
# =============================================================================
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

# argparse: reads command-line options like --mode and --ids (like System.CommandLine).
# time: used for time.sleep (like Thread.Sleep).
import argparse
import json
import time
from pathlib import Path

from google.genai._interactions_errors import APIConnectionError, InternalServerError, RateLimitError
from pydantic import ValidationError
# tenacity: a retry library (like Polly in .NET).
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

# Reuse the same prompt and answer shape as the real app, so the exam tests the real thing.
from rag_demo import TOP_K, CitedAnswer, build_prompt, normalize
from search import client, search

QUESTIONS_FILE = Path("eval/questions.jsonl")
RESULTS_DIR = Path("eval/results")
ANSWER_MODEL = "gemini-3.5-flash-lite"
PAUSE_SECONDS = 4.5  # stay under the free tier's requests-per-minute limit


# Ask Gemini for an answer (as CitedAnswer JSON).
# @retry is a "decorator" that wraps this function, like a Polly retry policy:
# on network, rate-limit or server (e.g. 503) errors, wait 5s..60s and try again, max 5 tries.
@retry(retry=retry_if_exception_type((APIConnectionError, RateLimitError, InternalServerError)),
       stop=stop_after_attempt(5), wait=wait_exponential(min=5, max=60), reraise=True)
def generate(prompt: str):
    return client.interactions.create(
        model=ANSWER_MODEL,
        input=prompt,
        response_format={"type": "text", "mime_type": "application/json", "schema": CitedAnswer.model_json_schema()},
        timeout=60,
    )


# Run one test question and return a "row" (a dict) with all its scores.
# q is one line of questions.jsonl, e.g. {"id": 1, "question": ..., "expected_url": ...}.
# Step 1: search, and check where the expected page landed (hit + rank).
# Step 2 (skipped with --retrieval-only): get the Gemini answer and check it.
def score_one(q: dict, mode: str, retrieval_only: bool) -> dict:
    results = search(q["question"], top_k=TOP_K, mode=mode)
    chunks = [chunk for _, chunk in results]
    urls = [c["url"] for c in chunks]
    row = {"id": q["id"], "type": q["type"], "question": q["question"], "top_urls": urls}
    # Out-of-scope questions have no expected_url, so they get no hit/rank.
    if q["expected_url"]:
        row["hit"] = q["expected_url"] in urls
        # urls.index(x) = position of x (0-based), +1 to make it 1-based.
        # "A if condition else B" is Python's ternary: condition ? A : B in C#.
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

    # Did the model correctly say whether the docs contain the answer?
    # q.get("expect_found", True) = read the key, or use True if it is missing.
    expect_found = q.get("expect_found", True)
    row["found"] = answer.found_in_sources
    row["found_correct"] = answer.found_in_sources == expect_found
    # facts = share of the must_include words that appear in the answer (0.0 to 1.0).
    text = normalize(answer.answer).lower()
    words = q["must_include"]
    row["facts_found"] = [w for w in words if normalize(w).lower() in text]
    row["facts"] = len(row["facts_found"]) / len(words) if words else None
    # One True/False per citation: is the source number real AND is the quote really in it?
    verified = [
        1 <= c.source <= len(chunks) and normalize(c.quote) in normalize(chunks[c.source - 1]["text"])
        for c in answer.citations
    ]
    row["citations"] = len(verified)
    # sum() of True/False counts the Trues (True = 1, False = 0).
    row["citations_ok"] = sum(verified) / len(verified) if verified else None
    row["answer"] = answer.answer
    return row


# Average of a list, skipping None (null) values. Returns None if nothing is left.
# C#: values.Where(v => v != null).DefaultIfEmpty().Average()
def average(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


# Format 0.94 as " 94%" for printing, or "  -  " if there is no value.
def pct(value: float | None) -> str:
    return "  -  " if value is None else f"{value * 100:4.0f}%"


# The exam itself: read options, load questions, score each one, print and save a summary.
def main() -> None:
    # Define the command-line options (like System.CommandLine or a CLI options class).
    # "--retrieval-only" becomes args.retrieval_only (dashes turn into underscores).
    # action="store_true" = a flag with no value: present -> True, missing -> False.
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="vector", help="vector, chroma, hybrid or rerank")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the Gemini answers")
    parser.add_argument("--ids", help="only these question ids, for example 1,2,3")
    args = parser.parse_args()

    # Load all questions (one JSON per line). With --ids, keep only those.
    # {int(i) for i in ...} is a "set comprehension": a HashSet<int> of the wanted ids.
    questions = [json.loads(line) for line in QUESTIONS_FILE.open()]
    if args.ids:
        wanted = {int(i) for i in args.ids.split(",")}
        questions = [q for q in questions if q["id"] in wanted]

    rows = []
    for q in questions:
        row = score_one(q, args.mode, args.retrieval_only)
        rows.append(row)
        # A small dict used as a lookup table: True -> "hit ", False -> "MISS", None -> "  - ".
        hit = {True: "hit ", False: "MISS", None: "  - "}[row.get("hit")]
        # {q['id']:>2} = right-align the id in 2 characters (like {id,2} in C#).
        line = f"{q['id']:>2} {hit} rank={row.get('rank') or '-'}"
        if not args.retrieval_only:
            line += f"  found_ok={row.get('found_correct')}  facts={pct(row.get('facts'))}  cites_ok={pct(row.get('citations_ok'))}"
        print(line, " ", q["question"][:60])
        # Pause between Gemini calls so the free tier does not reject us.
        # (Search-only runs make no Gemini call, except rerank, which calls Gemini to sort.)
        if not args.retrieval_only or args.mode == "rerank":
            time.sleep(PAUSE_SECONDS)

    # The overall scores. hit@5 and MRR are only counted for questions that have an expected page.
    # MRR: 1 / rank for each question (0 if the page was not found), then the average.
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

    # Print the summary: scores as percentages, MRR with 2 decimals, token averages as whole numbers.
    print()
    for key, value in summary.items():
        shown = pct(value) if isinstance(value, float) and value <= 1 and key not in ("mrr",) else value
        if key == "mrr":
            shown = f"{value:.2f}"
        elif key.startswith("avg_"):
            shown = f"{value:.0f}"
        print(f"{key:>18}: {shown}")

    # Save everything to eval/results/<mode>.json (or <mode>-retrieval.json),
    # so different modes can be compared later.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{args.mode}{'-retrieval' if args.retrieval_only else ''}.json"
    (RESULTS_DIR / name).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(f"\nSaved eval/results/{name}")


# Run main() only when started as "python run_eval.py" (not when imported).
if __name__ == "__main__":
    main()
