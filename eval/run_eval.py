"""Evaluation skeleton.

Usage:
  python eval/run_eval.py --base-url http://localhost:8000 \
      --document-id <id> --questions eval/questions.sample.json

Expand the question file to 50 questions before any frontend switch:
30 answerable, 10 unanswerable, 10 tricky. Measures retrieval hit rate
at top 5 (by expected section in citations), refusal accuracy on
unanswerable questions, citation presence and average response time.
"""
import argparse
import json
import statistics

import httpx

REFUSAL = "This is not in the CV."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--questions", default="eval/questions.sample.json")
    args = parser.parse_args()

    questions = json.load(open(args.questions))
    hits = refusals = refusal_total = cited = 0
    times = []
    for item in questions:
        response = httpx.post(
            f"{args.base_url}/ask",
            json={"document_id": args.document_id,
                  "question": item["question"]},
            timeout=60,
        )
        data = response.json()
        times.append(data.get("response_time_ms", 0))
        if item["answerable"]:
            sections = [c["section_title"] for c in data.get("citations", [])]
            if item.get("expected_section") in sections:
                hits += 1
            if data.get("citations"):
                cited += 1
        else:
            refusal_total += 1
            if data.get("answer") == REFUSAL:
                refusals += 1
    answerable = sum(1 for q in questions if q["answerable"])
    print(f"questions: {len(questions)}")
    print(f"retrieval section hit: {hits}/{answerable}")
    print(f"cited answers: {cited}/{answerable}")
    print(f"refusal accuracy: {refusals}/{refusal_total}")
    print(f"avg response ms: {round(statistics.mean(times)) if times else 0}")


if __name__ == "__main__":
    main()
