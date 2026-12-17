"""Resume Bot evaluation against a live backend.

Usage:
  BASE_URL=https://resume-bot-backend-one.vercel.app \
  DOCUMENT_ID=<seeded-doc-id> python eval/run_eval.py

Scoring (Step 1 baseline, 2026-12-17):
- Answerable pass: not refused, and a citation section matches
  expected_section OR a keyword appears in the answer.
- Unanswerable pass: exact refusal "This is not in the CV."
Saves eval/results_baseline_17dec2026.json by default.
"""
import argparse
import json
import os
import statistics
import time

import httpx

REFUSAL = "This is not in the CV."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url",
                        default=os.environ.get("BASE_URL",
                                               "http://localhost:8000"))
    parser.add_argument("--document-id",
                        default=os.environ.get("DOCUMENT_ID", ""))
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--out",
                        default="eval/results_baseline_17dec2026.json")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="seconds between calls (rate limit respect)")
    args = parser.parse_args()
    if not args.document_id:
        raise SystemExit("Set DOCUMENT_ID or pass --document-id")

    questions = json.load(open(args.questions))
    results = []
    for i, item in enumerate(questions, 1):
        if i > 1:
            time.sleep(args.delay)
        try:
            # trust_env False: malformed NO_PROXY in some shells makes
            # httpx raise Invalid port before any request.
            proxy = os.getenv("https_proxy") or os.getenv("HTTPS_PROXY")
            verify = os.getenv("SSL_CERT_FILE") or True
            data = {}
            for attempt in range(4):
                with httpx.Client(proxy=proxy, trust_env=False,
                                  verify=verify, timeout=90) as client:
                    response = client.post(
                        f"{args.base_url}/ask",
                        json={"document_id": args.document_id,
                              "question": item["question"]},
                    )
                data = response.json()
                if response.status_code == 200 and data.get("answer"):
                    break
                # Rate limited or empty answer: back off and retry so
                # the baseline measures quality, not throttling.
                time.sleep(10 * (attempt + 1))
        except Exception as exc:
            data = {"answer": f"ERROR: {exc}", "citations": []}
        answer = data.get("answer", "")
        sections = [c.get("section_title", "")
                    for c in data.get("citations", [])]
        refused = answer.strip() == REFUSAL
        if item["answerable"]:
            section_ok = any(
                item.get("expected_section", "").lower() in s.lower()
                for s in sections)
            keyword_ok = any(k.lower() in answer.lower()
                             for k in item.get("keywords", []))
            passed = (not refused) and (section_ok or keyword_ok)
            reason = ("ok" if passed else
                      "refused" if refused else
                      f"no section/keyword match, sections={sections}")
        else:
            passed = refused
            reason = "ok" if passed else "did not refuse"
        results.append({
            "question": item["question"],
            "answerable": item["answerable"],
            "expected_section": item.get("expected_section"),
            "passed": passed,
            "reason": reason,
            "answer": answer,
            "sections": sections,
            "mode": data.get("mode"),
            "model_used": data.get("model_used"),
            "model_route": data.get("model_route"),
            "routing_reason": data.get("routing_reason"),
            "retrieval_loops": data.get("retrieval_loops"),
            "confidence": data.get("confidence"),
            "response_time_ms": data.get("response_time_ms"),
        })
        print(f"{i:2d}. {'PASS' if passed else 'FAIL'}  "
              f"{item['question'][:70]}", flush=True)

    answerable = [r for r in results if r["answerable"]]
    unanswerable = [r for r in results if not r["answerable"]]
    summary = {
        "total": f"{sum(r['passed'] for r in results)}/{len(results)}",
        "answerable": (f"{sum(r['passed'] for r in answerable)}/"
                       f"{len(answerable)}"),
        "refusal": (f"{sum(r['passed'] for r in unanswerable)}/"
                    f"{len(unanswerable)}"),
        "avg_response_ms": round(statistics.mean(
            [r["response_time_ms"] or 0 for r in results])),
        "base_url": args.base_url,
        "document_id": args.document_id,
    }
    print("\n=== Summary ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\n=== Failures ===")
        for r in failures:
            print(f"- {r['question']}\n  {r['reason']}\n"
                  f"  answer: {r['answer'][:200]}")
    json.dump({"summary": summary, "results": results},
              open(args.out, "w"), indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
