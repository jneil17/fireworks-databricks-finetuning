"""Send chat requests to the fine-tuned model through Unity Gateway and print the answers.

    UC_SCHEMA=main.fireworks_ft python3 scripts/query_gateway.py [--run-tag <run_id>] ["What is 42 - 20?" ...]

--run-tag sends the same Databricks-Ai-Gateway-Request-Tags keys the app's chat sends (application, run_tag), so the
calls count in that run's usage (the app's Governance tab, docs/headless.md section 12).

If the deployment scaled to zero, the first call returns 502/503 while a replica starts (about 4 minutes).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gateway import chat, host, request_tags, service, token  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-tag", default="", help="train job run id to attribute the calls to (request tag run_tag)")
ap.add_argument("questions", nargs="*", default=["What is 42 - 20?", "What is 7 * 8?", "What is 93 + 4?"])
a = ap.parse_args()

tags = request_tags(a.run_tag)
h, t, model = host(), token(), service()
failed = False
for q in a.questions:
    status, ms, text = chat(h, t, model, q, tags=tags)
    print(f"Q: {q}\n{status} in {ms} ms: {text!r}\n", flush=True)
    failed |= status != 200
sys.exit(1 if failed else 0)
