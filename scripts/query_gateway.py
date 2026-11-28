"""Send chat requests to the fine-tuned model through Unity Gateway and print the answers.

    UC_SCHEMA=main.fireworks_ft python3 scripts/query_gateway.py ["What is 42 - 20?" ...]

If the deployment scaled to zero, the first call returns 502/503 while a replica starts (about 4 minutes).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gateway import chat, host, service, token  # noqa: E402

h, t, model = host(), token(), service()
failed = False
for q in sys.argv[1:] or ["What is 42 - 20?", "What is 7 * 8?", "What is 93 + 4?"]:
    status, ms, text = chat(h, t, model, q)
    print(f"Q: {q}\n{status} in {ms} ms: {text!r}\n", flush=True)
    failed |= status != 200
sys.exit(1 if failed else 0)
