"""Steady test traffic through Unity Gateway: N requests per minute for M minutes, random arithmetic.

Useful for filling the gateway's metrics and inference table. Every request bills at Fireworks, and keeps the
deployment's replica up (GPU time) for the whole run.

    UC_SCHEMA=main.fireworks_ft python3 scripts/gateway_load.py [--per-minute 10] [--minutes 20]
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gateway import chat, host, service, token  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--per-minute", type=int, default=10)
ap.add_argument("--minutes", type=int, default=20)
a = ap.parse_args()
h, model = host(), service()

ok = err = 0
start = time.time()
for minute in range(a.minutes):
    tok = token()  # refresh each minute; OAuth tokens last about an hour
    for i in range(a.per_minute):
        x, y, op = random.randint(1, 99), random.randint(1, 99), random.choice("+-*")
        q = f"What is {x} {op} {y}?"
        status, ms, text = chat(h, tok, model, q, max_tokens=30, route="openai", timeout=120)
        ok, err = (ok + 1, err) if status == 200 else (ok, err + 1)
        print(f"{time.strftime('%H:%M:%S')} {status} {ms} ms {q} -> {str(text)[:120]!r}", flush=True)
        # spread requests evenly across the minute
        time.sleep(max(0, start + minute * 60 + (i + 1) * 60 / a.per_minute - time.time()))
print(f"done: {ok} ok, {err} errors in {int(time.time() - start)} s", flush=True)
