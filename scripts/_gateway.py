"""Shared helpers for the scripts in this folder: workspace host, token, one gateway call.

Auth: the Databricks CLI's OAuth login (`databricks auth login --profile <name>`), with the profile from
DATABRICKS_CONFIG_PROFILE. Tokens are fetched fresh and never printed. If both DATABRICKS_HOST and
DATABRICKS_TOKEN are set (for example a service principal's OAuth token in CI), those are used instead.

Callers only ever hold a Databricks token. The Fireworks key stays inside the provider service.
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request


def _cli(*args):
    try:
        out = subprocess.run(["databricks", *args, "-o", "json"], capture_output=True, text=True, check=True)
    except FileNotFoundError:
        sys.exit("databricks CLI not found: install it (https://docs.databricks.com/dev-tools/cli/install.html)")
    except subprocess.CalledProcessError as e:
        sys.exit(f"`databricks {' '.join(args)}` failed: {e.stderr.strip()[:300]}\n"
                 "Run `databricks auth login` or set DATABRICKS_HOST and DATABRICKS_TOKEN.")
    return json.loads(out.stdout)


def host():
    h = os.environ.get("DATABRICKS_HOST") or _cli("auth", "describe")["details"]["host"]
    h = h.rstrip("/")
    return h if h.startswith("http") else "https://" + h


def token():
    return os.environ.get("DATABRICKS_TOKEN") or _cli("auth", "token")["access_token"]


def service():
    s = os.environ.get("GATEWAY_SERVICE", "")
    if s:
        return s
    schema = os.environ.get("UC_SCHEMA", "")
    if not schema:
        sys.exit("set UC_SCHEMA (catalog.schema) or GATEWAY_SERVICE (catalog.schema.service)")
    return f"{schema}.{os.environ.get('SERVICE_NAME', 'fireworks_ft_chat')}"


def request_tags(run_tag="", application="fireworks-ft-cli"):
    """The Databricks-Ai-Gateway-Request-Tags value, with the same keys the app sends (app/backend/runs.py chat):
    application, and run_tag when given, so the inference table attributes the call to a training run."""
    if run_tag and not str(run_tag).isdigit():
        sys.exit(f"--run-tag must be the numeric train job run id, got {run_tag!r}")
    return json.dumps({"application": application, **({"run_tag": str(run_tag)} if run_tag else {})})


def chat(host, token, model, content, max_tokens=40, route="mlflow", timeout=180, tags=None):
    """One chat completion through the gateway. Returns (status, milliseconds, answer or error text).
    tags: a request_tags() value, sent as Databricks-Ai-Gateway-Request-Tags."""
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0}
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    if tags:
        headers["Databricks-Ai-Gateway-Request-Tags"] = tags
    req = urllib.request.Request(f"{host}/ai-gateway/{route}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=headers)
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        m = d["choices"][0]["message"]
        # Some Fireworks models answer in reasoning_content rather than content.
        return 200, int((time.time() - t0) * 1000), m.get("content") or m.get("reasoning_content")
    except urllib.error.HTTPError as e:
        return e.code, int((time.time() - t0) * 1000), e.read()[:400].decode(errors="replace")
    except Exception as e:  # network errors, timeouts
        return "ERR", int((time.time() - t0) * 1000), str(e)[:200]
