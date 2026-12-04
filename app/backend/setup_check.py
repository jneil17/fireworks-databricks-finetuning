"""GET /api/setup: is the loop set up to reach Fireworks? Free; reads what the jobs already recorded.

Three checks, each ok (True), broken (False) or not known yet (None), with a one-line fix:

- account: the Fireworks account id (bundle variable fw_account) is set, and preflight didn't report it unknown
- key:     the Unity Catalog secret with the Fireworks key is readable and Fireworks accepts the key
- reach:   serverless compute can reach api.fireworks.ai and isn't rate limited

The app holds no Fireworks key and never calls Fireworks, so the evidence is the models lookup (fw_models rows and
its last job run) and the last preflight run. For each check the newest evidence wins.
"""
import re
import threading
import time

from databricks.sdk import WorkspaceClient
from fastapi import APIRouter, Depends, HTTPException

from . import settings
from .catalog import _lookup_rows, _parse_at, last_finished_run
from .clients import user_client

router = APIRouter(prefix="/api")

CACHE_SECONDS = 60
_cache: dict = {}
_lock = threading.Lock()

# What a job wrote (src/fwdbx.py messages) -> (check, problem kind). First match wins.
_PATTERNS = [
    (re.compile(r"API key not found in|can't read the Unity Catalog secret"), "key", "missing"),
    (re.compile(r"Fireworks rejected the API key in \S+ for account"), "account", "rejected"),  # 403 on the account
    (re.compile(r"Fireworks rejected the API key|-> 40[13]\b"), "key", "rejected"),
    (re.compile(r"Fireworks account id '.*' not found"), "account", "not_found"),
    (re.compile(r"set the Fireworks account id"), "account", "not_set"),
    (re.compile(r"rate limited|-> 429\b"), "reach", "rate_limited"),
    (re.compile(r"can't reach api\.fireworks\.ai"), "reach", "unreachable"),
]


def _classify(text: str) -> dict:
    """{check: (False, the job's own line)} for every known problem found in a job's error or log."""
    found = {}
    for line in (text or "").splitlines():
        line = line.strip().lstrip("- ").strip()
        for rx, check, _kind in _PATTERNS:
            if rx.search(line):
                found.setdefault(check, (False, line[:300]))
                break
    return found


def _observations(w: WorkspaceClient) -> list:
    """[(when, {check: (ok, detail)})] from the models lookup and the last preflight."""
    obs = []
    rows = None
    try:
        rows = _lookup_rows(w)
    except HTTPException:
        pass  # the user can't read fw_models: other evidence still counts
    if rows:
        when = max((_parse_at(r["checked_at"] or "") for r in rows.values()), default=0.0)
        if any(not r["error"] for r in rows.values()):
            obs.append((when, {"key": (True, ""), "reach": (True, "")}))
        else:
            seen = {}
            for r in rows.values():
                for k, v in _classify(r["error"] or "").items():
                    seen.setdefault(k, v)
            if seen:
                obs.append((when, seen))
    last = last_finished_run("models")
    if last and last["result"] != "SUCCESS":
        found = _classify(last["error"] or "")
        if found:
            obs.append((last["ended"], found))
    pre = last_finished_run("preflight")
    if pre:
        text = "\n".join(filter(None, [pre["error"], pre["log"]]))
        found = _classify(text)
        if "readable, looks like a Fireworks key" in text and "key" not in found:
            found["key"] = (True, "")
        if re.search(r"^fireworks account:", text, re.M):
            found.setdefault("account", (True, ""))
            found.setdefault("key", (True, ""))
            found.setdefault("reach", (True, ""))
        if found:
            obs.append((pre["ended"], found))
    return obs


FIX = {
    "account": "Set the bundle variable fw_account to your Fireworks account id (Fireworks console, Settings), "
               "then run databricks bundle deploy again.",
    "key": "Run scripts/store_fireworks_key.sh {schema} in a terminal: it stores the key in Unity Catalog with the "
           "input hidden. Then click Look up again.",
    "reach": "Allow api.fireworks.ai in the workspace's serverless network policy. If Fireworks rate limited the "
             "call, wait a minute and click Look up again.",
}
LABEL = {"account": "Fireworks account id", "key": "Fireworks API key", "reach": "Fireworks API reachable"}


@router.get("/setup")
def setup(w: WorkspaceClient = Depends(user_client)):
    from .main import fw_account, ft_schema  # late import: main imports this module
    with _lock:
        hit = _cache.get("setup")
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]
    schema = ft_schema()
    state = {k: (None, "") for k in LABEL}
    if schema:
        for _, found in sorted(_observations(w), key=lambda o: o[0]):  # oldest first: newer evidence overwrites
            state.update(found)
    account = fw_account()
    if not account:
        state["account"] = (False, "fw_account is not set for this app's jobs.")
    jobs = settings.job_ids()
    out = {
        "ok": all(v[0] is not False for v in state.values()) and all(jobs.values()),
        "jobs_configured": all(jobs.values()),
        "checks": [{"id": k, "label": LABEL[k], "ok": state[k][0], "detail": state[k][1],
                    "fix": FIX[k].format(schema=schema or "<catalog>.<schema>")} for k in LABEL],
    }
    with _lock:
        _cache["setup"] = (time.time(), out)
    return out
