"""Model picker and run comparison.

- GET  /api/models          the catalog (backend/models.py) merged with what the `models` job found in the Fireworks
                            models API (<schema>.fw_models, read as the user and cached). Starts the free lookup job
                            when nothing has been looked up yet.
- POST /api/models/lookup   look the catalog up again (free: read-only Fireworks GETs from a serverless job).
- GET  /api/compare         2 to 4 training runs side by side, from ft_runs and the job runs.

The app never calls Fireworks itself: it holds no key. Only the jobs read the Unity Catalog secret.
"""
import calendar
import json
import re
import threading
import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError
from fastapi import APIRouter, Depends, HTTPException, Query

from . import models
from .clients import sp_client, user_client
from .common import db_error, q_table, run_sql, table_name, training_rows_sql
from .runs import _ft_schema, _job_id, _run_tag, _start, _steps

router = APIRouter(prefix="/api")

CACHE_SECONDS = 120
STALE_SECONDS = 7 * 24 * 3600  # look up again when the newest lookup is older than this
# Don't start the lookup on page load again within this long of the last one ending: a lookup that fails (no key
# secret, no network) would otherwise be relaunched on every load. "Look up again" (POST) ignores it.
LOOKUP_COOLDOWN_SECONDS = 30 * 60
LAST_RUN_CACHE_SECONDS = 30
_cache: dict = {}
_lock = threading.Lock()


# --------------------------------------------------------------------------------------------------------------
# Model lookup
# --------------------------------------------------------------------------------------------------------------

def _lookup_rows(w: WorkspaceClient, fresh: bool = False):
    """{model id: row} from fw_models, or None if the table doesn't exist yet. Cached for CACHE_SECONDS."""
    tbl = _ft_schema() + ".fw_models"
    with _lock:
        hit = _cache.get(tbl)
        if hit and not fresh and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]
    try:
        _, data = run_sql(w, f"SELECT model, display_name, state, CAST(context_length AS BIGINT), error, "
                             f"CAST(checked_at AS STRING) FROM {q_table(tbl)}")
    except HTTPException as e:
        if e.status_code in (400, 404) and "TABLE_OR_VIEW_NOT_FOUND" in str(e.detail):
            data = None
        else:
            raise
    rows = None if data is None else {
        r[0]: {"display_name": r[1], "state": r[2], "context_length": int(r[3]) if r[3] else None, "error": r[4],
               "checked_at": r[5]} for r in data}
    if rows is not None:  # never cache "not looked up yet": the lookup job may finish any moment
        with _lock:
            _cache[tbl] = (time.time(), rows)
    return rows


def _active_lookup():
    try:
        runs = list(sp_client().jobs.list_runs(job_id=_job_id("models"), active_only=True, limit=1))
    except DatabricksError as e:
        raise db_error(e)
    return runs[0].run_id if runs else None


def _start_lookup() -> dict:
    with _lock:
        _cache.clear()
        _last_runs.clear()
    return _start("models", {"models": ",".join(m["candidate"] for m in models.CATALOG)})


_last_runs: dict = {}


def last_finished_run(kind: str):
    """The newest finished run of one of the app's jobs: run_id, url, result, ended (epoch seconds), error (the
    failed task's error, the job's own words) and log (the task's stdout tail, preflight only). None if it never
    ran. Read as the app; cached LAST_RUN_CACHE_SECONDS. The jobs never print the key, so neither field holds it."""
    with _lock:
        hit = _last_runs.get(kind)
        if hit and time.time() - hit[0] < LAST_RUN_CACHE_SECONDS:
            return hit[1]
    sp = sp_client()
    try:
        runs = list(sp.jobs.list_runs(job_id=_job_id(kind), completed_only=True, expand_tasks=True, limit=1))
    except (DatabricksError, HTTPException):  # HTTPException: the job id isn't configured
        return None  # can't tell: callers treat it as unknown
    out = None
    if runs:
        r = runs[0]
        result = r.state.result_state.value if r.state and r.state.result_state else None
        out = {"run_id": r.run_id, "url": r.run_page_url, "result": result, "ended": (r.end_time or 0) / 1000,
               "error": None, "log": None}
        task = next((t for t in reversed(r.tasks or []) if t.run_id), None)
        if task and (result != "SUCCESS" or kind == "preflight"):
            try:
                o = sp.jobs.get_run_output(task.run_id)
                out["error"] = (o.error or "")[:1500] or None
                out["log"] = (o.logs or "")[-4000:] if kind == "preflight" else None
            except DatabricksError:
                pass
        if result != "SUCCESS" and not out["error"]:
            out["error"] = (r.state.state_message if r.state else None) or f"the job ended {result or 'without a result'}"
    with _lock:
        _last_runs[kind] = (time.time(), out)
    return out


def availability(w: WorkspaceClient, entry: dict, rows=None):
    """(available, reason). Available only if the lookup found the id READY; never guessed."""
    rows = _lookup_rows(w) if rows is None else rows
    if rows is None:
        return False, "not looked up in the Fireworks models API yet"
    r = rows.get(models.model_id(entry))
    if not r:
        return False, "not looked up in the Fireworks models API yet"
    if r["error"]:
        code = re.search(r"-> (\d{3})", r["error"])
        if code and code.group(1) == "404":
            return False, "not found in the Fireworks models API (404): your account may need access to it"
        # The job writes known problems (no key, key rejected, rate limited, no network) in plain words with the fix.
        return False, (f"lookup failed: {r['error'][:160]}" if code else r["error"][:300])
    if r["state"] != "READY":
        return False, f"state {r['state']}, not READY"
    return True, ""


@router.get("/models")
def list_models(w: WorkspaceClient = Depends(user_client)):
    active = _active_lookup()
    rows = _lookup_rows(w, fresh=bool(active))
    newest = max((r["checked_at"] or "" for r in (rows or {}).values()), default="")
    missing = rows is None or any(models.model_id(m) not in rows for m in models.CATALOG)
    stale = bool(newest) and time.time() - _parse_at(newest) > STALE_SECONDS
    started = None
    last = None if active else last_finished_run("models")
    if (missing or stale) and not active:
        # A lookup that just ended (failed, or wrote nothing) isn't relaunched on every page load.
        if not (last and time.time() - last["ended"] < LOOKUP_COOLDOWN_SECONDS):
            started = _start_lookup()["run_id"]  # free; at most one at a time (max_concurrent_runs: 1)
            active = started
            last = None
    failed = ({"run_id": last["run_id"], "url": last["url"], "error": last["error"], "ended": last["ended"]}
              if last and last["result"] != "SUCCESS" else None)
    out = []
    for m in models.CATALOG:
        ok, why = availability(w, m, rows)
        r = (rows or {}).get(models.model_id(m)) or {}
        out.append({"short": m["short"], "name": m["name"], "id": models.model_id(m), "usd_per_m": m["usd_per_m"],
                    "serve_path": m["serve_path"], "serve_note": m["serve_note"],
                    "needs_access": bool(m.get("needs_access")), "serve_usd_30min": models.serve_cost_30min(m),
                    "tested_minutes": m.get("tested_minutes"), "available": ok, "unavailable_reason": why,
                    "context_length": r.get("context_length"), "state": r.get("state"),
                    "checked_at": r.get("checked_at"), "default": m["short"] == models.DEFAULT_SHORT})
    return {"models": out, "lookup": {"running_run_id": active, "started_now": bool(started), "checked_at": newest or None,
                                      "last_failed": failed},
            "price_source": "https://docs.fireworks.ai/fine-tuning/training-api/serverless (pulled 2026-12-01)",
            "gpu_hour_usd": models.GPU_HOUR_USD, "gpu_prices": models.GPU_LIST_USD_PER_HOUR,
            "gpu_price_label": models.GPU_PRICE_LABEL}


@router.post("/models/lookup")
def lookup_models():
    """Free: starts the models job, which GETs each catalog id from the Fireworks models API."""
    active = _active_lookup()
    return {"run_id": active, "already_running": True} if active else _start_lookup()


def _parse_at(at: str) -> float:
    try:
        return calendar.timegm(time.strptime(at[:19], "%Y-%m-%d %H:%M:%S"))  # ft tables store UTC
    except ValueError:
        return 0.0


# --------------------------------------------------------------------------------------------------------------
# Compare runs
# --------------------------------------------------------------------------------------------------------------

_METRICS = re.compile(r'\{"type": "metrics"[^\n]*\}')


def _loss_from_logs(task_run_id: int):
    """Final ce_loss from the train task's stdout (the cookbook prints one metrics line per step). For runs from
    before train_done recorded it. Read as the app (CAN_MANAGE_RUN)."""
    try:
        logs = sp_client().jobs.get_run_output(task_run_id).logs or ""
    except DatabricksError:
        return None, None
    losses = []
    for m in _METRICS.finditer(logs):
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        if "ce_loss" in d:
            losses.append(float(d["ce_loss"]))
    return (losses[0], losses[-1]) if losses else (None, None)


def _last(steps: list, name: str) -> dict:
    row = next((s for s in reversed(steps) if s["step"] == name), None)
    return row["details"] if row and isinstance(row["details"], dict) else {}


def _serve_outcome(steps: list) -> dict:
    """The latest serve result: the serve_outcome row, or (older runs) derived from the serve rows."""
    names = [s["step"] for s in steps]

    def real(s):  # a deploy attempt, not a free plan: a later plan must not hide an earlier deploy
        return s["step"] in ("serve", "serve_failed") or (
            s["step"] == "serve_outcome" and isinstance(s["details"], dict)
            and s["details"].get("outcome") in ("served", "failed"))
    last = next((s for s in reversed(steps) if real(s)), None) or \
        next((s for s in reversed(steps) if s["step"] in ("serve_outcome", "serve_plan")), None)
    if not last:
        return {"outcome": "not_served"}
    d = last["details"] if isinstance(last["details"], dict) else {}
    if last["step"] == "serve_outcome":
        return d
    if last["step"] == "serve":
        return {"outcome": "served", "ready_seconds": d.get("ready_seconds"), "mode": d.get("mode"),
                "shape": d.get("shape"), "deleted": "deploy_deleted" in names or "teardown" in names}
    if last["step"] == "serve_failed":
        return {"outcome": "failed", "error": d.get("error"), "deleted": "deploy_deleted" in names}
    return {"outcome": "planned" if d.get("shape") else "no_shape", "mode": d.get("mode"), "shape": d.get("shape"),
            "shape_details": d.get("shape_details")}


def _optional_rows(w: WorkspaceClient, sql: str) -> list:
    """Rows of a query on a table that may not exist yet (runs from before it was added): [] then."""
    try:
        return run_sql(w, sql)[1]
    except HTTPException as e:
        if e.status_code in (400, 404) and "TABLE_OR_VIEW_NOT_FOUND" in str(e.detail):
            return []
        raise


def _training(w: WorkspaceClient, run_tag: str, steps: list) -> dict:
    """Loss curves (ft_metrics), checkpoints (ft_checkpoints) and the MLflow / Unity Catalog links (registered row)."""
    schema = _ft_schema()
    curve: dict = {}
    for st, name, value in _optional_rows(w, f"SELECT step, name, value FROM {q_table(schema + '.ft_metrics')} "
                                             f"WHERE run_tag = '{run_tag}' ORDER BY step"):
        curve.setdefault(name, []).append([int(st), float(value)])
    cols = ["checkpoint", "step", "epoch", "train_loss", "checkpoint_eval_loss", "eval_loss", "promoted", "session",
            "created_at", "pick_reason"]
    ckpts = [dict(zip(cols, r)) for r in _optional_rows(
        w, f"SELECT {', '.join(cols)} FROM {q_table(schema + '.ft_checkpoints')} WHERE run_tag = '{run_tag}' ORDER BY step")]
    for c in ckpts:
        for k in ("step", "epoch"):
            c[k] = int(c[k]) if c[k] is not None else None
        for k in ("train_loss", "checkpoint_eval_loss", "eval_loss"):
            c[k] = float(c[k]) if c[k] is not None else None
        c["promoted"] = c["promoted"] in (True, "true")
    return {"curve": curve, "checkpoints": ckpts, "registered": _with_current_alias(w, _last(steps, "registered"))}


def _with_current_alias(w: WorkspaceClient, reg: dict):
    """The registered row with `alias` set only while this version still holds it. Every register step moves
    `champion` to its new version, so the holder is the version in the newest registered row for the same UC model
    (a move made by hand in Catalog Explorer isn't seen here)."""
    if not reg:
        return None
    reg = dict(reg)
    try:
        model = table_name(str(reg.get("uc_model") or ""))
    except HTTPException:
        return reg
    rows = _optional_rows(w, f"SELECT get_json_object(details, '$.version') FROM {q_table(_ft_schema() + '.ft_runs')} "
                             f"WHERE step = 'registered' AND get_json_object(details, '$.uc_model') = '{model}' "
                             "ORDER BY at DESC LIMIT 1")
    current = int(rows[0][0]) if rows and rows[0][0] is not None else None
    if current is not None and current != int(reg.get("version") or 0):
        reg["alias"], reg["champion_version"] = None, current
    return reg


@router.get("/runs/{run_id}/training")
def run_training(run_id: str, w: WorkspaceClient = Depends(user_client)):
    """Curves, checkpoints and MLflow / UC links for one training run. Read as the user; free."""
    tag = _run_tag(run_id)
    return _training(w, tag, _steps(w, tag))


def _one(w: WorkspaceClient, run_tag: str) -> dict:
    sp = sp_client()
    try:
        r = sp.jobs.get_run(int(run_tag))
    except DatabricksError as e:
        raise db_error(e)
    if r.job_id != _job_id("train"):
        raise HTTPException(400, f"run {run_tag} is not a run of the train job")
    steps = _steps(w, run_tag)
    snap, start, done = _last(steps, "snapshot"), _last(steps, "train_start"), _last(steps, "train_done")
    if snap and _last(steps, "snapshot_dropped").get("existed"):
        snap = {**snap, "dropped": True}
    base = str(start.get("base_model") or "")
    if not base:
        base = next((p.value or p.default for p in (r.job_parameters or []) if p.name == "base_model"), "") or ""
    entry = models.by_id(base)
    task = next((t for t in reversed(r.tasks or []) if t.task_key == "train"), None)
    train_seconds = done.get("train_seconds")
    if train_seconds is None and task and task.start_time and task.end_time:
        train_seconds = int((task.end_time - task.start_time) / 1000)

    training = _training(w, run_tag, steps)
    first_loss, final_loss, loss_source = done.get("first_loss"), done.get("final_loss"), "ft_runs"
    if final_loss is None and task and task.run_id and done:
        first_loss, final_loss = _loss_from_logs(task.run_id)
        loss_source = "job log" if final_loss is not None else None

    est = None
    if snap.get("snapshot") and start:
        try:
            _, data = run_sql(w, f"SELECT count(*), avg(length(prompt) + length(response)) FROM "
                                 f"{training_rows_sql(snap)} WHERE prompt IS NOT NULL AND response IS NOT NULL")
            n, avg_chars = data[0] if data else (0, 0)
            tokens = models.estimate_tokens(entry, int(n or 0), float(avg_chars or 0), int(start.get("epochs") or 1))
            est = {"training_tokens": tokens, "usd": round(tokens / 1e6 * entry["usd_per_m"], 2) if entry else None}
        except HTTPException:
            est = None  # snapshot dropped (README "Clean up"); the rest still compares
    measured = start.get("train_tokens")
    serve = _serve_outcome(steps)
    answers = _last(steps, "serve").get("answers") or {}
    return {
        "run_id": run_tag, "base_model": base, "model_name": entry["name"] if entry else None,
        "output_model": done.get("model") or start.get("output_model"), "model_state": done.get("state"),
        "state": r.state.life_cycle_state.value if r.state and r.state.life_cycle_state else None,
        "result": r.state.result_state.value if r.state and r.state.result_state else None,
        "start_time": r.start_time, "source": snap.get("source"), "rows": snap.get("row_count"),
        "epochs": start.get("epochs"), "lora_rank": start.get("lora_rank"), "train_seconds": train_seconds,
        "estimate": est,
        "measured": ({"training_tokens": measured, "usd": round(measured / 1e6 * entry["usd_per_m"], 2) if entry else None}
                     if measured else None),
        "first_loss": first_loss, "final_loss": final_loss, "loss_source": loss_source,
        "serve_path": entry["serve_path"] if entry else "untested",
        "serve_note": entry["serve_note"] if entry else "Not in the app's model catalog.",
        "serve": serve, "answers": answers,
        "final_eval_loss": done.get("final_eval_loss") if done.get("final_eval_loss") is not None
        else (training["curve"].get("eval/loss") or [[None, None]])[-1][1],
        "curve": {k: v for k, v in training["curve"].items() if k in ("train/loss", "eval/loss")},
        "registered": training["registered"], "promoted_checkpoint": next(
            (c for c in training["checkpoints"] if c["promoted"]), None),
    }


@router.get("/compare")
def compare(runs: str = Query(..., description="2 to 4 train run ids, comma-separated"),
            w: WorkspaceClient = Depends(user_client)):
    tags = list(dict.fromkeys(_run_tag(t.strip()) for t in runs.split(",") if t.strip()))
    if not 1 <= len(tags) <= 4:
        raise HTTPException(400, "pick 1 to 4 runs (2 or more to compare)")
    return {"runs": [_one(w, t) for t in tags]}
