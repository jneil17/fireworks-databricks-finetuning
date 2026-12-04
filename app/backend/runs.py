"""Step 4: run the bundle jobs from the app and report progress.

Who does what:
- The app service principal starts and reads the jobs (it holds CAN_MANAGE_RUN through the app resources).
- Before a run, the signed-in user's own token (OBO) must be able to read the table, so the app can't be used to
  train on data the user can't see. The jobs still run as the bundle's run-as identity.
- Progress rows come from <catalog>.<schema>.ft_runs, read as the user. Chat goes through the Unity Gateway model
  service as the user, tagged with the app name and run.

Spend guard: train, serve with confirm, and keep each need `confirm_cost: true` in the request body. The UI only
sends it after the user accepts the estimate it shows. Nothing here reads or returns the Fireworks key.
"""
import json
import re
import time
import urllib.error
import urllib.request
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from . import models, settings
from .clients import sp_client, user_client
from .common import columns_of, db_error, q, q_table, run_sql, table_name, training_rows_sql

router = APIRouter(prefix="/api")

# Prices (training per token, GPU list prices per hour), serve paths and the default model live in the model
# catalog (backend/models.py).
SERVICE_NAME = "fireworks_ft_chat"  # scripts/gateway_setup.sh default


# --------------------------------------------------------------------------------------------------------------
# Request bodies
# --------------------------------------------------------------------------------------------------------------

class Mapping(BaseModel):
    table: str
    id_col: str = ""
    prompt_col: str
    response_col: str
    base_model: str = settings.TRAINING_DEFAULTS["base_model"]


class TrainRequest(Mapping):
    # tokenizer and renderer come from the model catalog, not the request (models.train_overrides).
    epochs: int = Field(settings.TRAINING_DEFAULTS["epochs"], ge=1, le=20)
    lora_rank: int = Field(settings.TRAINING_DEFAULTS["lora_rank"], ge=1, le=256)
    learning_rate: float = Field(settings.TRAINING_DEFAULTS["learning_rate"], gt=0, lt=1)
    batch_size: int = Field(settings.TRAINING_DEFAULTS["batch_size"], ge=1, le=1024)
    max_seq_len: int = Field(settings.TRAINING_DEFAULTS["max_seq_len"], ge=128, le=262144)
    drop_snapshot: bool = False  # drop ft_snapshot_<run> after lineage and register (nothing to drop when not copied)
    confirm_cost: bool = False


class ServeRequest(BaseModel):
    run_tag: str
    confirm: bool = False   # False: plan only, nothing created
    keep: bool = False      # True: leave the deployment up (scales to zero when idle)
    confirm_cost: bool = False
    untested_ok: bool = False  # the user saw that serving this base model is untested


class RunTag(BaseModel):
    run_tag: str
    confirm: bool = False
    list_only: bool = False  # teardown lists what the run left behind and deletes nothing (free, no confirm)


class ChatRequest(BaseModel):
    run_tag: str = ""
    messages: list = Field(..., min_length=1, max_length=40)
    max_tokens: int = Field(256, ge=1, le=2048)


# --------------------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------------------

def _ft_schema() -> str:
    from .main import ft_schema  # late import: main imports this module
    s = ft_schema()
    if not s:
        raise HTTPException(500, "FT_SCHEMA is not set; start the app with `databricks bundle run fireworks_ft_app`")
    return s


def _job_id(kind: str) -> int:
    v = settings.job_ids().get(kind)
    if not v:
        raise HTTPException(500, f"{kind} job id is not set; check the app resources")
    return int(v)


def _run_tag(tag: str) -> str:
    if not tag.isdigit():
        raise HTTPException(400, f"run_tag must be a numeric job run id; got {tag!r}")
    return tag


def _user_name(w: WorkspaceClient) -> str:
    try:
        return w.current_user.me().user_name or ""
    except DatabricksError:
        return ""


def _check_mapping(w: WorkspaceClient, m: Mapping, need_available: bool = True) -> dict:
    """The user can read the table and the mapped columns exist. Returns the job parameters for the mapping."""
    table_name(m.table)
    known = {c["name"] for c in columns_of(w, m.table)}  # as the user: 403/404 if they can't see it
    for role, col in (("id", m.id_col), ("prompt", m.prompt_col), ("response", m.response_col)):
        if (col or role != "id") and col not in known:
            raise HTTPException(400, f"{role} column {col!r} is not a column of {m.table}")
    entry = models.by_id(m.base_model)
    if not entry:
        raise HTTPException(400, f"base_model {m.base_model!r} is not in the app's model catalog")
    from .catalog import availability  # late import: catalog imports this module
    ok, why = availability(w, entry) if need_available else (True, "")
    if not ok:
        raise HTTPException(400, f"{entry['name']} is unavailable: {why}")
    # Proves the user has SELECT, not just BROWSE: the jobs read as their own identity, so don't let the app widen
    # what the user can read.
    run_sql(w, f"SELECT 1 FROM {q_table(m.table)} LIMIT 0")
    return {"source_table": m.table, "id_col": m.id_col, "prompt_col": m.prompt_col,
            "response_col": m.response_col, "base_model": m.base_model}


# A second click while a job runs: Databricks would skip the new run ("limit of N maximum concurrent runs"), which
# reads as a bare failure. Read-only jobs join the run already going with the same parameters; the others say
# what is running and start nothing.
ATTACH = {"preflight": "A preflight is already running for this table; showing that one.",
          "models": "A model lookup is already running; showing that one."}
BUSY = {"train": "A training run is already going (run {id}): open it from Training runs.",
        "serve": "A serve job is already running (run {id}): wait for it to finish, then try again.",
        "teardown": "A teardown job is already running (run {id}): wait for it to finish, then try again.",
        "register": "A register job is already running (run {id}): wait for it to finish, then try again.",
        "gateway": "A Unity Gateway connect is already running (run {id}): wait for it to finish.",
        "preflight": "Too many preflights are running (run {id} is one): wait for one to finish.",
        "models": "A model lookup is already running (run {id})."}


def _params_of(r) -> dict:
    return {p.name: p.value if p.value is not None else p.default for p in (r.job_parameters or [])}


def _active_runs(kind: str) -> list:
    try:
        return list(sp_client().jobs.list_runs(job_id=_job_id(kind), active_only=True, limit=25))
    except DatabricksError:
        return []  # can't tell: let run_now decide


def _max_concurrent(kind: str) -> int:
    try:
        return int(sp_client().jobs.get(_job_id(kind)).settings.max_concurrent_runs or 1)
    except (DatabricksError, AttributeError, TypeError, ValueError):
        return 1


def _start(kind: str, params: dict) -> dict:
    params = {k: str(v) for k, v in params.items()}
    active = _active_runs(kind)
    if kind in ATTACH:
        same = next((r for r in active if all(str(_params_of(r).get(k)) == v for k, v in params.items())), None)
        if same:
            return {"run_id": same.run_id, "job": kind, "url": _run_url(kind, same.run_id), "attached": True,
                    "message": ATTACH[kind]}
    if active and len(active) >= _max_concurrent(kind):
        raise HTTPException(409, BUSY.get(kind, "This job is already running (run {id}).").format(id=active[0].run_id))
    try:
        r = sp_client().jobs.run_now(job_id=_job_id(kind), job_parameters=params)
    except DatabricksError as e:
        raise db_error(e)
    return {"run_id": r.run_id, "job": kind, "url": _run_url(kind, r.run_id)}


def _run_url(kind: str, run_id) -> str:
    return f"{sp_client().config.host.rstrip('/')}/jobs/{_job_id(kind)}/runs/{run_id}"


def _steps(w: WorkspaceClient, run_tag: str) -> list:
    """ft_runs rows for a run, as the user. Empty if the table doesn't exist yet."""
    tbl = _ft_schema() + ".ft_runs"
    try:
        _, rows = run_sql(w, f"SELECT step, CAST(at AS STRING), details FROM {q_table(tbl)} "
                             f"WHERE run_tag = '{_run_tag(run_tag)}' ORDER BY at")
    except HTTPException as e:
        if e.status_code in (400, 404) and "TABLE_OR_VIEW_NOT_FOUND" in str(e.detail):
            return []
        raise
    out = []
    for step, at, details in rows:
        try:
            details = json.loads(details)
        except (TypeError, ValueError):
            pass
        out.append({"step": step, "at": at, "details": details})
    return out


def _progress(w: WorkspaceClient, job_run: int, limit: int = 5) -> list:
    """The job's latest live progress rows (ft_progress, written by the job every ~15 s), newest first, as the user.
    Empty if the table doesn't exist yet or the user can't read it: progress is a convenience."""
    tbl = _ft_schema() + ".ft_progress"
    try:
        _, rows = run_sql(w, f"SELECT task, phase, message, pct, CAST(at AS STRING) FROM {q_table(tbl)} "
                             f"WHERE job_run = '{int(job_run)}' ORDER BY at DESC LIMIT {int(limit)}")
    except HTTPException:
        return []
    return [{"task": t, "phase": ph, "message": m, "pct": float(p) if p is not None else None, "at": at}
            for t, ph, m, p, at in rows]


def _estimate(rows: int, avg_chars: float, epochs: int, base_model: str) -> dict:
    """Cost (and a rough time) for the selected model, plus the same for every catalog model (the picker cards)."""
    # Tokens depend on the model's chat template, so each catalog model gets its own count.
    entry = models.by_id(base_model)
    per_model = {m["short"]: {**models.estimate(m, models.estimate_tokens(m, rows, avg_chars, epochs)),
                              "training_tokens": models.estimate_tokens(m, rows, avg_chars, epochs),
                              "template_tokens": m.get("template_tokens"),
                              "template_measured": m.get("template_tokens") is not None} for m in models.CATALOG}
    tokens = models.estimate_tokens(entry, rows, avg_chars, epochs)
    sel = per_model.get(entry["short"]) if entry else None
    return {"rows": rows, "training_tokens": tokens,
            "template_tokens": (entry or {}).get("template_tokens"), "usd_per_m_tokens": sel["usd_per_m_tokens"] if sel else None,
            "usd": sel["usd"] if sel else None, "minutes": sel["minutes"] if sel else None,
            "per_model": per_model,
            "note": "Estimate: about 4 characters per token of text, plus this model's chat-template tokens per row "
                    "(measured with its tokenizer). Digits and code tokenize denser, so such tables run higher; the "
                    "train step counts the rendered template exactly and the run page shows the measured cost. Training "
                    "bills per training token; prices from docs.fireworks.ai/fine-tuning/training-api/serverless "
                    "(2026-12-01)."}


# --------------------------------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------------------------------

@router.post("/estimate")
def estimate(body: TrainRequest, w: WorkspaceClient = Depends(user_client)):
    """Rows the user can see and a training cost estimate. Free (one warehouse query)."""
    _check_mapping(w, body, need_available=False)  # estimates are free; training checks availability
    p, r = q(body.prompt_col), q(body.response_col)
    _, data = run_sql(w, f"SELECT count(*), avg(length({p}) + length({r})), max(length({p}) + length({r})) "
                         f"FROM {q_table(body.table)} WHERE {p} IS NOT NULL AND {r} IS NOT NULL")
    n, avg_chars, max_chars = data[0] if data else (0, 0, 0)
    est = _estimate(int(n or 0), float(avg_chars or 0), body.epochs, body.base_model)
    est["max_tokens_per_row"] = int(float(max_chars or 0) / models.CHARS_PER_TOKEN) + (
        (models.by_id(body.base_model) or {}).get("template_tokens") or models.DEFAULT_TEMPLATE_TOKENS)
    est["rows_over_max_seq_len_likely"] = est["max_tokens_per_row"] > body.max_seq_len
    return est


@router.post("/preflight")
def preflight(body: Mapping, w: WorkspaceClient = Depends(user_client)):
    """Free: checks the key, the base model and the mapped table as the job identity."""
    return _start("preflight", _check_mapping(w, body))


@router.post("/train")
def train(body: TrainRequest, w: WorkspaceClient = Depends(user_client)):
    if not body.confirm_cost:
        raise HTTPException(400, "training bills training tokens and serverless compute: confirm the estimate first")
    params = _check_mapping(w, body)
    # Row-set check (README.md, "Running it in production"): what this user sees of the table, computed as the user; step 1 refuses to
    # train if the job's identity read different rows.
    _, fp = run_sql(w, f"SELECT count(*), CAST(coalesce(sum(CAST(xxhash64({q(body.prompt_col)}, {q(body.response_col)}) "
                       f"AS DECIMAL(38, 0))), 0) AS STRING) FROM {q_table(body.table)}")
    params.update({"expected_rows": str(fp[0][0]), "expected_fingerprint": str(fp[0][1])})
    params.update({
        # Other models need tokenizer and renderer "" (the cookbook's defaults), see README "Choosing a base model".
        **models.train_overrides(models.by_id(body.base_model)),
        "epochs": body.epochs, "lora_rank": body.lora_rank, "learning_rate": body.learning_rate,
        "batch_size": body.batch_size, "max_seq_len": body.max_seq_len,
        "drop_snapshot": "true" if body.drop_snapshot else "false", "requested_by": _user_name(w)})
    return _start("train", params)


@router.get("/runs")
def runs(limit: int = 20):
    """Recent train runs (newest first) with their state. Read as the app."""
    try:
        items = list(sp_client().jobs.list_runs(job_id=_job_id("train"), limit=min(max(limit, 1), 25)))[:limit]
    except DatabricksError as e:
        raise db_error(e)
    return {"runs": [{"run_id": r.run_id, "start_time": r.start_time, "end_time": r.end_time or None,
                      "state": r.state.life_cycle_state.value if r.state and r.state.life_cycle_state else None,
                      "result": r.state.result_state.value if r.state and r.state.result_state else None,
                      "params": {p.name: p.value if p.value is not None else p.default for p in (r.job_parameters or [])},
                      "url": _run_url("train", r.run_id)} for r in items]}


@router.get("/runs/{run_id}")
def run_status(run_id: str, w: WorkspaceClient = Depends(user_client)):
    """A job run (any of the app's jobs): state, tasks, the error of a failed task, and its ft_runs rows."""
    sp = sp_client()
    try:
        r = sp.jobs.get_run(int(_run_tag(run_id)))
    except DatabricksError as e:
        raise db_error(e)
    kind = next((k for k, v in settings.job_ids().items() if v and int(v) == r.job_id), None)
    if not kind:
        raise HTTPException(404, "not a run of this app's jobs")
    tasks = []
    # A repaired run lists every attempt of a task; only the latest counts (an old failed attempt isn't an error now).
    latest = {}
    for t in r.tasks or []:
        if t.task_key not in latest or (t.attempt_number or 0) >= (latest[t.task_key].attempt_number or 0):
            latest[t.task_key] = t
    # DAG order (a task after everything it depends on), so the list reads top to bottom as the job runs.
    order, seen = [], set()

    def visit(k, depth=0):
        if k in seen or k not in latest or depth > 50:
            return
        for d in latest[k].depends_on or []:
            visit(d.task_key, depth + 1)
        seen.add(k)
        order.append(k)
    for k in latest:
        visit(k)
    for t in (latest[k] for k in order):
        info = {"task": t.task_key, "attempt": t.attempt_number,
                "state": t.state.life_cycle_state.value if t.state and t.state.life_cycle_state else None,
                "result": t.state.result_state.value if t.state and t.state.result_state else None,
                "state_message": (t.state.state_message or None) if t.state else None,
                "depends_on": [d.task_key for d in t.depends_on or []],
                # if/else condition tasks (should_register, should_drop_snapshot): the app hides them
                "condition": t.condition_task is not None,
                "start_time": t.start_time or None, "end_time": t.end_time or None}
        if info["result"] in ("FAILED", "TIMEDOUT") or (kind == "preflight" and info["state"] == "TERMINATED"):
            try:
                out = sp.jobs.get_run_output(t.run_id)
                info["error"] = out.error
                info["log_tail"] = (out.logs or "")[-4000:]  # job stdout: the steps never print the key
            except DatabricksError:
                pass
        tasks.append(info)
    params = {p.name: p.value if p.value is not None else p.default for p in (r.job_parameters or [])}
    tag = params.get("run_tag") or str(r.run_id)
    # Preflight prints how step 1 will pin the data: "pin: copy: ..." or "pin: version: ...".
    pin = None
    for t in tasks:
        m = re.search(r"^pin: (copy|version): (.+)$", t.get("log_tail") or "", re.M)
        if m:
            pin = {"mode": m.group(1), "reason": m.group(2).strip()}
    # Skipped (another run of this job held the concurrency limit): say so plainly and point at the run that's going.
    skipped = None
    if r.state and r.state.life_cycle_state and r.state.life_cycle_state.value == "SKIPPED":
        active = [a for a in _active_runs(kind) if a.run_id != r.run_id]
        same = next((a for a in active if all(_params_of(a).get(k) == v for k, v in params.items())), None)
        other = same or (active[0] if active else None)
        what = {"preflight": "A preflight", "train": "A training run", "models": "A model lookup"}.get(kind, f"A {kind} job")
        skipped = {"active_run_id": other.run_id if other else None, "same_params": bool(same),
                   "message": (f"{what} was already running, so Databricks skipped this one"
                               + ("; showing that one." if same else
                                  f" (run {other.run_id})." if other else "; it has finished since, so start it again."))}
    return {"run_id": r.run_id, "job": kind, "run_tag": tag, "url": r.run_page_url, "start_time": r.start_time,
            "pin": pin, "skipped": skipped,
            # Live progress while the job runs (Databricks returns a serverless task's stdout only at the end).
            "progress": _progress(w, r.run_id) if not (r.state and r.state.life_cycle_state and
                                                   r.state.life_cycle_state.value in ("QUEUED", "SKIPPED")) else [],
            "end_time": r.end_time or None,
            "state": r.state.life_cycle_state.value if r.state and r.state.life_cycle_state else None,
            "result": r.state.result_state.value if r.state and r.state.result_state else None,
            "params": params, "tasks": tasks,
            "steps": _steps(w, tag) if tag.isdigit() and kind != "preflight" else []}


@router.get("/runs/{run_id}/estimate")
def run_estimate(run_id: str, w: WorkspaceClient = Depends(user_client)):
    """Training cost estimate for a recorded run, from its snapshot table (columns id, prompt, response) and the
    epochs and base model in its train_start row. Free (one warehouse query, as the user). 404 before training."""
    steps = _steps(w, _run_tag(run_id))
    snap = next((s["details"] for s in reversed(steps) if s["step"] == "snapshot"), None)
    start = next((s["details"] for s in reversed(steps) if s["step"] == "train_start"), None)
    if isinstance(snap, dict) and any(s["step"] == "snapshot_dropped" and isinstance(s["details"], dict)
                                      and s["details"].get("existed") for s in steps):
        snap = {**snap, "dropped": True}
    if not isinstance(snap, dict) or not isinstance(start, dict) or not snap.get("snapshot"):
        raise HTTPException(404, "no snapshot and train_start rows for this run yet")
    _, data = run_sql(w, f"SELECT count(*), avg(length(prompt) + length(response)) FROM {training_rows_sql(snap)} "
                         "WHERE prompt IS NOT NULL AND response IS NOT NULL")
    n, avg_chars = data[0] if data else (0, 0)
    return _estimate(int(n or 0), float(avg_chars or 0), int(start.get("epochs") or 1),
                     str(start.get("base_model") or ""))


@router.post("/serve")
def serve(body: ServeRequest, w: WorkspaceClient = Depends(user_client)):
    """Plan by default (free). confirm deploys, smoke-tests and deletes; keep leaves it up. Both bill GPU time."""
    _run_tag(body.run_tag)
    if body.confirm or body.keep:
        entry = _run_model(w, body.run_tag)
        if entry and entry["serve_path"] in ("none", "serverless_lora"):
            raise HTTPException(400, f"{entry['name']} can't be deployed from this app: {entry['serve_note']}")
        if (not entry or entry["serve_path"] == "untested") and not body.untested_ok:
            raise HTTPException(400, "serving this base model is untested: confirm that first")
    if (body.confirm or body.keep) and not body.confirm_cost:
        raise HTTPException(400, f"deploying bills GPU time while a replica runs ({models.GPU_PRICE_LABEL}): "
                                 "confirm the cost first")
    if body.keep and not body.confirm:
        raise HTTPException(400, "keep needs confirm")
    return _start("serve", {"run_tag": body.run_tag, "confirm": "--confirm" if body.confirm else "--plan-only",
                            "keep": "--keep" if body.keep else "--no-keep", "requested_by": _user_name(w)})


def _run_model(w: WorkspaceClient, run_tag: str):
    """The catalog entry of a run's base model (from its train_start row), or None if it isn't in the catalog."""
    start = next((s["details"] for s in reversed(_steps(w, run_tag)) if s["step"] == "train_start"), None)
    return models.by_id(str(start.get("base_model") or "")) if isinstance(start, dict) else None


@router.post("/teardown")
def teardown(body: RunTag):
    """Deletes the Fireworks deployments this run recorded. Free; asks for confirm because it deletes.
    list_only: deletes nothing, writes a `leftovers` row (snapshot, deployments, UC versions, MLflow run)."""
    if body.list_only:
        return _start("teardown", {"run_tag": _run_tag(body.run_tag), "list_only": "--list-only"})
    if not body.confirm:
        raise HTTPException(400, "teardown deletes this run's deployments: confirm first")
    return _start("teardown", {"run_tag": _run_tag(body.run_tag)})


@router.get("/gateway")
def gateway(run_tag: str = "", w: WorkspaceClient = Depends(user_client)):
    """Unity Gateway for this app: the model service, where it routes now and whether that deployment still exists
    (from ft_runs), and this run's kept deployment if any. Read as the user. Connecting is the `gateway` job."""
    schema = _ft_schema()
    service = f"{schema}.{SERVICE_NAME}"
    # Where the service routes now: the service itself (as the user), else the last connect recorded in ft_runs.
    current, source, configured = None, None, None
    try:
        svc = w.api_client.do("GET", f"/api/2.1/unity-catalog/model-services/{service}")
        configured = True
        current = next((d["external_model_config"]["target"]["model"] for d in svc["config"]["routing"]["destinations"]
                        if d.get("external_model_config")), None)
        source = "model service"
    except DatabricksError as e:
        if "NOT_FOUND" in str(getattr(e, "error_code", "")) or "does not exist" in str(e).lower():
            configured = False
    tbl = q_table(_ft_schema() + ".ft_runs")
    checked_at = None
    if current is None and configured is not False:
        # The app's user token can't read model services: use the last connect or check the gateway job recorded.
        try:
            _, rows = run_sql(w, f"SELECT step, details, CAST(at AS STRING) FROM {tbl} WHERE step IN ('gateway', "
                                 f"'gateway_check') ORDER BY at DESC LIMIT 1")
            if rows:
                d = json.loads(rows[0][1])
                current = d.get("target") if rows[0][0] == "gateway" else d.get("previous_target")
                configured = rows[0][0] == "gateway" or d.get("service_action") == "update target"
                source, checked_at = ("last connect" if rows[0][0] == "gateway" else "last check"), rows[0][2]
        except HTTPException:
            pass
    dep = current.split("#", 1)[1] if current and "#" in current else None
    m = re.search(r"/models/uc-loop-(\d+)#", current or "")
    dep_state = None
    if dep:
        try:
            _, rows = run_sql(w, f"SELECT count(*) FROM {tbl} WHERE (step = 'deploy_deleted' AND "
                                 f"get_json_object(details, '$.deployment') = '{_safe(dep)}') OR "
                                 f"(step = 'teardown' AND details LIKE '%{_safe(dep)}%')")
            dep_state = "deleted" if rows and int(rows[0][0]) else "up"
        except HTTPException:
            dep_state = None
    # This run's kept deployment: its latest serve row whose deployment wasn't deleted since.
    kept = None
    if run_tag:
        steps = _steps(w, run_tag)
        gone = {str(x["details"].get("deployment")) for x in steps if x["step"] == "deploy_deleted" and isinstance(x["details"], dict)}
        for x in steps:
            if x["step"] == "teardown" and isinstance(x["details"], dict):
                gone |= {str(d) for d in x["details"].get("deleted") or []}
        serves = [x["details"] for x in steps if x["step"] == "serve" and isinstance(x["details"], dict)]
        live = [d for d in serves if str(d.get("deployment")) not in gone]
        kept = live[-1].get("target") if live else None
    return {"service": service, "configured": configured, "current_target": current, "current_source": source,
            "checked_at": checked_at,
            "current_deployment": dep, "current_run_tag": m.group(1) if m else None, "deployment_state": dep_state,
            "points_here": bool(kept and current == kept), "kept_target": kept,
            "base_url": f"{(w.config.host or '').rstrip('/')}/ai-gateway/openai/v1",
            "inference_table": f"{schema}.{SERVICE_NAME}_payload",
            "grant_command": f"databricks grants update model_service {service} --json "
                             "'{\"changes\": [{\"principal\": \"<group-or-user>\", \"add\": [\"EXECUTE\"]}]}'",
            "setup_command": f'UC_SCHEMA={schema} bash scripts/gateway_setup.sh "{kept or current or "<target>"}"'}


def _safe(s: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9/_.#-]+", s or ""):
        raise HTTPException(400, "unexpected characters in a deployment name")
    return s


class GatewayConnect(BaseModel):
    run_tag: str
    confirm: bool = False        # False: plan only, changes nothing
    confirm_spend: bool = False  # the user read that EXECUTE holders can spend the Fireworks key


@router.post("/gateway/connect")
def gateway_connect(body: GatewayConnect, w: WorkspaceClient = Depends(user_client)):
    """Starts the `gateway` job: points fireworks_ft_chat at this run's kept deployment (runs as the job identity, so
    the app's service principal holds no gateway rights). Free; confirm needs confirm_spend."""
    if body.confirm and not body.confirm_spend:
        raise HTTPException(400, "connecting lets anyone with EXECUTE on the model service spend the Fireworks key: "
                                 "confirm that first")
    return _start("gateway", {"run_tag": _run_tag(body.run_tag), "confirm": "--confirm" if body.confirm else "--plan-only",
                              "requested_by": _user_name(w)})


@router.post("/chat")
def chat(body: ChatRequest, request: Request, w: WorkspaceClient = Depends(user_client)):
    """One chat completion through the Unity Gateway model service, as the user (their EXECUTE grant, the service's
    rate limit and inference table apply). Tagged with the app and run for attribution."""
    service = f"{_ft_schema()}.{SERVICE_NAME}"
    msgs = []
    for m in body.messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant") \
                or not isinstance(m.get("content"), str):
            raise HTTPException(400, "messages must be [{role: system|user|assistant, content: string}]")
        msgs.append({"role": m["role"], "content": m["content"][:20000]})
    token = request.headers.get("x-forwarded-access-token")
    if not token:
        raise HTTPException(401, "chat needs the user's token (open the app through Databricks Apps)")
    tags = json.dumps({"application": settings.env("DATABRICKS_APP_NAME", "fireworks-ft-app"),
                       **({"run_tag": _run_tag(body.run_tag)} if body.run_tag else {})})
    req = urllib.request.Request(
        f"{w.config.host.rstrip('/')}/ai-gateway/mlflow/v1/chat/completions",
        data=json.dumps({"model": service, "messages": msgs, "max_tokens": body.max_tokens,
                         "temperature": 0}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                 "User-Agent": settings.USER_AGENT, "Databricks-Ai-Gateway-Request-Tags": tags})
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=240).read())
    except urllib.error.HTTPError as e:
        hint = (" The deployment may have scaled to zero; retry in about 4 minutes."
                if e.code in (502, 503) else "")
        raise HTTPException(e.code if 400 <= e.code < 600 else 502,
                            f"gateway answered {e.code}: {e.read()[:300].decode(errors='replace')}{hint}")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"gateway call failed: {type(e).__name__}: {str(e)[:200]}")
    m = d["choices"][0]["message"]
    return {"service": service, "ms": int((time.time() - t0) * 1000),
            "content": m.get("content") or m.get("reasoning_content"), "usage": d.get("usage")}
