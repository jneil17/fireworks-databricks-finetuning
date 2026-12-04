"""FastAPI app: Unity Catalog browsing and previews as the user, job orchestration as the app (step 4).

Run locally:   LOCAL_DEV=1 uvicorn backend.main:app --reload    (from app/, after `npm run build`)
In Databricks: see app.yaml.
"""
import functools
import itertools
import logging
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import settings
from .clients import has_user_token, sp_client, user_client
from .common import (PREVIEW_MAX, _NAME_PART, _db_error, _name, _q, _q_table, _run_sql, _table, columns_of,
                     training_line)

log = logging.getLogger("fireworks_ft_app")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Fireworks fine-tuning on Unity Catalog", version=settings.APP_VERSION)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
LIST_CAP = 500          # max catalogs / schemas / tables returned to the UI

@functools.lru_cache(maxsize=1)
def _from_jobs() -> dict:
    """Fallback when FT_SCHEMA / FW_ACCOUNT are not in the env: read them from the preflight job's parameters,
    which the bundle set from the same variables. Read as the app service principal (CAN_MANAGE_RUN)."""
    job_id = settings.job_ids().get("preflight")
    found = {}
    if not job_id:
        return found
    try:
        s = sp_client().jobs.get(int(job_id)).settings
    except Exception as e:  # noqa: BLE001 - best effort; config shows what's missing
        log.warning("could not read preflight job settings: %s", type(e).__name__)
        return found
    for p in s.parameters or []:
        if p.name in ("schema", "fw_account") and p.default:
            found[p.name] = p.default
    for t in s.tasks or []:
        args = list((t.spark_python_task.parameters if t.spark_python_task else None) or [])
        for flag, key in (("--schema", "schema"), ("--fw-account", "fw_account")):
            if flag in args and args.index(flag) + 1 < len(args) and "{{" not in args[args.index(flag) + 1]:
                found.setdefault(key, args[args.index(flag) + 1])
    return found


def ft_schema() -> str:
    return settings.env("FT_SCHEMA") or _from_jobs().get("schema", "")


def fw_account() -> str:
    return settings.env("FW_ACCOUNT") or _from_jobs().get("fw_account", "")


# --------------------------------------------------------------------------------------------------------------
# Health, config, identity
# --------------------------------------------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "version": settings.APP_VERSION}


@app.get("/api/config")
def config(request: Request):
    """Non-secret settings only. No tokens, no keys."""
    jobs = settings.job_ids()
    return {
        "version": settings.APP_VERSION,
        "user_agent": settings.USER_AGENT,
        "ft_schema": ft_schema(),
        "fw_account": fw_account(),
        "warehouse_id": settings.warehouse_id(),
        "jobs": jobs,
        "jobs_configured": all(jobs.values()),
        "user_token_present": has_user_token(request),
        "local_dev": settings.local_dev(),
        "training_defaults": settings.TRAINING_DEFAULTS,
        # For deep links to Databricks pages (Catalog Explorer, MLflow, jobs, Unity Gateway): built in the browser.
        **_workspace(),
    }


@functools.lru_cache(maxsize=1)
def _workspace() -> dict:
    from .clients import sp_client
    try:
        w = sp_client()
        host = (w.config.host or "").rstrip("/")
        try:
            wid = str(w.get_workspace_id())
        except Exception:  # noqa: BLE001  (older SDKs, or no permission: links work without ?o=)
            wid = ""
        return {"workspace_host": host, "workspace_id": wid}
    except Exception:  # noqa: BLE001
        return {"workspace_host": "", "workspace_id": ""}


@app.get("/api/me")
def me(w: WorkspaceClient = Depends(user_client)):
    try:
        u = w.current_user.me()
    except DatabricksError as e:
        raise _db_error(e)
    return {"user_name": u.user_name, "display_name": u.display_name}


# --------------------------------------------------------------------------------------------------------------
# Unity Catalog browsing, as the user
# --------------------------------------------------------------------------------------------------------------

@app.get("/api/catalogs")
def catalogs(w: WorkspaceClient = Depends(user_client)):
    try:
        items = [c.name for c in itertools.islice(w.catalogs.list(), LIST_CAP) if c.name]
    except DatabricksError as e:
        raise _db_error(e)
    return {"catalogs": sorted(items)}


@app.get("/api/schemas")
def schemas(catalog: str = Query(...), w: WorkspaceClient = Depends(user_client)):
    _name(catalog, "catalog")
    try:
        items = [s.name for s in itertools.islice(w.schemas.list(catalog_name=catalog), LIST_CAP) if s.name]
    except DatabricksError as e:
        raise _db_error(e)
    return {"schemas": sorted(i for i in items if i != "information_schema")}


@app.get("/api/tables")
def tables(catalog: str = Query(...), schema: str = Query(...), w: WorkspaceClient = Depends(user_client)):
    _name(catalog, "catalog")
    _name(schema, "schema")
    try:
        items = [{"name": t.name, "full_name": t.full_name,
                  "table_type": t.table_type.value if t.table_type else None,
                  "supported": bool(t.name and _NAME_PART.match(t.name))}
                 for t in itertools.islice(w.tables.list(catalog_name=catalog, schema_name=schema), LIST_CAP)]
    except DatabricksError as e:
        raise _db_error(e)
    return {"tables": sorted(items, key=lambda t: t["name"] or "")}


@app.get("/api/columns")
def columns(table: str = Query(...), w: WorkspaceClient = Depends(user_client)):
    _table(table)
    return {"table": table, "columns": columns_of(w, table)}


@app.get("/api/preview")
def preview(table: str = Query(...), prompt_col: str = Query(...), response_col: str = Query(...),
            id_col: str = Query(""), limit: int = Query(20, ge=1, le=PREVIEW_MAX),
            w: WorkspaceClient = Depends(user_client)):
    """Rows as the user sees them (their grants, row filters and masks apply) and the JSONL lines that the train
    step would build from them. Column names are checked against the table's real columns, then backtick-quoted."""
    _table(table)
    known = {c["name"] for c in columns_of(w, table)}
    picked = {"prompt": prompt_col, "response": response_col}
    if id_col:
        picked["id"] = id_col
    for role, col in picked.items():
        if col not in known:
            raise HTTPException(400, f"{role} column {col!r} is not a column of {table}")
    if prompt_col == response_col:
        raise HTTPException(400, "prompt and response must be different columns")

    id_expr = f"{_q(id_col)}" if id_col else "CAST(NULL AS BIGINT)"
    sql = (f"SELECT {id_expr} AS id, {_q(prompt_col)} AS prompt, {_q(response_col)} AS response "
           f"FROM {_q_table(table)} LIMIT {int(limit)}")
    _, data = _run_sql(w, sql)

    rows, lines, skipped = [], [], 0
    for i, (rid, prompt, response) in enumerate(data):
        rid = rid if id_col else str(i + 1)
        rows.append({"id": rid, "prompt": prompt, "response": response})
        if prompt is None or response is None:
            skipped += 1
            continue
        lines.append(training_line(prompt, response))
    return {
        "table": table,
        "mapping": {"id": id_col or None, "prompt": prompt_col, "response": response_col},
        "id_generated": not id_col,
        "rows": rows,
        "jsonl": lines,
        "null_rows": skipped,
        "note": "Preview runs as you, so your row filters and column masks apply. Training runs as the jobs' "
                "identity and reads the table through its own grants.",
    }


# Step 4: jobs, progress, serve, chat, teardown (backend/runs.py).
from .runs import router as runs_router  # noqa: E402
from .catalog import router as catalog_router  # noqa: E402
from .records import router as records_router  # noqa: E402
from .setup_check import router as setup_router  # noqa: E402

app.include_router(runs_router)
app.include_router(catalog_router)
app.include_router(records_router)
app.include_router(setup_router)


@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
def api_not_found(path: str):
    raise HTTPException(404, f"no API route /api/{path}")


# --------------------------------------------------------------------------------------------------------------
# Frontend: the React build (npm run build -> app/static). Mounted last so /api routes win.
# --------------------------------------------------------------------------------------------------------------

if STATIC_DIR.is_dir():
    class _Static(StaticFiles):
        """index.html must never be cached (a browser kept an old one after a redeploy and loaded the old bundle,
        TESTED 2026-12-02: no Cache-Control, so browsers cached it heuristically). Hashed assets can be cached forever."""
        async def get_response(self, path, scope):
            resp = await super().get_response(path, scope)
            if path.startswith("assets/"):
                resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
            else:
                resp.headers["Cache-Control"] = "no-cache, must-revalidate"
            return resp

    app.mount("/", _Static(directory=STATIC_DIR, html=True), name="static")
else:
    @app.get("/")
    def no_frontend():
        return JSONResponse(status_code=503, content={"detail": "frontend not built: run `npm install && npm run build` in app/"})
