"""Helpers shared by the routes: name checks, quoting, error mapping, SQL on the app's warehouse."""
import json
import re
import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError, NotFound, PermissionDenied
from databricks.sdk.service.sql import Disposition, Format, StatementState
from fastapi import HTTPException

from . import settings

PREVIEW_MAX = 100       # max preview rows

# Same rule the jobs apply to catalog, schema and table names (src/fwdbx.py _NAME_PART).
_NAME_PART = re.compile(r"^[A-Za-z0-9_-]+$")


# --------------------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------------------

def _name(value: str, what: str) -> str:
    if not value or not _NAME_PART.match(value):
        raise HTTPException(400, f"{what} must be letters, digits, _ or -; got {value!r}")
    return value


def _table(full_name: str) -> str:
    parts = (full_name or "").split(".")
    if len(parts) != 3:
        raise HTTPException(400, f"table must be catalog.schema.table; got {full_name!r}")
    for p, what in zip(parts, ("catalog", "schema", "table")):
        _name(p, what)
    return full_name


def _q(identifier: str) -> str:
    """Backtick-quote one identifier, escaping backticks. Only used on names already validated."""
    return "`" + identifier.replace("`", "``") + "`"


def _q_table(full_name: str) -> str:
    return ".".join(_q(p) for p in full_name.split("."))


def _db_error(e: Exception) -> HTTPException:
    if isinstance(e, NotFound):
        return HTTPException(404, str(e))
    if isinstance(e, PermissionDenied):
        return HTTPException(403, str(e))
    return HTTPException(502, f"{type(e).__name__}: {e}")


def training_line(prompt, response) -> str:
    """Same bytes as src/fwdbx.py training_lines() (without the trailing newline)."""
    return json.dumps({"messages": [{"role": "user", "content": prompt},
                                    {"role": "assistant", "content": response}]}, sort_keys=True)


def _run_sql(w: WorkspaceClient, statement: str, timeout_s: int = 120):
    """Run one statement on the app's warehouse as whoever `w` is. Returns (column names, rows of strings)."""
    wh = settings.warehouse_id()
    if not wh:
        raise HTTPException(500, "WAREHOUSE_ID is not set; add the SQL warehouse app resource")
    try:
        r = w.statement_execution.execute_statement(
            statement=statement, warehouse_id=wh, wait_timeout="30s",
            disposition=Disposition.INLINE, format=Format.JSON_ARRAY)
        deadline = time.time() + timeout_s
        while r.status and r.status.state in (StatementState.PENDING, StatementState.RUNNING):
            if time.time() > deadline:
                w.statement_execution.cancel_execution(r.statement_id)
                raise HTTPException(504, "query timed out (is the warehouse starting?); try again")
            time.sleep(2)
            r = w.statement_execution.get_statement(r.statement_id)
    except DatabricksError as e:
        raise _db_error(e)
    state = r.status.state if r.status else None
    if state != StatementState.SUCCEEDED:
        msg = r.status.error.message if r.status and r.status.error else str(state)
        raise HTTPException(400, f"query failed: {msg}")
    cols = [c.name for c in (r.manifest.schema.columns or [])] if r.manifest and r.manifest.schema else []
    rows = (r.result.data_array or []) if r.result else []
    return cols, rows




def columns_of(w: WorkspaceClient, table: str) -> list:
    try:
        t = w.tables.get(full_name=table)
    except DatabricksError as e:
        raise db_error(e)
    return [{"name": c.name, "type": c.type_text or (c.type_name.value if c.type_name else None),
             "nullable": c.nullable} for c in (t.columns or [])]


def training_rows_sql(snap: dict) -> str:
    """FROM-clause SQL for a run's training rows as columns prompt and response, from its ft_runs snapshot row: the
    snapshot table, or for a no-copy run (mode "version") the source at its pinned Delta version. A dropped snapshot
    (`dropped` set by the caller from a snapshot_dropped row) falls back to the source as it is now, under its filters:
    close enough for an estimate, not the exact rows."""
    if snap.get("mode") == "version" or snap.get("dropped"):
        m = snap.get("mapping") or {}
        p, r = _q(_name(str(m.get("prompt") or "prompt"), "column")), _q(_name(str(m.get("response") or "response"), "column"))
        pin = f" VERSION AS OF {int(snap['source_version'])}" if snap.get("mode") == "version" else ""
        return f"(SELECT {p} AS prompt, {r} AS response FROM {_q_table(_table(str(snap['source'])))}{pin})"
    return _q_table(_table(str(snap["snapshot"])))


# Public names for the other modules.
name_part, table_name, q, q_table, db_error, run_sql = _name, _table, _q, _q_table, _db_error, _run_sql
