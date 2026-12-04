"""Governance tab: everything the loop built for one run, its usage through Unity Gateway, the audit log, and the
free actions on it (re-run lineage, re-register, make champion). Reads run as the user (OBO), so their grants apply.
"""
import json

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .clients import sp_client, user_client
from .common import db_error, q_table, run_sql
from .runs import SERVICE_NAME, _ft_schema, _run_tag, _start, _steps, _user_name, gateway

router = APIRouter(prefix="/api")


def _rows(w, sql):
    try:
        return run_sql(w, sql)[1]
    except HTTPException as e:
        if e.status_code in (400, 403, 404):
            return None  # table missing or no grant: the tab says so
        raise


@router.get("/runs/{run_tag}/records")
def records(run_tag: str, w: WorkspaceClient = Depends(user_client)):
    tag = _run_tag(run_tag)
    schema = _ft_schema()
    steps = _steps(w, tag)
    last = {}
    for s in steps:
        last[s["step"]] = s
    det = lambda k: (last.get(k) or {}).get("details") if isinstance((last.get(k) or {}).get("details"), dict) else {}
    snap, start, done, lin, reg = det("snapshot"), det("train_start"), det("train_done"), det("lineage"), det("registered")

    # Champion: the newest alias move for this UC model across all runs (register moves it; Make champion too).
    champion = None
    uc_model = reg.get("uc_model")
    if uc_model:
        rows = _rows(w, f"SELECT step, details FROM {q_table(schema + '.ft_runs')} WHERE step IN ('registered', "
                        f"'champion_moved') AND get_json_object(details, '$.uc_model') = '{uc_model}' ORDER BY at DESC LIMIT 1")
        if rows:
            d = json.loads(rows[0][1])
            champion = d.get("version")

    expected_edges = 1 if snap.get("mode") == "version" else 2
    edges = lin.get("edges") if isinstance(lin.get("edges"), list) else None
    gaps = []
    if not last.get("snapshot"):
        gaps.append("no snapshot row: this run never pinned its data")
    if last.get("train_done") and not last.get("lineage"):
        gaps.append("lineage missing: re-run lineage")
    elif edges is not None and len(edges) < expected_edges:
        gaps.append(f"lineage has {len(edges)} of {expected_edges} edges: re-run lineage")
    if last.get("train_done") and not last.get("registered"):
        gaps.append("not registered in Unity Catalog: re-register")
    dropped = det("snapshot_dropped")

    gw = gateway(run_tag=tag, w=w)

    usage, recent = None, None
    payload = f"{schema}.{SERVICE_NAME}_payload"
    rows = _rows(w, f"SELECT count(*), CAST(max(event_time) AS STRING), count(DISTINCT requester), "
                    f"percentile_approx(latency_ms, 0.5), count_if(status_code >= 400) FROM {q_table(payload)} "
                    f"WHERE request_tags['run_tag'] = '{tag}'")
    if rows is not None:
        n, lastc, callers, p50, errs = rows[0] if rows else (0, None, 0, None, 0)
        usage = {"calls": int(n or 0), "last_call": lastc, "callers": int(callers or 0),
                 "p50_ms": int(float(p50)) if p50 is not None else None, "errors": int(errs or 0)}
        rr = _rows(w, f"SELECT requester, CAST(event_time AS STRING), status_code, latency_ms, "
                      f"substr(get_json_object(request, '$.messages[0].content'), 1, 120) FROM {q_table(payload)} "
                      f"WHERE request_tags['run_tag'] = '{tag}' ORDER BY event_time DESC LIMIT 10") or []
        recent = [{"requester": a, "at": b, "status": int(c) if c is not None else None,
                   "latency_ms": int(d) if d is not None else None, "prompt": e} for a, b, c, d, e in rr]

    progress = _rows(w, f"SELECT task, phase, message, CAST(at AS STRING), job_run FROM {q_table(schema + '.ft_progress')} "
                        f"WHERE run_tag = '{tag}' ORDER BY at DESC LIMIT 50")
    return {
        "run_tag": tag, "schema": schema, "gaps": gaps,
        "source": {"table": snap.get("source"), "version": snap.get("source_version"), "mode": snap.get("mode") or "copy",
                   "requested_by": snap.get("requested_by")},
        "snapshot": {"table": None if snap.get("mode") == "version" else snap.get("snapshot"),
                     "version": snap.get("snapshot_version"), "sha256": snap.get("sha256"), "rows": snap.get("row_count"),
                     "dropped": bool(dropped.get("existed")) if dropped else False},
        "train": {"run_tag": tag, "done": bool(last.get("train_done")), "base_model": start.get("base_model"),
                  "requested_by": start.get("requested_by") or snap.get("requested_by")},
        "fireworks_model": {"name": done.get("model"), "state": done.get("state")},
        "lineage": {"recorded": bool(last.get("lineage")), "object": lin.get("external_metadata"),
                    "edges": len(edges) if edges is not None else None, "expected_edges": expected_edges},
        "uc_model": {"name": uc_model, "version": reg.get("version"), "champion": champion,
                     "is_champion": champion is not None and champion == reg.get("version"),
                     "mlflow_run_url": reg.get("mlflow_run_url"), "model_url": reg.get("model_url"),
                     "experiment_id": reg.get("experiment_id"), "mlflow_run_id": reg.get("mlflow_run_id")},
        "gateway": gw, "inference_table": payload,
        "usage": usage, "recent_calls": recent,
        "audit": [{"step": s["step"], "at": s["at"],
                   "by": (s["details"].get("requested_by") if isinstance(s["details"], dict) else None)} for s in steps],
        "progress": [{"task": a, "phase": b, "message": c, "at": d, "job_run": e} for a, b, c, d, e in (progress or [])],
    }


class RecordAction(BaseModel):
    run_tag: str
    action: str           # lineage | register | champion
    version: int | None = None
    confirm: bool = False


@router.post("/runs/records/action")
def record_action(body: RecordAction, w: WorkspaceClient = Depends(user_client)):
    """Free actions from the Governance tab, each behind a confirm in the UI."""
    tag = _run_tag(body.run_tag)
    if not body.confirm:
        raise HTTPException(400, "confirm first")
    who = _user_name(w)
    if body.action == "lineage":
        # Re-run only the lineage task of the original train job run (job repair); free.
        try:
            sp = sp_client()
            # A run that was repaired before needs the latest repair id (TESTED: InvalidParameterValue without it).
            hist = sp.jobs.get_run(int(tag), include_history=True).repair_history or []
            latest = next((h.id for h in reversed(hist) if h.id and str(getattr(h.type, "value", h.type)) == "REPAIR"), None)
            sp.jobs.repair_run(run_id=int(tag), rerun_tasks=["lineage"], latest_repair_id=latest)  # a waiter; don't wait
        except DatabricksError as e:
            raise db_error(e)
        return {"run_id": int(tag), "job": "train",
                "message": "Lineage task re-running on the train job run (a few minutes); Refresh to see the result."}
    if body.action == "register":
        return _start("register", {"run_tag": tag, "new_version": "--new-version",
                                   "reason": f"re-registered from the app by {who}"})
    if body.action == "champion":
        if not body.version:
            raise HTTPException(400, "which version?")
        return _start("champion", {"run_tag": tag, "version": str(body.version), "requested_by": who})
    raise HTTPException(400, f"unknown action {body.action!r}")
