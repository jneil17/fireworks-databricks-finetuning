"""Step 5: delete the Fireworks deployments this run created, as recorded in ft_runs (deploy_start rows).

--list-only deletes nothing: it prints what this run left behind (its snapshot table, the deployments it
recorded and their state, its Unity Catalog model versions and its MLflow run) and logs a `leftovers` row.
Clean-up of anything but deployments stays manual (README, "Clean up"), with the user's OK.

    python step5_teardown.py <run_tag> --schema <catalog.schema> --fw-account <id> [--list-only]
"""
import json, os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import RUNS_TABLE, fw, last_step, log_step, progress, q, require_account, spark, workspace

require_account()

list_only = "--list-only" in sys.argv
tag = next(x for x in sys.argv[1:] if not x.startswith("--"))
if not tag.isdigit():
    raise SystemExit(f"run_tag must be the numeric job run id, got {tag!r}")
progress("started", "listing what this run left behind" if list_only else "deleting this run's deployments", run_tag=tag)


def details(step):
    return [json.loads(r["details"]) for r in spark().sql(
        f"SELECT details FROM {q(RUNS_TABLE)} WHERE run_tag = :tag AND step = :step ORDER BY at",
        args={"tag": tag, "step": step}).collect()]


# Only deployments this run recorded in ft_runs (deploy_start rows), never anything matched by name.
recorded = sorted({d["deployment"] for d in details("deploy_start") if d.get("deployment")})


def deployment_state(name):
    try:
        return fw("GET", f"/v1/{name}").get("state") or "UNKNOWN"
    except Exception as e:  # a deleted deployment can 404
        return "NOT FOUND" if "404" in str(e) else f"error: {str(e)[:120]}"


def leftovers():
    """What still exists from this run. Read-only."""
    out = {}
    try:
        snap = last_step(tag, "snapshot")
        if snap.get("mode") == "version":  # no copy: nothing of this run's to clean up; the source is the user's
            out["snapshot_table"] = {"name": None, "mode": "version", "source": snap["source"],
                                     "source_version": snap["source_version"], "sha256": snap["sha256"]}
        else:
            out["snapshot_table"] = {"name": snap["snapshot"], "mode": "copy",
                                     "exists": spark().catalog.tableExists(snap["snapshot"]),
                                     "sha256": snap["sha256"], "version": snap["snapshot_version"]}
    except Exception as e:
        out["snapshot_table"] = {"error": str(e)[:200]}
    out["deployments"] = {name: deployment_state(name) for name in recorded}
    w = workspace()
    versions, runs = [], []
    for reg in details("registered"):
        v = {"uc_model": reg.get("uc_model"), "version": reg.get("version"), "url": reg.get("model_url")}
        try:
            mv = w.model_versions.get(reg["uc_model"], int(reg["version"]), include_aliases=True)
            v["exists"], v["aliases"] = True, [a.alias_name for a in (mv.aliases or [])]
        except Exception as e:
            v["exists"] = False if "NOT_FOUND" in str(e) or "does not exist" in str(e) else f"error: {str(e)[:120]}"
        versions.append(v)
        rid = reg.get("mlflow_run_id")
        if rid and rid not in {r["run_id"] for r in runs}:
            try:
                st = w.experiments.get_run(rid).run.info.lifecycle_stage
            except Exception as e:
                st = f"error: {str(e)[:120]}"
            runs.append({"run_id": rid, "lifecycle_stage": st, "url": reg.get("mlflow_run_url")})
    out["uc_model_versions"], out["mlflow_runs"] = versions, runs
    return out


# No SystemExit(0) here: serverless runs this file in IPython, where any SystemExit fails the task.
if list_only:
    left = leftovers()
    print(json.dumps(left, indent=2, default=str), flush=True)
    log_step(tag, "leftovers", left)
else:
    deleted = []
    for name in recorded:
        state = fw("GET", f"/v1/{name}").get("state") if name else None
        if state and state not in ("DELETED", "DELETING"):
            fw("DELETE", f"/v1/{name}?ignoreChecks=true")  # it served requests in the last hour; ours to delete
            deleted.append(name)
    log_step(tag, "teardown", {"recorded": recorded, "deleted": deleted})
