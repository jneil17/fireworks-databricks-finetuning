"""Step 5: delete the Fireworks deployments this run created, as recorded in ft_runs (deploy_start rows).

    python step5_teardown.py <run_tag> --schema <catalog.schema> --fw-account <id>
"""
import json, os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import RUNS_TABLE, fw, log_step, q, require_account, spark

require_account()

tag = sys.argv[1]
# Only deployments this run recorded in ft_runs (deploy_start rows), never anything matched by name.
rows = spark().sql(f"SELECT details FROM {q(RUNS_TABLE)} WHERE run_tag = :tag AND step = 'deploy_start'",
                   args={"tag": tag}).collect()
recorded = sorted({json.loads(r["details"])["deployment"] for r in rows})
deleted = []
for name in recorded:
    state = fw("GET", f"/v1/{name}").get("state") if name else None
    if state and state not in ("DELETED", "DELETING"):
        fw("DELETE", f"/v1/{name}")
        deleted.append(name)
log_step(tag, "teardown", {"recorded": recorded, "deleted": deleted})
