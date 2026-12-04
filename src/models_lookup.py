"""Look up base models in the Fireworks models API and record what exists. Free: read-only GETs, no training.

The app shows a model picker but holds no Fireworks key, so this job (which reads the key from the Unity Catalog
secret like the other steps) resolves each candidate id and writes one row per model to <catalog>.<schema>.fw_models.
A model that isn't found is recorded with its error, and the app shows it as unavailable.

When nothing can be looked up (the key secret is missing, Fireworks rejects the key, or api.fireworks.ai is
unreachable), every model gets a row saying why and how to fix it, and the job then fails, so both the app and the
job run show the reason.

    python models_lookup.py --schema <catalog.schema> --fw-account <id> --models muse-glimmer-30b,qwen3p6-35b-a3b
"""
import argparse, json, os, re, sys, urllib.error
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import (CATALOG_SCHEMA, FireworksError, explain_fw_error, fireworks_key, fw, key_missing_message, progress,
                   q, spark, unreachable_message)

# The lookup reads public base models (accounts/fireworks/...), so it doesn't need fw_account: the app's Setup card
# reports a missing account id on its own, and model availability still shows.
ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True, help="comma-separated ids under accounts/fireworks/models/")
a = ap.parse_args()

ids = [m.strip() for m in a.models.split(",") if m.strip()]
if not ids or not all(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,99}", m) for m in ids):
    raise SystemExit(f"--models must be comma-separated model ids (lowercase letters, digits, -); got {a.models!r}")

rows = []
progress("started", f"looking up {len(ids)} models", 0)
# A problem that stops every lookup (no key, key rejected, no network): recorded on every row, then the job fails.
blocker = None
try:
    fireworks_key()
except SystemExit:
    blocker = key_missing_message()
for i, mid in enumerate(ids):
    progress("lookup", f"model {i + 1} of {len(ids)}: {mid}", 100 * i / len(ids))
    name = f"accounts/fireworks/models/{mid}"
    if blocker:
        rows.append((name, None, None, None, None, blocker[:300], None))
        print(f"{name}: {blocker}", flush=True)
        continue
    try:
        m = fw("GET", f"/v1/{name}")
        ctx = m.get("contextLength")
        rows.append((name, m.get("displayName"), m.get("state"), int(ctx) if ctx else None, m.get("kind"), None,
                     json.dumps({k: m.get(k) for k in ("baseModelDetails", "tunable", "supportsLora", "huggingFaceUrl")
                                 if m.get(k) is not None}, sort_keys=True)))
    except FireworksError as e:  # status and error body (never the key)
        if e.status in (401, 403, 429):  # the same answer for every model: stop asking
            blocker = explain_fw_error(e, "the models lookup")
        rows.append((name, None, None, None, None, (blocker or str(e))[:300], None))
    except (urllib.error.URLError, OSError) as e:  # DNS, egress policy, timeout
        blocker = unreachable_message(e)
        rows.append((name, None, None, None, None, blocker[:300], None))
    print(f"{name}: {rows[-1][2] or rows[-1][5]} context={rows[-1][3]}", flush=True)

table = f"{CATALOG_SCHEMA}.fw_models"
progress("writing", f"writing {len(rows)} rows to fw_models", 95)
spark().sql(f"""CREATE TABLE IF NOT EXISTS {q(table)} (
    model STRING, display_name STRING, state STRING, context_length BIGINT, kind STRING, error STRING,
    details STRING, checked_at TIMESTAMP)
    COMMENT 'Fireworks base models looked up by the fine-tuning loop (models job); one row per model, latest lookup'""")
df = spark().createDataFrame(rows, "model string, display_name string, state string, context_length bigint, "
                                   "kind string, error string, details string") \
    .selectExpr("*", "current_timestamp() AS checked_at")
df.createOrReplaceTempView("fw_models_new")
spark().sql(f"""MERGE INTO {q(table)} t USING fw_models_new s ON t.model = s.model
                WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *""")
found = sum(1 for r in rows if not r[5])
if blocker and not found:
    progress("failed", blocker, 100)
    raise SystemExit(f"models lookup FAILED: {blocker}. Each model's row in {table} records this reason.")
progress("done", f"{found} of {len(rows)} models found", 100)
print(f"models lookup: {found} of {len(rows)} found; written to {table}")
