"""Step 0: can this compute reach Fireworks, does the key work, and can this principal read the source? Free, read-only.

    python step0_preflight.py --schema <catalog.schema> --fw-account <id>
"""
import os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import BASE_MODEL, FW_SECRET_KEY, FW_SECRET_SCOPE, SOURCE_TABLE, fireworks_key, fw, q, require_account, spark

FW_ACCOUNT = require_account()

_k = fireworks_key()  # report only its shape, never the value
print(f"secret {FW_SECRET_SCOPE}/{FW_SECRET_KEY}: found, looks like a Fireworks key: {_k.startswith('fw_')}")
del _k

acct = fw("GET", f"/v1/accounts/{FW_ACCOUNT}")
print("fireworks account:", acct.get("name"), "state:", acct.get("state"))
base = fw("GET", "/v1/" + BASE_MODEL)
print("base model:", base.get("name"), "state:", base.get("state"), "context:", base.get("contextLength"))
n = spark().sql(f"SELECT count(*) AS n FROM {q(SOURCE_TABLE)}").first()["n"]
print(f"source {SOURCE_TABLE}: {n} rows visible to this principal (row filter applied)")
print("preflight OK")
