"""Free check of how step 1 would pin a source table, without a run: no ft_runs rows, no snapshot table, no spend.

Prints the pin mode (copy or version) and why. For a version-pinned source it reads the rows the way step 1 does,
then rebuilds the query the way step 2 does from the values step 1 would log (round-tripped through JSON, as
ft_runs stores them), and checks both reads give the same sha256.

    python pin_check.py --schema <catalog.schema> --source <table> [--id-col id] [--prompt-col prompt] ...
"""
import hashlib, json, os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import (EVAL_FRACTION, MAPPING, SOURCE_TABLE, SPLIT_COL, dataset_select, fingerprint_sql, governance,  # noqa: E402
                   pin_mode, q, snapshot_blob, spark, split_rows)

s = spark()
print(f"source {SOURCE_TABLE}: {json.dumps(governance(SOURCE_TABLE))}", flush=True)
mode, reason = pin_mode(SOURCE_TABLE)
print(f"pin mode: {mode} ({reason})", flush=True)
if mode == "version":
    v = s.sql(f"DESCRIBE HISTORY {q(SOURCE_TABLE)} LIMIT 1").first()["version"]
    step1 = s.sql(dataset_select(f"{q(SOURCE_TABLE)} VERSION AS OF {int(v)}") + " ORDER BY id").collect()
    sha1 = hashlib.sha256(snapshot_blob(*split_rows(step1))).hexdigest()
    logged = json.loads(json.dumps({"mapping": MAPPING, "split_col": SPLIT_COL or None, "eval_fraction": EVAL_FRACTION,
                                    "source": SOURCE_TABLE, "source_version": v}))
    step2 = s.sql(dataset_select(f"{q(logged['source'])} VERSION AS OF {int(logged['source_version'])}",
                                 mapping=logged["mapping"], split_col=logged.get("split_col") or "",
                                 eval_fraction=logged.get("eval_fraction") or "auto") + " ORDER BY id").collect()
    sha2 = hashlib.sha256(snapshot_blob(*split_rows(step2))).hexdigest()
    train, ev = split_rows(step1)
    print(f"version {v}: {len(step1)} rows ({len(train)} train, {len(ev)} eval); step 1 sha256 {sha1[:16]}..., "
          f"step 2 sha256 {sha2[:16]}...: {'MATCH' if sha1 == sha2 else 'MISMATCH'}", flush=True)
    if sha1 != sha2:
        raise RuntimeError("step 1 and step 2 reads differ")
# The row-set check's numbers as this job reads the source (compare with the app's, computed as the user).
fp = s.sql(fingerprint_sql(f"({dataset_select(q(SOURCE_TABLE))})")).first()
print(f"row-set check as the job identity: {fp['n']} rows, fingerprint {fp['fp']}", flush=True)
print("pin check OK", flush=True)
