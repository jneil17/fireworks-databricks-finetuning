"""Step 7 (optional): drop this run's snapshot table once lineage and registration are written.

Runs only when the train job's drop_snapshot parameter is "true" (default "false"). ft_runs keeps the snapshot's
name, Delta version, row count and sha256 (the snapshot row), so the run stays auditable: the hash says exactly what
was trained on, and the lineage edges and the MLflow dataset input still name the table. What is lost is the copy
itself: the serve smoke test then reads prompts from the source table, and a later register rerun skips the
dataset input. Free: one DROP TABLE.

    python step7_drop_snapshot.py <run_tag> --schema <catalog.schema>
"""
import os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import CATALOG_SCHEMA, last_step, log_step, progress, q, spark  # noqa: E402

tag = sys.argv[1]
if not tag.isdigit():
    raise SystemExit(f"run_tag must be the numeric job run id, got {tag!r}")
progress("started", "dropping the snapshot copy", run_tag=tag)
snap = last_step(tag, "snapshot")
table = snap["snapshot"]
if snap.get("mode") == "version":  # no copy was made; never drop the source
    print(f"run {tag} was pinned to {table} version {snap['source_version']} without a copy: nothing to drop",
          flush=True)
    log_step(tag, "snapshot_dropped", {"snapshot": None, "mode": "version", "existed": False})
    table = None
# Only the table this run created and logged, and only one named like a snapshot in this schema.
if table is not None:
    if table != f"{CATALOG_SCHEMA}.ft_snapshot_{tag}":
        raise SystemExit(f"refusing to drop {table}: not this run's snapshot table")
    s = spark()
    existed = s.catalog.tableExists(table)
    if existed:
        s.sql(f"DROP TABLE {q(table)}")
    log_step(tag, "snapshot_dropped", {"snapshot": table, "existed": existed,
                                       "snapshot_version": snap["snapshot_version"], "sha256": snap["sha256"],
                                       "row_count": snap["row_count"]})
    print(f"dropped {table}" if existed else f"{table} was already gone", flush=True)
