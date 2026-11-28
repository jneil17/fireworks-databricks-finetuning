"""Step 1: snapshot the governed table into a pinned table, hash it, log it.

Reads through Unity Catalog, so the row filter and column mask apply to whoever runs the job. Selects only
id, prompt, response: the masked email column never leaves the source table.
Time travel isn't allowed on tables with row filters or masks, so we record the source version before and
after the copy and abort if it moved. The snapshot table has no filter, so it can be pinned by version.

    python step1_snapshot.py <run_tag> --schema <catalog.schema>
"""
import hashlib, json, os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import CATALOG_SCHEMA, SOURCE_TABLE, log_step, q, spark, training_lines

tag = sys.argv[1]
if not tag.isdigit():
    raise SystemExit(f"run_tag must be the numeric job run id, got {tag!r}")
s = spark()
version = lambda t: s.sql(f"DESCRIBE HISTORY {q(t)} LIMIT 1").first()["version"]

v_before = version(SOURCE_TABLE)
snap = f"{CATALOG_SCHEMA}.ft_snapshot_{tag}"
s.sql(f"CREATE TABLE {q(snap)} COMMENT 'Training snapshot of {SOURCE_TABLE} for run {tag}' "
      f"AS SELECT id, prompt, response FROM {q(SOURCE_TABLE)}")
v_after = version(SOURCE_TABLE)
if v_before != v_after:
    s.sql(f"DROP TABLE {q(snap)}")
    raise SystemExit(f"{SOURCE_TABLE} changed during the copy (v{v_before} -> v{v_after}); dropped {snap}, rerun")

rows = s.table(q(snap)).orderBy("id").collect()
sha = hashlib.sha256("".join(training_lines(rows)).encode()).hexdigest()

log_step(tag, "snapshot", {"source": SOURCE_TABLE, "source_version": v_before, "snapshot": snap,
                           "snapshot_version": version(snap), "row_count": len(rows), "sha256": sha,
                           "columns": ["id", "prompt", "response"]})
