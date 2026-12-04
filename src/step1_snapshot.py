"""Step 1: snapshot the governed table into a pinned table, hash it, log it.

Reads through Unity Catalog, so the row filter and column mask apply to whoever runs the job. Selects only the
mapped id, prompt and response columns (renamed to id, prompt, response): other columns, such as the masked
email column in the demo table, never leave the source table.
Time travel isn't allowed on tables with row filters or masks, so such a source is copied to ft_snapshot_<run>: we
record the source version before and after the copy and abort if it moved, and the copy (no filter) is pinned by
version. A source with neither (and a working VERSION AS OF) is not copied: the run is pinned to the source's own
Delta version, and step 2 reads it again with VERSION AS OF (mode "version" in ft_runs).

    python step1_snapshot.py <run_tag> --schema <catalog.schema> [--id-col id] [--prompt-col prompt] [--response-col response]
        [--eval-fraction auto|0|0.1] [--split-col split]
"""
import hashlib, json, os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import (CATALOG_SCHEMA, EVAL_FRACTION, EXPECTED_FINGERPRINT, EXPECTED_ROWS, MAPPING, REQUESTED_BY, SOURCE_TABLE,
                   SPLIT_COL, dataset_select, fingerprint_sql, log_step, pin_mode, progress, q, snapshot_blob, spark, split_expr,
                   split_rows)

tag = sys.argv[1]
if not tag.isdigit():
    raise SystemExit(f"run_tag must be the numeric job run id, got {tag!r}")
progress("started", f"reading {SOURCE_TABLE}", run_tag=tag)
s = spark()
version = lambda t: s.sql(f"DESCRIBE HISTORY {q(t)} LIMIT 1").first()["version"]

v_before = version(SOURCE_TABLE)
mode, mode_reason = pin_mode(SOURCE_TABLE)
print(f"pin: {mode}: {mode_reason}", flush=True)
owner, direct, inherited = None, [], []
if mode == "version":
    # No copy: the rows are the source at v_before, read the same way again by step 2. Nothing to revoke or drop.
    snap, snap_version = SOURCE_TABLE, v_before
    rows = s.sql(dataset_select(f"{q(SOURCE_TABLE)} VERSION AS OF {int(v_before)}") + " ORDER BY id").collect()
else:
    snap = f"{CATALOG_SCHEMA}.ft_snapshot_{tag}"
    # Held-out eval rows stay in the snapshot with split = 'eval', so its hash covers what was evaluated.
    s.sql(f"CREATE TABLE {q(snap)} COMMENT 'Training snapshot of {SOURCE_TABLE} for run {tag}' AS "
          f"{dataset_select(q(SOURCE_TABLE))}")
    v_after = version(SOURCE_TABLE)
    if v_before != v_after:
        s.sql(f"DROP TABLE {q(snap)}")
        raise SystemExit(f"{SOURCE_TABLE} changed during the copy (v{v_before} -> v{v_after}); dropped {snap}, rerun")
    # Owner-only: the job's identity owns the new table. Revoke any grant made directly on it (a new table has
    # none), and record what it inherits from the catalog and schema: those grants reach the snapshot too, and only
    # a schema or catalog owner can change them (README, "Snapshot permissions and cleanup").
    owner = next((r["data_type"] for r in s.sql(f"DESCRIBE TABLE EXTENDED {q(snap)}").collect()
                  if r["col_name"] == "Owner"), None)
    for g in s.sql(f"SHOW GRANTS ON TABLE {q(snap)}").collect():
        d = g.asDict()
        obj = (d.get("ObjectType") or "").upper()
        entry = f"{d.get('Principal')}:{d.get('ActionType')}"
        if obj == "TABLE" and d.get("Principal") != owner:
            s.sql(f"REVOKE {d['ActionType']} ON TABLE {q(snap)} FROM `{d['Principal']}`")
            direct.append(entry)
        elif d.get("Principal") != owner:
            inherited.append(f"{entry} (from {obj.lower()})")
    if inherited:
        print(f"note: {snap} is owner-only, but these schema or catalog grants also reach it: {inherited}", flush=True)
    snap_version = version(snap)
    rows = s.table(q(snap)).orderBy("id").collect()

# Row-set check: the job's identity (a service principal in prod) may see more rows than the user who asked for the
# run. The app passes what the user sees (count and content fingerprint, computed as the user); refuse on a mismatch.
row_check = "skipped (no expected rows passed: not started from the app)"
if EXPECTED_ROWS or EXPECTED_FINGERPRINT:
    read_from = (f"({dataset_select(f'{q(SOURCE_TABLE)} VERSION AS OF {int(v_before)}')})" if mode == "version"
                 else q(snap))
    got = s.sql(fingerprint_sql(read_from)).first()
    if str(got["n"]) != str(EXPECTED_ROWS) or str(got["fp"]) != str(EXPECTED_FINGERPRINT):
        if mode == "copy":
            s.sql(f"DROP TABLE {q(snap)}")
        log_step(tag, "row_check_failed", {"source": SOURCE_TABLE, "job_rows": got["n"], "user_rows": EXPECTED_ROWS,
                                           "fingerprint_match": str(got["fp"]) == str(EXPECTED_FINGERPRINT)})
        raise SystemExit(f"the job read {got['n']} rows of {SOURCE_TABLE}, but the requesting user sees "
                         f"{EXPECTED_ROWS} (or different rows): refusing to train on rows they can't see"
                         + ("; dropped the snapshot copy" if mode == "copy" else ""))
    row_check = f"match ({got['n']} rows)"
train_rows, eval_rows = split_rows(rows)
sha = hashlib.sha256(snapshot_blob(train_rows, eval_rows)).hexdigest()
split = split_expr()

log_step(tag, "snapshot", {"source": SOURCE_TABLE, "source_version": v_before, "snapshot": snap,
                           "snapshot_version": snap_version, "mode": mode, "mode_reason": mode_reason,
                           "row_count": len(rows), "sha256": sha,
                           "columns": ["id", "prompt", "response"] + (["split"] if split else []), "mapping": MAPPING,
                           "eval_fraction": EVAL_FRACTION, "split_col": SPLIT_COL or None,
                           "train_rows": len(train_rows), "eval_rows": len(eval_rows),
                           "requested_by": REQUESTED_BY or None, "owner": owner, "revoked_direct_grants": direct,
                           "inherited_grants": inherited, "row_check": row_check})
