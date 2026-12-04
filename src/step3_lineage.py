"""Step 3: write Unity Catalog lineage from the source table and snapshot to the Fireworks model.

Creates one external metadata object for the model (system type OTHER, entity type model), then two edges:
source table -> model and snapshot table -> model. Run facts (sha256, rows, versions, job) go on the edges.
https://docs.databricks.com/aws/en/data-governance/unity-catalog/external-lineage/

    python step3_lineage.py <run_tag> --schema <catalog.schema> --fw-account <id>
"""
import os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
import databricks.sdk.errors as _errs
from databricks.sdk.errors import NotFound, ResourceAlreadyExists
# The lineage API answers an existing edge with AlreadyExists (TESTED 2026-12-02 on a repaired task), not ResourceAlreadyExists.
_EXISTS = tuple({ResourceAlreadyExists, getattr(_errs, "AlreadyExists", ResourceAlreadyExists)})
from fwdbx import last_step, log_step, progress, require_account, workspace

FW_ACCOUNT = require_account()

tag = sys.argv[1]
progress("started", "recording lineage (external metadata and edges)", run_tag=tag)
snap, done = last_step(tag, "snapshot"), last_step(tag, "train_done")
model_id = done["model"].split("/")[-1]
meta_name = "fireworks_model_" + model_id.replace("-", "_")
api = workspace().api_client

# Get-or-create, so a repaired task can rerun. Declare the column the edges map into.
try:
    api.do("GET", f"/api/2.0/lineage-tracking/external-metadata/{meta_name}")
except NotFound:
    api.do("POST", "/api/2.0/lineage-tracking/external-metadata", body={
        "name": meta_name, "system_type": "OTHER", "entity_type": "model", "columns": ["messages"],
        "description": f"Fireworks fine-tuned model {model_id}, trained from {snap['snapshot']}",
        "url": f"https://app.fireworks.ai/models/{FW_ACCOUNT}/{model_id}"})

props = {"provider": "fireworks", "model": done["model"], "trainer": str(done.get("trainer", done.get("fine_tuning_job"))),
         "run_tag": tag, "sha256": snap["sha256"], "row_count": str(snap["row_count"]),
         "source_version": str(snap["source_version"]), "snapshot": snap["snapshot"],
         "snapshot_version": str(snap["snapshot_version"]), "method": "sft_lora"}
edges = []
# The source edge is implied by the CTAS lineage to the snapshot; we keep it so Catalog Explorer shows the
# governed table -> model link directly. The source and column mapping come from the snapshot step's log row, so a
# repaired task writes the same edges. Snapshots logged before column mapping used prompt and response.
mapping = snap.get("mapping") or {"prompt": "prompt", "response": "response"}
props["mapping"] = str(mapping)
pairs = [(snap["source"], (mapping["prompt"], mapping["response"]))]
if snap.get("mode") != "version":  # no-copy runs read the source itself at source_version: one edge
    pairs.append((snap["snapshot"], ("prompt", "response")))
props["pinned_by"] = snap.get("mode") or "copy"
for table, cols in pairs:
  try:
    r = api.do("POST", "/api/2.0/lineage-tracking/external-lineage", body={
        "source": {"table": {"name": table}}, "target": {"external_metadata": {"name": meta_name}},
        "columns": [{"source": c, "target": "messages"} for c in cols],
        "properties": props})
    edges.append({"from": table, "id": r.get("id")})
  except _errs.DatabricksError as e:  # AlreadyExists on a rerun (not ResourceAlreadyExists); anything else is real
    if not isinstance(e, _EXISTS) and "already exists" not in str(e).lower():
        raise
    edges.append({"from": table, "id": "already exists"})

log_step(tag, "lineage", {"external_metadata": meta_name, "edges": edges})
