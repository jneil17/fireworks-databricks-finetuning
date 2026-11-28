"""Step 3: write Unity Catalog lineage from the source table and snapshot to the Fireworks model.

Creates one external metadata object for the model (system type OTHER, entity type model), then two edges:
source table -> model and snapshot table -> model. Run facts (sha256, rows, versions, job) go on the edges.
https://docs.databricks.com/aws/en/data-governance/unity-catalog/external-lineage/

    python step3_lineage.py <run_tag> --schema <catalog.schema> --fw-account <id>
"""
import os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, ResourceAlreadyExists
from fwdbx import SOURCE_TABLE, last_step, log_step, require_account

FW_ACCOUNT = require_account()

tag = sys.argv[1]
snap, done = last_step(tag, "snapshot"), last_step(tag, "train_done")
model_id = done["model"].split("/")[-1]
meta_name = "fireworks_model_" + model_id.replace("-", "_")
api = WorkspaceClient().api_client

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
# governed table -> model link directly.
for table in (SOURCE_TABLE, snap["snapshot"]):
  try:
    r = api.do("POST", "/api/2.0/lineage-tracking/external-lineage", body={
        "source": {"table": {"name": table}}, "target": {"external_metadata": {"name": meta_name}},
        "columns": [{"source": "prompt", "target": "messages"}, {"source": "response", "target": "messages"}],
        "properties": props})
    edges.append({"from": table, "id": r.get("id")})
  except ResourceAlreadyExists:
    edges.append({"from": table, "id": "already exists"})

log_step(tag, "lineage", {"external_metadata": meta_name, "edges": edges})
