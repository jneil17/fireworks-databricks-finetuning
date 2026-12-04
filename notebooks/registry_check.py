# Databricks notebook source
# DBTITLE 1,Registry check
# MAGIC %md
# MAGIC # Registry check for one fine-tuning run
# MAGIC
# MAGIC Read-only view of what `src/step6_register.py` recorded for one `run_tag`: the MLflow run (params, tags, the
# MAGIC `train/loss`, `eval/loss` and `checkpoint_eval/loss` curves), its `checkpoints.json` table artifact, the Unity Catalog
# MAGIC model version logged on that run (tags and aliases), and the tables Unity Catalog lineage shows upstream of it.
# MAGIC
# MAGIC It only reads: it does not train, serve, register, start jobs, call the model or the gateway, or create the experiment.
# MAGIC Set the widgets, then run all.

# COMMAND ----------

# DBTITLE 1,Widgets
dbutils.widgets.text("run_tag", "", "run_tag (train job run id)")
dbutils.widgets.text("catalog", "", "catalog")
dbutils.widgets.text("schema", "", "schema")
dbutils.widgets.text("uc_model", "fireworks_ft_model", "UC model (in the schema)")
dbutils.widgets.text("experiment", "/Shared/fireworks-finetuning", "MLflow experiment")

# COMMAND ----------

# DBTITLE 1,Find the MLflow run for the run_tag
import json, re

import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient

tag = dbutils.widgets.get("run_tag").strip()
catalog, schema, uc_model = (dbutils.widgets.get(k).strip() for k in ("catalog", "schema", "uc_model"))
experiment = dbutils.widgets.get("experiment").strip()
if not tag.isdigit():
    raise ValueError(f"run_tag must be the numeric job run id, got {tag!r}")
for k, v in (("catalog", catalog), ("schema", schema), ("uc_model", uc_model)):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", v):
        raise ValueError(f"set the {k} widget (letters, digits, _ or -); got {v!r}")
UC_MODEL = f"{catalog}.{schema}.{uc_model}"

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
w = WorkspaceClient()
host = w.config.host.rstrip("/")

# get_experiment_by_name, not set_experiment: set_experiment would create a missing experiment.
exp = client.get_experiment_by_name(experiment)
if exp is None:
    raise ValueError(f"MLflow experiment {experiment} not found")
runs = client.search_runs([exp.experiment_id], filter_string=f"tags.run_tag = '{tag}'",
                          order_by=["attributes.start_time DESC"])
if not runs:
    raise ValueError(f"no MLflow run with tag run_tag = {tag} in {experiment}; has the register step run?")
if len(runs) > 1:
    print(f"WARNING: {len(runs)} runs carry run_tag {tag} (step6 expects one); showing the newest")
run = runs[0]
RUN_ID = run.info.run_id
print(f"run {run.info.run_name} ({RUN_ID}), status {run.info.status}")
print(f"{host}/ml/experiments/{exp.experiment_id}/runs/{RUN_ID}")

# COMMAND ----------

# DBTITLE 1,Params, tags and summary metrics
display(pd.DataFrame(sorted(run.data.params.items()), columns=["param", "value"]))
display(pd.DataFrame(sorted((k, v) for k, v in run.data.tags.items() if not k.startswith("mlflow.")),
                     columns=["tag", "value"]))
# Latest value of every metric on the run (final_loss, final_eval_loss, train_seconds and the curves).
display(pd.DataFrame(sorted(run.data.metrics.items()), columns=["metric", "latest_value"]))

# COMMAND ----------

# DBTITLE 1,Metric history: train/loss, eval/loss, checkpoint_eval/loss
CURVES = ["train/loss", "eval/loss", "checkpoint_eval/loss"]
hist = pd.DataFrame([{"metric": k, "step": m.step, "value": m.value}
                     for k in CURVES for m in client.get_metric_history(RUN_ID, k)],
                    columns=["metric", "step", "value"])
# points > distinct_steps means a step was logged more than once.
display(pd.DataFrame([{"metric": k, "points": int((hist.metric == k).sum()),
                       "distinct_steps": hist[hist.metric == k].step.nunique(),
                       "first_step": hist[hist.metric == k].step.min(), "last_step": hist[hist.metric == k].step.max(),
                       "last_value": hist[hist.metric == k].sort_values("step").value.iloc[-1]
                       if (hist.metric == k).any() else None} for k in CURVES]))
if not hist.empty:
    display(hist.pivot_table(index="step", columns="metric", values="value").reset_index())
else:
    print("no curve points on this run (ft_metrics was empty when it was registered; see --from-log)")

# COMMAND ----------

# DBTITLE 1,checkpoints.json table artifact
artifacts = [f.path for f in client.list_artifacts(RUN_ID)]
print("artifacts:", artifacts)
if "checkpoints.json" in artifacts:
    # The client call takes the run's experiment (mlflow.load_table would look in the notebook's own experiment).
    # It downloads the artifact to a temp dir; nothing is written to MLflow.
    ckpts = client.load_table(exp.experiment_id, "checkpoints.json", run_ids=[RUN_ID])
    print(f"{len(ckpts)} rows, {ckpts.checkpoint.nunique()} distinct checkpoints, promoted: "
          f"{sorted(set(ckpts.loc[ckpts['promoted'] == True, 'checkpoint']))}")  # noqa: E712
    if ckpts.duplicated("checkpoint").any():
        # Older step6 versions called log_table on every rerun, and log_table appends to an existing table artifact.
        print("WARNING: checkpoints repeat in the artifact (a register rerun appended them)")
    display(ckpts)
else:
    ckpts = None
    print("no checkpoints.json on this run (ft_checkpoints had no rows for it)")

# COMMAND ----------

# DBTITLE 1,Unity Catalog model version, tags and aliases
versions = [v for v in client.search_model_versions(f"name = '{UC_MODEL}'") if v.run_id == RUN_ID]
if not versions:
    raise ValueError(f"no version of {UC_MODEL} was logged on MLflow run {RUN_ID}")
if len(versions) > 1:
    print(f"WARNING: {len(versions)} versions of {UC_MODEL} come from this run (step6 makes one); showing the newest")
mv = client.get_model_version(UC_MODEL, max(versions, key=lambda v: int(v.version)).version)
model_aliases = client.get_registered_model(UC_MODEL).aliases  # {alias: version} for the whole model

display(pd.DataFrame([{"model": UC_MODEL, "version": mv.version, "status": mv.status, "run_id": mv.run_id,
                       "aliases_on_this_version": ", ".join(mv.aliases or []) or None,
                       "all_model_aliases": json.dumps(model_aliases),
                       "created": pd.to_datetime(mv.creation_timestamp, unit="ms"), "source": mv.source,
                       "description": mv.description}]))
display(pd.DataFrame(sorted(mv.tags.items()), columns=["tag", "value"]))
if mv.tags.get("run_tag") != tag:
    print(f"WARNING: version tag run_tag is {mv.tags.get('run_tag')!r}, expected {tag}")
print(f"{host}/explore/data/models/{UC_MODEL.replace('.', '/')}/version/{mv.version}")

# COMMAND ----------

# DBTITLE 1,Upstream lineage tables of the version
from databricks.sdk.errors import DatabricksError

# Unity Catalog builds model version lineage from the run's logged dataset inputs. For each candidate table (the run's
# Delta inputs plus the source_table / snapshot_table params), ask UC lineage whether this model version is downstream.
logged = {}
for d in run.inputs.dataset_inputs:
    if d.dataset.source_type == "delta_table":
        src = json.loads(d.dataset.source)
        logged[src["delta_table_name"].lower()] = {
            "logged_version": src.get("delta_table_version"),
            "context": next((t.value for t in d.tags if t.key == "mlflow.data.context"), None)}
candidates = set(logged) | {run.data.params[k].lower() for k in ("source_table", "snapshot_table") if run.data.params.get(k)}

rows = []
for t in sorted(candidates):
    row = {"table": t, **logged.get(t, {"logged_version": None, "context": None}), "lineage_edge": False,
           "lineage_timestamp": None, "note": None}
    try:
        lin = w.api_client.do("GET", "/api/2.0/lineage-tracking/table-lineage",
                              query={"table_name": t, "include_entity_lineage": "true"})
        edge = next((d["modelInfo"] for d in lin.get("downstreams", [])
                     if (d.get("modelInfo") or {}).get("model_name", "").lower() == UC_MODEL.lower()
                     and str(d["modelInfo"].get("version")) == str(mv.version)), None)
        if edge:
            row.update(lineage_edge=True, lineage_timestamp=edge.get("lineage_timestamp"))
    except DatabricksError as e:  # e.g. the snapshot table was dropped by teardown, or no access
        row["note"] = f"{type(e).__name__}: {str(e)[:200]}"
    rows.append(row)
lineage = pd.DataFrame(rows)
display(lineage)
print(f"{int(lineage.lineage_edge.sum())} of {len(lineage)} tables show {UC_MODEL} v{mv.version} downstream in UC lineage")

# COMMAND ----------

# DBTITLE 1,Checklist
checks = {
    "one MLflow run for the run_tag": len(runs) == 1,
    "train/loss curve logged": (hist.metric == "train/loss").any(),
    "no step logged twice": not hist.duplicated(["metric", "step"]).any(),
    "checkpoints.json artifact": ckpts is not None,
    "no checkpoint repeated in checkpoints.json": ckpts is not None and not ckpts.duplicated("checkpoint").any(),
    "one UC model version from the run": len(versions) == 1,
    "version tag run_tag matches": mv.tags.get("run_tag") == tag,
    "snapshot table is a lineage upstream": bool(lineage[lineage.table == run.data.params.get("snapshot_table", "").lower()]
                                                 .lineage_edge.any()),
}
for k, ok in checks.items():
    print(f"{'OK  ' if ok else 'MISS'} {k}")
print(f"champion -> v{model_aliases.get('champion')} (this run is v{mv.version})")