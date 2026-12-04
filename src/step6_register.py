"""Step 6: record the run in MLflow and register it in the Unity Catalog model registry. Free: no Fireworks spend.

- MLflow: one run per training run (found again by its run_tag tag, so a rerun updates it), in --experiment.
  Params (base model, settings, source, snapshot, sha256), the curves from ft_metrics with their steps, the
  checkpoint list from ft_checkpoints as a table artifact, tags (run_tag, requested_by, fireworks_model), and the
  snapshot table as the training dataset input (plus the source table as a second input).
- Unity Catalog: a version of --uc-model per run, logged on that same MLflow run, so the model version's lineage
  points back at the tables. The version is a small proxy (gateway_model.py) that calls the Unity Gateway model
  service; the weights stay on Fireworks and their ids are version tags. Alias `champion` moves to the new version.

--from-log backfills a run trained before checkpoints and curves were recorded: it rebuilds ft_metrics and
ft_checkpoints from the train task's own log (the recipe prints every metric and checkpoint), and checks the
Fireworks model still exists. It creates no deployment.

    python step6_register.py <run_tag> --schema <catalog.schema> --fw-account <id> --experiment /Shared/fireworks-finetuning
        --uc-model fireworks_ft_model [--service fireworks_ft_chat] [--from-log]
"""
import argparse, json, os, re, sys, tempfile
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
HERE = os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or "."))
sys.path[:0] = [HERE, os.getcwd()]
from fwdbx import (CATALOG_SCHEMA, CHECKPOINTS_TABLE, METRICS_TABLE, REQUESTED_BY, fw, last_step, log_step, progress, q,  # noqa: E402
                   require_account, spark, workspace, write_checkpoints, write_metrics)

FW_ACCOUNT = require_account()
ap = argparse.ArgumentParser()
ap.add_argument("run_tag")
ap.add_argument("--experiment", default="/Shared/fireworks-finetuning")
ap.add_argument("--uc-model", default="fireworks_ft_model", help="model name in --schema")
ap.add_argument("--service", default="fireworks_ft_chat", help="Unity Gateway model service in --schema")
ap.add_argument("--from-log", action="store_true", help="backfill ft_metrics and ft_checkpoints from the train log")
ap.add_argument("--no-op", action="store_true", help="placeholder the register job passes for an unset flag")
ap.add_argument("--new-version", action="store_true",
                help="register a new version even if this run has one; older versions of the run get a deprecated tag")
ap.add_argument("--reason", default="", help="why the older versions are deprecated (with --new-version)")
a = ap.parse_args()
tag = a.run_tag
if not tag.isdigit():
    raise SystemExit(f"run_tag must be the numeric job run id, got {tag!r}")
uc_model = f"{CATALOG_SCHEMA}.{a.uc_model}"
progress("started", f"registering in MLflow and {uc_model}", run_tag=tag)
service = f"{CATALOG_SCHEMA}.{a.service}"

snap, start, done = last_step(tag, "snapshot"), last_step(tag, "train_start"), last_step(tag, "train_done")
s = spark()

# ------------------------------------------------------------------------------------------------ backfill

LOG_TS = r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"


def backfill_from_log():
    """Rebuild curves and checkpoints for an older run from its train task log. Read-only on Fireworks."""
    w = workspace()
    run = w.jobs.get_run(int(tag))
    task = next((t for t in reversed(run.tasks or []) if t.task_key == "train"), None)
    if not task:
        raise SystemExit(f"run {tag} has no train task")
    logs = w.jobs.get_run_output(task.run_id).logs or ""
    points = []
    for m in re.finditer(r'\{"type": "metrics"[^\n]*\}', logs):
        d = json.loads(m.group(0))
        for k, name in (("ce_loss", "train/loss"), ("eval_loss", "eval/loss"),
                        ("checkpoint_eval_loss", "checkpoint_eval/loss")):
            if d.get(k) is not None:
                points.append((int(d["step"]), name, float(d[k])))
    write_metrics(tag, points, source="job log")
    session = (re.search(r"Serverless training session (ts-[A-Za-z0-9-]+)", logs) or [None, None])[1]
    promoted = (re.search(r"Promoting newest promotable checkpoint: (\S+)", logs) or [None, None])[1]
    by = {}
    for st, n, v in points:
        by.setdefault(st, {})[n] = v
    last = max((st for st, n, _ in points if n == "train/loss"), default=0)
    epochs = int(start.get("epochs") or 1)
    per_epoch = max(1, round(last / epochs))
    rows = []
    for line in logs.splitlines():
        m = re.search(LOG_TS + r".*Sampler server-stored name '([^']+)'", line)
        if not m:
            continue
        name = m.group(2)
        st = int(re.search(r"step-(\d+)", name).group(1))
        rows.append({"checkpoint": name, "step": st, "epoch": min(epochs, -(-st // per_epoch)),
                     "train_loss": by.get(st, {}).get("train/loss"),
                     "checkpoint_eval_loss": by.get(st, {}).get("checkpoint_eval/loss"),
                     "eval_loss": by.get(st, {}).get("eval/loss"), "promoted": name == promoted,
                     "promotable": True, "session": f"accounts/{FW_ACCOUNT}/trainingSessions/{session}" if session else None,
                     "created_at": m.group(1).replace(" ", "T") + "Z",
                     "pick_reason": ("newest (the recipe's default; this run had no eval set, so no checkpoint was "
                                     "scored)") if name == promoted else None})
    write_checkpoints(tag, rows)
    model = fw("GET", f"/v1/{done['model']}")  # still there? (the session and its checkpoints were closed)
    print(f"backfill: {len(points)} metric points, {len(rows)} checkpoints, session {session}, "
          f"model {model.get('name')} {model.get('state')}", flush=True)
    return {"metric_points": len(points), "checkpoints": len(rows), "model_state": model.get("state")}


backfill = backfill_from_log() if a.from_log else None

# ------------------------------------------------------------------------------------------------ MLflow

import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.entities import Metric  # noqa: E402
from mlflow.models import ModelSignature  # noqa: E402
from mlflow.types import ColSpec, Schema  # noqa: E402

mlflow.set_registry_uri("databricks-uc")
exp = mlflow.set_experiment(a.experiment)
client = MlflowClient()

metrics = [(r["step"], r["name"], r["value"]) for r in
           s.sql(f"SELECT step, name, value FROM {q(METRICS_TABLE)} WHERE run_tag = :t ORDER BY step",
                 args={"t": tag}).collect()] if s.catalog.tableExists(METRICS_TABLE) else []
ckpts = [r.asDict() for r in
         s.sql(f"SELECT * EXCEPT (run_tag) FROM {q(CHECKPOINTS_TABLE)} WHERE run_tag = :t ORDER BY step",
               args={"t": tag}).collect()] if s.catalog.tableExists(CHECKPOINTS_TABLE) else []
promoted = next((c for c in ckpts if c["promoted"]), None)

hits = mlflow.search_runs([exp.experiment_id], filter_string=f"tags.run_tag = '{tag}'", output_format="list")
fw_model = done["model"]
with mlflow.start_run(run_id=hits[0].info.run_id) if hits else \
        mlflow.start_run(run_name=fw_model.rsplit("/", 1)[-1], tags={"run_tag": tag}) as run:
    mlflow.set_tags({"run_tag": tag, "requested_by": snap.get("requested_by") or REQUESTED_BY or "",
                     "fireworks_model": fw_model, "base_model": start["base_model"],
                     "fireworks_session": done.get("session") or (promoted or {}).get("session") or "",
                     "databricks_job_run": tag, "source": "fireworks-finetuning-loop"})
    mlflow.log_params({k: start.get(k) for k in ("base_model", "epochs", "lora_rank", "learning_rate", "batch_size",
                                                 "max_seq_len", "renderer", "tokenizer", "rows", "eval_rows", "eval")
                       if start.get(k) is not None})
    mlflow.log_params({"source_table": snap["source"], "snapshot_table": snap["snapshot"],
                       "snapshot_version": snap["snapshot_version"], "snapshot_sha256": snap["sha256"],
                       "eval_fraction": snap.get("eval_fraction", "auto (not recorded)"),
                       "pinned_by": snap.get("mode") or "copy"})
    # A rerun of this step doesn't log the curves twice. Check the curve names only: final_loss etc. below are on
    # the run after any first pass, and they must not stop a --from-log backfill from adding the curves.
    if metrics and not (hits and {n for _, n, _ in metrics} & set(hits[0].data.metrics)):
        client.log_batch(run.info.run_id, metrics=[Metric(n, v, 0, st) for st, n, v in metrics])
    if ckpts:
        table = {k: [c.get(k) for c in ckpts] for k in ckpts[0]}
        if "checkpoints.json" in {f.path for f in client.list_artifacts(run.info.run_id)}:
            # log_table appends to an existing table artifact, so a rerun would double the rows: replace the file
            # instead, written the way log_table writes it (its mlflow.loggedArtifacts tag is already on the run).
            import pandas as pd
            with tempfile.TemporaryDirectory() as d:
                pd.DataFrame(table).to_json(os.path.join(d, "checkpoints.json"), orient="split", index=False,
                                            date_format="iso")
                mlflow.log_artifact(os.path.join(d, "checkpoints.json"))
        else:
            mlflow.log_table(table, artifact_file="checkpoints.json")
    for k in ("final_loss", "final_eval_loss", "train_seconds"):
        if done.get(k) is not None:
            mlflow.log_metric(k, float(done[k]))

    # Inputs: the snapshot is what was trained on (no row filter, so it is pinned by version); the governed source
    # is recorded too. table_name + version record the Delta source without a time-travel read of the source.
    if snap.get("mode") == "version":  # no copy: the source at source_version is the training data
        mlflow.log_input(mlflow.data.from_spark(s.table(q(snap["source"])), table_name=snap["source"],
                                                version=str(snap["source_version"]),
                                                name=snap["source"].rsplit(".", 1)[-1]), context="training")
    elif not s.catalog.tableExists(snap["snapshot"]):  # dropped (drop_snapshot=true): sha256 and version are params
        print(f"{snap['snapshot']} was dropped; dataset inputs not logged again", flush=True)
    else:
        snap_df = s.table(q(snap["snapshot"]))
        mlflow.log_input(mlflow.data.from_spark(snap_df, table_name=snap["snapshot"], version=str(snap["snapshot_version"]),
                                              name=snap["snapshot"].rsplit(".", 1)[-1]), context="training")
        mlflow.log_input(mlflow.data.from_spark(snap_df, table_name=snap["source"], version=str(snap["source_version"]),
                                              name=snap["source"].rsplit(".", 1)[-1]), context="source")

    # One UC model version per run: skip when this run already has one.
    existing = [v for v in client.search_model_versions(f"name = '{uc_model}'") if v.run_id == run.info.run_id] \
        if hits else []
    if existing and not a.new_version:
        version = existing[0].version
        print(f"{uc_model} version {version} already belongs to this run", flush=True)
    else:
        info = mlflow.pyfunc.log_model(
            name="model", python_model=os.path.join(HERE, "gateway_model.py"),
            model_config={"service": service, "max_tokens": 256},
            # Explicit signature (Unity Catalog requires one) and no input example, so logging never calls the gateway.
            signature=ModelSignature(inputs=Schema([ColSpec("string", "prompt")]), outputs=Schema([ColSpec("string")])),
            pip_requirements=["mlflow>=3.4", "databricks-sdk", "pydantic"],
            registered_model_name=uc_model)
        version = info.registered_model_version
        for old in existing:  # never deleted here: tagged, so the registry keeps the history
            client.set_model_version_tag(uc_model, str(old.version), "deprecated",
                                         (a.reason or f"superseded by version {version}")[:5000])
            client.set_model_version_tag(uc_model, str(old.version), "superseded_by", str(version))

for k, v in {"run_tag": tag, "fireworks_model": fw_model, "base_model": start["base_model"],
             "checkpoint": (promoted or {}).get("checkpoint") or done.get("promoted_checkpoint") or "",
             "pick_reason": (promoted or {}).get("pick_reason") or done.get("pick_reason") or "",
             "gateway_service": service, "snapshot_sha256": snap["sha256"]}.items():
    client.set_model_version_tag(uc_model, str(version), k, str(v)[:5000])
client.update_model_version(uc_model, str(version),
                            description=f"Fireworks fine-tune {fw_model} (run {tag}). Weights stay on Fireworks; this "
                                        f"version calls the Unity Gateway model service {service}.")
client.set_registered_model_alias(uc_model, "champion", str(version))

host = workspace().config.host.rstrip("/")
log_step(tag, "registered", {"experiment": a.experiment, "experiment_id": exp.experiment_id,
                             "mlflow_run_id": run.info.run_id,
                             "mlflow_run_url": f"{host}/ml/experiments/{exp.experiment_id}/runs/{run.info.run_id}",
                             "uc_model": uc_model, "version": int(version), "alias": "champion",
                             "model_url": f"{host}/explore/data/models/{uc_model.replace('.', '/')}/version/{version}",
                             "metric_points": len(metrics), "checkpoints": len(ckpts), "backfill": backfill})
