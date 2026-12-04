"""Move the `champion` alias of the loop's Unity Catalog model to one version, by hand. Free.

Register moves `champion` to the newest version on every run (a design choice under review); this is the manual
override from the app's Governance tab. It refuses a version that doesn't belong to the given run.

    python set_champion.py <run_tag> --version <n> --schema <catalog.schema> [--uc-model fireworks_ft_model]
"""
import argparse, os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import CATALOG_SCHEMA, REQUESTED_BY, log_step, progress  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run_tag")
ap.add_argument("--version", required=True)
ap.add_argument("--uc-model", default="fireworks_ft_model")
a = ap.parse_args()
if not a.run_tag.isdigit() or not a.version.isdigit():
    raise SystemExit(f"run_tag and version must be numbers, got {a.run_tag!r} and {a.version!r}")
uc_model = f"{CATALOG_SCHEMA}.{a.uc_model}"
progress("started", f"moving champion of {uc_model} to version {a.version}", run_tag=a.run_tag)

import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
mv = client.get_model_version(uc_model, a.version)
run = client.get_run(mv.run_id) if mv.run_id else None
owner = (run.data.tags.get("run_tag") if run else None) or (mv.tags or {}).get("run_tag")
if owner != a.run_tag:
    raise SystemExit(f"version {a.version} of {uc_model} belongs to run {owner}, not {a.run_tag}; nothing changed")
try:
    previous = client.get_model_version_by_alias(uc_model, "champion").version
except Exception:  # noqa: BLE001  (no champion yet)
    previous = None
client.set_registered_model_alias(uc_model, "champion", a.version)
log_step(a.run_tag, "champion_moved", {"uc_model": uc_model, "version": int(a.version),
                                        "previous": int(previous) if previous else None,
                                        "requested_by": REQUESTED_BY or None})
progress("done", f"champion is now version {a.version} (was {previous})", 100, run_tag=a.run_tag)
