"""Point Unity Gateway at a run's kept deployment: the job version of scripts/gateway_setup.sh. Free, but after it
anyone with EXECUTE on the model service can spend the Fireworks key through that deployment, so the app asks first.

First connect creates a custom provider service (base_url https://api.fireworks.ai/inference/v1, the key by
secret_reference only, never read here) and a model service with an inference table and a rate limit. Later
connects change only the target model#deployment on both (granular update masks keep the key, rate limit and
inference table). Grants on the model service stay a separate, explicit step.

Without --confirm it prints what it would do and changes nothing.

    python gateway_connect.py <run_tag> --schema <catalog.schema> --fw-account <id> [--confirm] [--rpm 60]
"""
import argparse, os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import (CATALOG_SCHEMA, FW_SECRET, REQUESTED_BY, RUNS_TABLE, fw, last_step, log_step, progress, q,  # noqa: E402
                   require_account, spark, workspace)

require_account()
ap = argparse.ArgumentParser()
ap.add_argument("run_tag")
ap.add_argument("--confirm", action="store_true")
ap.add_argument("--plan-only", action="store_true", help="no-op; the job passes it when confirm is off")
ap.add_argument("--provider", default="fireworks_ft_provider")
ap.add_argument("--service", default="fireworks_ft_chat")
ap.add_argument("--rpm", type=int, default=60, help="rate limit for a new model service (requests per minute)")
a = ap.parse_args()
tag = a.run_tag
if not tag.isdigit():
    raise SystemExit(f"run_tag must be the numeric job run id, got {tag!r}")
progress("started", "finding this run's kept deployment", run_tag=tag)

# The run's latest serve row that was kept up (deployed, smoke-tested, not deleted since).
target = last_step(tag, "serve")["target"]
deployment = target.split("#", 1)[1]
deleted = spark().sql(f"SELECT count(*) AS n FROM {q(RUNS_TABLE)} WHERE run_tag = :t AND "
                      "((step = 'deploy_deleted' AND get_json_object(details, '$.deployment') = :d) OR "
                      "(step = 'teardown' AND details LIKE :like))",
                      args={"t": tag, "d": deployment, "like": f"%{deployment}%"}).first()["n"]
try:
    state = "DELETED (ft_runs)" if deleted else fw("GET", f"/v1/{deployment}").get("state")
except RuntimeError as e:  # 404: gone
    state = f"not found ({str(e)[:80]})"
problem = None if state in ("READY", "CREATING", "UPDATING") else \
    f"{deployment} is {state}: deploy and keep one up first (Deploy > Deploy and keep up)"

api = workspace().api_client
UC = "/api/2.1/unity-catalog"
provider = f"{CATALOG_SCHEMA}.{a.provider}"
service = f"{CATALOG_SCHEMA}.{a.service}"


def get(kind, name):
    from databricks.sdk.errors import NotFound
    try:
        return api.do("GET", f"{UC}/{kind}/{name}")
    except NotFound:
        return None


# endpoint_route goes on the provider target only (the gateway rejects it on a model service destination); without
# it the gateway calls base_url unchanged and Fireworks answers 404 "Path not found".
p_target = {"model": target, "native_api_types": ["openai/v1/chat/completions"], "endpoint_route": "chat/completions"}
dest = [{"name": "fireworks", "destination_type": "DESTINATION_TYPE_EXTERNAL_FOUNDATION_MODEL",
         "external_model_config": {"model_provider_service": f"model-provider-services/{provider}",
                                   "target": {"model": target, "native_api_types": ["openai/v1/chat/completions"]}}}]
have_p, have_s = get("model-provider-services", provider), get("model-services", service)
before = None
if have_s:
    before = next((d["external_model_config"]["target"]["model"] for d in have_s["config"]["routing"]["destinations"]
                   if d.get("external_model_config")), None)
plan = {"provider": provider, "provider_action": "update target" if have_p else "create",
        "service": service, "service_action": "update target" if have_s else "create (inference table, rate limit)",
        "target": target, "previous_target": before, "deployment_state": state, "secret": FW_SECRET}
print(f"plan: {plan}", flush=True)
if problem and a.confirm:
    raise SystemExit(problem)
if not a.confirm:
    if problem:
        print(f"would refuse: {problem}", flush=True)
    # What the gateway routes to now, for the app (its user token can't read model services).
    log_step(tag, "gateway_check", {**plan, "would_refuse": problem, "requested_by": REQUESTED_BY or None})
    progress("done", f"plan: {'repoint' if have_s else 'create'} {service} to {deployment}"
             + (f" (would refuse: {problem})" if problem else "") + "; nothing changed", 100, run_tag=tag)
    print("Nothing changed. Rerun with --confirm to connect.")  # no SystemExit(0): serverless IPython fails the task
else:
    progress("provider", f"{plan['provider_action']} provider service {provider}", run_tag=tag)
    if have_p:
        api.do("PATCH", f"{UC}/model-provider-services/{provider}", query={"update_mask": "config.targets"},
               body={"config": {"targets": [p_target]}})
    else:
        api.do("POST", f"{UC}/model-provider-services",
               query={"model_provider_service_id": a.provider, "parent": f"schemas/{CATALOG_SCHEMA}"},
               body={"comment": "Fireworks fine-tuned model deployments", "config": {
                   "provider_type": "EXTERNAL_MODEL_PROVIDER_TYPE_CUSTOM",
                   "custom": {"direct": {"base_url": "https://api.fireworks.ai/inference/v1",
                                         "api_key": {"secret_reference": {"name": f"secrets/{FW_SECRET}"}}}},
                   "allow_all_targets": False, "targets": [p_target],
                   "forward_headers": False, "forward_query_parameters": False, "forward_unmanaged_paths": False}})
    progress("service", f"{plan['service_action']} model service {service}", run_tag=tag)
    if have_s:
        api.do("PATCH", f"{UC}/model-services/{service}", query={"update_mask": "config.routing.destinations"},
               body={"config": {"routing": {"destinations": dest}}})
    else:
        api.do("POST", f"{UC}/model-services",
               query={"model_service_id": a.service, "parent": f"schemas/{CATALOG_SCHEMA}"},
               body={"comment": "Fireworks fine-tuned model through Unity Gateway", "config": {
                   "inference_table": {"parent": f"schemas/{CATALOG_SCHEMA}", "table_name_prefix": a.service},
                   "rate_limits": [{"key": "RATE_LIMIT_KEY_SERVICE", "renewal_period": "RATE_LIMIT_RENEWAL_PERIOD_MINUTE",
                                    "requests": a.rpm}],
                   "routing": {"destinations": dest}}})
    log_step(tag, "gateway", {**plan, "requested_by": REQUESTED_BY or None})
    progress("done", f"{service} now routes to {deployment}", 100, run_tag=tag)
    print(f"connected: {service} -> {target}")
