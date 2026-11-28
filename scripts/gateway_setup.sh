#!/usr/bin/env bash
# Put a Fireworks deployment behind Databricks Unity Gateway, or repoint an existing setup at a new one.
#
# First run: creates a custom provider service (holds the Fireworks key) and a model service (what callers
# address) with an inference table and a rate limit. Later runs: changes only the target model#deployment,
# leaving the key, rate limit and inference table alone. Creating and updating these objects is free.
#
#   UC_SCHEMA=<catalog>.<schema> bash scripts/gateway_setup.sh "accounts/<acct>/models/<model>#accounts/<acct>/deployments/<id>"
#
# The target is the `target` value in the serve job's output (or the `serve` row in ft_runs).
#
# The Fireworks key (first run only) comes from the Databricks secret the jobs use (FW_SECRET_SCOPE/FW_SECRET_KEY,
# default fireworks/api_key), read straight into a 0600 temp file and never printed. FIREWORKS_API_KEY in the
# environment overrides it.
#
# Required: UC_SCHEMA (catalog.schema).
# Optional: DATABRICKS_CONFIG_PROFILE, PROVIDER_NAME (default fireworks_ft_provider),
#           SERVICE_NAME (default fireworks_ft_chat), RATE_LIMIT_RPM (default 60, first run only),
#           GRANT_PRINCIPAL (gets EXECUTE on the model service only).
set -euo pipefail
TARGET="${1:?usage: gateway_setup.sh '<model>#<deployment>'}"
SCHEMA_FQN="${UC_SCHEMA:?set UC_SCHEMA to catalog.schema}"
PROVIDER="model-provider-services/${SCHEMA_FQN}.${PROVIDER_NAME:-fireworks_ft_provider}"
SERVICE="model-services/${SCHEMA_FQN}.${SERVICE_NAME:-fireworks_ft_chat}"
RPM="${RATE_LIMIT_RPM:-60}"
[[ "$TARGET" == *"#"* ]] || { echo "target must be <model>#<deployment>" >&2; exit 1; }
command -v databricks >/dev/null || { echo "install the Databricks CLI first" >&2; exit 1; }

payload="$(mktemp)"; trap 'rm -f "$payload"' EXIT; chmod 600 "$payload"

# The provider's base_url is .../inference/v1 and the target carries endpoint_route: chat/completions.
# Without endpoint_route the gateway calls base_url unchanged and Fireworks answers 404 "Path not found".
# endpoint_route goes on the provider target only; the gateway rejects it on a model service destination.
export TARGET SCHEMA_FQN PROVIDER SERVICE RPM

if databricks ai-gateway get-model-provider-service "$PROVIDER" >/dev/null 2>&1; then
  # Granular update mask: keeps the credential and forwarding settings.
  python3 -I -c '
import json, os, sys
t = {"model": os.environ["TARGET"], "native_api_types": ["openai/v1/chat/completions"], "endpoint_route": "chat/completions"}
json.dump({"config": {"targets": [t]}}, open(sys.argv[1], "w"))' "$payload"
  databricks ai-gateway update-model-provider-service "$PROVIDER" config.targets --json @"$payload" -o json \
    | python3 -c 'import json,sys; print("provider targets:", [t["model"] for t in json.load(sys.stdin)["config"]["targets"]])'
else
  python3 -I -c '
import base64, json, os, subprocess, sys
key = os.environ.get("FIREWORKS_API_KEY", "")
if not key:
    scope, name = os.environ.get("FW_SECRET_SCOPE", "fireworks"), os.environ.get("FW_SECRET_KEY", "api_key")
    r = subprocess.run(["databricks", "secrets", "get-secret", scope, name, "-o", "json"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"could not read the Databricks secret {scope}/{name}; create it (see README) or set FIREWORKS_API_KEY")
    key = base64.b64decode(json.loads(r.stdout)["value"]).decode().strip()
t = {"model": os.environ["TARGET"], "native_api_types": ["openai/v1/chat/completions"], "endpoint_route": "chat/completions"}
json.dump({"comment": "Fireworks fine-tuned model deployments", "config": {
  "provider_type": "EXTERNAL_MODEL_PROVIDER_TYPE_CUSTOM",
  "custom": {"direct": {"base_url": "https://api.fireworks.ai/inference/v1",
                        "api_key": {"plaintext": key}}},
  "allow_all_targets": False, "targets": [t],
  "forward_headers": False, "forward_query_parameters": False, "forward_unmanaged_paths": False}},
  open(sys.argv[1], "w"))' "$payload"
  echo "creating provider service ${PROVIDER#*/} (key not shown)"
  databricks ai-gateway create-model-provider-service "schemas/${SCHEMA_FQN}" "${PROVIDER##*.}" --json @"$payload" -o json \
    | python3 -c 'import json,sys; print(" ->", json.load(sys.stdin).get("name"))'
fi

python3 -I -c '
import json, os, sys
e = os.environ
dest = [{"name": "fireworks", "destination_type": "DESTINATION_TYPE_EXTERNAL_FOUNDATION_MODEL",
         "external_model_config": {"model_provider_service": e["PROVIDER"],
                                   "target": {"model": e["TARGET"], "native_api_types": ["openai/v1/chat/completions"]}}}]
if sys.argv[2] == "create":
    cfg = {"inference_table": {"parent": "schemas/" + e["SCHEMA_FQN"], "table_name_prefix": e["SERVICE"].rsplit(".", 1)[1]},
           "rate_limits": [{"key": "RATE_LIMIT_KEY_SERVICE", "renewal_period": "RATE_LIMIT_RENEWAL_PERIOD_MINUTE",
                            "requests": int(e["RPM"])}],
           "routing": {"destinations": dest}}
    body = {"comment": "Fireworks fine-tuned model through Unity Gateway", "config": cfg}
else:
    body = {"config": {"routing": {"destinations": dest}}}
json.dump(body, open(sys.argv[1], "w"))' "$payload" \
  "$(databricks ai-gateway get-model-service "$SERVICE" >/dev/null 2>&1 && echo update || echo create)"

if databricks ai-gateway get-model-service "$SERVICE" >/dev/null 2>&1; then
  # Granular update mask: rate limit and inference table untouched.
  databricks ai-gateway update-model-service "$SERVICE" config.routing.destinations --json @"$payload" -o json \
    | python3 -c 'import json,sys; print("service routes to:", [x["external_model_config"]["target"]["model"] for x in json.load(sys.stdin)["config"]["routing"]["destinations"]])'
else
  echo "creating model service ${SERVICE#*/} (inference table ${SERVICE##*.}_payload, ${RPM} requests per minute)"
  databricks ai-gateway create-model-service "schemas/${SCHEMA_FQN}" "${SERVICE##*.}" --json @"$payload" -o json \
    | python3 -c 'import json,sys; print(" ->", json.load(sys.stdin).get("name"))'
fi

if [[ -n "${GRANT_PRINCIPAL:-}" ]]; then
  grant="$(python3 -I -c 'import json,os; print(json.dumps({"changes":[{"principal":os.environ["GRANT_PRINCIPAL"],"add":["EXECUTE"]}]}))')"
  # Model service only. EXECUTE on the provider service would let callers call it directly, skipping the
  # model service's rate limit and inference table.
  databricks grants update model-service "${SERVICE#*/}" --json "$grant" >/dev/null
  echo "granted EXECUTE on ${SERVICE#*/} to ${GRANT_PRINCIPAL} (callers also need USE CATALOG and USE SCHEMA)"
fi
echo "done. Try it: UC_SCHEMA=${SCHEMA_FQN} python3 scripts/query_gateway.py"
