#!/usr/bin/env bash
# Store your Fireworks API key as a Unity Catalog secret: <catalog>.<schema>.fireworks_api_key by default.
# Run it yourself: it prompts for the key without echoing it, and the key never appears in a command line, shell
# history, process list or this repo. Rerun it to rotate the key: the gateway reads the secret at request time,
# so nothing else needs to change.
#
# Usage: bash scripts/store_fireworks_key.sh <catalog>.<schema> [secret_name]
# Needs CREATE SECRET and USE SCHEMA on the schema (or ownership), USE CATALOG on the catalog.
set -euo pipefail
SCHEMA_FQN="${1:?usage: store_fireworks_key.sh <catalog>.<schema> [secret_name]}"
NAME="${2:-fireworks_api_key}"
[[ "$SCHEMA_FQN" =~ ^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$ && "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] \
  || { echo "expected <catalog>.<schema> and a simple secret name" >&2; exit 1; }
FULL="${SCHEMA_FQN}.${NAME}"

read -r -s -p "Fireworks API key (input hidden): " FW_KEY; echo
[[ "$FW_KEY" == fw_* ]] || { echo "that doesn't look like a Fireworks key (they start with fw_)" >&2; exit 1; }
payload="$(mktemp)"; trap 'rm -f "$payload"; unset FW_KEY' EXIT; chmod 600 "$payload"

if databricks secrets-uc get-secret "$FULL" >/dev/null 2>&1; then
  FW_KEY="$FW_KEY" python3 -I -c 'import json,os,sys; json.dump({"value": os.environ["FW_KEY"]}, open(sys.argv[1], "w"))' "$payload"
  databricks api patch "/api/2.1/unity-catalog/secrets/${FULL}?update_mask=value" --json @"$payload" >/dev/null
  echo "updated secret ${FULL}"
else
  FW_KEY="$FW_KEY" python3 -I -c '
import json, os, sys
c, s = sys.argv[2].split(".")
json.dump({"name": sys.argv[3], "catalog_name": c, "schema_name": s, "value": os.environ["FW_KEY"],
           "comment": "Fireworks API key, read by the Fireworks jobs and Unity Gateway"}, open(sys.argv[1], "w"))
' "$payload" "$SCHEMA_FQN" "$NAME"
  databricks secrets-uc create-secret --json @"$payload" >/dev/null
  echo "created secret ${FULL}"
fi
