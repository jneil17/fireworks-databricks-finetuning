#!/usr/bin/env bash
# Least-privilege grants for the runner service principal the prod target's jobs run as (README.md, "Running it in production").
# Prints the commands by default; --apply runs them. Ask the workspace owner before --apply: it changes grants.
#
# Usage: bash scripts/sp_grants.sh <catalog>.<schema> <sp-application-id> [--source <catalog.schema.table>]
#          [--secret fireworks_api_key] [--experiment /Shared/fireworks-finetuning] [--no-lineage] [--apply]
#
# Grants: USE CATALOG; USE SCHEMA + CREATE TABLE + CREATE MODEL on the loop schema; SELECT on the source;
# READ SECRET on the one key secret; CREATE EXTERNAL METADATA on the metastore (lineage, skip with --no-lineage);
# CAN_MANAGE on the MLflow experiment. Nothing schema-wide on secrets, no ALL PRIVILEGES, no MANAGE.
set -euo pipefail
SCHEMA_FQN="${1:?usage: sp_grants.sh <catalog>.<schema> <sp-application-id> [options]}"
SP="${2:?usage: sp_grants.sh <catalog>.<schema> <sp-application-id> [options]}"
shift 2
SOURCE="${SCHEMA_FQN}.sft_governed"; SECRET="fireworks_api_key"; EXPERIMENT="/Shared/fireworks-finetuning"
LINEAGE=1; APPLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) SOURCE="$2"; shift 2 ;;
    --secret) SECRET="$2"; shift 2 ;;
    --experiment) EXPERIMENT="$2"; shift 2 ;;
    --no-lineage) LINEAGE=0; shift ;;
    --apply) APPLY=1; shift ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
name='^[A-Za-z0-9_-]+$'
IFS=. read -r CAT SCH <<<"$SCHEMA_FQN"
IFS=. read -r SCAT SSCH STBL <<<"$SOURCE"
for p in "$CAT" "$SCH" "$SCAT" "$SSCH" "$STBL" "$SECRET"; do
  [[ "$p" =~ $name ]] || { echo "bad name part: $p" >&2; exit 1; }
done
[[ "$SP" =~ ^[0-9a-f-]{36}$ ]] || { echo "the service principal must be its application id (a UUID)" >&2; exit 1; }

grant() {  # grant <securable-type> <full-name> <privilege>...
  local type="$1" full="$2"; shift 2
  local privs; privs="$(printf '"%s",' "$@")"; privs="[${privs%,}]"
  local json="{\"changes\": [{\"principal\": \"${SP}\", \"add\": ${privs}}]}"
  echo "databricks grants update ${type} ${full} --json '${json}'"
  if [[ $APPLY -eq 1 ]]; then databricks grants update "$type" "$full" --json "$json" >/dev/null; fi
}

grant catalog "$CAT" USE_CATALOG
grant schema "$SCHEMA_FQN" USE_SCHEMA CREATE_TABLE CREATE_MODEL
if [[ "$SCAT" != "$CAT" ]]; then grant catalog "$SCAT" USE_CATALOG; fi
if [[ "$SCAT.$SSCH" != "$SCHEMA_FQN" ]]; then grant schema "$SCAT.$SSCH" USE_SCHEMA; fi
grant table "$SOURCE" SELECT
grant secret "${SCHEMA_FQN}.${SECRET}" READ_SECRET
if [[ $LINEAGE -eq 1 ]]; then
  MS="$(databricks metastores current -o json | python3 -c 'import json,sys; print(json.load(sys.stdin)["metastore_id"])')"
  grant metastore "$MS" CREATE_EXTERNAL_METADATA
fi

# MLflow experiment: workspace object permission, not a Unity Catalog grant.
EXP_ID="$(databricks experiments get-by-name "$EXPERIMENT" -o json 2>/dev/null \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["experiment"]["experiment_id"])' 2>/dev/null || true)"
if [[ -n "$EXP_ID" ]]; then
  json="{\"access_control_list\": [{\"service_principal_name\": \"${SP}\", \"permission_level\": \"CAN_MANAGE\"}]}"
  echo "databricks experiments update-permissions ${EXP_ID} --json '${json}'"
  if [[ $APPLY -eq 1 ]]; then databricks experiments update-permissions "$EXP_ID" --json "$json" >/dev/null; fi
else
  echo "# experiment ${EXPERIMENT} doesn't exist yet: the first register run as the SP creates it (and owns it)"
fi
[[ $APPLY -eq 1 ]] && echo "applied" || echo "# printed only; rerun with --apply to grant (ask the owner first)"
