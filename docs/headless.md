# Headless: the whole loop from the CLI

Everything the [Databricks App](runbook-app.md) does, as CLI and API steps, one section per app button, in the
same order. The app and these commands start the same jobs and read the same tables, so you can mix them: train
here, look at the run in the app, or the reverse.

Written for a coding agent (Claude Code, Codex, Cursor) or a person at a terminal. The rules from
[AGENTS.md](../AGENTS.md) apply: ask before anything marked **BILLS** and before anything that deletes, never print
the Fireworks key or a Databricks token.

Each step is marked:

- **FREE**: no Fireworks cost; at most a few minutes of Databricks serverless compute or one warehouse query.
- **BILLS**: Fireworks spend. The cost formula is given; state the number to the user and get an explicit yes first.

## Contents

0. [Is the data ready?](#0-is-the-data-ready-free) (gate)
1. [Set up once](#1-set-up-once-free)
2. [Pick the table, map columns, preview](#2-pick-the-table-map-columns-preview-free)
3. [Models: look up and pick](#3-models-look-up-and-pick-free)
4. [Estimate](#4-estimate-free)
5. [Preflight, and copy vs pin](#5-preflight-and-copy-vs-pin-free)
6. [Train](#6-train-bills)
7. [Watch progress](#7-watch-progress-free)
8. [Training results: checkpoints, MLflow, UC model version](#8-training-results-free)
9. [Compare runs](#9-compare-runs-free)
10. [Deploy: plan, smoke test, keep up](#10-deploy-plan-free-smoke-test-and-keep-up-bills)
11. [Register in Unity Catalog (gateway) and hand over the endpoint](#11-register-in-unity-catalog-unity-gateway-free-exposes-spend)
12. [Governance: lineage, usage, audit, actions](#12-governance-free)
13. [Tear down, and what a run left behind](#13-tear-down-and-what-a-run-left-behind)
14. [App vs CLI: what differs](#14-app-vs-cli-what-differs)

## Shell setup used below

Each shell command is separate for an agent, so prefix every command with the exports (or put them in `.env` and
`set -a; source .env; set +a`):

```bash
export DATABRICKS_CONFIG_PROFILE=<profile>              # databricks auth profiles; ask the user which one
export BUNDLE_VAR_catalog=<catalog> BUNDLE_VAR_fw_account=<fireworks-account-id> BUNDLE_VAR_warehouse_id=<warehouse-id>
export S=<catalog>.<schema>                              # the loop's schema, default schema fireworks_ft
```

A SQL helper over the [Statement Execution API](https://docs.databricks.com/aws/en/dev-tools/sql-execution-tutorial),
run as you (your grants, row filters and masks apply, as in the app):

```bash
sql() {  # usage: sql "SELECT ..."   prints one JSON array per row
  databricks api post /api/2.0/sql/statements --json "$(python3 -c 'import json,os,sys; print(json.dumps({
    "warehouse_id": os.environ["BUNDLE_VAR_warehouse_id"], "wait_timeout": "50s", "format": "JSON_ARRAY",
    "statement": sys.argv[1]}))' "$1")" | python3 -c 'import json,sys; d=json.load(sys.stdin); s=d["status"]
print(s["state"], (s.get("error") or {}).get("message", "")); [print(json.dumps(r)) for r in (d.get("result") or {}).get("data_array") or []]'
}
```

If it prints `PENDING` (a cold warehouse), poll `databricks api get /api/2.0/sql/statements/<statement_id>`.

Job ids, for `databricks jobs ...` commands and for job parameters that contain commas (`--params` splits on
commas, so those go through `jobs run-now --json`):

```bash
databricks bundle summary -o json | python3 -c 'import json,sys
for k, v in json.load(sys.stdin)["resources"]["jobs"].items(): print(k, v.get("id"))'
```

The run tag of a training run is the `train` job's run id. Every step writes rows keyed by it to `$S.ft_runs`.

## 0. Is the data ready? (FREE)

This loop is for someone whose training data is already in a Unity Catalog table. It doesn't build or clean a
dataset. Check the table against README, "Bring your own data":

| Check | Needed |
| --- | --- |
| Where | A Delta table (not a view) the user can `SELECT` |
| Columns | One prompt and one response column, strings, no nulls |
| Id | A unique int or bigint column, or none (`id_col=` generates one) |
| Shape | One user turn and one assistant reply per row; no multi-turn chats or system prompts |
| Length | Rows under `max_seq_len` tokens (default 4,096); the train step stops if more than 20% are longer |
| Size | At least about 100 rows; up to a few hundred thousand |

```bash
databricks tables get <catalog>.<schema>.<table> -o json | python3 -c 'import json,sys; t=json.load(sys.stdin)
print(t["table_type"], t.get("data_source_format")); [print(c["name"], c["type_text"]) for c in t["columns"]]'
sql "SELECT count(*), count_if(<prompt_col> IS NULL OR <response_col> IS NULL), count(DISTINCT <id_col>),
     max(length(<prompt_col>) + length(<response_col>)) FROM <catalog>.<schema>.<table>"
```

Not ready? Stop and offer one of these; don't change the user's data without their OK:

1. The `CREATE TABLE ... AS SELECT` in README, "Bring your own data", which maps columns to `id, prompt, response`
   and filters nulls. Propose it, let the user run or approve it.
2. For building or cleaning the dataset (chat formatting, filtering, dedup): the
   [Fireworks fine-tuning docs](https://docs.fireworks.ai/fine-tuning/training-api/serverless) and the
   [Fireworks cookbook](https://github.com/fw-ai-external/cookbook).
3. Just testing: the demo table, `databricks bundle run setup` (creates `$S.sft_governed` with a row filter and a
   mask, leaves an existing table alone).

## 1. Set up once (FREE)

App equivalent: deploying the bundle and opening the app. Follow AGENTS.md, "Before you run anything":

```bash
databricks current-user me                                  # login works
databricks schemas create <schema> <catalog>                # only if missing, with the user's OK
databricks secrets-uc get-secret $S.fireworks_api_key       # metadata only; never --include-value
bash scripts/store_fireworks_key.sh $S                      # if missing: the USER runs this (prompts, input hidden)
databricks bundle validate --strict                         # must print "Validation OK!"
databricks bundle deploy                                    # 9 jobs + the app; no Fireworks cost
```

You don't need to start the app to run headless. `databricks bundle run fireworks_ft_app` starts it if the user
also wants the UI (the app bills Databricks compute while it runs; `databricks apps stop fireworks-ft-app`).

## 2. Pick the table, map columns, preview (FREE)

App: **New fine-tune**, Data and Columns tabs, **Preview 20 rows**. The preview runs as you, so a masked column
never shows and a row filter applies.

```bash
databricks catalogs list
databricks schemas list <catalog>
databricks tables list <catalog> <schema>
databricks tables get <catalog>.<schema>.<table>            # columns and types
sql "SELECT <id_col> AS id, <prompt_col> AS prompt, <response_col> AS response FROM <catalog>.<schema>.<table> LIMIT 20"
```

The JSONL lines the train step builds from those rows (same keys and order as `src/fwdbx.py` `training_lines`):

```bash
sql "SELECT to_json(named_struct('messages', array(named_struct('content', <prompt_col>, 'role', 'user'),
     named_struct('content', <response_col>, 'role', 'assistant')))) FROM <catalog>.<schema>.<table> LIMIT 20"
```

Backtick-quote any name with a hyphen or space (`` `my-col` ``).

## 3. Models: look up and pick (FREE)

App: the model cards on the Settings tab, and **Look up again**. The catalog (names, list price per 1M training
tokens, serve path) is [`app/backend/models.py`](../app/backend/models.py). The free `models` job checks each id in
the Fireworks models API (read-only GETs) and writes `$S.fw_models`.

```bash
python3 -c 'import sys; sys.path.insert(0, "app"); from backend import models
for m in models.CATALOG: print(m["short"], models.model_id(m), m["usd_per_m"], m["serve_path"])'

IDS=$(python3 -c 'import sys; sys.path.insert(0, "app"); from backend import models; print(",".join(m["candidate"] for m in models.CATALOG))')
databricks jobs run-now <models_job_id> --json "{\"job_parameters\": {\"models\": \"$IDS\"}}"   # waits; add --no-wait to poll
sql "SELECT model, state, context_length, error, CAST(checked_at AS STRING) FROM $S.fw_models ORDER BY model"
```

A model is available only if its row is `READY` with no error (the app's rule, `app/backend/catalog.py`).
`serve_path` decides what step 10 may do: `live_merge` (tested), `untested` (tell the user it may fail), `none` or
`serverless_lora` (don't deploy; the app disables Deploy for these). Any model other than Muse Glimmer 30B needs
`tokenizer=` and `renderer=` (empty) at train time.

## 4. Estimate (FREE)

App: the cost and time on each model card. Same arithmetic, from your laptop, creating nothing:

```bash
python3 scripts/test_models.py --profile <profile> --models glimmer,qwen3.8-27b \
  --table <catalog>.<schema>.<table> --id-col <id_col> --prompt-col <prompt_col> --response-col <response_col> --epochs 3
```

It prints training cost, rough time, serve path and GPU cost per 30 minutes per model, and stops (no `--confirm`).
The formula: `rows x (avg characters per row / 4 + the model's template tokens) x epochs x price per 1M / 1,000,000`
(`app/backend/models.py` `estimate_tokens`). Digits and code tokenize denser, so such tables run higher; the train
step records the measured `train_tokens`.

## 5. Preflight, and copy vs pin (FREE)

App: **Run preflight (free)**, and the pin label above the result.

```bash
databricks bundle run preflight --params source_table=<catalog>.<schema>.<table>,id_col=<id_col>,prompt_col=<prompt_col>,response_col=<response_col>,base_model=accounts/fireworks/models/<model>
```

Pass: the output ends with `preflight OK`. On failure it lists each problem with its fix; show the list to the
user, propose fixes, don't change their data or their governance. Use `id_col=` (empty) to generate ids.

Copy vs pin: preflight prints one line, `pin: copy: <why>` (the table has a row filter or column mask, so step 1
copies it to an owner-only `ft_snapshot_<run>`) or `pin: version: <why>` (no copy; the run is pinned to the
table's Delta version). If you started it with `--no-wait`, read the line from the task output:

```bash
databricks jobs get-run <run_id> -o json | python3 -c 'import json,sys; print([t["run_id"] for t in json.load(sys.stdin)["tasks"]])'
databricks jobs get-run-output <task_run_id> -o json | python3 -c 'import json,sys,re
d=json.load(sys.stdin); print("\n".join(re.findall(r"^(?:pin: .*|preflight .*)$", d.get("logs") or "", re.M)) or d.get("error"))'
```

The app also joins a preflight already running with the same parameters (`max_concurrent_runs: 5`). Headless,
check first: `databricks jobs list-runs --job-id <preflight_job_id> --active-only -o json`.

## 6. Train (BILLS)

App: **Train...**, then **Start training (bills)**. Cost: `training tokens x price per 1M tokens / 1,000,000` from
step 4 (the 180-row demo on Muse Glimmer 30B was about $0.11), plus Databricks serverless compute while the job
waits (about 10 to 50 minutes on the demo table). State the estimate and get a yes.

Only one training run at a time (`max_concurrent_runs: 1`, and one Fireworks training session slot). Check:

```bash
databricks jobs list-runs --job-id <train_job_id> --active-only -o json
```

**Row-set check** (the app always does this): compute, as the requesting user, the row count and content
fingerprint of the table. Step 1 refuses to train if the job's identity reads different rows
(`row_check_failed` in `ft_runs`), so a run never trains on rows the user can't see:

```bash
sql "SELECT count(*), CAST(coalesce(sum(CAST(xxhash64(<prompt_col>, <response_col>) AS DECIMAL(38, 0))), 0) AS STRING)
     FROM <catalog>.<schema>.<table>"
```

Then start training with every parameter the app passes (`app/backend/runs.py` `train`):

```bash
databricks bundle run train --no-wait --params \
source_table=<catalog>.<schema>.<table>,id_col=<id_col>,prompt_col=<prompt_col>,response_col=<response_col>,\
base_model=accounts/fireworks/models/<model>,tokenizer=,renderer=,\
epochs=3,lora_rank=16,learning_rate=0.0001,batch_size=16,max_seq_len=4096,\
drop_snapshot=false,requested_by=<user-email>,expected_rows=<count>,expected_fingerprint=<fingerprint>
```

- `tokenizer=,renderer=` (empty) for every model except Muse Glimmer 30B; for Glimmer leave both out (the bundle
  defaults are its own).
- `drop_snapshot=true` drops `ft_snapshot_<run>` after lineage and register (no-copy runs have nothing to drop).
- `expected_rows` and `expected_fingerprint` are the two values from the query above. Leave both out to skip the
  check (only when the job identity and the user are the same person and that is fine with them).
- CLI-only extras the app doesn't send: `eval_fraction` (`auto` default, `0`, or a fraction such as `0.1`),
  `split_col` (a column whose value `eval` marks held-out rows), `register=false` (skip MLflow and the UC model).

`--no-wait` prints the run URL ending in `/runs/<run_id>`. That `run_id` is the run tag for everything below.

If a task fails, fix the cause, then rerun only the failed tasks on the same run (a new run gets a new tag):
`databricks jobs repair-run <run_id> --rerun-all-failed-tasks --no-wait`. Stop and hand back to the user on the
cases listed in AGENTS.md (too many long rows, tokenizer mismatch, missing privilege, Fireworks 401/403/429).

## 7. Watch progress (FREE)

App: the run page's Progress card and live lines. Databricks returns a serverless task's output only when it
ends, so each job appends progress rows to `$S.ft_progress` (keyed by the job run id) at most every 15 seconds per
phase. Poll every few minutes, not in a tight loop.

```bash
# Job and task states (QUEUED, RUNNING, TERMINATED; result SUCCESS, FAILED, SKIPPED)
databricks jobs get-run <run_id> -o json | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["state"])
for t in r["tasks"]: print(t["task_key"], t.get("attempt_number"), t["state"].get("life_cycle_state"), t["state"].get("result_state"), t["run_id"])'

# Latest live progress lines (also works for preflight, serve, gateway, teardown runs: use that job's run id)
sql "SELECT task, phase, message, pct, CAST(at AS STRING) FROM $S.ft_progress WHERE job_run = '<run_id>' ORDER BY at DESC LIMIT 5"

# The run's step log
sql "SELECT step, CAST(at AS STRING), details FROM $S.ft_runs WHERE run_tag = '<run_id>' ORDER BY at"

# Error and log tail of a failed task
databricks jobs get-run-output <task_run_id> -o json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("error")); print((d.get("logs") or "")[-4000:])'
```

A repaired run lists every attempt of a task; only the highest `attempt_number` counts. Recent runs (the app's
Training runs page): `databricks jobs list-runs --job-id <train_job_id> --limit 20 -o json`.

Done when `snapshot`, `train` and `lineage` are SUCCESS (and `register`, unless skipped) and `ft_runs` has a
`train_done` row with the model `accounts/<fireworks-account-id>/models/uc-loop-<run_id>`.

## 8. Training results (FREE)

App: the run page's Details, Training card (loss curve, checkpoints, **PROMOTED**), Run lineage, and the MLflow and
Unity Catalog links.

```bash
# Checkpoints: one row per sampler checkpoint; promoted = the one made the model, with why
sql "SELECT checkpoint, step, epoch, train_loss, checkpoint_eval_loss, eval_loss, promoted, pick_reason
     FROM $S.ft_checkpoints WHERE run_tag = '<run_id>' ORDER BY step"

# Loss curves (train/loss, eval/loss, checkpoint_eval/loss)
sql "SELECT name, step, value FROM $S.ft_metrics WHERE run_tag = '<run_id>' ORDER BY name, step"

# Settings, data pin and outcome
sql "SELECT step, details FROM $S.ft_runs WHERE run_tag = '<run_id>' AND step IN ('snapshot', 'train_start', 'train_done', 'registered')"

# MLflow run and UC model version (the registered row has mlflow_run_url, model_url, version)
databricks model-versions list $S.fireworks_ft_model -o json
databricks model-versions get-by-alias $S.fireworks_ft_model champion -o json
```

The `snapshot` row says how the data was pinned (`mode`: `copy` with `snapshot` and `snapshot_version`, or
`version` with `source_version`), with `sha256`, `row_count` and `row_check`. Measured training cost:
`train_tokens` (in `train_start`) `x price per 1M / 1,000,000`.

## 9. Compare runs (FREE)

App: **Compare**, 2 to 4 runs side by side.

```bash
sql "WITH r AS (SELECT run_tag, step, details FROM $S.ft_runs WHERE run_tag IN ('<run_a>', '<run_b>')
       QUALIFY row_number() OVER (PARTITION BY run_tag, step ORDER BY at DESC) = 1)
     SELECT s.run_tag, get_json_object(s.details, '\$.base_model') AS base_model,
       get_json_object(s.details, '\$.rows') AS rows, get_json_object(s.details, '\$.epochs') AS epochs,
       get_json_object(s.details, '\$.lora_rank') AS lora_rank, get_json_object(s.details, '\$.train_tokens') AS train_tokens,
       get_json_object(d.details, '\$.train_seconds') AS train_seconds, get_json_object(d.details, '\$.final_loss') AS final_loss,
       get_json_object(d.details, '\$.final_eval_loss') AS final_eval_loss,
       get_json_object(d.details, '\$.promoted_checkpoint') AS promoted,
       get_json_object(o.details, '\$.outcome') AS serve_outcome, get_json_object(o.details, '\$.ready_seconds') AS ready_seconds
     FROM r s LEFT JOIN r d ON d.run_tag = s.run_tag AND d.step = 'train_done'
     LEFT JOIN r o ON o.run_tag = s.run_tag AND o.step = 'serve_outcome'
     WHERE s.step = 'train_start'"
```

Cost per run: `train_tokens x the model's usd_per_m / 1,000,000` (prices in `app/backend/models.py`). Smoke test
answers: the `answers` field of the run's `serve` row. Eval loss near zero together with training loss near zero
means memorization. Note: the newest `serve_outcome` can be a later free plan; the app prefers the newest real
deploy attempt (`served` or `failed`).

## 10. Deploy: plan (FREE), smoke test and keep up (BILLS)

App: Get an endpoint, step 2 **Deploy and keep up...**, and the **Deploy** menu: **Plan (pick a shape)**,
**Deploy + smoke test, then delete...**.
Check the run's base model `serve_path` first (step 3): don't deploy `none` or `serverless_lora`; for `untested`,
tell the user it may fail (a failed deployment is deleted automatically).

```bash
# Plan: picks the shape with the fewest GPUs (live merge, then addon); creates nothing
databricks bundle run serve --params run_tag=<run_id>
```

The plan prints `Plan: live merge on <n> x <GPU> ..., about $<cost> per 30 minutes while a replica runs` and
writes `serve_plan` and `serve_outcome` (`planned` or `no_shape`) rows. Cost formula for the next two:
`GPUs x $8.00 per GPU hour (H200 list price, November 2026) x hours a replica runs`. A deploy takes about 4 to 7
minutes to READY; the job gives up after 30 minutes.

```bash
# BILLS, real use: deploy and keep up for callers (needed for step 11). Bills whenever a replica runs (1 GPU: about
# $4 per 30 minutes); scales to zero after 10 idle minutes ($0 while idle, the next call waits about 3 to 4 minutes);
# Fireworks deletes it after 7 days with no traffic
databricks bundle run serve --params run_tag=<run_id>,confirm=--confirm,keep=--keep

# BILLS, test: deploy, send 3 prompts, delete (about 10 to 15 minutes of 1 GPU for Glimmer: roughly $1.50 to $2)
databricks bundle run serve --params run_tag=<run_id>,confirm=--confirm
```

`min_replicas=1` (CLI only) keeps a replica warm all the time: `$8.00 x GPUs x 24` per day. Don't pass it without
an explicit ask.

Results:

```bash
sql "SELECT step, CAST(at AS STRING), details FROM $S.ft_runs WHERE run_tag = '<run_id>'
     AND step IN ('serve_plan', 'deploy_start', 'serve', 'serve_failed', 'deploy_deleted', 'serve_outcome') ORDER BY at"
```

The `serve` row has `deployment`, `target` (`<model>#<deployment>`, what the gateway needs), `ready_seconds` and the
three `answers`.

## 11. Register in Unity Catalog: Unity Gateway (FREE, exposes spend)

App: Get an endpoint, step 3, **Connect to Unity Gateway...**. Creating or repointing the gateway is free, but
afterwards anyone with `EXECUTE` on `$S.fireworks_ft_chat` can spend the Fireworks key through this deployment
(rate-limited to 60 requests per minute, every call logged to `$S.fireworks_ft_chat_payload`). Say that to the user
and get a yes before `confirm`. The run needs a kept deployment (step 10 with `keep=--keep`).

```bash
databricks bundle run gateway --params run_tag=<run_id>                     # plan: what it would create or repoint
databricks bundle run gateway --params run_tag=<run_id>,confirm=--confirm   # after the user's yes
```

The job runs as the job identity (`src/gateway_connect.py`): first time it creates the provider service
`fireworks_ft_provider` (base URL `https://api.fireworks.ai/inference/v1`, the key by secret reference only) and the
model service `fireworks_ft_chat` with an inference table and a rate limit; later it repoints only the target. The
terminal alternative is `scripts/gateway_setup.sh` (AGENTS.md, Run order).

Where it routes now (the app's **Check now**; the CLI user can read it directly):

```bash
databricks ai-gateway get-model-service model-services/$S.fireworks_ft_chat -o json | python3 -c 'import json,sys
d=json.load(sys.stdin); print([x["external_model_config"]["target"]["model"] for x in d["config"]["routing"]["destinations"] if x.get("external_model_config")])'
```

**The endpoint to hand an application** (the app's Your endpoint card):

| | |
| --- | --- |
| Base URL | `https://<workspace-host>/ai-gateway/openai/v1` (OpenAI-compatible) |
| Model | `<catalog>.<schema>.fireworks_ft_chat` |
| Auth | A Databricks token of the caller: a user's OAuth token, or a service principal's OAuth token for apps. Never the Fireworks key |
| Grant | `EXECUTE` on the model service, plus `USE CATALOG` and `USE SCHEMA`. Never on the provider service |
| Logged to | `<catalog>.<schema>.fireworks_ft_chat_payload` |

```bash
# Grant (ask first; say who will be able to spend the key)
databricks grants update model_service $S.fireworks_ft_chat --json '{"changes": [{"principal": "<group-or-user>", "add": ["EXECUTE"]}]}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="https://<workspace-host>/ai-gateway/openai/v1", api_key="<databricks-token>")
r = client.chat.completions.create(model="<catalog>.<schema>.fireworks_ft_chat",
                                   messages=[{"role": "user", "content": "What is 6 * 7?"}])
print(r.choices[0].message.content)
```

Chat (the app's Chat card; BILLS only as the running deployment already does):

```bash
UC_SCHEMA=$S python3 scripts/query_gateway.py --run-tag <run_id> "<a question from your data>"
```

`--run-tag` sends the same request tag keys as the app's chat (`application`, here `fireworks-ft-cli`, and
`run_tag`), so the calls count in the run's usage (section 12). Without it the calls are logged but untagged.

A 502/503 means the deployment scaled to zero; retry after about 4 minutes.

## 12. Governance (FREE)

App: the run page's **Governance** tab.

**What this run built** (the chain): the `snapshot`, `train_start`, `train_done`, `lineage`, `registered`,
`champion_moved`, `serve`, `gateway` and `teardown` rows of the run in `ft_runs` (step 7's query), plus:

```bash
# Lineage: the external metadata object for the model, and its upstream edges (source table, and snapshot when copied)
databricks api get /api/2.0/lineage-tracking/external-metadata/fireworks_model_uc_loop_<run_id>
databricks api get '/api/2.0/lineage-tracking/external-lineage?object_info.external_metadata.name=fireworks_model_uc_loop_<run_id>&lineage_direction=UPSTREAM'

# Which UC version is champion now
databricks model-versions get-by-alias $S.fireworks_ft_model champion -o json
```

Gaps the app flags: no `snapshot` row; `train_done` without `lineage` (re-run lineage); fewer edges than expected
(2 for a copy, 1 for a version pin); `train_done` without `registered` (re-register).

**Usage through Unity Gateway** (calls tagged with this run; read as you, so your grants on the inference table
apply):

```bash
sql "SELECT count(*), CAST(max(event_time) AS STRING), count(DISTINCT requester), percentile_approx(latency_ms, 0.5),
     count_if(status_code >= 400) FROM $S.fireworks_ft_chat_payload WHERE request_tags['run_tag'] = '<run_id>'"
sql "SELECT requester, CAST(event_time AS STRING), status_code, latency_ms,
     substr(get_json_object(request, '\$.messages[0].content'), 1, 120)
     FROM $S.fireworks_ft_chat_payload WHERE request_tags['run_tag'] = '<run_id>' ORDER BY event_time DESC LIMIT 10"
```

Drop the `WHERE` to see all calls to the service.

**Audit log**: every `ft_runs` row of the run with `get_json_object(details, '$.requested_by')`, and the progress
lines: `sql "SELECT task, phase, message, CAST(at AS STRING), job_run FROM $S.ft_progress WHERE run_tag = '<run_id>' ORDER BY at DESC LIMIT 50"`.

**Actions** (each free; confirm with the user anyway, as the app does):

```bash
# Re-run lineage: only the lineage task of the original train run. A run repaired before needs the latest repair id
databricks jobs get-run <run_id> --include-history -o json | python3 -c 'import json,sys
h=[x["id"] for x in json.load(sys.stdin).get("repair_history") or [] if x.get("type") == "REPAIR"]; print(h[-1] if h else "none")'
databricks jobs repair-run <run_id> --json '{"rerun_tasks": ["lineage"]}' --no-wait            # add --latest-repair-id <id> if one printed

# Re-register: a new UC version for the run (older ones get a deprecated tag); moves champion to it
databricks jobs run-now <register_job_id> --json '{"job_parameters": {"run_tag": "<run_id>", "new_version": "--new-version", "reason": "<why>"}}'

# Backfill curves and checkpoints of an old run from its train log (CLI only)
databricks bundle run register --params run_tag=<run_id>,from_log=--from-log

# Make champion: move the alias to a version of this run (refuses a version of another run)
databricks bundle run champion --params run_tag=<run_id>,version=<n>,requested_by=<user-email>
```

Connect gateway: step 11. Tear down: step 13.

## 13. Tear down, and what a run left behind

App: **What this run left behind**, **Check (free)**, and **Actions**, **Tear down...**. Teardown is not a step of
a run: it is an optional deletion for when the user is done with a deployment (after a test, or when a newer model
replaces it), and it needs their OK like any delete.

```bash
# FREE, deletes nothing: snapshot table, deployments and their state, UC versions, MLflow run (a `leftovers` row)
databricks bundle run teardown --params run_tag=<run_id>,list_only=--list-only

# Deletes this run's Fireworks deployments (only those recorded in its deploy_start rows). Ask first. If the gateway
# points at one of them, the endpoint stops answering until you deploy and connect again (check step 11 first)
databricks bundle run teardown --params run_tag=<run_id>
```

Everything else (the Fireworks model, snapshot tables, UC versions, gateway services, external metadata, the secret,
the bundle) stays until the user asks: README, "Clean up" lists each with its command.

## 14. App vs CLI: what differs

Everything the app does has a command above. Differences to know:

| App does | Headless |
| --- | --- |
| Computes the row-set check as you before Train | Run the fingerprint query (step 6) and pass both values; leaving them out skips the check |
| Blocks Deploy for `none` / `serverless_lora` models, warns on `untested`, blocks unavailable models | Check `serve_path` and `fw_models` yourself (step 3) |
| Joins a running preflight or lookup, says when train or serve is busy | `jobs list-runs --active-only` first; a second run of a busy job is SKIPPED |
| Chat tags each call with `run_tag`, so Governance usage counts it per run | `scripts/query_gateway.py --run-tag <run_id>` sends the same tag keys. From your own client, send the header `Databricks-Ai-Gateway-Request-Tags: {"application": "<your-app>", "run_tag": "<run_id>"}` |
| Fills `requested_by` with the signed-in user | Pass `requested_by=<user-email>` on train, serve, gateway, champion |
| Deep links (Catalog Explorer, MLflow, job run, Fireworks console) | `mlflow_run_url` and `model_url` in the `registered` row, the run URL from `--no-wait`, `https://app.fireworks.ai/models/<fireworks-account-id>/uc-loop-<run_id>` |

CLI-only: `eval_fraction`, `split_col`, `register=false` on train; `min_replicas` on serve; `from_log` on register;
`scripts/test_models.py --confirm` (train several models in a row, serve opt-in, always tear down).
