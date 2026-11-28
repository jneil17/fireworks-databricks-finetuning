# Fireworks fine-tuning on Databricks Unity Catalog

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Fine-tune a [Fireworks](https://fireworks.ai) model on data governed by Unity Catalog, driven entirely by
Databricks jobs, then serve it to your Databricks users through Unity Gateway. The source table stays in Unity
Catalog, and its row filter and column mask apply to the training read. No dataset is uploaded or stored in
Fireworks: the training rows are streamed to the Fireworks Training API as tokenized batches during the run.
Lineage from the source table to the trained model lands back in Unity Catalog.

Only need to serve an off-the-shelf Fireworks model with Unity Catalog governance? See the companion repo,
[fireworks-databricks-serving](https://github.com/jneil17/fireworks-databricks-serving).

![Overview: your Unity Catalog data feeds a Databricks job, Fireworks trains and deploys the model, your users call it through Unity Gateway, and Unity Catalog records every step](docs/overview.png)

## How it works

| Step | Job | What it does |
| --- | --- | --- |
| Setup (optional) | `setup` | Creates a demo table, `sft_governed`: 200 arithmetic Q&A rows, a row filter that only returns `split = 'train'`, and an email column mask |
| 0. Preflight | `preflight` | Checks the job can reach `api.fireworks.ai`, the key works, the base model is ready, and how many rows the row filter lets through. No Fireworks cost |
| 1. Snapshot | `train` | Copies `id, prompt, response` from the governed table into `ft_snapshot_<run>` and records the versions and a sha256. Tables with filters or masks don't allow time travel, so the copy is what pins the data |
| 2. Train | `train` | Re-checks the sha256, then runs LoRA SFT on Fireworks serverless training with the [training cookbook](https://github.com/fw-ai-external/cookbook), streaming token batches. Closes the training session afterwards |
| 3. Lineage | `train` | Registers the model as an external metadata object and writes lineage edges from the source table and the snapshot, with the run facts on the edges |
| 4. Serve | `serve` | Picks the deployment shape with the fewest GPUs that fits the model, deploys it (scales to zero when idle), sends test prompts. Prints a plan only, unless you pass `confirm=--confirm` |
| 5. Gateway | `scripts/gateway_setup.sh` | Creates or repoints the Unity Gateway provider and model service at the new deployment |
| 6. Teardown | `teardown` | Deletes the deployments a run recorded in `ft_runs` |

Every step appends a row to `ft_runs` (run tag, step, timestamp, details), so one query shows a whole run.

The [detailed architecture diagram](docs/architecture.png) shows every table, job, secret and API call.

## Terms

- **LoRA SFT:** supervised fine-tuning that trains a small adapter on top of the base model instead of all its
  weights. Cheaper and faster; the result is served on top of the base model.
- **Tokenizer, renderer:** how a chat is turned into tokens for a given model. Each base model has its own; the
  train step checks they match.
- **Deployment shape:** a Fireworks hardware configuration (GPU type and count) for serving a model.
- **Live merge vs addon:** two ways to serve a LoRA; merged into its own deployment, or loaded onto a shared base
  model deployment. The serve job tries live merge first.
- **External metadata:** a Unity Catalog entry for something outside Databricks (here, the Fireworks model), so
  lineage can point at it.
- **Provider service, model service:** the two Unity Gateway objects; the provider holds the Fireworks endpoint
  and key reference, the model service is what callers address, with the rate limit, inference table and access
  check. The [serving repo](https://github.com/jneil17/fireworks-databricks-serving) explains them in more depth.

## Prerequisites

- **Databricks:** a workspace with Unity Catalog and serverless jobs. For serving through the gateway, a region
  where [Unity Gateway](https://docs.databricks.com/aws/en/ai-gateway/) is available.
- **Privileges:** `USE CATALOG` plus `CREATE SCHEMA` on a catalog (or a schema you own); `SELECT` on your source
  table; `CREATE TABLE` in the schema (snapshots and the `ft_runs` log); `CREATE FUNCTION` for the demo table
  only; `CREATE EXTERNAL METADATA` on the metastore for lineage (optional, see Troubleshooting in AGENTS.md);
  `CREATE SECRET` in the schema for the key; `CREATE SERVICE` in the schema for the gateway step.
- **Network:** serverless compute needs outbound access to `api.fireworks.ai`, and to `github.com` and
  `pypi.org` to install the training cookbook.
- **CLI:** a recent [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html) with the `bundle`
  and `secrets-uc` commands, logged in with OAuth (`databricks auth login --host <workspace-url> --profile <name>`).
  Tested with v1.27.0. Python 3.9 or newer locally for `scripts/`.
- **Fireworks:** an [account](https://app.fireworks.ai) and an
  [API key](https://app.fireworks.ai/settings/users/api-keys). Your account id is shown in the console
  settings and in every model path, `accounts/<account-id>/models/...`.

## Quick start

```bash
git clone https://github.com/jneil17/fireworks-databricks-finetuning.git
cd fireworks-databricks-finetuning

export DATABRICKS_CONFIG_PROFILE=<profile>                 # the CLI profile for your workspace (OAuth login)

# 1. A schema for the loop, and the Fireworks key as a Unity Catalog secret in it
databricks schemas create fireworks_ft <catalog>            # skip if it exists
bash scripts/store_fireworks_key.sh <catalog>.fireworks_ft  # prompts for the key (hidden); jobs read it at run time

# 2. Deploy the jobs (uploads src/ and creates five serverless jobs)
databricks bundle validate --strict --var="catalog=<catalog>" --var="fw_account=<fireworks-account-id>"
databricks bundle deploy --var="catalog=<catalog>" --var="fw_account=<fireworks-account-id>"

# 3. Run
databricks bundle run setup        # optional: demo table <catalog>.<schema>.sft_governed
databricks bundle run preflight    # free check
databricks bundle run train        # snapshot -> train -> lineage, about 50 minutes with the default model
```

Set the variables once instead of on every command with `export BUNDLE_VAR_catalog=<catalog>
BUNDLE_VAR_fw_account=<id>`, or fill in `.env` from `.env.example` and load it with
`set -a; source .env; set +a` (the CLI doesn't read `.env` itself). All variables and defaults are in
[`databricks.yml`](databricks.yml).

See what happened:

```sql
SELECT * FROM <catalog>.<schema>.ft_runs ORDER BY at DESC;
```

## Bring your own data

Skip `setup` and point `source_table` at your table:

```bash
databricks bundle deploy --var="catalog=<catalog>" --var="fw_account=<id>" --var="source_table=<catalog>.<schema>.<table>"
databricks bundle run preflight
```

What the table needs:

- A **Delta table**, not a view (step 1 pins the data by its version history). It can live in any catalog and
  schema; give the full `catalog.schema.table`.
- Columns **`id`** (int or bigint, unique), **`prompt`** and **`response`** (string, not null). Each row becomes one
  training example: a user message (`prompt`) and the assistant reply to learn (`response`). Multi-turn chats and
  system prompts aren't supported by this loop.
- Rows up to `max_seq_len` tokens (default 4096). Longer rows are dropped by the trainer; the train step stops if
  more than 20% would be.

If your columns are named differently, or you need to filter, copy them into a new table in a schema you control
(the copy keeps whatever your row filters let you see, so keep that schema restricted):

```sql
CREATE TABLE <catalog>.<schema>.sft_source AS
SELECT row_number() OVER (ORDER BY created_at) AS id, question AS prompt, answer AS response
FROM <your_table>
WHERE question IS NOT NULL AND answer IS NOT NULL;
```

`preflight` checks all of this (table type, columns, types, nulls, duplicate ids) and prints a rough token count,
so run it before `train`.

### Size, time and cost

Training cost is about `rows x tokens per row x epochs x price per 1M tokens`. Muse Glimmer 30B was $5.86 per 1M
training tokens in November 2026, so the 180-row demo (about 18,000 tokens for 3 epochs) cost about $0.11; see
[current prices](https://docs.fireworks.ai/fine-tuning/training-api/serverless). The demo's train task took about
47 minutes on Muse Glimmer 30B and 8 minutes on Qwen 3.6 35B A3B. For large tables, raise
`train_timeout_seconds` (default 7200). Steps 1 and 2 collect the rows on the job's driver, so this loop suits
tables up to roughly hundreds of thousands of rows; beyond that, sample or split.

## Choosing a base model

The default is Muse Glimmer 30B (`accounts/fireworks/models/muse-glimmer-30b`), the model the full loop was
tested with, including serving. To use another model, pick one that supports
[serverless training](https://docs.fireworks.ai/fine-tuning/training-api/serverless), and set `tokenizer` and
`renderer` to `""` so they match it:

```bash
databricks bundle deploy --var="catalog=<catalog>" --var="fw_account=<id>" \
  --var="base_model=accounts/fireworks/models/qwen3p6-35b-a3b" --var="tokenizer=" --var="renderer="
```

The tokenizer then comes from the cookbook's table for that model, and the chat template (renderer) is inferred
from it. The train step refuses to run if the tokenizer or renderer belongs to a different model.

## Training settings

Change these with `--var` on `bundle deploy` (defaults in brackets): `epochs` [3], `lora_rank` [16],
`learning_rate` [1e-4], `batch_size` [16], `max_seq_len` [4096], `train_timeout_seconds` [7200]. Each run
records its settings in the `train_start` row of `ft_runs`.

## Checking the result

The `serve` job sends three prompts from your data to the deployed model and logs the answers, a smoke test, not
an evaluation (those rows were trained on). To evaluate properly, hold out rows from training and compare base and
fine-tuned answers on them; the [Fireworks training cookbook](https://github.com/fw-ai-external/cookbook) has
evaluation options for the SFT recipe used here (`evaluation_dataset`, generation evals).

## Serve it

The run tag is the `train` job's run id (the `run_tag` column in `ft_runs`).

```bash
databricks bundle run serve --params run_tag=<run_id>                        # plan only: creates nothing
databricks bundle run serve --params run_tag=<run_id>,confirm=--confirm      # deploy, test 3 prompts, delete
```

To keep the deployment up for callers, add `keep=--keep`. It then bills GPU time whenever a replica runs (it
scales to zero after 10 idle minutes), until you run `teardown`:

```bash
databricks bundle run serve --params run_tag=<run_id>,confirm=--confirm,keep=--keep
```

Then put it behind Unity Gateway, using the `target` from the serve job's output:

```bash
export UC_SCHEMA=<catalog>.<schema>        # the provider references the same fireworks_api_key secret
bash scripts/gateway_setup.sh "accounts/<id>/models/uc-loop-<run_id>#accounts/<id>/deployments/<deployment>"
python3 scripts/query_gateway.py "What is 6 * 7?"
```

Callers use their Databricks identity and need `EXECUTE` on the model service (plus `USE CATALOG` and
`USE SCHEMA`). Don't grant `EXECUTE` on the provider service: callers could then call it directly and skip the
model service's rate limit and inference table. The Fireworks key stays inside the gateway, and every call lands in the inference table
`fireworks_ft_chat_payload`. OpenAI-compatible clients work:

```python
from openai import OpenAI
client = OpenAI(base_url="https://<workspace-host>/ai-gateway/openai/v1", api_key="<databricks-token>")
client.chat.completions.create(model="<catalog>.<schema>.fireworks_ft_chat",
                               messages=[{"role": "user", "content": "What is 6 * 7?"}])
```

## Clean up

Each of these deletes something; run only what you want gone.

```bash
databricks bundle run teardown --params run_tag=<run_id>     # Fireworks deployments recorded for the run
databricks ai-gateway delete-model-service model-services/<catalog>.<schema>.fireworks_ft_chat
databricks ai-gateway delete-model-provider-service model-provider-services/<catalog>.<schema>.fireworks_ft_provider
databricks bundle destroy --var="catalog=<catalog>" --var="fw_account=<id>"   # the five jobs and the uploaded code
```

These stay until you remove them: the fine-tuned model in your Fireworks account (Custom Models), the snapshot
tables `ft_snapshot_<run>`, `ft_runs`, the inference table `fireworks_ft_chat_payload`, the external metadata
object `fireworks_model_<model>` (deleting it also deletes its lineage edges), and the Unity Catalog secret
`<catalog>.<schema>.fireworks_api_key` (`databricks secrets-uc delete-secret ...`).

## Running it in production

The `dev` target deploys jobs that run as you. For anything shared, add a `prod` target that runs as a service
principal, so jobs and gateway services don't depend on a person:

```yaml
targets:
  prod:
    mode: production
    workspace: {profile: <prod-profile>}
    run_as: {service_principal_name: <sp-application-id>}
```

The service principal needs `USE CATALOG` and `USE SCHEMA`, `SELECT` on the source, `CREATE TABLE` in the
schema, and `READ SECRET` on the key's secret
(`databricks grants update secret <catalog>.<schema>.fireworks_api_key --json '{"changes": [{"principal": "<sp>", "add": ["READ_SECRET"]}]}'`).
This repo was tested with the `dev` target only; whether `READ SECRET` alone is enough for a job to read the value
(the CLI help also mentions owner or `MANAGE`) is untested.

## What it costs

| Step | Cost |
| --- | --- |
| Setup, preflight, snapshot, lineage | A few minutes of Databricks serverless compute; no Fireworks cost |
| Train | Fireworks serverless training, per training token (about 18,000 tokens for the demo table), plus Databricks serverless compute while the job waits |
| Serve | Fireworks GPU time per second while a replica runs (1x H200 was $8.00 per hour in November 2026). Scales to zero after 10 idle minutes |
| Gateway | Creating services is free; requests bill as served |

Check current prices at [fireworks.ai/pricing](https://fireworks.ai/pricing). The serve job creates nothing
without `confirm=--confirm`, stops waiting for the deployment after 30 minutes, and deletes it at the end unless
you pass `keep=--keep`. A deployment that fails or never answers is deleted even with `keep=--keep`.

## Gotchas

- **Cold starts.** After 10 idle minutes the deployment scales to zero. The next call gets a 502/503 while a
  replica starts (about 3 to 4 minutes). Fireworks deletes deployments with min replicas 0 after 7 days with
  no traffic; rerun `serve` and `gateway_setup.sh` to bring it back.
- **`endpoint_route` is required.** The provider's `base_url` is `https://api.fireworks.ai/inference/v1` and
  its target carries `endpoint_route: chat/completions`. Without it Fireworks answers `404 Path not found`.
- **Not every LoRA serves both ways.** In our tests a Qwen 3.6 LoRA did not come up with live merge while Muse
  Glimmer 30B did; the serve job falls back to addon serving on a base deployment.
- **The training dependency is pinned, its dependencies are not.** `databricks.yml` pins the cookbook to a
  commit; the packages it pulls in (`fireworks-ai`, `torch` and others) resolve to ranges at install time.
- **Snapshots are unfiltered copies.** Keep the schema restricted, or drop snapshots after training.

More, with numbers from the test runs: [docs/findings.md](docs/findings.md).

## What it looks like

| | |
| --- | --- |
| ![Governed source table with a column mask on email](docs/screenshots/01_governed_source_table.jpg) | ![Job run: snapshot, train, lineage succeeded](docs/screenshots/02_job_run_snapshot_train_lineage.jpg) |
| Source table: column mask on `email`, row filter on `split` | The `train` job: snapshot 1 min, train 47 min, lineage 18 s |
| ![Lineage graph from the governed table to the Fireworks model](docs/screenshots/03_lineage_graph.jpg) | ![The fine-tuned LoRA in the Fireworks console](docs/screenshots/04_fireworks_lora_model.jpg) |
| Lineage: `sft_governed` -> snapshot -> Fireworks model | The trained LoRA in Fireworks, created by the Databricks job |
| ![Unity Gateway model service with inference table and rate limit](docs/screenshots/05_gateway_model_service.jpg) | ![Gateway metrics during a 20-minute load](docs/screenshots/06_gateway_metrics_load.jpg) |
| The model service in Unity Gateway | Gateway metrics, 10 requests per minute |

## Layout

```
README.md                    this file
AGENTS.md                    instructions for coding agents (CLAUDE.md points here)
databricks.yml               the jobs, as a Databricks Asset Bundle
.env.example                 settings for the local gateway scripts
src/
  fwdbx.py                   shared settings (from job flags) and helpers
  setup_source_table.py      optional demo table with a row filter and a column mask
  step0_preflight.py ... step5_teardown.py
scripts/
  gateway_setup.sh           create or repoint the Unity Gateway services
  query_gateway.py           chat requests through the gateway
  gateway_load.py            steady test traffic
  _gateway.py                shared auth and request helper
docs/
  overview.svg / .png        one-glance diagram (SVG is the source)
  architecture.svg / .png    detailed diagram
  findings.md                what we tested and what happened
  screenshots/               redacted UI captures
```

## License

[Apache 2.0](LICENSE)
