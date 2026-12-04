# Fireworks fine-tuning on Databricks Unity Catalog

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Fine-tune a [Fireworks](https://fireworks.ai) model on data governed by Unity Catalog, driven entirely by
Databricks jobs, then serve it to your Databricks users through Unity Gateway. The source table stays in Unity
Catalog, and its row filter and column mask apply to the training read. No dataset is uploaded or stored in
Fireworks: the training rows are streamed to the Fireworks Training API as tokenized batches during the run.
Lineage from the source table to the trained model lands back in Unity Catalog.

Never used Fireworks? Start with [New to Fireworks](#new-to-fireworks) (account, billing, key). Stuck? See
[Get help](#get-help).

## Two ways to run it

1. **Headless, with a coding agent.** Open this repo in Claude Code, Codex, Cursor or your IDE's agent and say what
   you want ("fine-tune on my table", "deploy run 123", "compare my last two runs"). [AGENTS.md](AGENTS.md) tells it
   how to check your data, ask before spending, and run every step; [docs/headless.md](docs/headless.md) has each
   command, so you can also run them yourself.
2. **The Databricks App.** A UI for the same jobs: pick a table, preview, train, watch, deploy, chat, govern. See
   [Run it from the app](#run-it-from-the-app) and the step-by-step [docs/runbook-app.md](docs/runbook-app.md).

Both use the same jobs and tables, so you can mix them: train from an agent, look at the run in the app. How the
jobs drive Fireworks and Databricks, for building your own: [docs/orchestration.md](docs/orchestration.md).

Only need to serve an off-the-shelf Fireworks model with Unity Catalog governance? See the companion repo,
[fireworks-databricks-serving](https://github.com/jneil17/fireworks-databricks-serving).

![Overview: your Unity Catalog data feeds a Databricks job, Fireworks trains and deploys the model, your users call it through Unity Gateway, and Unity Catalog records every step](docs/overview.png)

## Walkthrough

One run from a governed table to a governed endpoint, in the order it happens. About 10 minutes to read; the
sections below have the detail.

**The picture.** Everything left of the line runs in your Databricks workspace; Fireworks only trains and serves.
The App and a coding agent start the same jobs.

![Reference architecture: a Databricks App or a coding agent starts serverless jobs in your workspace; Fireworks trains and serves; Unity Gateway and Unity Catalog govern every call](docs/architecture.png)

**1. Start from a governed table.** Any Unity Catalog Delta table with an id, a prompt and a response (or columns
you map to them). Its row filter and column mask apply to the training read, so the model only sees what the job
identity is allowed to see. Here the email column is masked and only `split = 'train'` rows are visible.

![Governed source table with a column mask on email](docs/screenshots/01_governed_source_table.jpg)

**2. Install once.** Store your Fireworks key in a Unity Catalog secret, then deploy the bundle: it creates the
jobs and the app, and costs nothing until you train ([Quick start](#quick-start)).

```bash
bash scripts/store_fireworks_key.sh <catalog>.<schema>      # prompts for the key, hidden; or Catalog Explorer
databricks bundle deploy --var="catalog=<catalog>" --var="fw_account=<fireworks-account-id>" --var="warehouse_id=<warehouse-id>"
```

**3. Pick how you drive it.** In the app: pick the table, map columns, choose a model and see the cost
([Run it from the app](#run-it-from-the-app)). Or open the repo in a coding agent and say "fine-tune on
`<catalog>.<schema>.<table>`": [AGENTS.md](AGENTS.md) has it check the table, run preflight and ask before
anything bills.

**4. Preflight, free.** Checks the key, the account, the base model, the table (rows, ids, nulls, size) and
whether the run can pin a Delta version or needs a snapshot copy. It lists every problem with its fix.

**5. Train.** One job: pin the exact rows (sha256), stream token batches to Fireworks serverless training (LoRA
SFT), score checkpoints on held-out rows and promote the best, then write lineage. The demo table trains in about
10 to 50 minutes depending on the model.

![Job run: snapshot, train, lineage succeeded](docs/screenshots/02_job_run_snapshot_train_lineage.jpg)

**6. See where the model came from.** Unity Catalog lineage runs from the source table through the snapshot to
the Fireworks model, and each run gets an MLflow run and a UC model version.

![Lineage graph from the governed table to the Fireworks model](docs/screenshots/03_lineage_graph.jpg)

![The fine-tuned LoRA in the Fireworks console](docs/screenshots/04_fireworks_lora_model.jpg)

**7. Deploy and register it in Unity Catalog.** Deploy and keep up a Fireworks deployment (it scales to zero
after 10 idle minutes), then point a Unity Gateway model service at it. Who can call it is an `EXECUTE` grant;
calls are rate limited and logged.

![Unity Gateway model service with inference table and rate limit](docs/screenshots/05_gateway_model_service.jpg)

**8. Use it and audit it.** Your users call `<catalog>.<schema>.fireworks_ft_chat` with their Databricks identity
(app chat, SDK, curl). Every call lands in the inference table with requester, latency, request and response.

![Gateway metrics during a 20-minute load](docs/screenshots/06_gateway_metrics_load.jpg)

**9. Clean up when you're done.** `teardown` deletes a deployment; `teardown list_only` shows what a run left
behind ([Clean up](#clean-up)). What each step costs: [What it costs](#what-it-costs).

## How it works

| Step | Job | What it does |
| --- | --- | --- |
| Setup (optional) | `setup` | Creates a demo table, `sft_governed`: 200 arithmetic Q&A rows, a row filter that only returns `split = 'train'`, and an email column mask |
| 0. Preflight | `preflight` | Checks the job can reach `api.fireworks.ai`, the key works, the base model is ready, and how many rows the row filter lets through. No Fireworks cost |
| 1. Snapshot | `train` | Pins the rows `id, prompt, response` and records a sha256. A source with a row filter or column mask is copied into an owner-only `ft_snapshot_<run>` (such tables don't allow time travel); a source with neither is not copied, and its Delta version is recorded instead (see [Snapshot permissions and cleanup](#snapshot-permissions-and-cleanup)) |
| 2. Train | `train` | Re-checks the sha256, then runs LoRA SFT on Fireworks serverless training with the [training cookbook](https://github.com/fw-ai-external/cookbook) recipe, streaming token batches. Scores the checkpoints on held-out eval rows, promotes the best one (lowest eval loss) to the model, then closes the training session |
| 3. Lineage | `train` | Registers the model as an external metadata object and writes lineage edges from the source table and the snapshot, with the run facts on the edges |
| 4. Register | `train` (or `register`) | Logs an MLflow run (parameters, loss curves, checkpoints, the pinned data as input) and a Unity Catalog model version, alias `champion`. Skip with `register=false` |
| 5. Serve | `serve` | Picks the deployment shape with the fewest GPUs that fits the model and deploys it. For real use keep it up (`keep=--keep`, the app's **Deploy and keep up**): it scales to zero after 10 idle minutes ($0 while idle, about 3 to 4 minutes to wake) and Fireworks deletes it after 7 days with no traffic. Without `keep` it is a test: deploy, three prompts, delete. Prints a plan only, unless you pass `confirm=--confirm` |
| 6. Gateway | `gateway` (or `scripts/gateway_setup.sh`) | Creates or repoints the Unity Gateway provider and model service at the kept deployment (the app's **Register in Unity Catalog**) |

Clean-up is not part of a run: when you're done with a deployment (after a test, or when a newer model replaces
it), the optional `teardown` job deletes the deployments a run recorded in `ft_runs`, behind a confirm. See
[Clean up](#clean-up).

Every step appends a row to `ft_runs` (run tag, step, timestamp, details), so one query shows a whole run.
While a job runs it also appends short progress lines to `ft_progress` (job run id, task, phase, message, percent),
at most one every 15 seconds within a phase, because Databricks returns a serverless task's output only when it
ends. The app shows the latest five on the run page.

The [detailed architecture diagram](docs/architecture.png) shows every table, job, secret and API call.

## Terms

- **LoRA SFT:** supervised fine-tuning that trains a small adapter on top of the base model instead of all its
  weights. Lower cost and faster to train; the result is served on top of the base model.
- **Tokenizer, renderer:** how a chat is turned into tokens for a given model. Each base model has its own; the
  train step checks they match.
- **Serverless training:** Fireworks' shared trainer for LoRA, billed per token; you don't pick or hold GPUs
  ([docs](https://docs.fireworks.ai/fine-tuning/training-api/serverless)).
- **Deployment, replica:** an on-demand deployment is a set of GPUs Fireworks runs for your model; each copy of the
  model on its own GPUs is a replica. Billed per GPU second while a replica runs
  ([pricing](https://fireworks.ai/pricing)).
- **Deployment shape:** a Fireworks template for a deployment that is known to work for a model: GPU type and
  count, precision and serving settings ([docs](https://docs.fireworks.ai/faq-new/deployment-infrastructure/what-is-a-deployment-shape)).
- **Live merge vs addon:** two ways to serve a LoRA. Live merge folds the adapter into the base model when the
  deployment starts, giving the model its own deployment. Addon (Fireworks calls it multi-LoRA) deploys the base
  model with addons enabled and loads the adapter onto it, so several adapters can share one deployment. The serve
  job tries live merge first ([docs](https://docs.fireworks.ai/fine-tuning/deploying-loras)).
- **Serverless LoRA:** serving a LoRA per token on Fireworks' shared serverless models, with no deployment.
  Fireworks calls it [Specialized Model Inference](https://docs.fireworks.ai/serverless/specialized-model-inference/overview);
  it is in Preview, on request, and this loop doesn't deploy that way yet.
- **firectl:** the Fireworks command line tool ([install](https://docs.fireworks.ai/tools-sdks/firectl/firectl)).
  Optional here: [New to Fireworks](#new-to-fireworks) gives the console path for each step where there is one.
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
- **Fireworks:** an account with credits, its account id, and an API key stored as a Unity Catalog secret. Never
  used Fireworks? [New to Fireworks](#new-to-fireworks) walks through all of it.

## New to Fireworks

[Fireworks](https://fireworks.ai) hosts open models and trains and serves fine-tuned versions of them. This loop uses
two of its products: **serverless training** (you send training batches to a shared trainer and pay per token) and
**on-demand deployments** (GPUs that serve your model, paid per GPU second while running). Here is what to set up
once, on the Fireworks side.

1. **Sign up** at [app.fireworks.ai](https://app.fireworks.ai). This is a Fireworks platform account; a Nexus
   account (nexus.fireworks.ai) is separate and won't work here
   ([docs](https://docs.fireworks.ai/nexus/quickstart#create-a-nexus-account)).
2. **Add billing.** Fireworks bills from prepaid credits: add a payment method and buy credits on the
   [Billing page](https://fireworks.ai/billing). Training and deployments draw from the balance, and usage pauses
   at $0 unless Auto Reload is on
   ([docs](https://docs.fireworks.ai/faq-new/billing-pricing/how-does-billing-and-credit-usage-work)). Without a
   payment method the account is held to 10 requests per minute and gets no training GPU quota
   ([docs](https://docs.fireworks.ai/guides/quotas_usage/account-quotas)), so add one before the first run. For
   any starter credit or current offer, see [pricing](https://fireworks.ai/pricing).
3. **Set a spend limit.** A monthly spend limit caps what the account can use, whatever the credit balance.
   Fireworks emails at 80% of it and pauses all API requests (training, deployments, inference) at 100%. Set it on
   the Billing page or with `firectl quota update monthly-spend-usd --value 200` for $200 per month. Adding credits
   does not raise the limit ([docs](https://docs.fireworks.ai/guides/quotas_usage/account-quotas#monthly-spend-limit)).
4. **Find your account id.** For a self-serve (developer) account it is generated from your sign-up email. It is the
   `<account-id>` in every resource path (`accounts/<account-id>/models/...`), and `firectl whoami` prints it
   ([docs](https://docs.fireworks.ai/getting-started/concepts#account)). Pass it as `fw_account`.
5. **Create an API key**, preferably for a service account so the loop doesn't depend on one person
   ([docs](https://docs.fireworks.ai/accounts/service-accounts)). Only an account admin can create service-account
   keys. In the console, manage service accounts on [Users](https://app.fireworks.ai/account/users); with
   [firectl](https://docs.fireworks.ai/tools-sdks/firectl/firectl) (the Fireworks CLI):

   ```bash
   firectl user create --user-id "databricks-ft-loop" --service-account --role=contributor
   firectl api-key create --service-account "databricks-ft-loop"    # shows the key once
   ```

   A service account's default role, `inference-user`, can't create models or deployments, and this loop creates
   both, so give it `contributor` or higher ([roles](https://docs.fireworks.ai/accounts/users#user-roles)). Whether
   `contributor` covers every call the loop makes is untested; `user` can also manage resources others created.
   For a quick try, a personal key from [API keys](https://app.fireworks.ai/settings/users/api-keys) works too. Keys expire after at most a year:
   see [The Fireworks API key](#the-fireworks-api-key) for rotation.
6. **Store the key in Unity Catalog**, never in a file or the chat. From a terminal,
   `bash scripts/store_fireworks_key.sh <catalog>.<schema>` prompts for it with input hidden. Without a terminal,
   in Catalog Explorer open the schema, click **Create > Secret**, name it `fireworks_api_key`, paste the key as
   the value and click **Create**; you need `USE CATALOG`, and `CREATE SECRET` plus `USE SCHEMA` on the schema (or
   own it) ([Databricks docs](https://docs.databricks.com/aws/en/security/secrets/unity-catalog-secrets)).
7. **Check model access.** Every model in the app's picker ([`app/backend/models.py`](app/backend/models.py)) is on
   Fireworks' serverless training list, and the free `models` job checks each one against your account (a model it
   can't find shows as unavailable). Serving differs: models marked `needs_access` (GLM 5.3
   Flash today) serve a LoRA only through [Specialized Model
   Inference](https://docs.fireworks.ai/serverless/specialized-model-inference/overview), which is in Preview and
   available on request; ask your Fireworks contact or [sales](#get-help). Some base models limit how many training
   runs an account can have at once, sometimes to 1
   ([docs](https://docs.fireworks.ai/fine-tuning/training-api/serverless#capacity-and-rate-limits)). Deployments
   use GPU quota, 16 GPUs per type (H100, H200, B200) by default
   ([docs](https://docs.fireworks.ai/guides/quotas_usage/account-quotas#on-demand-deployment-quotas)); one GPU is
   enough for the tested models.

### What it costs, in one table

| You do | Fireworks bills | Formula |
| --- | --- | --- |
| Preflight, the models lookup, the serve plan | Nothing | Free |
| Train | Serverless training, per token | training tokens x price per 1M tokens (Muse Glimmer 30B: $5.86 per 1M; the 180-row demo cost about $0.11) |
| Deploy and keep up | On-demand GPU time, per second while a replica runs | GPUs x $8 per GPU hour (H100 and H200 list price on 2026-12-04). Scales to zero after 10 idle minutes ($0 while idle); Fireworks deletes it after 7 days with no traffic |
| Test deploy (no `keep`) | The same, for about 10 to 15 minutes | About $1.30 to $2.00 on 1 GPU |
| Chat through the gateway | Nothing extra | Served by the running deployment |

Databricks bills its own serverless compute while the jobs run. Prices change: check
[fireworks.ai/pricing](https://fireworks.ai/pricing) and the
[serverless training price table](https://docs.fireworks.ai/fine-tuning/training-api/serverless#pricing). The app
and `scripts/test_models.py` print the estimate for your table before anything bills. More detail:
[What it costs](#what-it-costs).

## Quick start

```bash
git clone https://github.com/jneil17/fireworks-databricks-finetuning.git
cd fireworks-databricks-finetuning

export DATABRICKS_CONFIG_PROFILE=<profile>                 # the CLI profile for your workspace (OAuth login)

# 1. A schema for the loop, and the Fireworks key as a Unity Catalog secret in it
databricks schemas create fireworks_ft <catalog>            # skip if it exists
bash scripts/store_fireworks_key.sh <catalog>.fireworks_ft  # prompts for the key (hidden); jobs read it at run time
                                                            # (or Catalog Explorer: New to Fireworks, step 6)

# 2. Deploy the jobs and the app (uploads src/ and app/, creates five serverless jobs and a Databricks App)
export BUNDLE_VAR_catalog=<catalog> BUNDLE_VAR_fw_account=<fireworks-account-id>
export BUNDLE_VAR_warehouse_id=<sql-warehouse-id>          # databricks warehouses list; the app's table previews use it
databricks bundle validate --strict
databricks bundle deploy

# 3. Run
databricks bundle run setup        # optional: demo table <catalog>.<schema>.sft_governed
databricks bundle run preflight    # free check
databricks bundle run train        # snapshot -> train -> lineage, about 50 minutes with the default model
```

Pass variables with `--var="name=value"` on each command instead of `export BUNDLE_VAR_<name>=...`, or fill in `.env` from `.env.example` and load it with
`set -a; source .env; set +a` (the CLI doesn't read `.env` itself). All variables and defaults are in
[`databricks.yml`](databricks.yml).

See what happened:

```sql
SELECT * FROM <catalog>.<schema>.ft_runs ORDER BY at DESC;
```

## Run it from the app

`bundle deploy` also creates a Databricks App, `fireworks-ft-app`, that runs the same jobs from a UI: pick a table,
map its columns, preview the training lines, see a cost estimate, run preflight and train, watch progress, deploy,
register the endpoint in Unity Catalog and chat (and, optionally, clean up a deployment you no longer need). Start it (and apply its settings) with:

```bash
databricks bundle run fireworks_ft_app     # prints the app URL
```

Optional: give the app a thumbnail in the Apps list. The bundle doesn't set one, so add it by hand once: open
`fireworks-ft-app` under Compute > Apps, edit the app, drop [docs/app-thumbnail.png](docs/app-thumbnail.png) (640 x 360 PNG) on the
thumbnail box and save.

- **Who does what.** Browsing tables, previews, the estimate and the progress log run as you (on-behalf-of-user
  authorization), so your grants, row filters and masks apply. The first time you open the app it asks you to
  authorize it. The app's service principal only starts and reads the app's jobs (models, preflight, train, serve, teardown,
  gateway, register, champion).
  Before a run, the app checks that you can `SELECT` the table; the jobs then read it as their own run-as
  identity (the deployer, unless you set `run_as`).
- **Spend.** Train, deploy and keep each open a confirm box with the cost first. Preflight and the serve plan are
  free. The confirm box is a guard against mistakes, not a permission: anyone with `CAN_USE` on the app can start
  billed training and deployments on your Fireworks account, and tear down deployments. Grant the app only to
  people you'd trust with the key; every run records `requested_by`.
- **Models.** The picker lists the serverless training models in [`app/backend/models.py`](app/backend/models.py)
  with their list price per 1M training tokens, an estimated cost and time for your table, and how the result can
  be served. The app has no Fireworks key, so a free `models` job looks each id up in the Fireworks models API
  (context length, state) and writes `<catalog>.<schema>.fw_models`; a model it doesn't find shows as unavailable.
  Deploy is off for a model with no working serve path, and the confirm box says when serving is untested.
- **Compare** puts 2 to 4 runs side by side: rows, epochs, train time, estimated and measured cost, final training
  loss, serve outcome, time to ready, and each model's smoke test answers.
- **Get an endpoint** on the run page: 1 Train, 2 Deploy on Fireworks (keep up), 3 Register in Unity Catalog. Step 3
  runs the free `gateway` job (the job version of `scripts/gateway_setup.sh`), behind a confirm that says anyone with
  `EXECUTE` on the model service can spend your Fireworks key. **Your endpoint** shows the base URL, model, auth, the
  grant and a Python snippet; **Chat** goes through the model service as you.
- **Governance** tab on the run page: the chain of records the run built (source, pin, train job, Fireworks model,
  lineage, UC version and champion, deployment, gateway, inference table) with links to where each lives, usage
  from the inference table, the audit log, and Re-run lineage, Re-register, Make champion, Connect gateway, Tear down.
- **The Fireworks key** never reaches the app. Only the jobs read the Unity Catalog secret, and the gateway
  references it.
- **Telemetry.** The app and the jobs send a partner User-Agent (`fireworks_finetuning-app/<version>`,
  `fireworks_finetuning-loop/<version>`), visible in `system.access.audit`.

Code is in [`app/`](app/) (FastAPI backend, React frontend built at deploy) and
[`resources/app.yml`](resources/app.yml).

To train several models on one table from your laptop and compare them, `scripts/test_models.py` prints a plan per
model (training cost, serve path, GPU cost per 30 minutes) and creates nothing until you add `--confirm`:

```bash
python3 scripts/test_models.py --profile <profile> --models all-main               # plan only
python3 scripts/test_models.py --profile <profile> --models all-main --serve glimmer --confirm
```

With `--confirm` it trains one model at a time, deploys and smoke-tests only the models in `--serve` (never one whose
serve path is `none`), always runs teardown for what it served (also on Ctrl-C), and prints a summary and the
Compare page link.

## Bring your own data

Skip `setup` and point the jobs at your table and its columns, per run (or set the same names as bundle
variables to change the defaults). The [app](#run-it-from-the-app) does this from dropdowns.

```bash
databricks bundle run preflight --params source_table=<catalog>.<schema>.<table>,prompt_col=question,response_col=answer,id_col=
databricks bundle run train     --params source_table=<catalog>.<schema>.<table>,prompt_col=question,response_col=answer,id_col=
```

What the table needs:

- A **Delta table**, not a view (step 1 pins the data by its version history). It can live in any catalog and
  schema; give the full `catalog.schema.table`.
- A **prompt** and a **response** column (string, not null), named by `prompt_col` and `response_col` (default
  `prompt` and `response`). Each row becomes one training example: a user message and the assistant reply to
  learn. Multi-turn chats and system prompts aren't supported by this loop.
- An **id** column (int or bigint, unique), named by `id_col` (default `id`). Set `id_col=` (empty) to generate one
  from a hash of each row's content.
- Rows up to `max_seq_len` tokens (default 4096). Longer rows are dropped by the trainer; the train step stops if
  more than 20% would be.

The snapshot copies only the mapped columns, renamed to `id, prompt, response`. If you need to filter rows or join,
copy them into a new table in a schema you control (the copy keeps whatever your row filters let you see, so keep
that schema restricted):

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

For real use, keep the deployment up with `keep=--keep`. It bills GPU time only while a replica runs: it scales to
zero after 10 idle minutes ($0 while idle; the next call waits about 3 to 4 minutes while a replica starts), and
Fireworks deletes it after 7 days with no traffic. Delete it sooner with the optional `teardown` job when you're
done with it:

```bash
databricks bundle run serve --params run_tag=<run_id>,confirm=--confirm,keep=--keep
```

Then put it behind Unity Gateway, using the `target` from the serve job's output (or, from the app, **Connect to
Unity Gateway**; from the CLI without a terminal script: `databricks bundle run gateway --params
run_tag=<run_id>,confirm=--confirm`, which prints a plan without `confirm`):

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

## Snapshot permissions and cleanup

Step 1 copies the mapped columns into `ft_snapshot_<run>`. The copy is created owner-only: the job's identity owns
it, the step revokes any grant made directly on the table (a new table has none) and records its owner and the
grants it inherits from the catalog and schema in `ft_runs` (`owner`, `inherited_grants`). Inherited grants still
reach it: anyone with `SELECT` on the schema can read the snapshot. Keep the loop's schema narrow, or share one
snapshot on purpose:

```sql
GRANT SELECT ON TABLE <catalog>.<schema>.ft_snapshot_<run> TO `<group>`;   -- e.g. the reviewers of this run
```

Why a copy at all: the snapshot holds the rows as the job's identity saw them through the source's row filter and
column mask. Unity Catalog doesn't allow time travel (`VERSION AS OF`) on a table with a row filter or mask, so a
filtered or masked source can only be pinned by copying it. A source with neither is not copied: step 1 records its
Delta version and sha256 (`mode: version` in `ft_runs`), and step 2 reads `<source> VERSION AS OF <n>` with the same
query and checks the same sha256. Lineage and the MLflow dataset input then point at the source table and that
version. Preflight prints which one a table gets (`pin: copy` or `pin: version`), and the app shows it before
training. Version pinning holds only until `VACUUM` removes the old files (7 days by default), so train soon after
step 1, as the job does.

To drop the copy once the run is recorded, pass `drop_snapshot=true` to the train job (or tick it in the app's
Train step; a no-copy run has nothing to drop). After lineage and
registration it drops `ft_snapshot_<run>`; `ft_runs` keeps its name, version, row count and sha256, and the lineage
edges and the MLflow dataset input still name it. The serve smoke test then reads its prompts from the source.

```bash
databricks bundle run train --params drop_snapshot=true
```

To see what a run left behind without deleting anything (snapshot table, deployments and their state, UC model
versions, MLflow run):

```bash
databricks bundle run teardown --params run_tag=<run_id>,list_only=--list-only
```

## Clean up

Each of these deletes something; run only what you want gone.

```bash
databricks bundle run teardown --params run_tag=<run_id>     # Fireworks deployments recorded for the run
databricks ai-gateway delete-model-service model-services/<catalog>.<schema>.fireworks_ft_chat
databricks ai-gateway delete-model-provider-service model-provider-services/<catalog>.<schema>.fireworks_ft_provider
databricks bundle destroy --var="catalog=<catalog>" --var="fw_account=<id>"   # the jobs, the app and the uploaded code
```

These stay until you remove them: the fine-tuned model in your Fireworks account (Custom Models in the console), the snapshot
tables `ft_snapshot_<run>`, `ft_runs`, `ft_progress` (safe to empty at any time), the inference table `fireworks_ft_chat_payload`, the external metadata
object `fireworks_model_<model>` (deleting it also deletes its lineage edges), and the Unity Catalog secret
`<catalog>.<schema>.fireworks_api_key` (`databricks secrets-uc delete-secret ...`).

## The Fireworks API key

Use a key for a Fireworks service account scoped to this loop, not a personal key: the jobs and the gateway then
don't depend on one person, and revoking it stops only this loop. A Fireworks account admin creates it, in the
console or with `firectl api-key create --service-account <name>`
([docs](https://docs.fireworks.ai/accounts/service-accounts)). Keys expire after at most a year
([docs](https://docs.fireworks.ai/api-reference/create-api-key)), so plan to rotate. The key lives only in the Unity
Catalog secret `<catalog>.<schema>.fireworks_api_key`; nothing else stores it (AGENTS.md, "Secrets: hard rules").

Rotate it without downtime:

1. Create a new key for the same service account in the Fireworks console.
2. Store it: `bash scripts/store_fireworks_key.sh <catalog>.<schema>` (prompts with input hidden; overwrites the
   secret). Or in Catalog Explorer: open the secret, then the kebab menu, **Edit**, enter the new value and
   **Confirm** (needs `WRITE SECRET`; [Databricks docs](https://docs.databricks.com/aws/en/security/secrets/unity-catalog-secrets)).
3. Check it: `databricks bundle run preflight` must end with `preflight OK`. The gateway provider references the
   secret rather than holding a copy; whether it picks up the new value without rerunning
   `scripts/gateway_setup.sh` is untested, so send one gateway request before step 4.
4. Delete the old key in the Fireworks console.

## Pinned dependencies

The train and register tasks install their dependencies at run time from pinned files in the bundle (from PyPI and
GitHub; a network policy must allow that):

- `requirements/train.txt`: the Fireworks training cookbook at the commit this loop was tested with, plus every
  package it adds to or changes in serverless environment 4, at the versions that ran on 2026-12-02.
- `requirements/mlflow.txt`: MLflow 3.18 and what it adds or changes.

They were produced by `pip freeze` of free job runs (one per environment) and diffed against the plain
environment. To regenerate after moving the cookbook pin or upgrading MLflow: put the new dependency in
`databricks.yml`, run a free job whose task prints `python -m pip freeze --all` (or ask an agent in this repo to),
diff against a freeze of the same environment with no dependencies, and replace the changed and
added lines in the file. Keep every pin: an unpinned dependency resolves to a newer version than the last tested
run.

## Running it in production

The `dev` target deploys jobs that run as you. For anything shared, use the `prod` target in `databricks.yml`:
every job runs as a service principal (`runner_sp`, its application id), so jobs and gateway services don't depend
on a person. `run_as` is set per job, not for the whole target, because this bundle also holds the app and a
bundle-wide `run_as` allows only jobs and pipelines. `scripts/sp_grants.sh` prints the grants (add `--apply`).

```bash
databricks bundle deploy -t prod --var="runner_sp=<sp-application-id>" --var="catalog=<catalog>" \
  --var="fw_account=<fireworks-account-id>" --var="warehouse_id=<warehouse-id>"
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
| Serve | Fireworks GPU time per second while a replica runs: GPUs x $8.00 per GPU hour (H100 and H200 list price on 2026-12-04). Scales to zero after 10 idle minutes; Fireworks deletes it after 7 days with no traffic |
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
SUPPORT.md                   where to get help, and what to include
databricks.yml               the jobs, as a Databricks Asset Bundle
resources/app.yml            the Databricks App: resources it may use, on-behalf-of-user scopes, settings
app/
  backend/                   FastAPI: UC browsing and previews as the user, job runs as the app, chat
    models.py                the model catalog: list prices, serve paths, default model
  frontend/                  React UI, built to app/static at deploy
.env.example                 settings for the local gateway scripts
src/
  fwdbx.py                   shared settings (from job flags) and helpers
  setup_source_table.py      optional demo table with a row filter and a column mask
  step0_preflight.py ... step5_teardown.py
  models_lookup.py           free: looks the catalog's model ids up in the Fireworks models API
scripts/
  gateway_setup.sh           create or repoint the Unity Gateway services
  query_gateway.py           chat requests through the gateway
  gateway_load.py            steady test traffic
  _gateway.py                shared auth and request helper
  test_models.py             train and compare several base models (plan only without --confirm)
docs/
  overview.svg / .png        one-glance diagram (SVG is the source)
  architecture.svg / .png    detailed diagram
  findings.md                what we tested and what happened
  headless.md                every app step as CLI and API commands (for agents and terminals)
  orchestration.md           what each job calls on Fireworks and Databricks, with file:line
  runbook-app.md             one full run from the app, step by step
  screenshots/               redacted UI captures
```

## Get help

- **Talk to sales** (credits, a quote, model access, higher GPU quota): [sales@fireworks.ai](mailto:sales@fireworks.ai)
- **Contact Fireworks:** [fireworks.ai/contact](https://fireworks.ai/contact)
- **Community:** [Fireworks Discord](https://discord.gg/fireworks-ai)
- **Docs:** [docs.fireworks.ai](https://docs.fireworks.ai); **pricing:** [fireworks.ai/pricing](https://fireworks.ai/pricing)
- **Bugs in this repo, or Databricks-side issues** (bundle, jobs, app, Unity Catalog, gateway):
  [open an issue](https://github.com/jneil17/fireworks-databricks-finetuning/issues)

[SUPPORT.md](SUPPORT.md) says what to include so we can help quickly. Never paste an API key or token into an
issue, a chat or an email.

## License

[Apache 2.0](LICENSE). Fireworks and the Fireworks logo are trademarks of Fireworks AI, Inc.; the license does
not grant rights to use them.
