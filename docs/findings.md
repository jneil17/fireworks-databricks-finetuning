# Findings

What happened when we ran this loop end to end in a live workspace (AWS us-west-2, Premium, serverless
compute) on 2026-11-24. Claims are tagged TESTED (ran it, numbers from the run) or DOCUMENTED (with a link).

## Runs

| Run | Base model | Snapshot | Train | Lineage | Served |
| --- | --- | --- | --- | --- | --- |
| 1 | Qwen 3.6 35B A3B | 1 min 6 s | 8 min | 23 s | No: two live-merge attempts did not come up (`INTERNAL` after about 23 min each) |
| 2 | Muse Glimmer 30B | 1 min 3 s | 47 min 18 s | 18 s | Yes: live merge on 1x H200 (BF16), `READY` in 244 s |

Both trained a rank-16 LoRA for 3 epochs on the 180 rows the row filter lets through (TESTED). Step 4 tries
live merge first, then addon serving on a base deployment, so a model that fails one path can still be served.

Multi-model run, 2026-12-02 (`scripts/test_models.py --confirm`, same 180 rows, 3 epochs, eval set = the recipe's
carve-out of 18 rows; TESTED):

| Model | Pinned by | Train task | Tokens (rendered) | Final train / eval loss | Promoted | Served |
| --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer 30B | copy | 17.6 min | 41,151 | 1.35e-5 / 1.66e-5 | step 11 of 33 (lowest eval loss, not the last) | live merge, 1x B200, ready in 432 s, deleted |
| Qwen 3.6 35B A3B | copy, then dropped | 9.0 min | 19,092 | 2.17e-5 / 3.38e-5 | step 33 | not asked (no serve path) |
| Qwen 3.8 27B | copy | 9.8 min | 41,772 | 1.52e-5 / 1.70e-5 | step 33 | live merge, 1x H100, ready in 281 s, deleted |
| GLM 5.3 Flash | copy | 30.7 min | 15,867 | 2.56e-5 / 1.77e-5 | step 33 | not asked (serverless LoRA) |
| Muse Glimmer 30B on the unfiltered copy | Delta version (no copy) | 9.3 min | 41,151 | 1.14e-5 / 1.17e-5 | step 33 | not asked |

Both smoke tests answered the three demo prompts correctly. Every run closed exactly its own training session
(session id from the recipe's return value). Each run got an MLflow run with 40 metric points and a UC model
version (3 to 7); `champion` moves to the newest registered version on every run, whatever its eval loss
(a design choice to revisit: promote by a metric, or only on an explicit step). Teardown afterwards found no
deployment left. Cost (list prices): about $0.83 of training tokens (measured tokens x price per 1M) plus about
$1.58 of GPU time (432 s and 281 s of one GPU at $8 per GPU hour, before any billing minimum).

## Data and governance

- Tables with a row filter or column mask don't allow time travel, so step 1 pins the training data by
  copying it to a snapshot table and recording its version and a sha256. Step 2 refuses to train if the hash
  no longer matches (TESTED).
- The masked `email` column is never selected, so it never leaves the source table (TESTED).
- The snapshot carries no row filter or mask. Keep it in a restricted schema or drop it after training.
- The snapshot is created owner-only: step 1 revokes direct grants and records the owner and inherited grants in
  `ft_runs`. Grants on the schema or catalog still reach it (Unity Catalog privilege inheritance, DOCUMENTED,
  [docs](https://docs.databricks.com/aws/en/data-governance/unity-catalog/manage-privileges/privileges)). On the
  2026-12-02 runs there were no direct grants to revoke, and each snapshot recorded one inherited grant: another
  user's `ALL PRIVILEGES` on the schema, which therefore reaches every snapshot (TESTED). Keep the loop's schema to
  the people who may read training data.
- `drop_snapshot=true` drops the snapshot after lineage and register; `ft_runs` keeps its sha256 and version
  (TESTED 2026-12-02 on the Qwen 3.6 run: table gone, `snapshot_dropped` row with sha256 `c64222e5...`).
- No-copy path: a source with no row filter or column mask is pinned by its Delta version instead of copied.
  Detection reads `information_schema.row_filters` and `column_masks` and then tries a `VERSION AS OF` read; any
  doubt means copy. `src/pin_check.py` (free, writes nothing) on the demo table picked copy (row filter and mask),
  and on an unfiltered CTAS of it picked version; step 1's read and step 2's rebuilt read gave the same sha256,
  with and without a 10% held-out eval split (TESTED). The unfiltered copy's hash equals the copied snapshot's
  hash for the same rows (`c64222e5...`). End to end on a paid Glimmer run (TESTED 2026-12-02): no snapshot table
  was created, train rebuilt the `VERSION AS OF` read and matched the same sha256, lineage wrote one edge (source
  to model), and the MLflow run's training input is the source table at version 0 (`pinned_by=version`).
- `teardown` with `list_only=--list-only` lists what a run left behind without deleting (TESTED on a demo
  run: snapshot table present, its deployment DELETED, UC versions 1 and 2, MLflow run active).
  A job script must not call `SystemExit(0)`: serverless runs it in IPython, where it fails the task (TESTED).
- Lineage to a model outside Databricks is an external metadata object (system type `OTHER`, entity type
  `model`) plus external lineage edges from the source and snapshot tables. Run facts (sha256, row count,
  versions, run tag) go on the edges as properties (TESTED,
  [docs](https://docs.databricks.com/aws/en/data-governance/unity-catalog/external-lineage/)).
- Every step appends a row to `ft_runs`, so one query shows the whole run (TESTED).

## Training

- Rows reach Fireworks as tokenized batches streamed to the Training API during the run. No dataset is
  uploaded or stored in Fireworks; the temp file on the job's disk is deleted when the task ends (TESTED).
- The cookbook's dataloader starts workers with `spawn`, which re-imports the entry script, so step 2 is a
  `.py` file with everything under `if __name__ == "__main__"`, not a notebook (TESTED).
- The recipe leaves its training session `READY`, which holds a serverless training slot. The promoted model
  survives the session, so step 2 closes it (TESTED). Step 2 takes the session id from the recipe's return value
  and closes exactly that one (TESTED on all five 2026-12-02 runs).
- Best checkpoint: the recipe runs with no output model, step 2 lists the session's checkpoints, promotes the one
  with the lowest `checkpoint_eval` loss and records all of them in `ft_checkpoints` with the reason (TESTED: on
  Glimmer the pick was step 11 of 33, not the newest).
- Rendered token counts run above the chars/4 + template estimate for these short arithmetic rows: Glimmer 41,151
  measured vs 36,384 estimated (13% low), consistent with the Token counts section (TESTED).

## The Fireworks key

- The key lives in one Unity Catalog secret. Serverless jobs read it at run time with
  `GET /api/2.1/unity-catalog/secrets/<name>?include_value=true` (field `effective_value`), and the gateway provider
  references it with `api_key.secret_reference = secrets/<catalog>.<schema>.<name>`, so neither copies it
  (TESTED 2026-11-27: preflight read it from a serverless job; a provider built this way served requests).
- Workspace secret scopes can't be referenced by a provider service; only Unity Catalog secrets (TESTED).
- A Unity Catalog secret can be created without a terminal: Catalog Explorer, open the schema, **Create > Secret**,
  name and value, **Create**. It needs `USE CATALOG`, and ownership of the schema or `CREATE SECRET` plus
  `USE SCHEMA`. Editing the value later (kebab menu, **Edit**) needs `WRITE SECRET` (DOCUMENTED,
  https://docs.databricks.com/aws/en/security/secrets/unity-catalog-secrets, read 2026-12-04; not tried from the
  UI here).
- A Fireworks service account gets the `inference-user` role by default, which can't create models or
  deployments; the loop needs `contributor` or higher (DOCUMENTED,
  https://docs.fireworks.ai/accounts/service-accounts and https://docs.fireworks.ai/accounts/users#user-roles,
  read 2026-12-04). Not yet run with a service-account key.
- A wrong `fw_account` with a valid key gets HTTP 403 from the Fireworks account API, not 404; preflight reports it
  as "Fireworks rejected the API key ... for account '<id>' (HTTP 403): check fw_account is the account the key
  belongs to". A missing secret is reported as "Fireworks API key not found in <catalog>.<schema>.<name>" with the
  fix. Both appear in the "preflight FAILED" list instead of a traceback (TESTED 2026-12-04, one-off free runs).

## Serving through Unity Gateway

- Point the provider service's `base_url` at `https://api.fireworks.ai/inference/v1` and set
  `endpoint_route: chat/completions` on its target. Without `endpoint_route` the gateway calls `base_url`
  unchanged and Fireworks answers `404 Path not found` (TESTED). The gateway rejects `endpoint_route` on a
  model service destination; it goes on the provider target only (TESTED).
- The gateway target for a deployed fine-tune is `<model>#<deployment>`, both full resource names (TESTED).
- A 20-minute load at 10 requests per minute: the inference table shows 10 calls and 0 errors per minute,
  about 300 ms average latency (TESTED, `screenshots/07_inference_table_per_minute.jpg`). The gateway's Metrics page showed p95 spikes (about 75 s at the cold start,
  about 300 s later) that the inference table does not; its slowest logged call was 2.8 s. Unexplained.
- Inference table rows land within seconds. `system.ai_gateway.usage` lags by hours (TESTED).

## Cost and scale to zero

- The deployment runs at min 0 / max 1 replicas and scales to zero after 10 idle minutes, so it costs nothing
  while idle. The first call after that gets 502/503 while a replica starts, about 3 to 4 minutes (TESTED).
  Set `minReplicaCount: 1` if callers can't wait.
- Fireworks bills GPU time per second while a replica runs. H200 list price on 2026-11-24: $8.00 per hour
  ([pricing](https://fireworks.ai/pricing)). Deployments with min replicas 0 are deleted
  after 7 days with no traffic (DOCUMENTED, [docs](https://docs.fireworks.ai/guides/ondemand-deployments)).
- Serverless training bills per training token; the demo table is about 18,000 tokens for 3 epochs.

- Serverless job tasks retry a failed task on their own even with `max_retries: 0` in the bundle: the API doesn't
  store a zero, and auto-optimization adds a retry. A preflight that failed ran a second attempt (TESTED,
  2026-12-01). Every task now sets `disable_auto_optimization: true`, so a failed `train` doesn't bill twice.

- A job run started while the job is at its `max_concurrent_runs` limit is not queued: Databricks ends it at once
  as `SKIPPED` with result `MAXIMUM_CONCURRENT_RUNS_REACHED` ("limit of 1 maximum concurrent runs") (TESTED
  2026-12-02: a second preflight click). The app now joins a running preflight or model lookup with the same
  parameters, refuses a second train, serve or teardown with the run that's going, shows `SKIPPED` as Skipped with
  that message, and preflight allows 5 concurrent runs.

- Databricks returns a serverless task's stdout only after the task ends (`get-run-output`), so a running job
  looks frozen in the app. Each job now appends progress lines to `ft_progress` with Spark (a new phase always
  writes, at most one row per 15 s within a phase). TESTED 2026-12-02 with one-time runs of the new code:
  preflight wrote 5 lines (key, account and model, table, pin mode, OK) over 18 s; the model lookup wrote 4;
  a serve plan on a demo run wrote 3 and finished 16 s after it started, so most of a plan's wait is
  serverless startup and package installs, not Fireworks. Lines came 2 to 6 s apart, which bounds what a write
  costs the task.

- The app's on-behalf-of-user token (scopes `sql`, `catalog.*:read`, `ai-gateway`) can't read a Unity Gateway model
  service's config (`GET /api/2.1/unity-catalog/model-services/<name>` failed from the app; TESTED 2026-12-02), so the
  app learns where the gateway routes from the `gateway` job, which records a `gateway_check` row in plan mode
  (TESTED: it reported the service still routes to a demo run's deployment, deleted since).
- Repairing a job run that was repaired before needs `latest_repair_id` (`InvalidParameterValue` without it), and
  the external lineage API answers an existing edge with `AlreadyExists`, not `ResourceAlreadyExists` (both TESTED
  2026-12-02 re-running lineage from the app; now idempotent, the rerun logged both edges as already existing).
- Catalog Explorer deep links: `/explore/data/<catalog>/<schema>/<table>?activeTab=lineage`,
  `/explore/data/models/<catalog>/<schema>/<model>/version/<n>`, and a model service at
  `/explore/model-services/<catalog>/<schema>/<service>?activeTab=permissions` (TESTED by opening them).

- Fireworks refuses to delete a deployment that served requests in the last hour (`400 ... pass ignore_checks`)
  unless the call passes `ignoreChecks=true` (TESTED 2026-12-01: teardown failed right after a chat test;
  DOCUMENTED, [delete deployment](https://docs.fireworks.ai/api-reference/delete-deployment)). Teardown and serve's
  delete-after-smoke-test now pass it; both only delete deployments the run recorded itself. Without it, the default
  serve path would have left a GPU deployment up after its smoke test.
- Databricks Apps: when the bundle's app `config` sets `env`, it replaces `app.yaml`'s env instead of merging with it.
  Job and warehouse ids set only through `app.yaml` `valueFrom` were empty after `bundle run` (TESTED 2026-12-01).
  `resources/app.yml` now sets every variable, with `value_from` for app resources.
- Partner User-Agent: SDK clients built with `Config(product=..., product_version=...)` plus
  `useragent.with_partner(...)` show up in `system.access.audit.user_agent` as
  `<product>/<version> databricks-sdk-py/... partner/<isv>` (TESTED, 2026-12-01). The app tags its clients
  `fireworks_finetuning-app`, the jobs `fireworks_finetuning-loop` (also on their Fireworks REST calls). The training
  cookbook's own Fireworks calls keep the cookbook's User-Agent.

- The Fireworks models API (`GET /v1/accounts/fireworks/models/<id>`) needs the API key, so the app (which holds no
  key) can't call it; a free `models` job resolves the ids instead. All 10 ids in the app's catalog were `READY` on
  2026-12-01 (TESTED). `contextLength` there is the model's own context (for example 1,048,576 for GLM 5.3 Flash),
  larger than the serverless training context in the pricing table (195K for the same model) (TESTED; DOCUMENTED,
  [serverless training](https://docs.fireworks.ai/fine-tuning/training-api/serverless)).

## MLflow and the Unity Catalog model registry

- A Unity Catalog model version can stand for a model whose weights live on Fireworks: a small pyfunc that calls the
  Unity Gateway model service, with the Fireworks model, base model and promoted checkpoint as version tags. Logging
  it on the MLflow run that also logged the snapshot (and the source) as `mlflow.log_input(mlflow.data.from_spark(df,
  table_name=..., version=...))` gives native lineage: the version's Lineage tab lists the source table, the snapshot
  table and the job as upstream (TESTED 2026-12-01, backfill of a demo run, version 1, alias `champion`).
- That makes the external-metadata step partly redundant: table -> model now shows natively. External metadata still
  adds a node for the Fireworks model itself, with the run facts (sha256, rows, versions) on its edges, which the UC
  version holds only as tags. Keep both for now; drop external metadata if the UC version is enough.
- A `ResponsesAgent` (what Genie proposed) always predicts on an example while it is logged, so registering would call
  the gateway and whatever deployment is behind it. With no deployment up, the call fails and registration fails
  (TESTED: 404). A plain `PythonModel` with an explicit signature and no input example registers without any call.
- A models-from-code pyfunc must read its `model_config` from `context.model_config` in `load_context`; `ModelConfig()`
  there returns the development defaults. Version 1 (the backfill) was logged before that fix and loads with an empty
  service name (TESTED by loading it, no gateway call); found by Genie Code's review, fix TESTED locally.
- The UC model version's own Metrics panel stays empty: the curves are on the MLflow run, not the logged model.

## Token counts

- Prompt + response text is not what trains: each row is rendered with the model's chat template first. On the 180
  demo rows (short arithmetic), rendered tokens per epoch with each model's own tokenizer (TESTED 2026-12-01):
  Muse Glimmer 30B 13,717 and Qwen 3.8 27B 13,924 (about 60 and 56 template tokens a row: both add a default system
  prompt); DeepSeek V4.1 Flash 1017 8,677; Nemotron 3.5 Super VL 7,084; Qwen 3.6 35B A3B 6,364; GLM 5.3 and 5.3 Flash
  5,289. The old app estimate (4 characters a token + 16) said 4,208 for every model: 1.3 to 3.3 times low.
- The app now estimates text at 4 characters a token plus the measured template tokens per row for the model
  (`template_tokens` in `app/backend/models.py`; 40 where unmeasured: the Kimi and Muse Spark tokenizers need remote
  code). On the demo table that is still about 12% low for Muse Glimmer, because digits tokenize denser than prose.
  The train step counts the rendered template exactly (`train_tokens` in `train_start`), which the run page and Compare
  show as the measured cost. The cookbook renders with its own renderer, not always the Hugging Face template, so the
  count is close, not exact.
- huggingface_hub 1.x downloads through Xet (`cas-server.xethub.hf.co`), another egress host. The train step sets
  `HF_HUB_DISABLE_XET=1`, so a serverless egress policy needs only `huggingface.co` and its CDN for the tokenizer
  (DOCUMENTED by the companion Snowflake build; not yet tested here, which needs a train run).

## Diagrams

- `docs/architecture.svg` and `docs/overview.svg` follow the partner diagram style of the Snowflake build. The
  Databricks zone uses Databricks red-orange `#FF3621` (2 px border) with a light tint `#FFF1EE` (fill) and the
  official Databricks symbol, from the icon linked on the Databricks press kit page
  (https://www.databricks.com/company/newsroom/press-kit,
  https://www.databricks.com/sites/default/files/2024-10/Databricks-Logo-Icon.svg, path fill `#FF3621`), fetched
  2026-12-02 (DOCUMENTED). This is a partner-color exception to the Fireworks brand: the color appears on the
  Databricks zone and its legend swatch only, never on a Fireworks element.

## Before production

- Run the jobs as a service principal, not a personal account, and own the gateway services with it.
- Keep the snapshot tables in a restricted schema, or drop them after training.
- Add a serverless egress policy that allows only `api.fireworks.ai` (plus GitHub and PyPI for the training
  dependency install, and `huggingface.co` and its CDN for the tokenizer).
- Keep training logs in a Unity Catalog volume instead of the job's temp dir.
- Grant callers `USE CATALOG`, `USE SCHEMA` and `EXECUTE` on the model service only. Avoid `ALL PRIVILEGES` on
  the schema (it also grants `EXECUTE` on every service in it) and `EXECUTE` on the provider service (callers
  could call it directly, skipping the rate limit and inference table).
