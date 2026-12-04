# How the loop orchestrates Fireworks and Databricks

For a team that wants to build its own version: what each step calls, on which side, and where in this repo. Only
public APIs and what our code does. File references are `file:line` on this branch.

```
Unity Catalog table ──(Databricks job, serverless)──> pinned rows ──tokenized batches──> Fireworks Training API
        │                                                                                     │ checkpoints
        │                                                                                     v
        │ lineage edges <── external metadata <── promoted model <── best checkpoint (eval loss)
        │                                                │
        │                                       Fireworks deployment ──> Unity Gateway provider + model service
        v                                                                       │ (EXECUTE, rate limit, inference table)
  MLflow run + UC model version (proxy that calls the model service) <──────────┘
```

Split of work: Databricks jobs do everything; they hold the only copy of the Fireworks key (read at run time from a
Unity Catalog secret). The Databricks App and the CLI only start jobs and read tables. Every step appends a row to
`<catalog>.<schema>.ft_runs` (`src/fwdbx.py:241`), so the jobs pass state to each other through Unity Catalog, not
through job outputs.

## 1. Databricks side: the jobs

| Job (`databricks.yml`) | Tasks | Script |
| --- | --- | --- |
| `models` (line 145) | lookup | `src/models_lookup.py` |
| `preflight` (line 171) | preflight | `src/step0_preflight.py` |
| `train` (line 204) | snapshot, train, lineage, register (if `register`), drop_snapshot (if `drop_snapshot`) | `src/step1_snapshot.py`, `step2_train.py`, `step3_lineage.py`, `step6_register.py`, `step7_drop_snapshot.py` |
| `register` (line 341) | register (rerun or backfill) | `src/step6_register.py` |
| `serve` (line 376) | serve | `src/step4_serve.py` |
| `teardown` (line 414) | teardown | `src/step5_teardown.py` |
| `gateway` (line 446) | gateway | `src/gateway_connect.py` |
| `champion` (line 478) | champion | `src/set_champion.py` |

All run on serverless compute with `max_retries: 0` and `disable_auto_optimization: true` (serverless otherwise
retries a failed task on its own, which would bill a failed training again). Run-time choices are
[job parameters](https://docs.databricks.com/aws/en/jobs/parameters), passed to each script as flags
(`databricks.yml:200`, `:266`); shared flags are parsed once in `src/fwdbx.py:43`. The train task installs the
Fireworks training cookbook at a pinned commit from `requirements/train.txt:19`. Docs:
[Databricks Asset Bundles](https://docs.databricks.com/aws/en/dev-tools/bundles/),
[repairing a run](https://docs.databricks.com/aws/en/jobs/repair-job-failures) (the app's Re-run lineage,
`app/backend/records.py:125`).

**The key.** Stored once as a Unity Catalog secret by the user (`scripts/store_fireworks_key.sh`). Jobs read it with
`GET /api/2.1/unity-catalog/secrets/<catalog>.<schema>.<name>?include_value=true` as their run-as identity
(`src/fwdbx.py:214`), keep it in memory for the run, and send it only as the bearer token to `api.fireworks.ai`
(`src/fwdbx.py:222`). The gateway provider references the secret by name and never holds a copy
(`src/gateway_connect.py:97`).

**Progress.** Serverless returns a task's stdout only when it ends, so jobs append short lines to `ft_progress`
(`src/fwdbx.py:263`), at most one per 15 seconds per phase; the app and `docs/headless.md` read them with SQL.

## 2. Pin the data (snapshot task)

1. **Copy or version** (`src/fwdbx.py:170`): read the table's row filters and column masks from
   `information_schema` (`src/fwdbx.py:157`). Unity Catalog refuses time travel on a table with either
   ([row filters and column masks](https://docs.databricks.com/aws/en/tables/row-and-column-filters)), so such a
   table is copied: `CREATE TABLE ft_snapshot_<run> AS SELECT <mapped columns>` (`src/step1_snapshot.py:39`), with
   the source version checked before and after (`:42`). A table with neither is pinned by its Delta version and read
   later with `VERSION AS OF` ([table history](https://docs.databricks.com/aws/en/delta/history)), no copy
   (`src/step1_snapshot.py:32`).
2. **Owner-only copy**: revoke grants made directly on the snapshot and record inherited ones
   (`src/step1_snapshot.py:48`).
3. **Row-set check**: the caller passes the row count and a content fingerprint computed as the requesting user
   (`app/backend/runs.py:269`); the job computes the same over what it read (`src/fwdbx.py:149`) and refuses on a
   mismatch (`src/step1_snapshot.py:67`). The job may run as a service principal that sees more rows than the user.
4. **Hash**: sha256 over the exact JSONL bytes that will be trained on (`src/fwdbx.py:296`, `:303`), logged in the
   `snapshot` row (`src/step1_snapshot.py:84`). Step 2 rebuilds the rows and refuses to train if the hash changed
   (`src/step2_train.py:75`).

## 3. Train: Fireworks Training API (serverless) through the cookbook SFT recipe

We don't call the training endpoints directly. Step 2 runs the
[Fireworks training cookbook](https://github.com/fw-ai-external/cookbook) SFT recipe (`training.recipes.sft_loop`)
in serverless mode inside the Databricks task (`src/step2_train.py:158`). Docs:
[Serverless training](https://docs.fireworks.ai/fine-tuning/training-api/serverless),
[cookbook reference](https://docs.fireworks.ai/fine-tuning/training-api/cookbook/reference).

What our code does around it, in order:

1. Writes the pinned rows as chat JSONL (`{"messages": [user, assistant]}`) to a temp file on the job's own disk
   (`src/step2_train.py:65`); the recipe takes a file path. The file is deleted when the task ends. No Fireworks
   dataset is created.
2. Resolves the tokenizer for the base model with the cookbook's table and refuses a tokenizer or renderer from
   another model (`src/step2_train.py:56`).
3. Counts each row's tokens with the model's chat template and stops if more than 20% exceed `max_seq_len`
   (`src/step2_train.py:92`); the recipe would drop them silently. The sum is the measured `train_tokens`.
4. Calls the recipe with LoRA settings (rank, learning rate, batch size, epochs, `max_seq_len`), an eval set
   (rows held out in the snapshot, or the recipe's own carve-out), `save_final_checkpoint=True`, no output model and
   `close_session_on_exit=False` (`src/step2_train.py:158`), so we pick and promote the checkpoint ourselves.

What the recipe does (public cookbook behavior our code relies on): renders each row with the model's chat template
(the renderer) and tokenizes it; opens a serverless training session (an id `ts-...`, returned as `job_id`,
`src/step2_train.py:166`); streams batches of tokens to it for each optimizer step (no dataset upload); saves
sampler checkpoints at save points (epoch ends and the end); scores the eval set at those save points
(`checkpoint_eval_loss`) and at epoch ends (`eval_loss`); and prints one metrics line per step, which we capture
into `ft_metrics` (`src/step2_train.py:139`).

## 4. Fireworks REST calls our code makes

All through one helper, `fw()` (`src/fwdbx.py:222`): `https://api.fireworks.ai`, bearer key, partner User-Agent.

| Call | Where | Why | Docs |
| --- | --- | --- | --- |
| `GET /v1/accounts/<id>` | `src/step0_preflight.py:35` | Key works for the account | |
| `GET /v1/accounts/fireworks/models/<model>` | `src/step0_preflight.py:37`, `src/models_lookup.py:29` | Base model exists, `READY`, context length | [Get Model](https://docs.fireworks.ai/api-reference/get-model) |
| `GET /v1/accounts/<id>/trainingSessions/<ts>/checkpoints` (paged) | `src/step2_train.py:176` | List the session's checkpoints; keep the `promotable` (sampler) ones | [List and promote](https://docs.fireworks.ai/fine-tuning/training-api/serverless#promote-a-sampler-checkpoint-to-a-model) |
| `POST /v1/<checkpoint name>:promote` | `src/step2_train.py:187` | Promote the best checkpoint (lowest `checkpoint_eval_loss`, newest if none scored, `src/fwdbx.py:354`) to `accounts/<id>/models/uc-loop-<run>` | same |
| `DELETE /v1/accounts/<id>/trainingSessions/<ts>` | `src/step2_train.py:196` | Close exactly this run's session (it holds a training slot), in a `finally` | |
| `GET /v1/accounts/<id>/models/uc-loop-<run>` | `src/step2_train.py:203`, `src/step6_register.py:92` | The promoted model's state and kind | [Get Model](https://docs.fireworks.ai/api-reference/get-model) |
| `POST /v1/accounts/<id>/deploymentShapeVersions:match` | `src/step4_serve.py:40` | Shapes that fit: the LoRA model itself (live merge), then the base with addons | [Match Deployment Shape Versions](https://docs.fireworks.ai/api-reference/match-deployment-shape-versions) |
| `GET /v1/<shape version>` | `src/step4_serve.py:45` | GPU type and count of each shape; we take the fewest GPUs | [Get Deployment Shape Version](https://docs.fireworks.ai/api-reference/get-deployment-shape-version) |
| `POST /v1/accounts/<id>/deployments` | `src/step4_serve.py:92` | Create the deployment (scale to zero after 600 s) | [Create Deployment](https://docs.fireworks.ai/api-reference/create-deployment) |
| `GET /v1/accounts/<id>/deployments/<d>` | `src/step4_serve.py:101`, `src/step5_teardown.py:35`, `src/gateway_connect.py:41` | Wait for `READY`; state before teardown or connect | [Get Deployment](https://docs.fireworks.ai/api-reference/get-deployment) |
| `POST` and `GET /v1/accounts/<id>/deployedModels` | `src/step4_serve.py:113`, `:116` | Addon path only: load the LoRA onto the base deployment | [Load LoRA](https://docs.fireworks.ai/api-reference/create-deployed-model), [List LoRAs](https://docs.fireworks.ai/api-reference/list-deployed-models) |
| `POST /inference/v1/chat/completions`, model `<model>#<deployment>` | `src/step4_serve.py:131` | Smoke test: 3 prompts from the data | [Sending requests to a LoRA](https://docs.fireworks.ai/fine-tuning/deploying-loras#sending-requests) |
| `DELETE /v1/accounts/<id>/deployments/<d>?ignoreChecks=true` | `src/step4_serve.py:147`, `src/step5_teardown.py:86` | Delete after a test, a failure, or teardown; only deployments this run recorded | [Delete Deployment](https://docs.fireworks.ai/api-reference/delete-deployment) |

Serving a LoRA, live merge vs addon: [Deploying LoRAs](https://docs.fireworks.ai/fine-tuning/deploying-loras).

## 5. Databricks side after training

| What | Call | Where | Docs |
| --- | --- | --- | --- |
| External metadata for the model | `GET`, then `POST /api/2.0/lineage-tracking/external-metadata` (system type `OTHER`, entity type `model`) | `src/step3_lineage.py:29` | [External lineage](https://docs.databricks.com/aws/en/data-governance/unity-catalog/external-lineage/) |
| Lineage edges | `POST /api/2.0/lineage-tracking/external-lineage`: source table to model, and snapshot to model when copied; run facts (sha256, rows, versions) as properties; idempotent on AlreadyExists | `src/step3_lineage.py:52` | same |
| MLflow run | One run per training run, found again by its `run_tag` tag: params, loss curves from `ft_metrics`, checkpoint table, the pinned data as a dataset input | `src/step6_register.py:108` | [MLflow on Databricks](https://docs.databricks.com/aws/en/mlflow/) |
| UC model version | `mlflow.pyfunc.log_model(..., registered_model_name=<catalog>.<schema>.fireworks_ft_model)`: a small proxy (`src/gateway_model.py`) that calls the gateway model service; weights stay on Fireworks, ids are version tags | `src/step6_register.py:177` | [Models in Unity Catalog](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/) |
| Alias `champion` | Moved to each new version (`src/step6_register.py:198`), or by hand (`src/set_champion.py:36`) | | same |
| Provider service | `POST /api/2.1/unity-catalog/model-provider-services` (custom provider, base URL `https://api.fireworks.ai/inference/v1`, key by `secret_reference`, target `<model>#<deployment>` with `endpoint_route: chat/completions`); later `PATCH` of `config.targets` only | `src/gateway_connect.py:88` | [Unity Gateway](https://docs.databricks.com/aws/en/ai-gateway/) |
| Model service | `POST /api/2.1/unity-catalog/model-services` with an inference table and a per-minute rate limit; later `PATCH` of `config.routing.destinations` only | `src/gateway_connect.py:101` | same |
| Calls through the gateway | `POST https://<workspace-host>/ai-gateway/mlflow/v1/chat/completions` (or `/ai-gateway/openai/v1`), model `<catalog>.<schema>.fireworks_ft_chat`, the caller's Databricks token, optional `Databricks-Ai-Gateway-Request-Tags` | `src/gateway_model.py:38`, `app/backend/runs.py:514`, `scripts/_gateway.py:49` | same |

Callers need `EXECUTE` on the model service only. Granting it on the provider service would let them skip the rate
limit and the inference table.

## 6. Build your own: the minimum

1. A job that reads your table through Unity Catalog as a known identity and pins what it read (copy or Delta
   version) with a hash.
2. A job task that installs the cookbook and runs the SFT recipe in serverless mode on that data, then lists the
   session's checkpoints, promotes one, and deletes the session.
3. Lineage from the table to an external metadata object for the model.
4. A deployment on Fireworks, behind a Unity Gateway provider and model service that reference the key as a secret.
5. A log table keyed by run, so every later step (and any UI) reads state from Unity Catalog.

Keep the key in one Unity Catalog secret, read only by jobs. Everything else (UI, agents, CLI) starts jobs and
reads tables.
