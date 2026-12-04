# Changelog

All notable changes to this project. The version matches the User-Agent the jobs and the app send
(`fireworks_finetuning-loop/<version>`, `fireworks_finetuning-app/<version>`).

## [0.1.0] - unreleased

First public release: fine-tune a Fireworks model on a Unity Catalog table from Databricks serverless jobs, with
lineage and an optional deployment served through Unity Gateway.

### Jobs (Databricks Asset Bundle)

- `setup` (optional demo table with a row filter and a column mask), `models` (free lookup of trainable base models
  through the Fireworks models API), `preflight` (source, columns, nulls, duplicate ids, model state, pin mode),
  `train`, `register`, `serve`, `gateway`, `champion` and `teardown`, all on serverless compute.
- Column mapping per run (id, prompt, response), or a generated id from the content.
- Snapshot: a governed source (row filter or column mask) is copied to an owner-only snapshot table; a source with
  neither is pinned by its Delta version with no copy. The training rows are hashed (sha256) and the train step
  refuses to run if they changed.
- Row-set check: when a run starts from the app, the job refuses to train on rows the requesting user can't see.
- Held-out eval rows (by fraction or a split column), train, eval and checkpoint losses, and promotion of the best
  checkpoint; the run closes only its own training session.
- Token and cost estimates that count each model's chat template; the train step records the measured tokens.
- Lineage from the source table to the Fireworks model in Unity Catalog (external lineage), an MLflow run, and a
  Unity Catalog model version with a `champion` alias.
- Optional snapshot drop after a run; `teardown` with a list-only mode that reports what a run left behind.
- Serve: plan by default (free); deploy and keep up (scales to zero after 10 idle minutes), or deploy, smoke-test and
  delete. Live merge first, then an addon deployment.
- Unity Gateway: a model service that holds the Fireworks key by secret reference, with rate limits and an
  inference table; requests are tagged per application and run.
- A `prod` target where every job runs as a runner service principal, and `scripts/sp_grants.sh` for its
  least-privilege grants (not yet tested end to end).
- Partner User-Agent on every Databricks SDK and Fireworks call.

### Databricks App

- Browse Unity Catalog tables as the signed-in user, map columns, preview rows and the training JSONL.
- Model picker with list prices, estimated cost and time, and the tested serve path for each model.
- Start preflight, training, serving, the gateway and clean-up with a cost confirmation before anything that bills.
- Run page with live progress, the loss curve, checkpoints, lineage, registry links and what the run left behind;
  a compare page across runs; a governance view; chat through the gateway.

### Scripts and docs

- `scripts/test_models.py`: free plan (cost and time) for several models, `--confirm` to run them.
- `scripts/store_fireworks_key.sh` (key prompt with input hidden), `scripts/gateway_setup.sh`,
  `scripts/query_gateway.py`, `scripts/gateway_load.py`.
- Headless runbook (every app action as a CLI or API call, marked free or billed), orchestration notes,
  architecture diagrams and findings, each tagged TESTED or DOCUMENTED.
- GPU costs are list estimates per GPU type from https://fireworks.ai/pricing.
- Unit tests (no network), a leak scan and CI checks.
