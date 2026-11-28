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

## Data and governance

- Tables with a row filter or column mask don't allow time travel, so step 1 pins the training data by
  copying it to a snapshot table and recording its version and a sha256. Step 2 refuses to train if the hash
  no longer matches (TESTED).
- The masked `email` column is never selected, so it never leaves the source table (TESTED).
- The snapshot carries no row filter or mask. Keep it in a restricted schema or drop it after training.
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
  survives the session, so step 2 closes it (TESTED). The recipe doesn't return the session name, so step 2
  closes a session only when exactly one started during the run; otherwise it logs the candidates.

## The Fireworks key

- The key lives in one Unity Catalog secret. Serverless jobs read it at run time with
  `GET /api/2.1/unity-catalog/secrets/<name>?include_value=true` (field `effective_value`), and the gateway provider
  references it with `api_key.secret_reference = secrets/<catalog>.<schema>.<name>`, so neither copies it
  (TESTED 2026-11-27: preflight read it from a serverless job; a provider built this way served requests).
- Workspace secret scopes can't be referenced by a provider service; only Unity Catalog secrets (TESTED).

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

## Before production

- Run the jobs as a service principal, not a personal account, and own the gateway services with it.
- Keep the snapshot tables in a restricted schema, or drop them after training.
- Add a serverless egress policy that allows only `api.fireworks.ai` (plus GitHub and PyPI for the training
  dependency install).
- Keep training logs in a Unity Catalog volume instead of the job's temp dir.
- Grant callers `USE CATALOG`, `USE SCHEMA` and `EXECUTE` on the model service only. Avoid `ALL PRIVILEGES` on
  the schema (it also grants `EXECUTE` on every service in it) and `EXECUTE` on the provider service (callers
  could call it directly, skipping the rate limit and inference table).
