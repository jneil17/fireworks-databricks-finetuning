# Databricks App: Fireworks fine-tuning UI

A FastAPI backend and a React (Vite, TypeScript) frontend in one Databricks App. The app orchestrates; the bundle
jobs (`preflight`, `train`, `serve`, `teardown`) do the work. Status: app plan step 4, not yet tested end to end in
a workspace. The UI covers table picking, column mapping, preview, a live cost estimate, preflight, train (behind a
cost confirm), serve plan and deploy (behind a GPU cost confirm), the gateway setup command, chat and teardown.

## Layout

```
app.yaml            Databricks Apps runtime: uvicorn command, env from app resources (valueFrom)
requirements.txt    Python deps (pip install at deploy)
package.json        Frontend deps and build; at the app root so Databricks Apps runs npm install + npm run build
vite.config.ts      builds frontend/ into static/
backend/
  main.py           routes: /api/health, /api/config, /api/me, /api/catalogs, /api/schemas, /api/tables,
                    /api/columns, /api/preview
  runs.py           step 4: estimate, preflight, train, runs, serve, gateway, chat, teardown (spend needs confirm_cost)
  common.py         name checks, quoting, SQL on the app's warehouse
  clients.py        two SDK clients: app service principal (jobs) and on-behalf-of-user (UC browsing, previews)
  settings.py       non-secret settings from env; partner User-Agent
frontend/src/       React stepper: Data, Columns, Settings (App.tsx), Train, Serve, Clean up (runs.tsx); api.ts
static/             build output (gitignored; rebuilt by the platform at deploy)
```

The bundle side is [`../resources/app.yml`](../resources/app.yml).

## Auth

- **User (on-behalf-of-user).** Databricks Apps forwards the signed-in user's token in the
  `x-forwarded-access-token` header. `user_client()` builds a `WorkspaceClient` from it (with `auth_type="pat"` so
  the SDK ignores the app's own OAuth env vars). Catalog, schema, table and column listing and the preview query
  run as the user, so their grants, row filters and column masks apply. Scopes requested: `sql`,
  `catalog.catalogs:read`, `catalog.schemas:read`, `catalog.tables:read`. The user also needs `CAN USE` on the
  warehouse and `SELECT` on the table.
- **App service principal.** `sp_client()` (default `WorkspaceClient()`) for the jobs, through the app resources
  that grant `CAN_MANAGE_RUN` on each job.
- **No Fireworks key in the app.** The key stays in the Unity Catalog secret that the jobs read at run time.
  `/api/config` returns non-secret settings only.

## Configuration

| Variable | Source |
| --- | --- |
| `PREFLIGHT_JOB_ID`, `TRAIN_JOB_ID`, `SERVE_JOB_ID`, `TEARDOWN_JOB_ID` | `app.yaml` `valueFrom` the job app resources; also `config.env` in `resources/app.yml` |
| `WAREHOUSE_ID` | `app.yaml` `valueFrom: sql-warehouse`; also `config.env` (bundle variable `warehouse_id`) |
| `FT_SCHEMA` (`<catalog>.<schema>`), `FW_ACCOUNT` (`<fireworks-account-id>`) | `config.env` in `resources/app.yml` from bundle variables. Fallback: read from the preflight job's parameters |

`config.env` is applied when the app is started with `databricks bundle run fireworks_ft_app`, not from the UI.

## Telemetry

Every SDK client carries `fireworks_finetuning-app/<version>` (`Config(product=..., product_version=...)`) and
`partner/fireworks` (`useragent.with_partner`), following the partner `<isv>_<product>/<version>` format.

## Run locally

```bash
cd app
npm install && npm run build                        # writes static/
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export DATABRICKS_CONFIG_PROFILE=<profile> WAREHOUSE_ID=<warehouse-id>
LOCAL_DEV=1 .venv/bin/uvicorn backend.main:app --port 8000   # open http://localhost:8000
```

Without the header, UC routes return 401 unless `LOCAL_DEV=1`, which makes the user client fall back to your CLI
profile. It is ignored inside Databricks Apps. For frontend work, `npm run dev` serves on :5173 and proxies `/api`
to :8000.

## Deploy

From the repo root, with the bundle variables set (`catalog`, `fw_account`, `warehouse_id`):

```bash
databricks bundle deploy
databricks bundle run fireworks_ft_app    # starts the app and applies config.env
```

## References followed

- Bundle `app` resource (`source_code_path`, `resources`, `user_api_scopes`, `config`):
  https://docs.databricks.com/aws/en/dev-tools/bundles/resources
- `config.env` is passed to the deployment and needs `bundle run` to apply:
  https://github.com/databricks/cli/issues/4901 , https://github.com/databricks/cli/issues/3679
- User authorization, `x-forwarded-access-token`, scope names:
  https://docs.databricks.com/aws/en/dev-tools/databricks-apps/auth
- Build order with `package.json` at the root (npm install, pip install, npm run build, command):
  https://docs.databricks.com/aws/en/dev-tools/databricks-apps/deploy
- `DATABRICKS_APP_PORT` substituted in `command`:
  https://docs.databricks.com/aws/en/dev-tools/databricks-apps/app-runtime
- Apps Cookbook: FastAPI layout and table read
  (https://apps-cookbook.dev/docs/fastapi/building_endpoints/tables_read), OBO header pattern
  (https://apps-cookbook.dev/docs/streamlit/authentication/users_obo), jobs
  (https://apps-cookbook.dev/docs/streamlit/workflows/workflows_run), source
  https://github.com/databricks-solutions/databricks-apps-cookbook/tree/main/fastapi
- Partner User-Agent: https://databrickslabs.github.io/partner-architecture/isv-partners/telemetry-attribution
  and https://databrickslabs.github.io/partner-architecture/isv-partners/telemetry-attribution/sdks
