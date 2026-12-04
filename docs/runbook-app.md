# Runbook: one full run from the app (manual test)

Goal: one person, starting from a ready table, picks a model in the app, trains it, serves it, chats with it, and
tears it down. If every step below passes, the app is ready to hand to someone else ("you can deploy with this app").

Time: about 60 to 90 minutes, mostly waiting on training and the deployment. Cost: about $0.10 to $0.50 of training
for the demo table, plus about $4 per 30 minutes while a deployment is up.

**SHOT n** marks a screenshot for the docs. Save them to one folder outside the repo (for example
`~/Desktop/runbook-shots/`), named as shown. Don't commit them as-is: they show your email and workspace URL. An
agent redacts them before any go into `docs/screenshots/`.

## 0. Is your data ready? (start here if you're new)

This app is for someone whose training data is already in a Unity Catalog table. It does not clean or build a
dataset. Check each line; if any is "no", stop here and fix the data first.

| Check | Needed |
| --- | --- |
| Where | A Delta table (not a view) you can `SELECT` |
| Columns | One prompt column and one response column, strings, no nulls |
| Id | A unique int id column, or none (the app can generate one) |
| Shape | One user turn and one assistant reply per row; no multi-turn chats or system prompts yet |
| Length | Rows under 4,096 tokens (the run stops if more than 20% are longer) |
| Size | At least about 100 rows; up to a few hundred thousand |

Not there yet? Do this first, then come back:
1. Read README, "Bring your own data": it has a `CREATE TABLE ... AS SELECT` that maps your columns to
   `id, prompt, response`.
2. Or open this repo in a coding agent (Claude Code, Codex, Cursor) and ask it to "get my table ready for training".
   `AGENTS.md` tells it what to check and to ask before it changes anything.
3. For building or cleaning the dataset itself (formatting chats, filtering, dedup), see the Fireworks fine-tuning
   docs and the Fireworks cookbook (`github.com/fw-ai-external/cookbook`).
4. Just testing? Use the demo table `sft_governed` (`databricks bundle run setup`), or `sft_open` (same rows, no
   row filter or mask) to test the no-copy path.

## 1. Before you start (once)

1. The bundle is deployed (`databricks bundle deploy`) and the Fireworks key secret exists (README, "Quick start").
2. No other training run is going in the same Fireworks account (a paid test from an agent counts; check the
   Fireworks console's training page).
3. Sign in to the workspace in your browser.

## 2. Open the app

1. `databricks bundle run fireworks_ft_app` prints the URL; open it. First time only: approve the authorization screen.
   **SHOT 01** `01_app_home.png`: the home page (Training runs) with the sidebar.
2. Pass: the page loads, your name shows at the bottom of the sidebar, no error banner.

## 3. Pick the table and map columns

1. Sidebar, **New fine-tune**. The wizard has four tabs: Data, Columns, Settings, Preflight and train.
   **Data**: pick catalog, schema, table; **Next**. **SHOT 02** `02_table_picker.png`.
2. **Columns**: map ID (or "None: generate"), Prompt and Response, then **Preview 20 rows**. The preview shows the
   rows and "JSONL that will be trained on". **SHOT 03** `03_mapping_preview.png`.
3. Pass: preview rows look right; a masked column never appears.

## 4. Pick a model

1. **Next** to the **Settings** tab ("Training settings"). The base models are cards: each shows its context
   length, price per 1M training tokens, an estimated cost and time for your table, and its serve path
   (**Look up again** refreshes which models are available). **SHOT 04** `04_model_picker.png`.
2. For a first full run pick **Muse Glimmer 30B** (the default; live merge TESTED). Qwen 3.8 27B also deploys
   (live merge on 1x H100, TESTED 2026-12-02). Any other model can be trained; Qwen 3.6 has no serve path, GLM 5.3
   Flash serves only as serverless LoRA (needs account access), and the rest are untested.
3. Leave the training settings below the cards at their defaults (3 epochs, LoRA rank 16) unless you're testing them.
   **SHOT 05** `05_settings_estimate.png`: the settings with the estimate.

## 5. Preflight (free)

1. **Next** to the **Preflight and train** tab. Under "1. Preflight", click **Run preflight (free)**. It checks the
   key, the model, the table, columns, nulls and duplicate ids, as the job identity (a few minutes).
2. Read the pin label above the result: **Copied to a snapshot table** (the table has a row filter or mask) or
   **No copy: pinned by Delta version**. **SHOT 06** `06_preflight_ok.png`.
3. Pass: "preflight OK". On failure it lists each problem with its fix; fix the data, not the governance.

## 6. Train (paid)

1. Optional, under "2. Train": tick **Drop the snapshot copy after the run is recorded** (`drop_snapshot`). It is
   always shown; for a no-copy table it says there is nothing to drop.
2. Click **Train...**. The "Start training?" box shows rows, tokens and cost; click **Start training (bills)**.
   **SHOT 07** `07_train_confirm.png`.
3. The run page opens. The **Progress** card shows Preflight, Snapshot, Train, Lineage, Serve (registration runs
   after Train and shows up as the links below). Leave it open or come back via **Training runs**.
   **SHOT 08** `08_run_in_progress.png`.
4. Pass, about 15 to 50 minutes later: Snapshot, Train and Lineage green, a Fireworks model `uc-loop-<run id>`
   READY. On the run page:
   - **Details** (right): base model, output model, dataset, rows, estimated cost. The measured cost is on Compare.
   - **Training** card: loss curve, one row per checkpoint with eval loss, which one was **PROMOTED** and why, and
     links to the MLflow run and the Unity Catalog model version (alias `champion`) at its top right.
   - **Run lineage**: source table, **Pinned by** (snapshot copy or Delta version), snapshot table and sha256.
   **SHOT 09** `09_run_done.png`, **SHOT 10** `10_checkpoints.png`.
5. Open the MLflow run (loss curves, parameters, the source as a dataset input) and the UC model's Lineage tab
   (source table, snapshot, job, model version). **SHOT 11** `11_mlflow_run.png`, **SHOT 12** `12_uc_lineage.png`.

## 7. Compare (free)

1. Sidebar, **Compare**: tick this run and one earlier run (2 to 4). Check estimated and measured cost, final train
   loss, final eval loss, the loss curve, best checkpoint, and the MLflow and UC links. **SHOT 13** `13_compare.png`.
2. Pass: numbers fill in for both; eval loss is not near zero while training loss is (that would mean
   memorization).

## 8. Get an endpoint: deploy, then register in Unity Catalog (deploy is paid, GPU)

The run page's **Overview** tab starts with a **Get an endpoint** card: 1 Train, 2 Deploy on Fireworks (keep up),
3 Register in Unity Catalog, one button each.

1. Optional and free: **Deploy** menu (top right), **Plan (pick a shape)**. When it finishes, **Job activity** says it
   in words: "Plan only: nothing deployed. It would use live merge on 1 x <GPU>, about $<n> per 30 minutes ...".
   A plan creates nothing, so there is no endpoint yet. (**Test: deploy, smoke test, delete...** only checks the model
   answers and ends with "Smoke-tested, then deleted (nothing left running)"; it gives no endpoint.)
2. Step 2: **Deploy and keep up...** (the first option in the Deploy menu: the one for real use). The confirm box
   shows the GPU cost and the lifecycle: it scales to zero after 10 idle minutes ($0 while idle; the next call waits
   about 3 to 4 minutes) and Fireworks deletes it after 7 days with no traffic. Click **Deploy (bills GPU)**.
   **SHOT 14** `14_deploy_confirm.png`. Wait for READY (about 4 to 7 minutes): **Job activity** shows live progress
   ("waiting for READY: <n> s"), then "Deployment <id> is up ...". The **Smoke test** card shows 3 answers and the
   **Deployments** table the state, with a **Fireworks** link to the console. **SHOT 15** `15_deployment_ready.png`.
3. Step 3: **Connect to Unity Gateway...**. The confirm box says plainly that anyone with `EXECUTE` on
   `<catalog>.<schema>.fireworks_ft_chat` can spend the Fireworks key through this deployment, and that calls are
   rate-limited and logged to `fireworks_ft_chat_payload`. Click **Connect**. It runs the free `gateway` job (as the
   job identity; the app's service principal gets no gateway rights). No terminal step any more.
4. When step 3 is ticked, click **See Unity Catalog endpoint**: it opens the model service in Unity Gateway. The
   **Your endpoint** card has the base URL (`https://<workspace-host>/ai-gateway/openai/v1`), the model name, how to
   authenticate (a Databricks token; a service principal's OAuth token for apps), what the gateway routes to now
   (**Check now (free)** refreshes it), the grant command with a link to the model service's **Permissions** tab, and
   a Python snippet.
5. The **Chat** card appears while a deployment is up: ask two or three questions from your own data.
   **SHOT 16** `16_chat.png`.
6. Pass: answers come back in the style of your responses; the inference table `fireworks_ft_chat_payload` gets a
   row with your name and the run's request tags (the **Governance** tab counts them).

## 8b. Governance tab (free)

1. Run page, **Governance** tab. **What this run built** shows the chain: source table (version), snapshot or Delta
   pin, train job run, Fireworks model, lineage, UC model version (and whether it's `champion`), deployment, Unity
   Gateway, inference table. Each has its state and a link to the page where it lives (Catalog Explorer, the job
   run, the Fireworks console, Unity Gateway). Gaps are listed at the top ("lineage missing: re-run lineage").
2. **Usage through Unity Gateway**: calls tagged with this run, callers, p50 latency, errors, last 10 calls; read
   as you, so your grants on the inference table apply.
3. **Audit log**: every `ft_runs` step with who asked for it, and the progress lines.
4. **Actions**, each behind a confirm: **Re-run lineage** (reruns only the lineage task), **Re-register** (new UC
   version; register also moves `champion`), **Make champion** (moves the alias to this run's version by hand),
   **Connect gateway**, **Tear down**. All free except what Tear down deletes. **SHOT 16b** `16b_governance.png`.

## 9. Optional clean-up: tear down a deployment you're done with (free; deletes it)

Not a step of every run. Do it after a test, or when a newer model replaces this one; a kept deployment otherwise
idles at $0 and Fireworks deletes it after 7 days with no traffic.

1. **Actions** menu, **Tear down...**, then **Delete deployments**. Only this run's deployments are deleted.
   (A "Deploy + smoke test, then delete" run already deleted its own.) If Unity Gateway points at this deployment,
   the confirm box warns that the endpoint stops answering until you deploy and connect again.
2. **What this run left behind** card, **Check (free)**: lists, deletes nothing. **SHOT 17** `17_left_behind.png`.
3. Pass: deployment DELETED. What stays on purpose: the Fireworks model, the UC model version, the MLflow run, the
   snapshot table (unless dropped), `ft_runs` rows. README, "Clean up" says how to remove those.
4. Stop the app when you're done (workspace **Compute**, **Apps**, the app, **Stop**; or
   `databricks apps stop <app-name>`) so it doesn't bill compute.

## 10. Sign-off

| # | Step | Pass? | Notes |
| --- | --- | --- | --- |
| 0 | Data check understood by a new user | | |
| 2 | App opens, authorizes | | |
| 3 | Table, mapping, preview | | |
| 4 | Model picker, estimate | | |
| 5 | Preflight OK, pin line right | | |
| 6 | Train done, best checkpoint, MLflow, UC model | | |
| 7 | Compare | | |
| 8 | Deploy, connect to Unity Gateway, endpoint card, chat | | |
| 8b | Governance tab: chain, usage, audit, actions | | |
| 9 | Optional clean-up: teardown, nothing left running | | |

All pass: the app is ready to hand over. Anything that fails: note the run id and step, and paste the error to an
agent in this repo.

Repeat with a second model to test the picker and Compare: Qwen 3.8 27B (about $0.17, can also deploy) or GLM 5.3
Flash (about $0.14, no deploy).
