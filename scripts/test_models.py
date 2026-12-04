#!/usr/bin/env python3
"""Train (and optionally serve) several base models on the same table, then compare them in the app.

Runs from your laptop with the Databricks CLI. It starts the bundle's own jobs (the same ones the app starts), one
model at a time: the train job allows one run at a time, and so does a Fireworks training-session slot.

    # 1. Dry run: prints the plan per model and creates nothing
    BUNDLE_VAR_catalog=<catalog> BUNDLE_VAR_schema=<schema> BUNDLE_VAR_fw_account=<fireworks-account-id> \\
    BUNDLE_VAR_warehouse_id=<warehouse-id> python3 scripts/test_models.py --profile <profile> --models all-main

    # 2. The same with --confirm: trains each model (bills training tokens), serves only the models in --serve
    #    (bills GPU while up), and always tears down what it deployed, even on Ctrl-C or an error
    ... python3 scripts/test_models.py --profile <profile> --models all-main --serve glimmer --confirm

    --eval-fraction auto|0|0.1 and --split-col set the held-out eval rows (the best checkpoint by eval loss is promoted);
    --skip-register skips the free MLflow + Unity Catalog model task after training.

--models takes short names from app/backend/models.py (`all-main` = glimmer, qwen3.6-35b, qwen3.8-27b, glm5.3-flash)
or `all`. A model whose serve path is `none` or `serverless_lora` is never served, even if listed in --serve.

Never prints keys or tokens: the Fireworks key stays in the Unity Catalog secret that the jobs read.
"""
import argparse
import atexit
import json
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from backend import models  # noqa: E402  (pure data: prices, serve paths, ids)

TERMINAL = {"TERMINATED", "SKIPPED", "INTERNAL_ERROR"}
POLL_SECONDS = 60


# ---------------------------------------------------------------------------------------------------- CLI helpers

def cli(*args, check=True) -> str:
    r = subprocess.run(["databricks", *args, "--profile", A.profile], cwd=ROOT, capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit(f"databricks {' '.join(args[:3])} failed: {(r.stderr or r.stdout).strip()[:600]}")
    return r.stdout


def cli_json(*args):
    return json.loads(cli(*args, "-o", "json") or "{}")


def sql(statement: str):
    """Rows (lists of strings) from the warehouse, or None if a table doesn't exist."""
    body = {"warehouse_id": WAREHOUSE, "statement": statement, "wait_timeout": "50s", "format": "JSON_ARRAY",
            "disposition": "INLINE"}
    r = json.loads(cli("api", "post", "/api/2.0/sql/statements", "--json", json.dumps(body)) or "{}")
    while r.get("status", {}).get("state") in ("PENDING", "RUNNING"):
        time.sleep(3)
        r = json.loads(cli("api", "get", f"/api/2.0/sql/statements/{r['statement_id']}") or "{}")
    st = r.get("status", {})
    if st.get("state") != "SUCCEEDED":
        msg = (st.get("error") or {}).get("message", str(st))
        if "TABLE_OR_VIEW_NOT_FOUND" in msg:
            return None
        raise SystemExit(f"query failed: {msg[:400]}")
    return (r.get("result") or {}).get("data_array") or []


def qn(name: str) -> str:
    parts = name.split(".")
    if len(parts) != 3 or not all(p.replace("_", "").replace("-", "").isalnum() for p in parts):
        raise SystemExit(f"--table must be catalog.schema.table (letters, digits, _ or -); got {name!r}")
    return ".".join(f"`{p}`" for p in parts)


def qc(col: str) -> str:
    if not col or any(c in col for c in "`\n\r"):
        raise SystemExit(f"invalid column name {col!r}")
    return f"`{col}`"


# ---------------------------------------------------------------------------------------------------- args

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--profile", required=True, help="Databricks CLI profile (databricks auth profiles)")
ap.add_argument("--models", default="all-main", help="comma-separated short names, all-main, or all")
ap.add_argument("--serve", default="", help="short names to deploy + smoke test after training (opt-in, bills GPU)")
ap.add_argument("--confirm", action="store_true", help="actually start the jobs; without it, print the plan only")
ap.add_argument("--table", default="", help="source table; default <catalog>.<schema>.<source_table or sft_governed>")
ap.add_argument("--id-col", default="id")
ap.add_argument("--prompt-col", default="prompt")
ap.add_argument("--response-col", default="response")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--eval-fraction", default="auto",
                help="held-out eval rows: auto (the recipe carves out up to 10%%, at most 20), 0 (none), or e.g. 0.1")
ap.add_argument("--split-col", default="", help="source column whose value 'eval' marks held-out rows")
ap.add_argument("--skip-register", action="store_true", help="skip the free MLflow + Unity Catalog model task")
ap.add_argument("--drop-snapshot", default="", help="short names whose train run drops its snapshot copy afterwards")
ap.add_argument("--max-usd", type=float, default=12.0,
                help="budget: a serve is skipped if its worst case (plan's GPUs x 30 minutes) would pass it")
A = ap.parse_args()

env = {k: os.environ.get(f"BUNDLE_VAR_{k}", "") for k in ("catalog", "schema", "fw_account", "warehouse_id", "source_table")}
missing = [k for k in ("catalog", "fw_account", "warehouse_id") if not env[k]]
if missing:
    raise SystemExit("export the bundle variables first: " + ", ".join(f"BUNDLE_VAR_{k}" for k in missing) +
                     " (AGENTS.md, Run order)")
SCHEMA = f"{env['catalog']}.{env['schema'] or 'fireworks_ft'}"
WAREHOUSE = env["warehouse_id"]
TABLE = A.table or f"{SCHEMA}.{env['source_table'] or 'sft_governed'}"
qn(TABLE)

names = [m.strip() for m in A.models.split(",") if m.strip()]
if names == ["all-main"]:
    names = models.ALL_MAIN
elif names == ["all"]:
    names = [m["short"] for m in models.CATALOG]
unknown = [n for n in names + [s.strip() for s in A.serve.split(",") if s.strip()] if n not in models.BY_SHORT]
if unknown:
    raise SystemExit(f"unknown model short names {unknown}; pick from {[m['short'] for m in models.CATALOG]}")
SERVE = {s.strip() for s in A.serve.split(",") if s.strip()}

# ---------------------------------------------------------------------------------------------------- plan

me = cli_json("current-user", "me")
print(f"workspace user: {me.get('userName')}   profile: {A.profile}")
p, r = qc(A.prompt_col), qc(A.response_col)
rows = sql(f"SELECT count(*), avg(length({p}) + length({r})) FROM {qn(TABLE)} WHERE {p} IS NOT NULL AND {r} IS NOT NULL")
if rows is None:
    raise SystemExit(f"table {TABLE} not found (or not visible to you)")
n_rows, avg_chars = int(rows[0][0] or 0), float(rows[0][1] or 0)
print(f"table: {TABLE}   rows: {n_rows:,}   epochs: {A.epochs}   (token estimates include each model's chat template)")
if A.split_col:
    ev = sql(f"SELECT count_if(lower(CAST({qc(A.split_col)} AS STRING)) = 'eval') FROM {qn(TABLE)}")
    n_eval = int(ev[0][0] or 0)
    split = (f"split column {A.split_col!r}: {n_eval} eval rows visible to you" +
             ("; none visible (a row filter may hide them), so the recipe carves out its own" if not n_eval else ""))
elif A.eval_fraction in ("0", "none"):
    split = "none: checkpoints go unscored, so the newest one is promoted"
elif A.eval_fraction == "auto":
    split = f"recipe carve-out: about {min(20, int(n_rows * 0.1))} rows held out of training (10%, at most 20)"
else:
    split = f"{float(A.eval_fraction):.0%} held out in the snapshot (stable by id): about {int(n_rows * float(A.eval_fraction))} rows"
print(f"eval split: {split}")
print("checkpoints: saved at each epoch end and scored on the eval set; the one with the lowest eval loss is promoted "
      "(the newest when none is scored), then the run's own training session is closed")
print("register: " + ("skipped (--skip-register)" if A.skip_register else
                      "MLflow run + Unity Catalog model version, alias champion (free)") + "\n")

looked = sql(f"SELECT model, state, error, CAST(checked_at AS STRING) FROM {qn(SCHEMA + '.fw_models')}")
looked = {x[0]: x for x in looked} if looked is not None else None


def available(entry):
    if looked is None:
        return False, "not looked up yet (open the app's New fine-tune page, or run the free `models` job)"
    x = looked.get(models.model_id(entry))
    if not x:
        return False, "not looked up yet"
    if x[2]:
        return False, f"not found in the Fireworks models API ({x[2][:80]})"
    return (True, "") if x[1] == "READY" else (False, f"state {x[1]}")


def will_serve(entry):
    return entry["short"] in SERVE and entry["serve_path"] not in ("none", "serverless_lora")


plan, total_train, total_serve = [], 0.0, 0.0
print(f"{'model':<28} {'available':<10} {'train cost':>10} {'train time':>14}  {'serve path':<16} {'GPU per 30 min':>14}  serve?")
for short in names:
    e = models.BY_SHORT[short]
    ok, why = available(e)
    tokens = models.estimate_tokens(e, n_rows, avg_chars, A.epochs)  # same estimate as the app
    est = models.estimate(e, tokens)
    s30 = models.serve_cost_30min(e)
    srv = will_serve(e)
    mins = est["minutes"]
    print(f"{e['name']:<28} {'yes' if ok else 'NO':<10} {'$%.2f' % est['usd']:>10} "
          f"{(('%d min' % mins[0] if mins[0] == mins[1] else '%d-%d min' % tuple(mins)) if mins else 'not measured'):>14}  {e['serve_path']:<16} "
          f"{('$%.2f' % s30) if s30 is not None else 'n/a':>14}  "
          f"{'yes' if srv else ('skipped: ' + e['serve_path'] if short in SERVE else 'no')}")
    if not ok:
        print(f"    unavailable: {why}")
    if short in SERVE and e["serve_path"] == "untested":
        print("    serving is untested for this model: it may fail; the serve job deletes a failed deployment")
    plan.append((e, ok, srv))
    total_train += est["usd"] if ok else 0
    total_serve += (s30 or 0) if ok and srv else 0
print(f"\ntotal if all available models train: about ${total_train:.2f} in training tokens"
      + (f", plus about ${total_serve:.2f} of GPU if each serve uses one GPU for 30 minutes (usually 10 to 20; bigger models need more GPUs)" if total_serve else "")
      + ".\nPrices: " + "docs.fireworks.ai/fine-tuning/training-api/serverless (2026-12-01); "
      f"GPU per 30 min is one GPU of the tested type at its {models.GPU_PRICE_LABEL} ({models.GPU_PRICE_AS_OF}).")

if not A.confirm:
    print("\nDry run: nothing was created. Add --confirm to start (bills training tokens"
          + (", and GPU for --serve" if SERVE else "") + ").")
    sys.exit(0)

todo = [(e, srv) for e, ok, srv in plan if ok]
skipped = [e["name"] for e, ok, _ in plan if not ok]
if skipped:
    print(f"\nskipping unavailable: {', '.join(skipped)}")
if not todo:
    raise SystemExit("nothing to run")

# ---------------------------------------------------------------------------------------------------- run

summary = cli_json("bundle", "summary")
JOBS = {k: int(v["id"]) for k, v in (summary.get("resources", {}).get("jobs") or {}).items() if v.get("id")}
for k in ("train", "serve", "teardown"):
    if k not in JOBS:
        raise SystemExit(f"bundle job {k!r} not deployed; run `databricks bundle deploy` first")

active: dict = {}       # job run id -> kind, while running
served_tags: list = []  # run tags with a serve run started: always torn down
results: list = []
_cleaned = False


def run_now(kind: str, params: dict) -> int:
    out = cli_json("jobs", "run-now", "--no-wait", "--json",
                   json.dumps({"job_id": JOBS[kind], "job_parameters": {k: str(v) for k, v in params.items()}}))
    rid = int(out["run_id"])
    active[rid] = kind
    return rid


def wait(rid: int, label: str) -> dict:
    last = None
    while True:
        r = cli_json("jobs", "get-run", str(rid))
        st = r.get("state", {})
        now = f"{st.get('life_cycle_state')} {st.get('result_state') or ''}".strip()
        if now != last:
            print(f"  {time.strftime('%H:%M')} {label}: {now}", flush=True)
            last = now
        if st.get("life_cycle_state") in TERMINAL:
            active.pop(rid, None)
            return r
        time.sleep(POLL_SECONDS)


def cleanup():
    """Always: cancel what this script still has running, then tear down every run it served."""
    global _cleaned
    if _cleaned:
        return
    _cleaned = True
    for rid, kind in list(active.items()):
        print(f"cancelling {kind} run {rid}", flush=True)
        cli("jobs", "cancel-run", str(rid), check=False)
    for rid, kind in list(active.items()):
        try:
            wait(rid, f"{kind} (cancelling)")
        except SystemExit:
            pass
    for tag in served_tags:
        print(f"teardown for run {tag} (deletes only deployments this run recorded)", flush=True)
        try:
            t = wait(run_now("teardown", {"run_tag": tag}), "teardown")
            print(f"  teardown {t.get('state', {}).get('result_state')}", flush=True)
        except SystemExit as e:
            print(f"  TEARDOWN DID NOT RUN for {tag}: {e}. Run it yourself: "
                  f"databricks bundle run teardown --params run_tag={tag}", flush=True)


def on_signal(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


atexit.register(cleanup)
signal.signal(signal.SIGTERM, on_signal)

DROP = {x.strip() for x in A.drop_snapshot.split(",") if x.strip()}
spent = 0.0  # worst-case dollars committed so far: training estimates plus each serve's GPUs x 30 minutes
try:
    for e, srv in todo:
        spent += models.estimate(e, models.estimate_tokens(e, n_rows, avg_chars, A.epochs))["usd"]
        print(f"\n== {e['name']}: train", flush=True)
        params = {"drop_snapshot": "true" if e["short"] in DROP else "false", "source_table": TABLE, "id_col": A.id_col, "prompt_col": A.prompt_col,
                  "response_col": A.response_col, "base_model": models.model_id(e), "epochs": A.epochs,
                  "requested_by": f"scripts/test_models.py ({me.get('userName', '')})", **models.train_overrides(e),
                  "eval_fraction": A.eval_fraction, "split_col": A.split_col,
                  "register": "false" if A.skip_register else "true"}
        rid = run_now("train", params)
        r = wait(rid, "train")
        res = {"model": e["name"], "run": rid, "train": r.get("state", {}).get("result_state"), "serve": "not asked"}
        results.append(res)
        if res["train"] != "SUCCESS":
            print(f"  train did not succeed; see {r.get('run_page_url')}", flush=True)
            continue
        if not srv:
            continue
        # Budget: the serve plan (free) says how many GPUs the deployment takes; worst case is the job's 30 minutes.
        wait(run_now("serve", {"run_tag": rid, "confirm": "--plan-only", "keep": "--no-keep",
                               "requested_by": params["requested_by"]}), "serve plan")
        pl = sql(f"SELECT details FROM {qn(SCHEMA + '.ft_runs')} WHERE run_tag = '{rid}' AND step = 'serve_plan' "
                 "ORDER BY at DESC LIMIT 1") or []
        sd = (json.loads(pl[0][0]).get("shape_details") or {}) if pl else {}
        gpus = int(sd.get("gpus") or 1)
        worst = gpus * models.gpu_hour_usd(sd.get("gpu")) / 2  # list price for the planned shape's GPU type
        if spent + worst > A.max_usd:
            print(f"  serve skipped: {gpus} GPU(s) x 30 min = ${worst:.2f} would pass --max-usd ${A.max_usd:.2f} "
                  f"(${spent:.2f} so far)", flush=True)
            res["serve"] = f"skipped ({gpus} GPUs)"
            continue
        spent += worst
        print(f"== {e['name']}: serve on {gpus} GPU(s) (deploy, smoke test, delete); budget so far ${spent:.2f} "
              "worst case", flush=True)
        served_tags.append(str(rid))
        s = wait(run_now("serve", {"run_tag": rid, "confirm": "--confirm", "keep": "--no-keep",
                                   "requested_by": params["requested_by"]}), "serve")
        res["serve"] = s.get("state", {}).get("result_state")
except KeyboardInterrupt:
    print("\ninterrupted: cleaning up", flush=True)
finally:
    cleanup()

# ---------------------------------------------------------------------------------------------------- summary

print("\nsummary")
print(f"{'model':<28} {'run':<18} {'train':<10} {'final loss':>10} {'eval loss':>10} {'best step':>9} {'train time':>11}  {'serve':<10} ready")
for res in results:
    tag = str(res["run"])
    got = sql(f"SELECT step, details FROM {qn(SCHEMA + '.ft_runs')} WHERE run_tag = '{tag}' "
              "AND step IN ('train_done', 'serve_outcome') ORDER BY at") or []
    d = {step: json.loads(det) for step, det in got}
    td, so = d.get("train_done", {}), d.get("serve_outcome", {})
    loss = td.get("final_loss")
    secs = td.get("train_seconds")
    ev = td.get("final_eval_loss")
    print(f"{res['model']:<28} {tag:<18} {res['train'] or '?':<10} {('%.3g' % loss) if loss is not None else 'n/a':>10} "
          f"{('%.3g' % ev) if ev is not None else 'n/a':>10} {str(td.get('promoted_step') or 'n/a'):>9} "
          f"{(f'{secs // 60} min' if secs else 'n/a'):>11}  {so.get('outcome', res['serve']):<10} "
          f"{(str(so['ready_seconds']) + ' s') if so.get('ready_seconds') else ''}")

app = cli_json("apps", "get", "fireworks-ft-app") if results else {}
if app.get("url"):
    print(f"\ncompare: {app['url']}/#/compare/{','.join(str(x['run']) for x in results[:4])}")
