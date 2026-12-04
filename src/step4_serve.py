"""Step 4: deploy the trained LoRA on Fireworks, send test prompts, delete the deployment.

Two documented ways to serve a LoRA (https://docs.fireworks.ai/fine-tuning/deploying-loras):
  live merge: deploy the LoRA model itself; the adapter is merged into the base at deploy time (one per deployment)
  addon:      deploy the base with enableAddons, then load the LoRA onto it (many per deployment)
--mode auto tries live merge first (the path documented for promoted models), then addon.

Costs GPU time while a replica runs. Guard rails: prints a plan and creates nothing without --confirm, stops waiting
for READY after --max-minutes, and deletes the deployment at the end unless --keep (a deployment that failed or
never answered is deleted even with --keep).

    python step4_serve.py <run_tag> --schema <catalog.schema> --fw-account <id> --confirm [--mode auto|live-merge|addon] [--shape-contains b200] [--max-minutes 30] [--keep]
"""
import argparse, os, sys, time
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import (GPU_PRICE_SOURCE, REQUESTED_BY, fw, gpu_hour_usd, last_step, log_step, progress, q, qcol,  # noqa: E402
                   require_account, spark)

FW_ACCOUNT = require_account()

ap = argparse.ArgumentParser()
ap.add_argument("run_tag")
ap.add_argument("--confirm", action="store_true")
ap.add_argument("--plan-only", action="store_true", help="no-op; the job passes it when confirm is off")
ap.add_argument("--no-keep", action="store_true", help="no-op; the job passes it when keep is off")
ap.add_argument("--mode", choices=["auto", "live-merge", "addon"], default="auto")
ap.add_argument("--shape-contains", default="")
ap.add_argument("--max-minutes", type=int, default=30)
ap.add_argument("--keep", action="store_true")
ap.add_argument("--min-replicas", type=int, default=0, help="1 keeps a replica warm (billed all the time)")
a = ap.parse_args()
progress("started", "reading this run's model from ft_runs", run_tag=a.run_tag)

model = last_step(a.run_tag, "train_done")["model"]
base = last_step(a.run_tag, "train_start")["base_model"]
acct = f"/v1/accounts/{FW_ACCOUNT}"


def match(deployment):
    r = fw("POST", f"{acct}/deploymentShapeVersions:match", {"createDeploymentRequest": {"deployment": deployment}})
    return [s["name"] for s in r.get("deploymentShapeVersions", [])]


def describe(shape_version):
    s = fw("GET", f"/v1/{shape_version}").get("snapshot", {})
    return {"gpus": s.get("acceleratorCount"), "gpu": s.get("acceleratorType"), "precision": s.get("precision")}


progress("shapes", "listing deployment shapes that fit (live merge, then addon)", run_tag=a.run_tag)
options = {"live-merge": match({"baseModel": model}), "addon": match({"baseModel": base, "enableAddons": True})}
_all = [n for names in options.values() for n in names]
details = {}
for _i, n in enumerate(_all):
    progress("shapes", f"checking shape {_i + 1} of {len(_all)}", 100 * _i / max(1, len(_all)), run_tag=a.run_tag)
    details[n] = describe(n)
for mode, names in options.items():
    print(f"{mode} shapes for {model if mode == 'live-merge' else base}:")
    for n in names or ["(none)"]:
        print("  ", n, details.get(n, ""))
modes = ["live-merge", "addon"] if a.mode == "auto" else [a.mode]
# Fewest GPUs first, then the order Fireworks returned.
ranked = [(m, n) for m in modes for n in sorted(options[m], key=lambda n: details[n]["gpus"] or 99)
          if a.shape_contains in n]
mode, shape = ranked[0] if ranked else (None, None)
log_step(a.run_tag, "serve_plan", {"requested_by": REQUESTED_BY or None, "confirm": a.confirm, "keep": a.keep,
                                   "model": model, "base_model": base, "mode": mode, "shape": shape,
                                   "shape_details": details.get(shape), "options": options, "details": details})


def outcome(result, **extra):
    """One serve_outcome row per serve run, so results per base model can be compared and the app's model notes
    updated from real runs: served, failed, no_shape or planned."""
    log_step(a.run_tag, "serve_outcome", {"outcome": result, "base_model": base, "model": model, "mode": mode,
                                          "shape": shape, "shape_details": details.get(shape), **extra})


if not shape:
    outcome("no_shape", options={k: len(v) for k, v in options.items()})
    raise SystemExit(f"no deployment shape fits {model} (mode {a.mode}); nothing created")
if not a.confirm:
    outcome("planned")
    _sd = details.get(shape) or {}
    _gpus = _sd.get("gpus") or 1
    print(f"Plan: {'live merge' if mode == 'live-merge' else 'addon'} on {_gpus} x "
          f"{str(_sd.get('gpu') or 'GPU').replace('_', ' ')} (shape {shape.split('/versions/')[0].rsplit('/', 1)[-1]}), "
          f"about ${_gpus * gpu_hour_usd(_sd.get('gpu')) / 2:.2f} per 30 minutes while a replica runs (list estimate "
          f"${gpu_hour_usd(_sd.get('gpu')):.2f} per GPU hour, see {GPU_PRICE_SOURCE}). "
          "Nothing created.", flush=True)
    progress("done", f"plan: {mode} on {details.get(shape, {}).get('gpus')}x {details.get(shape, {}).get('gpu')}; nothing created", 100, run_tag=a.run_tag)
else:
    progress("deploying", f"creating the deployment ({mode})", run_tag=a.run_tag)
    spec = {"baseModel": model} if mode == "live-merge" else {"baseModel": base, "enableAddons": True}
    dep = fw("POST", f"{acct}/deployments", {**spec, "deploymentShape": shape,
             "minReplicaCount": a.min_replicas, "maxReplicaCount": max(1, a.min_replicas),
             "displayName": f"uc-loop-{a.run_tag}", "autoscalingPolicy": {"scaleToZeroWindow": "600s"}})
    name = dep["name"]
    t0 = time.time()
    ok, error = False, None
    try:
        log_step(a.run_tag, "deploy_start", {"deployment": name, "mode": mode, "shape": shape})
        while True:
            d = fw("GET", f"/v1/{name}")
            progress("waiting", f"waiting for READY: {int(time.time() - t0)} s, state {d.get('state')}", run_tag=a.run_tag)
            print(f"  {int(time.time() - t0)}s state={d.get('state')} replicas={d.get('replicaStats')}", flush=True)
            if d.get("state") == "READY" and d.get("replicaStats", {}).get("readyReplicaCount"):
                break
            if d.get("state") in ("FAILED", "DELETED", "DELETING"):
                raise RuntimeError(f"deployment {name} {d.get('state')}: {d.get('status')}")
            if time.time() - t0 > a.max_minutes * 60:
                raise RuntimeError(f"deployment {name} not ready after {a.max_minutes} minutes")
            time.sleep(30)
        if mode == "addon":
            progress("loading", "loading the LoRA onto the base deployment", run_tag=a.run_tag)
            fw("POST", f"{acct}/deployedModels", {"model": model, "deployment": name})
            for _ in range(40):
                if any(m.get("model") == model and m.get("deployment") == name and m.get("state") == "DEPLOYED"
                       for m in fw("GET", f"{acct}/deployedModels").get("deployedModels", [])):
                    break
                time.sleep(15)
        answers = {}
        # Smoke test with three prompts from the training snapshot: checks the deployment answers in your domain.
        # It is not an evaluation (these rows were trained on); see the README for evaluating properly.
        snap = last_step(a.run_tag, "snapshot")
        if snap.get("mode") != "version" and spark().catalog.tableExists(snap["snapshot"]):
            sql = f"SELECT prompt FROM {q(snap['snapshot'])} ORDER BY id LIMIT 3"
        else:  # no copy, or dropped after training (drop_snapshot=true): three prompts from the source, under its filters
            col = (snap.get("mapping") or {}).get("prompt") or "prompt"
            sql = f"SELECT {qcol(col)} AS prompt FROM {q(snap['source'])} WHERE {qcol(col)} IS NOT NULL LIMIT 3"
        prompts = [r["prompt"] for r in spark().sql(sql).collect()]
        for _i, prompt in enumerate(prompts):
            progress("smoke", f"smoke test {_i + 1} of {len(prompts)}", run_tag=a.run_tag, force=True)
            out = fw("POST", "/inference/v1/chat/completions", {"model": f"{model}#{name}", "max_tokens": 200,
                     "temperature": 0, "messages": [{"role": "user", "content": prompt}]}, timeout=120)
            answers[prompt[:200]] = out["choices"][0]["message"]["content"]
        log_step(a.run_tag, "serve", {"deployment": name, "mode": mode, "shape": shape, "target": f"{model}#{name}",
                                      "ready_seconds": int(time.time() - t0), "answers": answers})
        ok = True
    except Exception as e:
        error = str(e)[:500]
        log_step(a.run_tag, "serve_failed", {"deployment": name, "error": error, "seconds": int(time.time() - t0)})
        raise
    finally:
        # --keep only keeps a deployment that came up and answered; a failed or timed-out one is always deleted.
        deleted, delete_error = False, None
        if not (a.keep and ok):
            try:
                progress("deleting", f"deleting the deployment ({'finished' if ok else 'failed'})", run_tag=a.run_tag)
                fw("DELETE", f"/v1/{name}?ignoreChecks=true")  # it served requests in the last hour; ours to delete
                deleted = True
                # Only `name`, the deployment this run just created; reason says whether it failed or finished.
                log_step(a.run_tag, "deploy_deleted", {"deployment": name, "reason": "finished" if ok else
                                                       f"auto-deleted after failure: {(error or '')[:200]}"})
            except Exception as e:  # recorded below; teardown can retry from the deploy_start row
                delete_error = str(e)[:300]
        outcome("served" if ok else "failed", deployment=name, kept=bool(a.keep and ok), deleted=deleted,
                delete_error=delete_error, error=None if ok else error,
                ready_seconds=int(time.time() - t0) if ok else None, gpu_seconds=int(time.time() - t0))
        progress("done", ("served and deleted" if deleted else "served, kept up") if ok else "failed", 100, run_tag=a.run_tag)
        if delete_error:
            raise RuntimeError(f"could not delete {name}: {delete_error}. Run teardown for this run.")
