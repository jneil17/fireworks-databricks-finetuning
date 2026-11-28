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
from fwdbx import fw, last_step, log_step, q, require_account, spark

FW_ACCOUNT = require_account()

ap = argparse.ArgumentParser()
ap.add_argument("run_tag")
ap.add_argument("--confirm", action="store_true")
ap.add_argument("--plan-only", action="store_true", help="no-op; the job passes it when confirm/keep are off")
ap.add_argument("--mode", choices=["auto", "live-merge", "addon"], default="auto")
ap.add_argument("--shape-contains", default="")
ap.add_argument("--max-minutes", type=int, default=30)
ap.add_argument("--keep", action="store_true")
ap.add_argument("--min-replicas", type=int, default=0, help="1 keeps a replica warm (billed all the time)")
a = ap.parse_args()

model = last_step(a.run_tag, "train_done")["model"]
base = last_step(a.run_tag, "train_start")["base_model"]
acct = f"/v1/accounts/{FW_ACCOUNT}"


def match(deployment):
    r = fw("POST", f"{acct}/deploymentShapeVersions:match", {"createDeploymentRequest": {"deployment": deployment}})
    return [s["name"] for s in r.get("deploymentShapeVersions", [])]


def describe(shape_version):
    s = fw("GET", f"/v1/{shape_version}").get("snapshot", {})
    return {"gpus": s.get("acceleratorCount"), "gpu": s.get("acceleratorType"), "precision": s.get("precision")}


options = {"live-merge": match({"baseModel": model}), "addon": match({"baseModel": base, "enableAddons": True})}
details = {n: describe(n) for names in options.values() for n in names}
for mode, names in options.items():
    print(f"{mode} shapes for {model if mode == 'live-merge' else base}:")
    for n in names or ["(none)"]:
        print("  ", n, details.get(n, ""))
modes = ["live-merge", "addon"] if a.mode == "auto" else [a.mode]
# Fewest GPUs first, then the order Fireworks returned.
ranked = [(m, n) for m in modes for n in sorted(options[m], key=lambda n: details[n]["gpus"] or 99)
          if a.shape_contains in n]
mode, shape = ranked[0] if ranked else (None, None)
log_step(a.run_tag, "serve_plan", {"model": model, "base_model": base, "mode": mode, "shape": shape,
                                   "shape_details": details.get(shape), "options": options, "details": details})
if not shape:
    raise SystemExit(f"no deployment shape fits {model} (mode {a.mode}); nothing created")
if not a.confirm:
    print(f"plan: mode={mode} shape={shape}. Nothing created. Rerun with --confirm to deploy (GPU billed while up).")
else:
    spec = {"baseModel": model} if mode == "live-merge" else {"baseModel": base, "enableAddons": True}
    dep = fw("POST", f"{acct}/deployments", {**spec, "deploymentShape": shape,
             "minReplicaCount": a.min_replicas, "maxReplicaCount": max(1, a.min_replicas),
             "displayName": f"uc-loop-{a.run_tag}", "autoscalingPolicy": {"scaleToZeroWindow": "600s"}})
    name = dep["name"]
    t0 = time.time()
    ok = False
    try:
        log_step(a.run_tag, "deploy_start", {"deployment": name, "mode": mode, "shape": shape})
        while True:
            d = fw("GET", f"/v1/{name}")
            print(f"  {int(time.time() - t0)}s state={d.get('state')} replicas={d.get('replicaStats')}", flush=True)
            if d.get("state") == "READY" and d.get("replicaStats", {}).get("readyReplicaCount"):
                break
            if d.get("state") in ("FAILED", "DELETED", "DELETING"):
                raise RuntimeError(f"deployment {name} {d.get('state')}: {d.get('status')}")
            if time.time() - t0 > a.max_minutes * 60:
                raise RuntimeError(f"deployment {name} not ready after {a.max_minutes} minutes")
            time.sleep(30)
        if mode == "addon":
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
        prompts = [r["prompt"] for r in spark().sql(f"SELECT prompt FROM {q(snap['snapshot'])} ORDER BY id LIMIT 3").collect()]
        for prompt in prompts:
            out = fw("POST", "/inference/v1/chat/completions", {"model": f"{model}#{name}", "max_tokens": 200,
                     "temperature": 0, "messages": [{"role": "user", "content": prompt}]}, timeout=120)
            answers[prompt[:200]] = out["choices"][0]["message"]["content"]
        log_step(a.run_tag, "serve", {"deployment": name, "mode": mode, "shape": shape, "target": f"{model}#{name}",
                                      "ready_seconds": int(time.time() - t0), "answers": answers})
        ok = True
    except Exception as e:
        log_step(a.run_tag, "serve_failed", {"deployment": name, "error": str(e)[:500],
                                             "seconds": int(time.time() - t0)})
        raise
    finally:
        # --keep only keeps a deployment that came up and answered; a failed or timed-out one is always deleted.
        if not (a.keep and ok):
            fw("DELETE", f"/v1/{name}")
            log_step(a.run_tag, "deploy_deleted", {"deployment": name})
