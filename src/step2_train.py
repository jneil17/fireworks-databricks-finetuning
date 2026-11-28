"""Step 2: LoRA SFT on Fireworks serverless training, driven from this Databricks job.

The snapshot is read with Spark and written to a temp file on this job's own disk only for the length of
the run (the cookbook recipe takes a file path). Nothing is uploaded as a Fireworks dataset: the recipe
streams tokenized batches to the Training API, and the temp dir is deleted when the job ends.

The recipe's dataloader starts worker processes with `spawn`, which re-imports the entry script. That's
why this is a .py file with everything under the __main__ guard, not a notebook cell.

Cost: serverless training bills per training token; the 180-row demo table is about 18,000 tokens for
3 epochs. Pricing: https://fireworks.ai/pricing. Docs: https://docs.fireworks.ai/fine-tuning/training-api/serverless

    python step2_train.py <run_tag> --schema <catalog.schema> --fw-account <id> [--epochs 3] [--lora-rank 16]
"""
import argparse, json, logging, os, sys, tempfile
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
import fwdbx  # noqa: E402,F401  (pops the shared flags before argparse runs)


def main():
    import hashlib
    from fwdbx import BASE_MODEL, fireworks_key, fw, last_step, log_step, q, require_account, spark, training_lines
    FW_ACCOUNT = require_account()

    ap = argparse.ArgumentParser()
    ap.add_argument("run_tag")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--base-model", default=None, help="defaults to --base-model / FT_BASE_MODEL in fwdbx.py")
    ap.add_argument("--tokenizer", default=None, help="Hugging Face repo; defaults to the cookbook's lookup")
    ap.add_argument("--renderer", default=None, help="cookbook chat renderer name, e.g. muse_glimmer")
    a = ap.parse_args()

    base_model = a.base_model or BASE_MODEL
    snap = last_step(a.run_tag, "snapshot")
    output_model = f"uc-loop-{a.run_tag}".lower().replace("_", "-")[:60]
    os.environ["FIREWORKS_API_KEY"] = fireworks_key()  # the recipe reads it from the environment

    import training.recipes.sft_loop as sft_loop
    from training.model_defaults import resolve_tokenizer_model
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from datetime import datetime, timezone
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "train.jsonl")
        rows = spark().sql(f"SELECT id, prompt, response FROM {q(snap['snapshot'])} VERSION AS OF "
                           f"{int(snap['snapshot_version'])} ORDER BY id").collect()
        blob = "".join(training_lines(rows)).encode()
        if hashlib.sha256(blob).hexdigest() != snap["sha256"]:
            raise SystemExit("snapshot hash changed since step 1; refusing to train")
        with open(path, "wb") as f:
            f.write(blob)
        log_step(a.run_tag, "train_start", {"snapshot": snap["snapshot"], "sha256": snap["sha256"],
                                             "base_model": base_model, "output_model": output_model,
                                             "epochs": a.epochs, "batch_size": a.batch_size, "lora_rank": a.lora_rank})
        extra = {"renderer_name": a.renderer} if a.renderer else {}
        sft_loop.main(sft_loop.Config(
            serverless=True, log_path=os.path.join(tmp, "runs"), base_model=base_model,
            tokenizer_model=a.tokenizer or resolve_tokenizer_model(base_model), dataset=path,
            output_model_id=output_model, epochs=a.epochs, learning_rate=1e-4, warmup_steps=5,
            lora_rank=a.lora_rank, lora_alpha=32, weight_decay=0.01, batch_size=a.batch_size,
            max_seq_len=a.max_seq_len, **extra))

    model = fw("GET", f"/v1/accounts/{FW_ACCOUNT}/models/{output_model}")

    # The recipe leaves its training session READY, which holds a serverless training slot. The promoted model
    # survives the session, so we close it. The recipe doesn't return the session name, and other people or jobs
    # may share this Fireworks account, so close only when exactly one READY session started during this run.
    candidates = [s["name"] for s in fw("GET", f"/v1/accounts/{FW_ACCOUNT}/trainingSessions?pageSize=200")
                  .get("trainingSessions", []) if s.get("state") == "READY" and s.get("createTime", "") >= started]
    sessions = candidates if len(candidates) == 1 else []
    for name in sessions:
        fw("DELETE", f"/v1/{name}")
    if len(candidates) > 1:
        print(f"{len(candidates)} READY training sessions started during this run; not closing any, since some may "
              f"belong to other jobs. Close yours in the Fireworks console: {candidates}", flush=True)

    log_step(a.run_tag, "train_done", {"model": model["name"], "state": model.get("state"),
                                       "kind": model.get("kind"), "trainer": model.get("fineTuningJob"),
                                       "sessions_closed": sessions, "sessions_left_open": candidates if not sessions else []})


if __name__ == "__main__":
    main()
