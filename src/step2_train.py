"""Step 2: LoRA SFT on Fireworks serverless training, driven from this Databricks job.

The snapshot is read with Spark and written to a temp file on this job's own disk only for the length of
the run (the cookbook recipe takes a file path). Nothing is uploaded as a Fireworks dataset: the recipe
streams tokenized batches to the Training API, and the temp dir is deleted when the job ends.

The recipe's dataloader starts worker processes with `spawn`, which re-imports the entry script. That's
why this is a .py file with everything under the __main__ guard, not a notebook cell.

Cost: serverless training bills per training token; the 180-row demo table is about 18,000 tokens for
3 epochs. Pricing: https://fireworks.ai/pricing. Docs: https://docs.fireworks.ai/fine-tuning/training-api/serverless

    python step2_train.py <run_tag> --schema <catalog.schema> --fw-account <id> [--epochs 3] [--lora-rank 16]
        [--learning-rate 1e-4] [--max-seq-len 4096] [--max-drop-fraction 0.2]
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
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--max-seq-len", type=int, default=4096, help="rows longer than this (in tokens) are dropped")
    ap.add_argument("--max-drop-fraction", type=float, default=0.2,
                    help="refuse to train if more than this share of rows is longer than --max-seq-len")
    ap.add_argument("--base-model", default=None, help="defaults to --base-model / FT_BASE_MODEL in fwdbx.py")
    ap.add_argument("--tokenizer", default="", help="Hugging Face repo; empty = the cookbook's default for the base model")
    ap.add_argument("--renderer", default="", help="cookbook chat renderer, e.g. muse_glimmer; empty = inferred")
    a = ap.parse_args()

    base_model = a.base_model or BASE_MODEL
    snap = last_step(a.run_tag, "snapshot")
    output_model = f"uc-loop-{a.run_tag}".lower().replace("_", "-")[:60]
    os.environ["FIREWORKS_API_KEY"] = fireworks_key()  # the recipe reads it from the environment

    import training.recipes.sft_loop as sft_loop
    from training.model_defaults import TOKENIZER_MODELS, resolve_tokenizer_model
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # A tokenizer or renderer left over from another base model trains on the wrong chat template: refuse.
    known = TOKENIZER_MODELS.get(base_model)
    if a.tokenizer and known and a.tokenizer != known:
        raise SystemExit(f"tokenizer {a.tokenizer!r} does not match {base_model} (expected {known!r}). "
                         "Set the bundle variables tokenizer and renderer to \"\" to use the defaults for this model.")
    tokenizer = resolve_tokenizer_model(base_model, a.tokenizer)
    if a.renderer == "muse_glimmer" and "Muse-Glimmer" not in tokenizer:
        raise SystemExit(f"renderer muse_glimmer is for Muse Glimmer, not {base_model}. "
                         "Set the bundle variable renderer to \"\" (inferred) or to this model's renderer.")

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

        # The recipe silently drops rows longer than max_seq_len. Estimate lengths first and stop if too many
        # would go (the chat template adds a few tokens per row, so this undercounts slightly).
        too_long, longest, tok = None, None, None
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(tokenizer)
        except Exception as e:  # the check is a convenience; never block training on it
            print(f"skipping the row-length check (could not load tokenizer {tokenizer}: {str(e)[:200]})", flush=True)
        if tok is not None:
            lengths = [len(tok.encode(r["prompt"] or "")) + len(tok.encode(r["response"] or "")) + 16 for r in rows]
            too_long, longest = sum(n > a.max_seq_len for n in lengths), max(lengths, default=0)
            print(f"token lengths (estimate): max {longest}, {too_long} of {len(rows)} rows over max_seq_len "
                  f"{a.max_seq_len}", flush=True)
            if rows and too_long / len(rows) > a.max_drop_fraction:
                raise SystemExit(f"{too_long} of {len(rows)} rows are longer than max_seq_len {a.max_seq_len} tokens "
                                 f"(longest about {longest}) and would be dropped. Raise the bundle variable "
                                 "max_seq_len, or shorten the rows.")

        log_step(a.run_tag, "train_start", {"snapshot": snap["snapshot"], "sha256": snap["sha256"],
                                             "base_model": base_model, "tokenizer": tokenizer,
                                             "renderer": a.renderer or "inferred", "output_model": output_model,
                                             "epochs": a.epochs, "batch_size": a.batch_size, "lora_rank": a.lora_rank,
                                             "learning_rate": a.learning_rate, "max_seq_len": a.max_seq_len,
                                             "rows": len(rows), "rows_over_max_seq_len": too_long,
                                             "longest_tokens": longest})
        extra = {"renderer_name": a.renderer} if a.renderer else {}
        sft_loop.main(sft_loop.Config(
            serverless=True, log_path=os.path.join(tmp, "runs"), base_model=base_model,
            tokenizer_model=tokenizer, dataset=path,
            output_model_id=output_model, epochs=a.epochs, learning_rate=a.learning_rate, warmup_steps=5,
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
