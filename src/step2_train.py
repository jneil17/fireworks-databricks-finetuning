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
import argparse, json, logging, os, sys, tempfile, time
# huggingface_hub 1.x downloads through Xet (cas-server.xethub.hf.co), another egress host. Off, the tokenizer comes
# from huggingface.co and its CDN only. Set before anything imports huggingface_hub (the cookbook does).
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
import fwdbx  # noqa: E402,F401  (pops the shared flags before argparse runs)


def main():
    import hashlib
    from fwdbx import (BASE_MODEL, EVAL_FRACTION, SPLIT_COL, fireworks_key, fw, last_step, log_step, pick_checkpoint, progress, q,
                       require_account, dataset_select, snapshot_blob, spark, split_rows, training_lines, write_checkpoints, write_metrics)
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
    progress("started", "reading the pinned rows", run_tag=a.run_tag)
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

    with tempfile.TemporaryDirectory() as tmp:
        path, eval_path = os.path.join(tmp, "train.jsonl"), os.path.join(tmp, "eval.jsonl")
        if snap.get("mode") == "version":  # no copy: the same query as step 1, over the source at that version
            sql = dataset_select(f"{q(snap['source'])} VERSION AS OF {int(snap['source_version'])}",
                                 mapping=snap["mapping"], split_col=snap.get("split_col") or "",
                                 eval_fraction=snap.get("eval_fraction") or "auto")
        else:
            sql = f"SELECT * FROM {q(snap['snapshot'])} VERSION AS OF {int(snap['snapshot_version'])}"
        rows = spark().sql(sql + " ORDER BY id").collect()
        rows, eval_rows = split_rows(rows)
        if hashlib.sha256(snapshot_blob(rows, eval_rows)).hexdigest() != snap["sha256"]:
            raise SystemExit("snapshot hash changed since step 1; refusing to train")
        with open(path, "w") as f:
            f.write("".join(training_lines(rows)))
        # Eval set: rows step 1 held out (split = 'eval'), else the recipe's own carve-out (auto), else none.
        if eval_rows:
            with open(eval_path, "w") as f:
                f.write("".join(training_lines(eval_rows)))
            eval_cfg, eval_mode = {"evaluation_dataset": eval_path}, f"held out in the snapshot ({len(eval_rows)} rows)"
        elif EVAL_FRACTION in ("0", "none"):
            eval_cfg, eval_mode = {}, "none: checkpoints are unscored"
        else:
            if SPLIT_COL:
                print(f"split column {SPLIT_COL!r} gave no eval rows this job can read (a row filter may hide them); "
                      "using the recipe's carve-out instead", flush=True)
            eval_cfg, eval_mode = {"eval_auto_carveout": True}, "recipe carve-out (up to 10% of rows, at most 20)"

        # The recipe silently drops rows longer than max_seq_len. Estimate lengths first and stop if too many
        # would go (the chat template adds a few tokens per row, so this undercounts slightly).
        too_long, longest, tok, train_tokens = None, None, None, None
        progress("tokenizer", "loading the tokenizer and counting tokens per row", run_tag=a.run_tag)
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(tokenizer)
        except Exception as e:  # the check is a convenience; never block training on it
            print(f"skipping the row-length check (could not load tokenizer {tokenizer}: {str(e)[:200]})", flush=True)
        if tok is not None:
            # Count what is trained on: the row rendered with the model's chat template (system prompt, role
            # markers and all). Prompt + response text alone came out 2 to 3 times low on short rows.
            def n_tokens(r):
                msgs = [{"role": "user", "content": r["prompt"] or ""}, {"role": "assistant", "content": r["response"] or ""}]
                if getattr(tok, "chat_template", None):
                    return len(tok.encode(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False))
                return len(tok.encode(r["prompt"] or "")) + len(tok.encode(r["response"] or "")) + 16
            lengths = [n_tokens(r) for r in rows]
            too_long, longest = sum(n > a.max_seq_len for n in lengths), max(lengths, default=0)
            # Tokens the trainer sees (rows it keeps, every epoch): the basis of the measured cost in the app.
            train_tokens = sum(n for n in lengths if n <= a.max_seq_len) * a.epochs
            print(f"token lengths (rendered chat template): max {longest}, {too_long} of {len(rows)} rows over max_seq_len "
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
                                             "rows": len(rows), "eval_rows": len(eval_rows), "eval": eval_mode,
                                             "rows_over_max_seq_len": too_long,
                                             "longest_tokens": longest, "train_tokens": train_tokens})
        # The recipe prints one metrics line per optimizer step (ce_loss) and, with an eval set, eval_loss at epoch
        # ends and checkpoint_eval_loss at every save point. Keep them all for ft_metrics, ft_checkpoints and MLflow.
        # The recipe looks the function up in its own module at call time, so replacing it there is enough.
        metrics = []
        _log_metrics_json = sft_loop.log_metrics_json
        # Steps to expect, for the app's progress bar: batches per epoch over the rows the recipe trains on (its
        # carve-out holds back 10% of rows, at least 1 and at most 20), times epochs. Approximate.
        n_fit = len(rows) - (too_long or 0)
        n_train = n_fit - (min(20, max(1, round(0.1 * n_fit))) if eval_cfg.get("eval_auto_carveout") else 0)
        total_steps = max(1, -(-n_train // a.batch_size)) * a.epochs

        def _capture(step, **kw):
            for k, name in (("ce_loss", "train/loss"), ("eval_loss", "eval/loss"),
                            ("checkpoint_eval_loss", "checkpoint_eval/loss")):
                if kw.get(k) is not None:
                    metrics.append((int(step), name, float(kw[k])))
            _log_metrics_json(step, **kw)
            if kw.get("checkpoint_eval_loss") is not None:
                progress("checkpoint", f"checkpoint saved at step {step}, eval loss {kw['checkpoint_eval_loss']:.4g}",
                         min(99, 100 * int(step) / total_steps), run_tag=a.run_tag, force=True)
            elif kw.get("ce_loss") is not None:
                progress("training", f"step {step} of about {total_steps}, loss {kw['ce_loss']:.4g}",
                         min(99, 100 * int(step) / total_steps), run_tag=a.run_tag)
        sft_loop.log_metrics_json = _capture
        t_train = time.time()
        progress("session", f"starting a Fireworks training session ({len(rows)} rows, about {total_steps} steps); "
                 "the first step takes a few minutes", 0, run_tag=a.run_tag)
        extra = {"renderer_name": a.renderer} if a.renderer else {}
        # No output_model_id: the recipe would promote the newest checkpoint. We promote the best one below, while
        # the session (which holds the checkpoints) is still open, then close exactly that session.
        result = sft_loop.main(sft_loop.Config(
            serverless=True, log_path=os.path.join(tmp, "runs"), base_model=base_model,
            tokenizer_model=tokenizer, dataset=path, output_model_id=None, close_session_on_exit=False,
            save_final_checkpoint=True, epochs=a.epochs, learning_rate=a.learning_rate, warmup_steps=5,
            lora_rank=a.lora_rank, lora_alpha=32, weight_decay=0.01, batch_size=a.batch_size,
            max_seq_len=a.max_seq_len, **eval_cfg, **extra))
        train_seconds = int(time.time() - t_train)

    session_id = (result or {}).get("job_id")  # the serverless training session (ts-...) the recipe used
    if not session_id or not str(session_id).startswith("ts-"):
        raise SystemExit(f"the recipe returned no training session id ({result!r}); can't list or promote checkpoints")
    session = f"accounts/{FW_ACCOUNT}/trainingSessions/{session_id}"
    write_metrics(a.run_tag, metrics)

    try:
        listed = []
        token = ""
        while True:
            page = fw("GET", f"/v1/{session}/checkpoints?pageSize=200" + (f"&pageToken={token}" if token else ""))
            listed += page.get("trainingSessionCheckpoints") or page.get("checkpoints") or []
            token = page.get("nextPageToken") or ""
            if not token:
                break
        cands = checkpoint_rows(listed, metrics, a.epochs, session)
        progress("promoting", f"picking the best of {len(cands)} checkpoints and promoting it", 100, run_tag=a.run_tag)
        chosen, reason = pick_checkpoint(cands)
        if not chosen:
            raise SystemExit(f"no promotable checkpoint in {session}: {[c['checkpoint'] for c in cands]}")
        print(f"promoting {chosen['checkpoint']} -> {output_model}: {reason}", flush=True)
        fw("POST", f"/v1/{chosen['name']}:promote",
           {"output_model": f"accounts/{FW_ACCOUNT}/models/{output_model}", "base_model": base_model}, timeout=600)
        for c in cands:
            c["promoted"] = c is chosen
            c["pick_reason"] = reason if c is chosen else None
        write_checkpoints(a.run_tag, cands)
    finally:
        # Exactly this run's session, whatever happened above: it holds a serverless training slot.
        try:
            fw("DELETE", f"/v1/{session}")
            closed = True
        except RuntimeError as e:
            print(f"could not close {session}: {e}. Close it in the Fireworks console.", flush=True)
            closed = False

    progress("done", f"trained; session {'closed' if closed else 'left open'}", 100, run_tag=a.run_tag)
    model = fw("GET", f"/v1/accounts/{FW_ACCOUNT}/models/{output_model}")
    losses = [(st, v) for st, n, v in metrics if n == "train/loss"]
    evals = [v for _, n, v in metrics if n == "eval/loss"]
    log_step(a.run_tag, "train_done", {"model": model["name"], "state": model.get("state"),
                                       "kind": model.get("kind"), "trainer": model.get("fineTuningJob"),
                                       "session": session, "session_closed": closed,
                                       "sessions_closed": [session] if closed else [],
                                       "sessions_left_open": [] if closed else [session],
                                       "train_seconds": train_seconds, "steps": len(losses),
                                       "first_loss": losses[0][1] if losses else None,
                                       "final_loss": losses[-1][1] if losses else None,
                                       "final_eval_loss": evals[-1] if evals else None, "eval": eval_mode,
                                       "promoted_checkpoint": chosen["checkpoint"], "promoted_step": chosen["step"],
                                       "pick_reason": reason, "checkpoints": len(cands)})


def checkpoint_rows(listed, metrics, epochs, session):
    """ft_checkpoints rows from the session's checkpoint list and the captured metrics. Server names look like
    run-<id>-step-<N>-<suffix>; only sampler checkpoints are promotable."""
    import re
    by = {}
    for st, n, v in metrics:
        by.setdefault(st, {})[n] = v
    last_step = max((st for st, n, _ in metrics if n == "train/loss"), default=0)
    per_epoch = max(1, round(last_step / epochs)) if epochs else 1
    out = []
    for c in listed:
        name = c.get("name", "")
        m = re.search(r"step-(\d+)", name.rsplit("/", 1)[-1])
        step = int(m.group(1)) if m else None
        if step is None or not c.get("promotable"):
            continue  # DCP (resume-only) rows; the sampler row with the same step is the promotable one
        mm = by.get(step, {})
        out.append({"name": name, "checkpoint": name.rsplit("/", 1)[-1], "step": step,
                    "epoch": min(epochs, -(-step // per_epoch)) if step else None,
                    "train_loss": mm.get("train/loss"), "checkpoint_eval_loss": mm.get("checkpoint_eval/loss"),
                    "eval_loss": mm.get("eval/loss"), "promotable": True, "session": session,
                    "created_at": c.get("createTime"), "promoted": False, "pick_reason": None})
    return sorted(out, key=lambda r: r["step"])

if __name__ == "__main__":
    main()
