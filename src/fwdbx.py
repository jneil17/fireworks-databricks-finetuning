"""Shared settings and helpers. Every step imports this.

Settings come from job flags (set by databricks.yml) or environment variables:

    --schema         FT_SCHEMA          catalog.schema for the snapshot, the ft_runs log and the source table
    --source         FT_SOURCE          source table name or full name (default sft_governed in --schema)
    --fw-account     FW_ACCOUNT         Fireworks account id (the <id> in accounts/<id>/models/...)
    --secret         FW_SECRET          Unity Catalog secret holding the Fireworks key, catalog.schema.name
                                        (default <schema>.fireworks_api_key; create it with scripts/store_fireworks_key.sh)
    --base-model     FT_BASE_MODEL      base model to fine-tune (default Muse Glimmer 30B)
    --id-col         FT_ID_COL          source column used as the row id (default id; "" generates one)
    --prompt-col     FT_PROMPT_COL      source column holding the user prompt (default prompt)
    --response-col   FT_RESPONSE_COL    source column holding the reply to learn (default response)
    --requested-by   FT_REQUESTED_BY    who asked for the run (the app passes the signed-in user); logged, not trusted
    --job-run        FT_JOB_RUN         this Databricks job run's id ({{job.run_id}}), the key of the progress rows
    --task           FT_TASK            this task's key, shown with the progress rows

The flags are removed from sys.argv on import, so each step's own argparse never sees them.
The Fireworks API key is read from the Unity Catalog secret at run time and never printed or stored.
"""
import functools
import json
import os
import re
import sys
import urllib.error
import urllib.request


def _flag(name, env, default=""):
    """Pop `--name value` from sys.argv if present, else read the env var, else the default."""
    value = os.environ.get(env, default)
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            value = sys.argv[i + 1]
            del sys.argv[i:i + 2]
        else:
            del sys.argv[i]
    return value.strip()


CATALOG_SCHEMA = _flag("--schema", "FT_SCHEMA")
_source = _flag("--source", "FT_SOURCE", "sft_governed")
FW_ACCOUNT = _flag("--fw-account", "FW_ACCOUNT")
_secret = _flag("--secret", "FW_SECRET")
BASE_MODEL = _flag("--base-model", "FT_BASE_MODEL", "accounts/fireworks/models/muse-glimmer-30b")
ID_COL = _flag("--id-col", "FT_ID_COL", "id")
PROMPT_COL = _flag("--prompt-col", "FT_PROMPT_COL", "prompt")
RESPONSE_COL = _flag("--response-col", "FT_RESPONSE_COL", "response")
REQUESTED_BY = _flag("--requested-by", "FT_REQUESTED_BY")
# Row-set check (README.md, "Running it in production"): what the requesting user can see of the source, computed by the app as that user.
JOB_RUN = _flag("--job-run", "FT_JOB_RUN")
TASK = _flag("--task", "FT_TASK")
EXPECTED_ROWS = _flag("--expected-rows", "FT_EXPECTED_ROWS")
EXPECTED_FINGERPRINT = _flag("--expected-fingerprint", "FT_EXPECTED_FINGERPRINT")
# Held-out rows for evaluation. "auto": the recipe carves out up to 10% (max 20 rows) itself; "0": no eval set;
# a fraction such as 0.1: step 1 marks that share of rows eval (stable by id) and keeps them in the snapshot.
EVAL_FRACTION = _flag("--eval-fraction", "FT_EVAL_FRACTION", "auto").lower()
# Optional source column whose value 'eval' marks held-out rows (overrides the fraction).
SPLIT_COL = _flag("--split-col", "FT_SPLIT_COL")
FW_API = "https://api.fireworks.ai"
# Partner telemetry, <isv>_<product>/<version>, on every Databricks SDK client and Fireworks call the jobs make.
# https://databrickslabs.github.io/partner-architecture/isv-partners/telemetry-attribution
UA_PRODUCT, UA_VERSION = "fireworks_finetuning-loop", "0.1.0"
USER_AGENT = f"{UA_PRODUCT}/{UA_VERSION}"

# GPU list prices, USD per GPU hour, for on-demand deployments (billed per GPU second while a replica runs), from
# https://fireworks.ai/pricing (checked 2026-12-04). A list estimate; same table as app/backend/models.py (a test
# keeps the two equal). GB300 is checked before B300.
GPU_PRICE_SOURCE = "https://fireworks.ai/pricing"
GPU_LIST_USD_PER_HOUR = {"GB300": 20.00, "B300": 15.00, "B200": 13.00, "H200": 8.00, "H100": 8.00}
GPU_HOUR_USD = 8.00  # GPU type unknown or not on the pricing page


def gpu_hour_usd(gpu_type=None):
    """List price per GPU hour for a deployment shape's acceleratorType, e.g. NVIDIA_B300_288GB -> 15.0."""
    t = str(gpu_type or "").upper()
    return next((usd for name, usd in GPU_LIST_USD_PER_HOUR.items() if name in t), GPU_HOUR_USD)

_NAME_PART = re.compile(r"^[A-Za-z0-9_-]+$")


def _check(name, parts, what):
    bits = name.split(".")
    if len(bits) != parts or not all(_NAME_PART.match(b) for b in bits):
        raise SystemExit(f"{what} must be {parts} dot-separated parts of letters, digits, _ or -; got {name!r}")
    return name


def q(name):
    """Backtick-quote a validated catalog.schema[.table] name for SQL (hyphenated names need it)."""
    return ".".join(f"`{b}`" for b in name.split("."))


CATALOG_SCHEMA = _check(CATALOG_SCHEMA, 2, "--schema / FT_SCHEMA (catalog.schema)")
SOURCE_TABLE = _check(_source if "." in _source else f"{CATALOG_SCHEMA}.{_source}", 3, "--source / FT_SOURCE")
RUNS_TABLE = f"{CATALOG_SCHEMA}.ft_runs"
FW_SECRET = _check(_secret or f"{CATALOG_SCHEMA}.fireworks_api_key", 3, "--secret / FW_SECRET")


def qcol(name):
    """Backtick-quote one column name. Any name works except one containing a backtick or a newline."""
    if not name or any(c in name for c in "`\n\r"):
        raise SystemExit(f"invalid column name {name!r}")
    return f"`{name}`"


for _c in (PROMPT_COL, RESPONSE_COL) + ((ID_COL,) if ID_COL else ()):
    qcol(_c)
if len({c for c in (ID_COL, PROMPT_COL, RESPONSE_COL) if c}) != len([c for c in (ID_COL, PROMPT_COL, RESPONSE_COL) if c]):
    raise SystemExit("id, prompt and response must map to different columns")

if EVAL_FRACTION not in ("auto", "0", "none"):
    try:
        if not 0 < float(EVAL_FRACTION) < 0.5:
            raise ValueError
    except ValueError:
        raise SystemExit(f"--eval-fraction must be auto, 0, or a number between 0 and 0.5; got {EVAL_FRACTION!r}")
if SPLIT_COL:
    qcol(SPLIT_COL)

# Column mapping as recorded in ft_runs and on the lineage edges.
MAPPING = {"id": ID_COL or None, "prompt": PROMPT_COL, "response": RESPONSE_COL}


def mapped_select(mapping=None):
    """SELECT list that turns the user's columns into id, prompt, response.

    With no id column, the id is a row number in order of a hash of the content, so it is stable for the same rows.
    """
    m = mapping or MAPPING
    p, r = qcol(m["prompt"]), qcol(m["response"])
    rid = (qcol(m["id"]) if m.get("id") else
           f"row_number() OVER (ORDER BY sha2(concat_ws(char(0), {p}, {r}), 256), {p}, {r})")
    return f"{rid} AS id, {p} AS prompt, {r} AS response"


def split_expr(split_col=None, eval_fraction=None):
    """SQL for the snapshot's split column ('train' or 'eval'), over the mapped columns (id). None when the recipe
    picks the eval rows itself (auto) or there is no eval set."""
    split_col = SPLIT_COL if split_col is None else split_col
    eval_fraction = (EVAL_FRACTION if eval_fraction is None else str(eval_fraction)).lower()
    if split_col:
        return f"CASE WHEN lower(CAST(src_split AS STRING)) = 'eval' THEN 'eval' ELSE 'train' END"
    if eval_fraction in ("auto", "0", "none"):
        return None
    return f"CASE WHEN pmod(xxhash64(id), 10000) < {int(float(eval_fraction) * 10000)} THEN 'eval' ELSE 'train' END"


def dataset_select(from_sql, mapping=None, split_col=None, eval_fraction=None):
    """The training rows (id, prompt, response[, split]) as SQL over `from_sql`: a quoted table, or a quoted table
    with VERSION AS OF. Step 1 uses it for the snapshot copy or the no-copy read; step 2 rebuilds the same query
    from the values step 1 logged, so both read exactly the same rows."""
    split_col = SPLIT_COL if split_col is None else split_col
    split = split_expr(split_col, eval_fraction)
    inner = f"SELECT {mapped_select(mapping)}" + (f", {qcol(split_col)} AS src_split" if split_col else "") + \
        f" FROM {from_sql}"
    return f"SELECT id, prompt, response, {split} AS split FROM ({inner})" if split else inner


def fingerprint_sql(from_sql, prompt="prompt", response="response"):
    """Row count and an order-free fingerprint of the rows' content, as one SQL query over `from_sql`. The app runs
    the same query as the user on a SQL warehouse; step 1 runs it on what the job read, so a run can't train on
    rows the requesting user can't see. Content, not ids, so a generated id doesn't matter."""
    return (f"SELECT count(*) AS n, CAST(coalesce(sum(CAST(xxhash64({prompt}, {response}) AS DECIMAL(38, 0))), 0) "
            f"AS STRING) AS fp FROM {from_sql}")


def governance(table):
    """Row filter and column masks on `table`, from information_schema. A table with neither can be pinned by its
    Delta version (VERSION AS OF) instead of copied; Unity Catalog refuses time travel on one with either."""
    cat = table.split(".")[0]
    args = {"s": table.split(".")[1], "t": table.split(".")[2]}
    where = "WHERE table_schema = :s AND table_name = :t"
    filters = [r["filter_name"] for r in spark().sql(
        f"SELECT filter_name FROM {q(cat)}.information_schema.row_filters {where}", args=args).collect()]
    masks = [f"{r['column_name']}: {r['mask_name']}" for r in spark().sql(
        f"SELECT column_name, mask_name FROM {q(cat)}.information_schema.column_masks {where}", args=args).collect()]
    return {"row_filters": filters, "column_masks": masks}


def pin_mode(table):
    """("version", reason) when `table` has no row filter or column mask and a VERSION AS OF read works, else
    ("copy", reason). Any doubt means copy."""
    try:
        g = governance(table)
    except Exception as e:
        return "copy", f"could not read its row filters and masks ({str(e)[:120]}), so it is copied"
    if g["row_filters"] or g["column_masks"]:
        what = ", ".join([f"row filter {f}" for f in g["row_filters"]] + [f"mask on {m}" for m in g["column_masks"]])
        return "copy", f"it has {what}: time travel isn't allowed, so it is copied to a snapshot table"
    try:
        v = spark().sql(f"DESCRIBE HISTORY {q(table)} LIMIT 1").first()["version"]
        spark().sql(f"SELECT 1 FROM {q(table)} VERSION AS OF {int(v)} LIMIT 0").collect()
    except Exception as e:
        return "copy", f"VERSION AS OF failed ({str(e)[:120]}), so it is copied"
    return "version", "no row filter or column mask: pinned by its Delta version, no copy"


def require_account():
    if not FW_ACCOUNT:
        raise SystemExit("set the Fireworks account id: --fw-account ACCOUNT_ID or FW_ACCOUNT "
                         "(bundle variable fw_account; find it at https://app.fireworks.ai/settings)")
    return FW_ACCOUNT


def spark():
    from pyspark.sql import SparkSession
    return SparkSession.builder.getOrCreate()


@functools.lru_cache(maxsize=1)
def workspace():
    """Databricks SDK client for the job's identity, tagged with the partner User-Agent."""
    from databricks.sdk import WorkspaceClient, useragent
    from databricks.sdk.config import Config
    useragent.with_partner("fireworks")
    return WorkspaceClient(config=Config(product=UA_PRODUCT, product_version=UA_VERSION))


@functools.lru_cache(maxsize=1)
def fireworks_key():
    """Read the key from the Unity Catalog secret (needs READ SECRET on it). Cached for the run; never printed."""
    from databricks.sdk.errors import NotFound, PermissionDenied
    try:
        r = workspace().api_client.do("GET", f"/api/2.1/unity-catalog/secrets/{FW_SECRET}",
                                            query={"include_value": "true"})
    except (NotFound, PermissionDenied) as e:
        raise SystemExit(f"can't read the Unity Catalog secret {FW_SECRET} ({type(e).__name__}). "
                         f"{key_missing_message()}.")
    return r["effective_value"].strip()


FW_CONTACT = "https://fireworks.ai/contact"  # SUPPORT.md lists every way to reach Fireworks


class FireworksError(RuntimeError):
    """A Fireworks API error response. `status` is the HTTP status code."""

    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


def fw(method, path, body=None, timeout=60):
    """Call the Fireworks REST API. Raises FireworksError (a RuntimeError) with the status and the first 400 bytes
    of the error body. Network failures (no route to api.fireworks.ai) raise urllib.error.URLError."""
    req = urllib.request.Request(
        FW_API + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {fireworks_key()}", "Content-Type": "application/json",
                 "User-Agent": USER_AGENT})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read() or b"{}")
    except urllib.error.HTTPError as e:
        raise FireworksError(f"{method} {path} -> {e.code}: {e.read()[:400].decode(errors='replace')}", e.code) from None


def key_missing_message():
    """What to do when the Unity Catalog secret with the Fireworks key can't be read."""
    return (f"Fireworks API key not found in {FW_SECRET}: run scripts/store_fireworks_key.sh {CATALOG_SCHEMA} "
            "(or grant READ SECRET on it to the job's run-as identity)")


def unreachable_message(e):
    """What to do when this compute can't open a connection to api.fireworks.ai."""
    return (f"can't reach api.fireworks.ai from this compute ({str(getattr(e, 'reason', e))[:120]}): allow "
            "api.fireworks.ai in the workspace's serverless network policy")


def explain_fw_error(e, what="the request"):
    """A Fireworks error in plain words with the fix, for 401/403/429; else the raw status and body."""
    status = getattr(e, "status", None)
    if status in (401, 403):
        return (f"Fireworks rejected the API key in {FW_SECRET} (HTTP {status}) for {what}: store a valid key with "
                f"scripts/store_fireworks_key.sh {CATALOG_SCHEMA}. Need access? {FW_CONTACT}")
    if status == 429:
        return (f"Fireworks rate limited {what} (HTTP 429): wait a minute and run it again. "
                f"For higher limits, contact Fireworks: {FW_CONTACT}")
    return str(e)[:300]


def ensure_runs_table():
    spark().sql(f"""CREATE TABLE IF NOT EXISTS {q(RUNS_TABLE)} (
        run_tag STRING, step STRING, at TIMESTAMP, details STRING)
        COMMENT 'Audit log for the Unity Catalog -> Fireworks fine-tuning loop, one row per step'""")


def log_step(run_tag, step, details):
    ensure_runs_table()
    spark().createDataFrame([(run_tag, step, json.dumps(details, sort_keys=True))], "run_tag string, step string, details string") \
        .selectExpr("run_tag", "step", "current_timestamp() AS at", "details") \
        .write.mode("append").saveAsTable(q(RUNS_TABLE))
    print(f"[{step}] {json.dumps(details, sort_keys=True)}", flush=True)
    if step in STEP_PROGRESS:
        progress(step, STEP_PROGRESS[step], run_tag=run_tag)


# ft_runs rows that also mark a phase in the app's live progress.
STEP_PROGRESS = {"snapshot": "snapshot written and hashed", "row_check_failed": "row-set check failed: not training",
                 "train_start": "rows checked; starting training", "lineage": "lineage recorded in Unity Catalog",
                 "registered": "registered in MLflow and Unity Catalog", "snapshot_dropped": "snapshot dropped",
                 "leftovers": "listed what this run left behind", "teardown": "deployments deleted"}


PROGRESS_TABLE = f"{CATALOG_SCHEMA}.ft_progress"
PROGRESS_EVERY_S = 15
_progress = {"phase": None, "at": 0.0, "ready": False}


def progress(phase, message="", pct=None, run_tag="", force=False):
    """Live progress for the app: Databricks returns a serverless task's stdout only after the task ends, so each
    job appends short rows to ft_progress (keyed by the job run id). A new phase always writes; within a phase at
    most one row per PROGRESS_EVERY_S seconds. Never fails the job: a progress row is a convenience."""
    import time
    now = time.time()
    print(f"[progress] {phase}: {message}" + (f" ({pct:.0f}%)" if pct is not None else ""), flush=True)
    if not JOB_RUN or (phase == _progress["phase"] and not force and now - _progress["at"] < PROGRESS_EVERY_S):
        return
    _progress.update(phase=phase, at=now)
    try:
        s = spark()
        if not _progress["ready"]:
            s.sql(f"""CREATE TABLE IF NOT EXISTS {q(PROGRESS_TABLE)} (job_run STRING, run_tag STRING, task STRING,
                      phase STRING, message STRING, pct DOUBLE, at TIMESTAMP)
                      COMMENT 'Live progress lines from the fine-tuning loop jobs, read by the app while a job runs'""")
            _progress["ready"] = True
        s.createDataFrame([(JOB_RUN, str(run_tag or ""), TASK, phase, str(message)[:500],
                            None if pct is None else float(pct))],
                          "job_run string, run_tag string, task string, phase string, message string, pct double") \
            .selectExpr("*", "current_timestamp() AS at").write.mode("append").saveAsTable(q(PROGRESS_TABLE))
    except Exception as e:  # noqa: BLE001
        print(f"[progress] not written: {type(e).__name__}: {str(e)[:200]}", flush=True)


def last_step(run_tag, step):
    row = spark().sql(f"SELECT details FROM {q(RUNS_TABLE)} WHERE run_tag = :tag AND step = :step "
                      "ORDER BY at DESC LIMIT 1", args={"tag": run_tag, "step": step}).first()
    if not row:
        raise SystemExit(f"no '{step}' row for run_tag {run_tag} in {RUNS_TABLE}; run that step first")
    return json.loads(row["details"])


def training_lines(rows):
    """Canonical chat-format JSONL lines. Step 1 hashes exactly these bytes and step 2 trains on them."""
    return [json.dumps({"messages": [{"role": "user", "content": r["prompt"]},
                                     {"role": "assistant", "content": r["response"]}]}, sort_keys=True) + "\n"
            for r in rows]


def snapshot_blob(train_rows, eval_rows=()):
    """The bytes step 1 hashes and step 2 checks: train lines in id order, then, if any rows were held out for
    evaluation, a marker line and the eval lines. With no eval rows this is exactly the pre-split format, so older
    snapshots keep their hash, and moving a row between the splits changes it."""
    blob = "".join(training_lines(train_rows))
    if eval_rows:
        blob += "#eval\n" + "".join(training_lines(eval_rows))
    return blob.encode()


def split_rows(rows):
    """(train, eval) from snapshot rows; snapshots from before the split column are all train."""
    has = rows and "split" in rows[0].asDict()
    return ([r for r in rows if not has or r["split"] != "eval"], [r for r in rows if has and r["split"] == "eval"])


METRICS_TABLE = f"{CATALOG_SCHEMA}.ft_metrics"
CHECKPOINTS_TABLE = f"{CATALOG_SCHEMA}.ft_checkpoints"


def write_metrics(run_tag, points, source="recipe"):
    """points: [(step, name, value)], e.g. (12, 'train/loss', 0.41). Replaces this run's rows from the same source."""
    s = spark()
    s.sql(f"""CREATE TABLE IF NOT EXISTS {q(METRICS_TABLE)} (run_tag STRING, step INT, name STRING, value DOUBLE,
              source STRING) COMMENT 'Training curves per run of the fine-tuning loop (train/loss, eval/loss, ...)'""")
    s.sql(f"DELETE FROM {q(METRICS_TABLE)} WHERE run_tag = :t AND source = :s", args={"t": run_tag, "s": source})
    if points:
        s.createDataFrame([(run_tag, int(st), n, float(v), source) for st, n, v in points],
                          "run_tag string, step int, name string, value double, source string") \
            .write.mode("append").saveAsTable(q(METRICS_TABLE))


def write_checkpoints(run_tag, rows):
    """rows: dicts with checkpoint, step, epoch, train_loss, checkpoint_eval_loss, eval_loss, promoted, session,
    created_at, promotable. Replaces this run's rows."""
    s = spark()
    s.sql(f"""CREATE TABLE IF NOT EXISTS {q(CHECKPOINTS_TABLE)} (run_tag STRING, checkpoint STRING, step INT,
              epoch INT, train_loss DOUBLE, checkpoint_eval_loss DOUBLE, eval_loss DOUBLE, promoted BOOLEAN,
              promotable BOOLEAN, session STRING, created_at STRING, pick_reason STRING)
              COMMENT 'Checkpoints saved by each training run of the fine-tuning loop; promoted = the one made the model'""")
    s.sql(f"DELETE FROM {q(CHECKPOINTS_TABLE)} WHERE run_tag = :t", args={"t": run_tag})
    if rows:
        cols = ["checkpoint", "step", "epoch", "train_loss", "checkpoint_eval_loss", "eval_loss", "promoted",
                "promotable", "session", "created_at", "pick_reason"]
        s.createDataFrame([tuple([run_tag] + [r.get(c) for c in cols]) for r in rows],
                          "run_tag string, checkpoint string, step int, epoch int, train_loss double, "
                          "checkpoint_eval_loss double, eval_loss double, promoted boolean, promotable boolean, "
                          "session string, created_at string, pick_reason string") \
            .write.mode("append").saveAsTable(q(CHECKPOINTS_TABLE))


def pick_checkpoint(cands):
    """Best checkpoint: lowest checkpoint_eval loss among promotable ones; newest when none is scored.
    cands: dicts with step, promotable, checkpoint_eval_loss. Returns (chosen, reason)."""
    ok = [c for c in cands if c.get("promotable")]
    if not ok:
        return None, "no promotable checkpoint"
    scored = [c for c in ok if c.get("checkpoint_eval_loss") is not None]
    newest = max(ok, key=lambda c: c.get("step") or 0)
    if not scored:
        return newest, f"newest (step {newest.get('step')}): no checkpoint was scored (no eval set)"
    best = min(scored, key=lambda c: (c["checkpoint_eval_loss"], -(c.get("step") or 0)))
    return best, (f"lowest checkpoint_eval loss {best['checkpoint_eval_loss']:.4g} at step {best.get('step')} "
                  f"of {len(scored)} scored")
