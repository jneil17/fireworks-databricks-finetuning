"""Shared settings and helpers. Every step imports this.

Settings come from job flags (set by databricks.yml) or environment variables:

    --schema         FT_SCHEMA          catalog.schema for the snapshot, the ft_runs log and the source table
    --source         FT_SOURCE          source table name or full name (default sft_governed in --schema)
    --fw-account     FW_ACCOUNT         Fireworks account id (the <id> in accounts/<id>/models/...)
    --secret         FW_SECRET          Unity Catalog secret holding the Fireworks key, catalog.schema.name
                                        (default <schema>.fireworks_api_key; create it with scripts/store_fireworks_key.sh)
    --base-model     FT_BASE_MODEL      base model to fine-tune (default Muse Glimmer 30B)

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
FW_API = "https://api.fireworks.ai"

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


def require_account():
    if not FW_ACCOUNT:
        raise SystemExit("set the Fireworks account id: --fw-account ACCOUNT_ID or FW_ACCOUNT "
                         "(bundle variable fw_account; find it at https://app.fireworks.ai/settings)")
    return FW_ACCOUNT


def spark():
    from pyspark.sql import SparkSession
    return SparkSession.builder.getOrCreate()


@functools.lru_cache(maxsize=1)
def fireworks_key():
    """Read the key from the Unity Catalog secret (needs READ SECRET on it). Cached for the run; never printed."""
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import NotFound, PermissionDenied
    try:
        r = WorkspaceClient().api_client.do("GET", f"/api/2.1/unity-catalog/secrets/{FW_SECRET}",
                                            query={"include_value": "true"})
    except (NotFound, PermissionDenied) as e:
        raise SystemExit(f"can't read the Unity Catalog secret {FW_SECRET} ({type(e).__name__}). Create it with "
                         "scripts/store_fireworks_key.sh, or grant READ SECRET on it to the job's run-as identity.")
    return r["effective_value"].strip()


def fw(method, path, body=None, timeout=60):
    """Call the Fireworks REST API. Raises with the status and the first 400 bytes of the error body."""
    req = urllib.request.Request(
        FW_API + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {fireworks_key()}", "Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read() or b"{}")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path} -> {e.code}: {e.read()[:400].decode()}") from None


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
