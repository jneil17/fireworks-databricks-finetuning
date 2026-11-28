"""Step 0: is everything in place to train? Checks, read-only, no Fireworks cost:

  - this compute can reach api.fireworks.ai and the key works for the account
  - the base model exists and is READY
  - the source is a Delta table (not a view) with id, prompt and response columns of the right types
  - the rows this principal can see have no null prompts or responses and no duplicate ids
  - rough sizes, so you can estimate training time and cost

Prints "preflight OK" at the end, or stops at the first problem with a message saying what to fix.

    python step0_preflight.py --schema <catalog.schema> --source <table> --fw-account <id>
"""
import os, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import BASE_MODEL, FW_SECRET, SOURCE_TABLE, fireworks_key, fw, q, require_account, spark

FW_ACCOUNT = require_account()
problems = []

_k = fireworks_key()  # report only whether it looks like a Fireworks key, never the value
print(f"secret {FW_SECRET}: readable, looks like a Fireworks key: {_k.startswith('fw_')}")
del _k

acct = fw("GET", f"/v1/accounts/{FW_ACCOUNT}")
print("fireworks account:", acct.get("name"), "state:", acct.get("state"))
base = fw("GET", "/v1/" + BASE_MODEL)
print("base model:", base.get("name"), "state:", base.get("state"), "context:", base.get("contextLength"))
if base.get("state") != "READY":
    problems.append(f"base model {BASE_MODEL} is {base.get('state')}, not READY")

s = spark()
detail = s.sql(f"DESCRIBE TABLE EXTENDED {q(SOURCE_TABLE)}").collect()
kind = next((r["data_type"] for r in detail if r["col_name"] == "Type"), "")
provider = next((r["data_type"] for r in detail if r["col_name"] == "Provider"), "")
print(f"source {SOURCE_TABLE}: type {kind or 'unknown'}, format {provider or 'unknown'}")
if kind.upper() == "VIEW" or (provider and provider.lower() != "delta"):
    problems.append("the source must be a Delta table, not a view or another format (step 1 reads its history). "
                    "Copy it into a Delta table first, e.g. CREATE TABLE ... AS SELECT id, prompt, response FROM ...")

types = {f.name: f.dataType.simpleString() for f in s.table(q(SOURCE_TABLE)).schema.fields}
for col, want in (("id", ("int", "bigint", "smallint")), ("prompt", ("string",)), ("response", ("string",))):
    if col not in types:
        problems.append(f"missing column {col!r}; the table has {sorted(types)}. "
                        "Rename with a CTAS into a new table: SELECT your_id_col AS id, your_question_col AS prompt, your_answer_col AS response FROM ...")
    elif types[col] not in want:
        problems.append(f"column {col!r} is {types[col]}, expected {' or '.join(want)}")

if not problems:
    st = s.sql(f"""SELECT count(*) AS n, count(DISTINCT id) AS ids,
                          count_if(prompt IS NULL OR response IS NULL) AS nulls,
                          avg(length(prompt) + length(response)) AS avg_chars,
                          max(length(prompt) + length(response)) AS max_chars
                   FROM {q(SOURCE_TABLE)}""").first()
    print(f"rows visible to this principal (row filter applied): {st['n']}, distinct ids: {st['ids']}, "
          f"null prompt or response: {st['nulls']}")
    if st["n"]:
        # About 4 characters per token for English text; the train step measures real token lengths.
        avg_tok, max_tok = int(st["avg_chars"] / 4), int(st["max_chars"] / 4)
        print(f"size: about {avg_tok} tokens per row on average, about {max_tok} at most; "
              f"about {st['n'] * avg_tok:,} tokens per epoch (estimate, ~4 characters per token)")
    if st["n"] == 0:
        problems.append("no rows visible: the table is empty or the row filter hides every row from this principal")
    if st["ids"] != st["n"]:
        problems.append(f"{st['n'] - st['ids']} duplicate ids: id must be unique (the snapshot is ordered and hashed by id)")
    if st["nulls"]:
        problems.append(f"{st['nulls']} rows with a null prompt or response: filter them out in a CTAS first")

if problems:
    raise SystemExit("preflight FAILED:\n  - " + "\n  - ".join(problems))
print("preflight OK")
