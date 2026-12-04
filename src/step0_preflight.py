"""Step 0: is everything in place to train? Checks, read-only, no Fireworks cost:

  - this compute can reach api.fireworks.ai and the key works for the account
  - the base model exists and is READY
  - the source is a Delta table (not a view) with the mapped id, prompt and response columns of the right types
  - the rows this principal can see have no null prompts or responses and no duplicate ids
  - rough sizes, so you can estimate training time and cost

Prints "preflight OK" at the end, or "preflight FAILED" with every problem found and what to fix.

    python step0_preflight.py --schema <catalog.schema> --source <table> --fw-account <id>
        [--id-col id] [--prompt-col prompt] [--response-col response]
"""
import os, sys, urllib.error
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import (BASE_MODEL, FW_CONTACT, FW_SECRET, ID_COL, MAPPING, PROMPT_COL, RESPONSE_COL, SOURCE_TABLE,
                   FireworksError, explain_fw_error, fireworks_key, fw, mapped_select, progress, q, require_account,
                   spark, unreachable_message)

problems = []
try:
    FW_ACCOUNT = require_account()
except SystemExit as e:  # report it with the other problems
    FW_ACCOUNT = ""
    problems.append(str(e))
progress("started", "check 1 of 4: the Fireworks key", 0)

try:
    _k = fireworks_key()  # report only whether it looks like a Fireworks key, never the value
    print(f"secret {FW_SECRET}: readable, looks like a Fireworks key: {_k.startswith('fw_')}")
    del _k
    key_ok = True
except SystemExit as e:  # keep going so the data checks below still report
    problems.append(str(e))
    key_ok = False


def fireworks_problem(e, what, not_found):
    """A Fireworks call that failed, as one line for the problem list."""
    if isinstance(e, FireworksError) and e.status == 404:
        return not_found
    if isinstance(e, FireworksError):
        return explain_fw_error(e, what)
    return unreachable_message(e)


def check_account():
    """Problems with the account call, or none. Returns whether the model check can still run."""
    try:
        acct = fw("GET", f"/v1/accounts/{FW_ACCOUNT}")
        print("fireworks account:", acct.get("name"), "state:", acct.get("state"))
        return True
    except FireworksError as e:
        if e.status == 403:  # a valid key for another account can also get 403 here
            problems.append(f"Fireworks rejected the API key in {FW_SECRET} for account '{FW_ACCOUNT}' (HTTP 403): "
                            "check fw_account is the account the key belongs to (console settings, "
                            f"https://app.fireworks.ai/settings). Need access? {FW_CONTACT}")
        else:
            problems.append(fireworks_problem(e, f"account '{FW_ACCOUNT}'",
                                              f"Fireworks account id '{FW_ACCOUNT}' not found: check fw_account "
                                              "(console settings, https://app.fireworks.ai/settings)"))
        return e.status not in (401, 403, 429)  # a wrong account id still lets the model check run
    except (urllib.error.URLError, OSError) as e:
        problems.append(unreachable_message(e))
        return False


if key_ok:
    progress("fireworks", "check 2 of 4: the Fireworks account and base model", 25)
    fw_ok = check_account() if FW_ACCOUNT else True  # a missing account id is already listed
    if fw_ok:
        try:
            base = fw("GET", "/v1/" + BASE_MODEL)
            print("base model:", base.get("name"), "state:", base.get("state"), "context:", base.get("contextLength"))
            if base.get("state") != "READY":
                problems.append(f"base model {BASE_MODEL} is {base.get('state')}, not READY")
        except (FireworksError, urllib.error.URLError, OSError) as e:
            problems.append(fireworks_problem(
                e, f"base model {BASE_MODEL}",
                f"base model {BASE_MODEL} not found in the Fireworks models API: pick another model, or ask "
                f"Fireworks for access: {FW_CONTACT}"))

progress("table", f"check 3 of 4: reading {SOURCE_TABLE}", 50)
s = spark()
detail = s.sql(f"DESCRIBE TABLE EXTENDED {q(SOURCE_TABLE)}").collect()
kind = next((r["data_type"] for r in detail if r["col_name"] == "Type"), "")
provider = next((r["data_type"] for r in detail if r["col_name"] == "Provider"), "")
print(f"source {SOURCE_TABLE}: type {kind or 'unknown'}, format {provider or 'unknown'}")
if kind.upper() == "VIEW" or (provider and provider.lower() != "delta"):
    problems.append("the source must be a Delta table, not a view or another format (step 1 reads its history). "
                    "Copy it into a Delta table first, e.g. CREATE TABLE ... AS SELECT id, prompt, response FROM ...")

types = {f.name: f.dataType.simpleString() for f in s.table(q(SOURCE_TABLE)).schema.fields}
print("column mapping:", MAPPING)
wanted = [(PROMPT_COL, "prompt", ("string",)), (RESPONSE_COL, "response", ("string",))]
if ID_COL:
    wanted.insert(0, (ID_COL, "id", ("int", "bigint", "smallint")))
n_before = len(problems)
for col, role, want in wanted:
    if col not in types:
        problems.append(f"missing column {col!r} (mapped to {role}); the table has {sorted(types)}. "
                        f"Set {role}_col to one of those columns")
    elif types[col] not in want:
        problems.append(f"the {role} column is {col!r}, a {types[col]}; the {role} column must be {' or '.join(want)}. "
                        f"Check the column mapping (id, prompt, response)")

if len(problems) == n_before:  # the mapped columns exist with the right types
    st = s.sql(f"""SELECT count(*) AS n, count(DISTINCT id) AS ids,
                          count_if(prompt IS NULL OR response IS NULL) AS nulls,
                          avg(length(prompt) + length(response)) AS avg_chars,
                          max(length(prompt) + length(response)) AS max_chars
                   FROM (SELECT {mapped_select()} FROM {q(SOURCE_TABLE)})""").first()
    print(f"rows visible to this principal (row filter applied): {st['n']}, distinct ids: {st['ids']}, "
          f"null prompt or response: {st['nulls']}")
    if st["n"]:
        # About 4 characters per token for English text; the train step measures real token lengths.
        avg_tok, max_tok = int(st["avg_chars"] / 4), int(st["max_chars"] / 4)
        # Text only. Training also renders each row with the model's chat template (tens of tokens a row, often more
        # than short rows' text) and repeats every epoch, so this is far below the billed tokens. The app's estimate
        # adds the template; the train step counts exactly.
        print(f"prompt + response text only: about {avg_tok} tokens per row on average, about {max_tok} at most "
              f"(4 characters a token), about {st['n'] * avg_tok:,} per epoch before the chat template. Billed "
              "training tokens add the template per row and multiply by epochs: see the app's estimate")
    if st["n"] == 0:
        problems.append("no rows visible: the table is empty or the row filter hides every row from this principal")
    if st["ids"] != st["n"]:
        problems.append(f"{st['n'] - st['ids']} duplicate ids in {ID_COL!r}: the id must be unique (the snapshot is "
                        "ordered and hashed by id). Pick another id column, or set id_col to \"\" to generate one")
    if st["nulls"]:
        problems.append(f"{st['nulls']} rows with a null prompt or response: filter them out in a CTAS first")

# How step 1 will pin the data (copy or Delta version); the app shows this line before a run.
if not problems:
    progress("pin", "check 4 of 4: copy or Delta version", 75)
    from fwdbx import pin_mode  # noqa: E402
    _mode, _why = pin_mode(SOURCE_TABLE)
    print(f"pin: {_mode}: {_why}", flush=True)

if problems:
    progress("failed", f"preflight FAILED: {len(problems)} problem(s)", 100)
    raise SystemExit("preflight FAILED:\n  - " + "\n  - ".join(problems))
progress("done", "preflight OK", 100)
print("preflight OK")
