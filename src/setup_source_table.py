"""Setup (optional): create a governed demo source table to fine-tune on.

Creates, in --schema:
  sft_governed       200 arithmetic Q&A rows (180 train, 20 eval) plus a synthetic email column
  fwft_only_train    row filter: readers only see split = 'train'
  fwft_mask_email    column mask: email always reads as '***'

This is the table the rest of the loop was tested on. Bring your own instead by pointing --source at any
table with id (int), prompt (string) and response (string) columns, and skip this step.

Safe to rerun: an existing table is left alone, and existing functions are never replaced. The filter and mask
are attached to the empty table before any rows are written, so the data is never readable unfiltered.
Costs a minute of serverless compute.

    python setup_source_table.py --schema <catalog.schema> [--source sft_governed]
"""
import os, random, sys
# Serverless runs the file via exec() in IPython, so __file__ is unset: use argv[0] and the cwd.
# IPython also treats SystemExit, even SystemExit(0), as a failed task: success paths must not exit early.
sys.path[:0] = [os.path.dirname(os.path.abspath(globals().get("__file__") or sys.argv[0] or ".")), os.getcwd()]
from fwdbx import CATALOG_SCHEMA, SOURCE_TABLE, progress, q, spark  # noqa: E402

progress("started", f"creating {SOURCE_TABLE} if missing")
s = spark()
s.sql(f"CREATE SCHEMA IF NOT EXISTS {q(CATALOG_SCHEMA)}")
if s.catalog.tableExists(SOURCE_TABLE):
    n = s.sql(f"SELECT count(*) AS n FROM {q(SOURCE_TABLE)}").first()["n"]
    print(f"{SOURCE_TABLE} already exists ({n} rows visible to you); leaving it as is")
else:
    only_train, mask_email = q(f"{CATALOG_SCHEMA}.fwft_only_train"), q(f"{CATALOG_SCHEMA}.fwft_mask_email")
    s.sql(f"CREATE FUNCTION IF NOT EXISTS {only_train}(split STRING) RETURN split = 'train'")
    s.sql(f"CREATE FUNCTION IF NOT EXISTS {mask_email}(email STRING) RETURN '***'")

    # Empty table first, governed before it holds any data.
    s.sql(f"CREATE TABLE {q(SOURCE_TABLE)} (id INT, split STRING, prompt STRING, response STRING, email STRING) "
          "COMMENT 'Demo SFT data for the Fireworks fine-tuning loop: arithmetic Q&A, row filter keeps split = train, "
          "email is masked'")
    s.sql(f"ALTER TABLE {q(SOURCE_TABLE)} SET ROW FILTER {only_train} ON (split)")
    s.sql(f"ALTER TABLE {q(SOURCE_TABLE)} ALTER COLUMN email SET MASK {mask_email}")

    rng = random.Random(42)
    ops = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y}
    rows = []
    for i in range(1, 201):
        x, y, op = rng.randint(1, 99), rng.randint(1, 9 if rng.random() < 0.3 else 99), rng.choice("+-*")
        rows.append((i, "train" if i <= 180 else "eval", f"What is {x} {op} {y}?",
                     f"{x} {op} {y} = {ops[op](x, y)}.", f"user{i:03d}@example.com"))
    s.createDataFrame(rows, "id int, split string, prompt string, response string, email string") \
        .write.mode("append").saveAsTable(q(SOURCE_TABLE))

    n = s.sql(f"SELECT count(*) AS n FROM {q(SOURCE_TABLE)}").first()["n"]
    email = s.sql(f"SELECT email FROM {q(SOURCE_TABLE)} LIMIT 1").first()["email"]
    print(f"created {SOURCE_TABLE}: 200 rows written, {n} visible through the row filter, email reads as {email!r}")
