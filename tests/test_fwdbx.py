"""src/fwdbx.py: names and quoting, the snapshot SELECT (column mapping, eval split), the pin, hashing, checkpoints."""
import hashlib
import json

import pytest

import fwdbx


class Row(dict):
    """Stand-in for a Spark Row: item access and asDict()."""

    def asDict(self):
        return dict(self)


# ---------------------------------------------------------------- names and quoting

def test_defaults_from_env():
    assert fwdbx.CATALOG_SCHEMA == "main.fireworks_ft"
    assert fwdbx.SOURCE_TABLE == "main.fireworks_ft.sft_governed"
    assert fwdbx.FW_SECRET == "main.fireworks_ft.fireworks_api_key"
    assert fwdbx.MAPPING == {"id": "id", "prompt": "prompt", "response": "response"}


def test_q_quotes_each_part():
    assert fwdbx.q("my-cat.s.t") == "`my-cat`.`s`.`t`"


@pytest.mark.parametrize("name,parts", [("a.b.c", 2), ("a.b", 3), ("a.b;drop", 2), ("a..b", 3), ("a.b c", 2)])
def test_check_rejects_bad_names(name, parts):
    with pytest.raises(SystemExit):
        fwdbx._check(name, parts, "x")


def test_check_accepts_hyphens_and_underscores():
    assert fwdbx._check("my-cat.my_schema", 2, "x") == "my-cat.my_schema"


def test_qcol():
    assert fwdbx.qcol("user prompt") == "`user prompt`"
    for bad in ("", "a`b", "a\nb"):
        with pytest.raises(SystemExit):
            fwdbx.qcol(bad)


# ---------------------------------------------------------------- column mapping and the snapshot SELECT

def test_mapped_select_with_id():
    sql = fwdbx.mapped_select({"id": "row_id", "prompt": "q", "response": "a"})
    assert sql == "`row_id` AS id, `q` AS prompt, `a` AS response"


def test_mapped_select_without_id_generates_a_content_ordered_id():
    sql = fwdbx.mapped_select({"id": None, "prompt": "q", "response": "a"})
    assert sql.startswith("row_number() OVER (ORDER BY sha2(concat_ws(char(0), `q`, `a`), 256)")
    assert sql.endswith("AS id, `q` AS prompt, `a` AS response")


@pytest.mark.parametrize("frac", ["auto", "0", "none"])
def test_split_expr_none_when_recipe_picks_eval(frac):
    assert fwdbx.split_expr(split_col="", eval_fraction=frac) is None


def test_split_expr_fraction_is_stable_by_id():
    assert fwdbx.split_expr(split_col="", eval_fraction="0.1") == \
        "CASE WHEN pmod(xxhash64(id), 10000) < 1000 THEN 'eval' ELSE 'train' END"


def test_split_expr_split_column_wins():
    assert "src_split" in fwdbx.split_expr(split_col="fold", eval_fraction="0.1")


def test_dataset_select_plain():
    sql = fwdbx.dataset_select("`c`.`s`.`t`", mapping={"id": "id", "prompt": "p", "response": "r"},
                               split_col="", eval_fraction="auto")
    assert sql == "SELECT `id` AS id, `p` AS prompt, `r` AS response FROM `c`.`s`.`t`"


def test_dataset_select_with_fraction_wraps_and_adds_split():
    sql = fwdbx.dataset_select("`c`.`s`.`t` VERSION AS OF 7", mapping=fwdbx.MAPPING, split_col="", eval_fraction="0.2")
    assert sql.startswith("SELECT id, prompt, response, CASE WHEN pmod(xxhash64(id), 10000) < 2000")
    assert "FROM (SELECT `id` AS id, `prompt` AS prompt, `response` AS response FROM `c`.`s`.`t` VERSION AS OF 7)" in sql


def test_dataset_select_with_split_column_selects_it():
    sql = fwdbx.dataset_select("`c`.`s`.`t`", mapping=fwdbx.MAPPING, split_col="fold", eval_fraction="auto")
    assert ", `fold` AS src_split FROM `c`.`s`.`t`" in sql
    assert sql.startswith("SELECT id, prompt, response, CASE WHEN lower(CAST(src_split AS STRING)) = 'eval'")


def test_fingerprint_sql():
    sql = fwdbx.fingerprint_sql("`c`.`s`.`t`")
    assert sql.startswith("SELECT count(*) AS n, ")
    assert "xxhash64(prompt, response)" in sql and sql.endswith("FROM `c`.`s`.`t`")


# ---------------------------------------------------------------- the pin: step 2 rebuilds step 1's query

@pytest.mark.parametrize("mapping,split_col,frac", [
    ({"id": "id", "prompt": "prompt", "response": "response"}, "", "auto"),
    ({"id": None, "prompt": "question", "response": "answer"}, "", "0.1"),
    ({"id": "row_id", "prompt": "q", "response": "a"}, "fold", "auto"),
])
def test_step2_rebuilds_the_same_query_from_the_logged_values(mapping, split_col, frac):
    """What pin_check.py checks on a live table: step 1's query and the one step 2 builds from the ft_runs row (a
    JSON round trip) are the same SQL, so a version-pinned run reads exactly the rows step 1 hashed."""
    src, version = "main.fireworks_ft.src", 12
    step1 = fwdbx.dataset_select(f"{fwdbx.q(src)} VERSION AS OF {version}", mapping=mapping, split_col=split_col,
                                 eval_fraction=frac)
    logged = json.loads(json.dumps({"mapping": mapping, "split_col": split_col or None, "eval_fraction": frac,
                                    "source": src, "source_version": version}))
    step2 = fwdbx.dataset_select(f"{fwdbx.q(logged['source'])} VERSION AS OF {int(logged['source_version'])}",
                                 mapping=logged["mapping"], split_col=logged.get("split_col") or "",
                                 eval_fraction=logged.get("eval_fraction") or "auto")
    assert step1 == step2


def _fake_spark(monkeypatch, filters=(), masks=(), history_error=None):
    class Result:
        def __init__(self, rows):
            self.rows = rows

        def collect(self):
            return self.rows

        def first(self):
            return self.rows[0] if self.rows else None

    class Spark:
        def sql(self, stmt, args=None):
            if "row_filters" in stmt:
                return Result([Row(filter_name=f) for f in filters])
            if "column_masks" in stmt:
                return Result([Row(column_name=c, mask_name=m) for c, m in masks])
            if history_error:
                raise RuntimeError(history_error)
            if stmt.startswith("DESCRIBE HISTORY"):
                return Result([Row(version=5)])
            return Result([])

    monkeypatch.setattr(fwdbx, "spark", lambda: Spark())


def test_pin_mode_version_when_ungoverned(monkeypatch):
    _fake_spark(monkeypatch)
    mode, why = fwdbx.pin_mode("main.fireworks_ft.src")
    assert mode == "version" and "no copy" in why


def test_pin_mode_copy_with_row_filter(monkeypatch):
    _fake_spark(monkeypatch, filters=["region_filter"])
    mode, why = fwdbx.pin_mode("main.fireworks_ft.src")
    assert mode == "copy" and "row filter region_filter" in why


def test_pin_mode_copy_with_mask(monkeypatch):
    _fake_spark(monkeypatch, masks=[("email", "mask_email")])
    mode, why = fwdbx.pin_mode("main.fireworks_ft.src")
    assert mode == "copy" and "mask on email: mask_email" in why


def test_pin_mode_copy_when_time_travel_fails(monkeypatch):
    _fake_spark(monkeypatch, history_error="TIME_TRAVEL_NOT_ALLOWED")
    mode, why = fwdbx.pin_mode("main.fireworks_ft.src")
    assert mode == "copy" and "VERSION AS OF failed" in why


def test_pin_mode_copy_when_governance_unreadable(monkeypatch):
    def boom():
        raise RuntimeError("no access to information_schema")
    monkeypatch.setattr(fwdbx, "spark", boom)
    assert fwdbx.pin_mode("main.fireworks_ft.src")[0] == "copy"


# ---------------------------------------------------------------- hashing

ROWS = [Row(id=1, prompt="hi", response="hello"), Row(id=2, prompt="2+2?", response="4")]


def test_training_lines_are_canonical_chat_jsonl():
    line = fwdbx.training_lines(ROWS[:1])[0]
    assert line.endswith("\n")
    assert json.loads(line) == {"messages": [{"role": "user", "content": "hi"},
                                             {"role": "assistant", "content": "hello"}]}
    assert line == json.dumps(json.loads(line), sort_keys=True) + "\n"


def test_snapshot_blob_without_eval_is_the_pre_split_format():
    assert fwdbx.snapshot_blob(ROWS) == "".join(fwdbx.training_lines(ROWS)).encode()


def test_moving_a_row_to_eval_changes_the_hash():
    all_train = hashlib.sha256(fwdbx.snapshot_blob(ROWS)).hexdigest()
    split = hashlib.sha256(fwdbx.snapshot_blob(ROWS[:1], ROWS[1:])).hexdigest()
    assert all_train != split
    assert b"#eval\n" in fwdbx.snapshot_blob(ROWS[:1], ROWS[1:])


def test_split_rows():
    rows = [Row(id=1, prompt="a", response="b", split="train"), Row(id=2, prompt="c", response="d", split="eval")]
    train, ev = fwdbx.split_rows(rows)
    assert [r["id"] for r in train] == [1] and [r["id"] for r in ev] == [2]
    # Snapshots from before the split column: everything is train.
    assert fwdbx.split_rows(ROWS) == (ROWS, [])
    assert fwdbx.split_rows([]) == ([], [])


# ---------------------------------------------------------------- checkpoints

def test_pick_checkpoint_lowest_eval_loss_then_newest():
    cands = [{"step": 10, "promotable": True, "checkpoint_eval_loss": 0.5},
             {"step": 20, "promotable": True, "checkpoint_eval_loss": 0.4},
             {"step": 30, "promotable": True, "checkpoint_eval_loss": 0.4},
             {"step": 40, "promotable": False, "checkpoint_eval_loss": 0.1}]
    best, why = fwdbx.pick_checkpoint(cands)
    assert best["step"] == 30 and "lowest checkpoint_eval loss" in why


def test_pick_checkpoint_newest_when_unscored():
    best, why = fwdbx.pick_checkpoint([{"step": 5, "promotable": True}, {"step": 9, "promotable": True}])
    assert best["step"] == 9 and why.startswith("newest")


def test_pick_checkpoint_none_promotable():
    assert fwdbx.pick_checkpoint([{"step": 1, "promotable": False}]) == (None, "no promotable checkpoint")


def test_checkpoint_rows_from_step2():
    import step2_train
    listed = [{"name": "accounts/a/checkpoints/run-1-step-4-x", "promotable": True, "createTime": "t1"},
              {"name": "accounts/a/checkpoints/run-1-step-4-dcp", "promotable": False},
              {"name": "accounts/a/checkpoints/run-1-step-8-x", "promotable": True}]
    metrics = [(4, "train/loss", 1.0), (8, "train/loss", 0.5), (8, "checkpoint_eval/loss", 0.7)]
    rows = step2_train.checkpoint_rows(listed, metrics, epochs=2, session="s")
    assert [(r["step"], r["epoch"], r["train_loss"], r["checkpoint_eval_loss"]) for r in rows] == \
        [(4, 1, 1.0, None), (8, 2, 0.5, 0.7)]
    assert rows[0]["checkpoint"] == "run-1-step-4-x" and all(r["promotable"] for r in rows)


# ---------------------------------------------------------------- GPU list prices

@pytest.mark.parametrize("gpu,usd", [("NVIDIA_H100_80GB", 8.0), ("NVIDIA_H200_141GB", 8.0), ("NVIDIA_B200_180GB", 13.0),
                                     ("NVIDIA_B300_288GB", 15.0), ("NVIDIA_GB300_288GB", 20.0), (None, 8.0),
                                     ("SOMETHING_NEW", 8.0)])
def test_gpu_hour_usd(gpu, usd):
    assert fwdbx.gpu_hour_usd(gpu) == usd
