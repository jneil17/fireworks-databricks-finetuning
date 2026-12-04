"""app/backend: the serve spend guard and serve-path gating, shared SQL helpers. Needs fastapi and databricks-sdk
installed (requirements-dev.txt); no workspace is contacted."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("databricks.sdk")

from fastapi import HTTPException  # noqa: E402

import fwdbx  # noqa: E402
from app.backend import common, models, runs  # noqa: E402


@pytest.fixture
def started(monkeypatch):
    """Capture what serve() would start instead of calling the Jobs API."""
    calls = []
    monkeypatch.setattr(runs, "_start", lambda kind, params: calls.append((kind, params)) or {"run_id": 1})
    monkeypatch.setattr(runs, "_user_name", lambda w: "someone")
    return calls


def _model(monkeypatch, short):
    monkeypatch.setattr(runs, "_run_model", lambda w, tag: models.BY_SHORT.get(short))


def _serve(**kw):
    return runs.serve(runs.ServeRequest(run_tag="123", **kw), w=None)


def test_plan_is_free_and_needs_no_confirmation(monkeypatch, started):
    _model(monkeypatch, "kimi-k3")  # untested: still fine to plan
    _serve()
    assert started == [("serve", {"run_tag": "123", "confirm": "--plan-only", "keep": "--no-keep",
                                  "requested_by": "someone"})]


def test_deploy_needs_the_cost_confirmed(monkeypatch, started):
    _model(monkeypatch, "glimmer")
    with pytest.raises(HTTPException) as e:
        _serve(confirm=True)
    assert e.value.status_code == 400 and "list estimate" in e.value.detail and "fireworks.ai/pricing" in e.value.detail
    assert started == []


def test_deploy_and_keep(monkeypatch, started):
    _model(monkeypatch, "glimmer")
    _serve(confirm=True, keep=True, confirm_cost=True)
    assert started[0][1]["confirm"] == "--confirm" and started[0][1]["keep"] == "--keep"


def test_keep_needs_confirm(monkeypatch, started):
    _model(monkeypatch, "glimmer")
    with pytest.raises(HTTPException, match="keep needs confirm"):
        _serve(keep=True, confirm_cost=True)


@pytest.mark.parametrize("short", ["qwen3.6-35b", "glm5.3-flash"])
def test_no_deployment_path_is_refused(monkeypatch, started, short):
    _model(monkeypatch, short)
    with pytest.raises(HTTPException, match="can't be deployed from this app"):
        _serve(confirm=True, confirm_cost=True, untested_ok=True)
    assert started == []


def test_untested_path_needs_its_own_confirmation(monkeypatch, started):
    _model(monkeypatch, "kimi-k3")
    with pytest.raises(HTTPException, match="untested"):
        _serve(confirm=True, confirm_cost=True)
    _serve(confirm=True, confirm_cost=True, untested_ok=True)
    assert len(started) == 1


def test_unknown_base_model_counts_as_untested(monkeypatch, started):
    _model(monkeypatch, "not-in-catalog")
    with pytest.raises(HTTPException, match="untested"):
        _serve(confirm=True, confirm_cost=True)


def test_run_tag_must_be_numeric(started):
    with pytest.raises(HTTPException, match="numeric"):
        runs.serve(runs.ServeRequest(run_tag="1; DROP TABLE x"), w=None)


def test_estimate_has_every_catalog_model():
    out = runs._estimate(rows=180, avg_chars=29.5, epochs=3, base_model=models.DEFAULT_ID)
    assert set(out["per_model"]) == set(models.BY_SHORT)
    assert out["training_tokens"] == out["per_model"][models.DEFAULT_SHORT]["training_tokens"]
    assert out["usd"] == out["per_model"][models.DEFAULT_SHORT]["usd"]
    unknown = runs._estimate(rows=10, avg_chars=8, epochs=1, base_model="accounts/x/models/unknown")
    assert unknown["usd"] is None and unknown["training_tokens"] == 10 * (2 + models.DEFAULT_TEMPLATE_TOKENS)


# ---------------------------------------------------------------- common.py

def test_app_training_line_matches_the_jobs_bytes():
    """The app's preview line and the line step 1 hashes are the same bytes (minus the newline)."""
    row = {"prompt": "Hi é \"there\"", "response": "line1\nline2"}
    assert common.training_line(row["prompt"], row["response"]) + "\n" == fwdbx.training_lines([row])[0]


def test_table_name_checks():
    assert common.table_name("c.s.t") == "c.s.t"
    for bad in ("c.s", "c.s.t.u", "c.s.t;", "c.s.`t`"):
        with pytest.raises(HTTPException):
            common.table_name(bad)


def test_q_escapes_backticks():
    assert common.q("a`b") == "`a``b`"
    assert common.q_table("c.s.t") == "`c`.`s`.`t`"


def test_training_rows_sql_copy_and_version():
    assert common.training_rows_sql({"snapshot": "c.s.ft_snapshot_1"}) == "`c`.`s`.`ft_snapshot_1`"
    snap = json.loads(json.dumps({"mode": "version", "source": "c.s.src", "source_version": 4,
                                  "mapping": {"id": None, "prompt": "q", "response": "a"}}))
    assert common.training_rows_sql(snap) == "(SELECT `q` AS prompt, `a` AS response FROM `c`.`s`.`src` VERSION AS OF 4)"
    # A dropped snapshot reads the source as it is now (no pin).
    dropped = {"snapshot": "c.s.ft_snapshot_1", "dropped": True, "source": "c.s.src", "mapping": {}}
    assert common.training_rows_sql(dropped) == "(SELECT `prompt` AS prompt, `response` AS response FROM `c`.`s`.`src`)"
