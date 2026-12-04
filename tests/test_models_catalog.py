"""app/backend/models.py: catalog shape, token and cost estimates, serve paths, GPU list prices."""
import pytest

import fwdbx
from app.backend import models

SERVE_PATHS = {"live_merge", "addon", "serverless_lora", "none", "untested"}


def test_catalog_shape():
    shorts = [m["short"] for m in models.CATALOG]
    assert len(shorts) == len(set(shorts))
    assert len({m["candidate"] for m in models.CATALOG}) == len(models.CATALOG)
    for m in models.CATALOG:
        assert {"short", "name", "candidate", "usd_per_m", "serve_path", "serve_note"} <= m.keys(), m["short"]
        assert m["serve_path"] in SERVE_PATHS, m["short"]
        assert m["usd_per_m"] > 0 and m["serve_note"]
        if "serve_shape" in m:
            gpus, gpu = m["serve_shape"]
            assert gpus >= 1 and gpu in models.GPU_LIST_USD_PER_HOUR, m["short"]
        if m.get("tested_minutes"):
            lo, hi = m["tested_minutes"]
            assert 0 < lo <= hi
    assert set(models.ALL_MAIN) <= set(models.BY_SHORT)
    assert models.DEFAULT_ID == "accounts/fireworks/models/muse-glimmer-30b"
    assert models.by_id(models.DEFAULT_ID)["short"] == models.DEFAULT_SHORT
    assert models.by_id("accounts/fireworks/models/not-in-catalog") is None


def test_tested_serve_paths_name_their_shape():
    """A TESTED live merge records the GPUs it ran on, so the cost shown is for that GPU type."""
    for m in models.CATALOG:
        if m["serve_path"] == "live_merge":
            assert "serve_shape" in m and "TESTED" in m["serve_note"], m["short"]


def test_nemotron_live_merge_on_b300():
    m = models.BY_SHORT["nemotron3.5-super-vl"]
    assert m["serve_path"] == "live_merge" and m["serve_shape"] == (4, "B300")


def test_train_overrides_only_for_non_default_models():
    assert models.train_overrides(models.BY_SHORT[models.DEFAULT_SHORT]) == {}
    assert models.train_overrides(models.BY_SHORT["qwen3.8-27b"]) == {"tokenizer": "", "renderer": ""}


def test_estimate_tokens():
    glimmer = models.BY_SHORT["glimmer"]  # 60 template tokens a row
    assert models.estimate_tokens(glimmer, rows=100, avg_chars=40, epochs=2) == int(100 * (40 / 4 + 60) * 2)
    # Unmeasured template and unknown model fall back to the default overhead.
    kimi = models.BY_SHORT["kimi-k3"]
    assert models.estimate_tokens(kimi, 10, 8, 1) == int(10 * (2 + models.DEFAULT_TEMPLATE_TOKENS))
    assert models.estimate_tokens(None, 10, 8, 1) == int(10 * (2 + models.DEFAULT_TEMPLATE_TOKENS))


def test_estimate_cost_and_time():
    glimmer = models.BY_SHORT["glimmer"]
    est = models.estimate(glimmer, 1_000_000)
    assert est["usd"] == glimmer["usd_per_m"] and est["usd_per_m_tokens"] == glimmer["usd_per_m"]
    lo, hi = est["minutes"]
    assert lo >= glimmer["tested_minutes"][0] and hi >= glimmer["tested_minutes"][1]


def test_estimate_never_scales_time_below_the_tested_run():
    glimmer = models.BY_SHORT["glimmer"]
    assert models.estimate(glimmer, 10)["minutes"] == list(glimmer["tested_minutes"])


def test_estimate_unmeasured_time():
    est = models.estimate(models.BY_SHORT["kimi-k3"], 1000)
    assert est["minutes"] is None and est["minutes_note"] == "Not measured yet for this model"


def test_serve_cost_30min():
    assert models.serve_cost_30min(models.BY_SHORT["qwen3.6-35b"]) is None          # serve_path none
    assert models.serve_cost_30min(models.BY_SHORT["glm5.3-flash"]) is None         # serverless LoRA
    assert models.serve_cost_30min(models.BY_SHORT["glimmer"]) == 4.0               # one H200, 30 min
    assert models.serve_cost_30min(models.BY_SHORT["nemotron3.5-super-vl"]) == 7.5  # one B300, 30 min
    assert models.serve_cost_30min(models.BY_SHORT["kimi-k3"]) == models.GPU_HOUR_USD / 2  # untested: default GPU


@pytest.mark.parametrize("gpu,usd", [("NVIDIA_H200_141GB", 8.0), ("NVIDIA_B200_180GB", 13.0),
                                     ("NVIDIA_B300_288GB", 15.0), ("NVIDIA_GB300_288GB", 20.0), ("", 8.0)])
def test_gpu_hour_usd(gpu, usd):
    assert models.gpu_hour_usd(gpu) == usd


def test_gpu_prices_match_the_jobs_copy():
    """The jobs (src/fwdbx.py) can't import the app's catalog, so they keep their own copy of the price table."""
    assert models.GPU_LIST_USD_PER_HOUR == fwdbx.GPU_LIST_USD_PER_HOUR
    assert models.GPU_HOUR_USD == fwdbx.GPU_HOUR_USD
    assert models.GPU_PRICE_SOURCE == fwdbx.GPU_PRICE_SOURCE
    assert "list estimate" in models.GPU_PRICE_LABEL and models.GPU_PRICE_SOURCE in models.GPU_PRICE_LABEL
