"""Base models the app offers for serverless LoRA training: one catalog for the app and scripts/test_models.py.

Pure data and arithmetic (no FastAPI), so the test script can import it too.

Prices are USD per 1M train tokens, from the serverless training pricing table at
https://docs.fireworks.ai/fine-tuning/training-api/serverless (pulled 2026-12-01). They change; check the page and
https://fireworks.ai/pricing before a large run.

`candidate` ids come from the same page's model list. They are only candidates: the free `models` job looks each one
up with the Fireworks models API (GET /v1/accounts/fireworks/models/<id>) and writes what it finds, including the
context length, to <catalog>.<schema>.fw_models. A model the lookup didn't find is shown as unavailable.

`serve_path` is how the trained LoRA can be served, from what this loop has tested (`serve_shape`: the GPUs a TESTED
serve ran on, so the cost shown before a serve plan picks a shape is for that many GPUs):
    live_merge       deploy the LoRA model itself (adapter merged at deploy time)          TESTED
    addon            deploy the base with addons enabled, load the LoRA onto it
    serverless_lora  per-token serving without a deployment (needs account access)
    none             tested and no serving path works: Deploy is disabled
    untested         not tried yet: Deploy is allowed, and the confirm dialog says so
"""

# GPU list prices, USD per GPU hour, for on-demand deployments (billed per GPU second while a replica runs). From
# https://fireworks.ai/pricing, checked 2026-12-04. A list estimate: an account's own rates may differ. Keys match the
# GPU part of a deployment shape's acceleratorType (NVIDIA_H200_141GB -> H200); GB300 is checked before B300.
GPU_PRICE_SOURCE = "https://fireworks.ai/pricing"
GPU_PRICE_AS_OF = "2026-12-04"
GPU_LIST_USD_PER_HOUR = {"GB300": 20.00, "B300": 15.00, "B200": 13.00, "H200": 8.00, "H100": 8.00}
GPU_HOUR_USD = 8.00  # when the GPU type isn't known yet (before a serve plan picks a shape): H100 and H200 list price
GPU_PRICE_LABEL = (f"list estimate: ${min(GPU_LIST_USD_PER_HOUR.values()):.0f} to "
                   f"${max(GPU_LIST_USD_PER_HOUR.values()):.0f} per GPU hour by GPU type, see {GPU_PRICE_SOURCE}")
DEMO_ROWS, DEMO_AVG_CHARS, DEMO_EPOCHS = 180, 29.5, 3  # the demo table the tested_minutes were measured on

DEFAULT_SHORT = "glimmer"

# short: stable name for scripts. tested_minutes: train task minutes seen for the demo table (TESTED runs).
CATALOG = [
    {"short": "glimmer", "template_tokens": 60, "name": "Muse Glimmer 30B", "candidate": "muse-glimmer-30b", "usd_per_m": 5.86,
     "serve_path": "live_merge", "tested_minutes": (9, 47), "serve_shape": (1, "H200"),
     "serve_note": "Live merge works on 1x H200 or 1x B200 (TESTED: ready in 244 s, 399 s and 432 s)."},
    {"short": "qwen3.6-35b", "template_tokens": 14, "name": "Qwen 3.6 35B A3B", "candidate": "qwen3p6-35b-a3b", "usd_per_m": 2.14,
     "serve_path": "none", "tested_minutes": (8, 9),
     "serve_note": "No serving path works yet: live merge failed twice (INTERNAL after about 23 minutes) and no "
                   "addon deployment shape fits (TESTED). Train it to compare, but it can't be deployed."},
    {"short": "qwen3.8-27b", "template_tokens": 56, "name": "Qwen 3.8 27B", "candidate": "qwen3p8-27b", "usd_per_m": 4.103,
     "serve_path": "live_merge", "tested_minutes": (10, 10), "serve_shape": (1, "H100"),
     "serve_note": "Live merge works on 1x H100 (TESTED 2026-12-02: ready in 281 s, smoke test answered)."},
    {"short": "glm5.3-flash", "template_tokens": 13, "name": "GLM 5.3 Flash", "candidate": "glm-5p3-flash", "usd_per_m": 8.89,
     "serve_path": "serverless_lora", "needs_access": True, "tested_minutes": (31, 31),
     "serve_note": "Serverless LoRA (per token, no deployment), but it needs account access, and this app doesn't "
                   "deploy that way yet."},
    {"short": "deepseek-v4.1-flash-1017", "template_tokens": 32, "name": "DeepSeek V4.1 Flash 1017", "candidate": "deepseek-v4p1-flash-1017",
     "usd_per_m": 4.98, "serve_path": "untested", "serve_note": "Serving not tested yet."},
    {"short": "nemotron3.5-super-vl", "template_tokens": 18, "name": "Nemotron 3.5 Super VL 120B",
     "candidate": "nvidia-nemotron-3p5-super-vl-120b-a12b-bf16", "usd_per_m": 2.32, "serve_path": "live_merge",
     "serve_shape": (4, "B300"),
     "serve_note": "Live merge works on 4x NVIDIA B300 (TESTED 2026-12-02: one smoke-test serve, ready in 522 s, 3 of "
                   "3 answers). The training price includes a limited-time 50% discount."},
    {"short": "glm5.3", "template_tokens": 13, "name": "GLM 5.3", "candidate": "glm-5p3", "usd_per_m": 14.58, "serve_path": "untested",
     "serve_note": "Serving not tested yet."},
    {"short": "muse-spark-open", "name": "Muse Spark Open", "candidate": "muse-spark-open-nvfp4", "usd_per_m": 18.58,
     "serve_path": "untested", "serve_note": "Serving not tested yet."},
    {"short": "kimi-k3.1-pro", "name": "Kimi K3.1 Pro", "candidate": "kimi-k3p1-pro", "usd_per_m": 25.00,
     "serve_path": "untested", "serve_note": "Serving not tested yet."},
    {"short": "kimi-k3", "name": "Kimi K3", "candidate": "kimi-k3", "usd_per_m": 32.55, "serve_path": "untested",
     "serve_note": "Serving not tested yet."},
]

# The test script's shortcut for the four models worth comparing first.
ALL_MAIN = ["glimmer", "qwen3.6-35b", "qwen3.8-27b", "glm5.3-flash"]

BY_SHORT = {m["short"]: m for m in CATALOG}


def model_id(entry: dict) -> str:
    return f"accounts/fireworks/models/{entry['candidate']}"


BY_ID = {model_id(m): m for m in CATALOG}
DEFAULT_ID = model_id(BY_SHORT[DEFAULT_SHORT])


def by_id(base_model: str):
    return BY_ID.get(base_model)


def train_overrides(entry: dict) -> dict:
    """Job parameters the train job needs for this model. The bundle's tokenizer and renderer defaults are for Muse
    Glimmer; every other model must pass both as "" so the cookbook picks its own (AGENTS.md)."""
    return {} if entry["short"] == DEFAULT_SHORT else {"tokenizer": "", "renderer": ""}


# Chat-template tokens each training row adds on top of its text, by model: the cookbook's tokenizer for the model,
# its chat template rendered on the 180 demo rows (user + assistant), minus the text alone. Measured 2026-12-01
# (docs/findings.md). Kimi and Muse Spark tokenizers need remote code and weren't measured: DEFAULT_TEMPLATE_TOKENS.
DEFAULT_TEMPLATE_TOKENS = 40
CHARS_PER_TOKEN = 4  # English prose; digits and code tokenize denser, so those tables estimate low


def estimate_tokens(entry, rows: int, avg_chars: float, epochs: int) -> int:
    """Training tokens: per row, its text (about 4 characters a token) plus the model's chat-template overhead."""
    per_row = avg_chars / CHARS_PER_TOKEN + ((entry or {}).get("template_tokens") or DEFAULT_TEMPLATE_TOKENS)
    return int(rows * per_row * epochs)


def estimate(entry: dict, tokens: int) -> dict:
    """Training cost and a rough time for `tokens` training tokens on this model. Free arithmetic."""
    usd = round(tokens / 1e6 * entry["usd_per_m"], 2)
    tm = entry.get("tested_minutes")
    minutes = None
    if tm:
        # Relative to the same estimate for the demo table; small tables are dominated by startup, so never scale down.
        scale = max(1.0, tokens / estimate_tokens(entry, DEMO_ROWS, DEMO_AVG_CHARS, DEMO_EPOCHS))
        minutes = [round(tm[0] * scale), round(tm[1] * scale)]
    return {"usd": usd, "usd_per_m_tokens": entry["usd_per_m"], "minutes": minutes,
            "minutes_note": ("Rough: scaled from TESTED runs on the 180-row demo table" if minutes else
                             "Not measured yet for this model")}


def gpu_hour_usd(gpu_type=None) -> float:
    """List price per GPU hour for a deployment shape's acceleratorType (e.g. NVIDIA_B300_288GB), or GPU_HOUR_USD
    when the type is unknown or not on the pricing page."""
    t = str(gpu_type or "").upper()
    return next((usd for name, usd in GPU_LIST_USD_PER_HOUR.items() if name in t), GPU_HOUR_USD)


def serve_cost_30min(entry: dict):
    """List-price cost of one GPU for 30 minutes, when serving makes a deployment (the UI labels it per GPU): the GPU
    type of the TESTED shape (serve_shape) where there is one, else GPU_HOUR_USD. Multiply by the shape's GPU count
    for a replica. None when there's no deployment."""
    if entry["serve_path"] in ("none", "serverless_lora"):
        return None
    _gpus, gpu = entry.get("serve_shape") or (1, None)
    return round(gpu_hour_usd(gpu) / 2, 2)
