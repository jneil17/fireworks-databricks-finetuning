"""Non-secret settings for the app, read from environment variables.

In Databricks Apps the variables come from app.yaml (`valueFrom` app resources) and, when the app is started with
`databricks bundle run fireworks_ft_app`, from the bundle's `config.env` (resources/app.yml). Locally, export them
yourself. No secret is ever read here: the Fireworks key stays in a Unity Catalog secret that only the jobs read.
"""
import os

from .models import DEFAULT_ID as DEFAULT_MODEL_ID

APP_VERSION = "0.1.0"

# Partner telemetry: <isv>_<product>/<version>, set on every Databricks SDK client.
# https://databrickslabs.github.io/partner-architecture/isv-partners/telemetry-attribution
UA_PARTNER = "fireworks"
UA_PRODUCT = "fireworks_finetuning-app"
USER_AGENT = f"{UA_PRODUCT}/{APP_VERSION}"

JOB_ENV = {
    "models": "MODELS_JOB_ID",
    "preflight": "PREFLIGHT_JOB_ID",
    "train": "TRAIN_JOB_ID",
    "serve": "SERVE_JOB_ID",
    "teardown": "TEARDOWN_JOB_ID",
    "gateway": "GATEWAY_JOB_ID",
    "register": "REGISTER_JOB_ID",
    "champion": "CHAMPION_JOB_ID",
}

TRAINING_DEFAULTS = {
    "base_model": DEFAULT_MODEL_ID,  # the model catalog's default (backend/models.py)
    "epochs": 3,
    "lora_rank": 16,
    "learning_rate": 1e-4,
    "batch_size": 16,
    "max_seq_len": 4096,
}


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def local_dev() -> bool:
    """LOCAL_DEV=1 lets the backend fall back to CLI profile auth when the OBO header is missing. Never on in Apps."""
    return env("LOCAL_DEV") == "1" and not env("DATABRICKS_APP_NAME")


def job_ids() -> dict:
    return {k: env(v) for k, v in JOB_ENV.items()}


def warehouse_id() -> str:
    return env("WAREHOUSE_ID")
