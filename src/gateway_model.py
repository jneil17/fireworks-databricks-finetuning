"""The Unity Catalog model for a fine-tuned run: a small MLflow pyfunc that calls the Unity Gateway model service.

The weights stay on Fireworks. This "proxy" model is what gets a Unity Catalog model version (one per training run),
so the registry, aliases and lineage live in Databricks next to the training table. Calling it goes through the
gateway as whoever calls it: their EXECUTE grant, the service's rate limit and its inference table apply.

Logged as MLflow "models from code" by step6_register.py, with model_config:
    service        <catalog>.<schema>.<model service>   (Unity Gateway)
    max_tokens     default reply length
It holds no key: the gateway's provider references the Fireworks key in a Unity Catalog secret.
"""
import json
import urllib.request

import mlflow
from mlflow.models import ModelConfig
from mlflow.pyfunc import PythonModel


class GatewayChatModel(PythonModel):
    """predict(DataFrame with a `prompt` column) -> one reply per row. A plain PythonModel with an explicit signature
    (step6_register.py), not a ResponsesAgent: those always call predict on an example while being logged, and that
    would call the gateway (and the deployment behind it) at registration time."""

    def load_context(self, context):
        # MLflow only exposes the logged model_config to ModelConfig() while this file is imported; by the time
        # load_context runs it is reset, so read it from the context (ModelConfig is the fallback for local tries).
        cfg = getattr(context, "model_config", None) or \
            ModelConfig(development_config={"service": "", "max_tokens": 256}).to_dict()
        self.service = cfg.get("service") or ""
        if not self.service:
            raise ValueError("model_config has no 'service' (the Unity Gateway model service to call)")
        self.max_tokens = int(cfg.get("max_tokens") or 256)

    def predict(self, context, model_input, params=None):
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        url = f"{w.config.host.rstrip('/')}/ai-gateway/mlflow/v1/chat/completions"
        out = []
        for prompt in model_input["prompt"]:
            body = {"model": self.service, "messages": [{"role": "user", "content": str(prompt)}],
                    "max_tokens": self.max_tokens, "temperature": 0}
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={**w.config.authenticate(), "Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=240).read())
            m = r["choices"][0]["message"]
            # Some Fireworks models answer in reasoning_content rather than content (as scripts/_gateway.py handles).
            out.append(m.get("content") or m.get("reasoning_content") or "")
        return out


mlflow.models.set_model(GatewayChatModel())
