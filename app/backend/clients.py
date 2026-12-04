"""Two Databricks SDK clients, both tagged with the partner User-Agent.

- `sp_client()`: the app's own service principal (Databricks Apps injects DATABRICKS_CLIENT_ID/SECRET). Runs and
  reads the bundle jobs, which the app holds CAN_MANAGE_RUN on through its app resources.
- `user_client(request)`: on-behalf-of-user, built from the `x-forwarded-access-token` header that Databricks Apps
  adds to each request. Used for Unity Catalog browsing and table previews, so the user's own grants, row filters
  and column masks apply. The token is scoped to the app's `user_api_scopes`.

The token is never logged or returned. Locally (no header), the user client falls back to the CLI profile only
when LOCAL_DEV=1 is set.
"""
import functools

from databricks.sdk import WorkspaceClient, useragent
from databricks.sdk.config import Config
from fastapi import HTTPException, Request

from . import settings

# Global partner tag (applies to every SDK request in this process), plus product/version on each Config below.
# https://databrickslabs.github.io/partner-architecture/isv-partners/telemetry-attribution/sdks
useragent.with_partner(settings.UA_PARTNER)

_PRODUCT = {"product": settings.UA_PRODUCT, "product_version": settings.APP_VERSION}


@functools.lru_cache(maxsize=1)
def sp_client() -> WorkspaceClient:
    """App service principal in Databricks Apps; the default CLI profile locally."""
    return WorkspaceClient(config=Config(**_PRODUCT))


@functools.lru_cache(maxsize=1)
def _host() -> str:
    return sp_client().config.host


def user_client(request: Request) -> WorkspaceClient:
    """FastAPI dependency: a client that acts as the signed-in user."""
    token = request.headers.get("x-forwarded-access-token")
    if token:
        # auth_type="pat" stops the SDK from also picking up the app's own OAuth client id/secret from the env.
        return WorkspaceClient(config=Config(host=_host(), token=token, auth_type="pat", **_PRODUCT))
    if settings.local_dev():
        return sp_client()
    raise HTTPException(
        status_code=401,
        detail="No user token. Open the app through Databricks Apps with user authorization enabled "
               "(or set LOCAL_DEV=1 for local development).")


def has_user_token(request: Request) -> bool:
    return bool(request.headers.get("x-forwarded-access-token"))
