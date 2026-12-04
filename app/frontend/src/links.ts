// Deep links to the exact Databricks or Fireworks page where something the app can't do is done. Built from the
// workspace host and id the backend reports (/api/config); no hard-coded ids.
import { AppConfig } from "./api";

/** Every way to reach Fireworks, in one place (same list as SUPPORT.md at the repo root). */
export const FIREWORKS = {
  salesEmail: "sales@fireworks.ai",
  sales: "mailto:sales@fireworks.ai",
  contact: "https://fireworks.ai/contact",
  discord: "https://discord.gg/fireworks-ai",
  docs: "https://docs.fireworks.ai",
  pricing: "https://fireworks.ai/pricing",
  /** Console settings: where the account id is shown. */
  settings: "https://app.fireworks.ai/settings",
} as const;

/** True when an error text is Fireworks refusing the key or rate limiting: the jobs' plain-words messages
 *  (src/fwdbx.py explain_fw_error) or a raw Fireworks API error ("GET /v1/... -> 401: ..."). */
export function isFireworksAccessError(text: string | null | undefined): boolean {
  return /->\s*(401|403|429)\b|Fireworks rejected the API key|Fireworks rate limited|API key not found in/.test(text ?? "");
}

export type Links = ReturnType<typeof linksFor>;

export function linksFor(cfg: AppConfig | null | undefined) {
  const host = (cfg?.workspace_host ?? "").replace(/\/$/, "");
  const o = cfg?.workspace_id ? `o=${cfg.workspace_id}` : "";
  const dbx = (path: string, query = "") => {
    if (!host) return "";
    const qs = [o, query].filter(Boolean).join("&");
    return `${host}${path}${qs ? `?${qs}` : ""}`;
  };
  const parts = (fqn: string) => fqn.split(".").map(encodeURIComponent).join("/");
  const fwAccount = cfg?.fw_account ?? "";
  return {
    host,
    /** Catalog Explorer: a table (overview, lineage, or permissions tab). */
    table: (fqn: string, tab?: "lineage" | "permissions" | "history") =>
      fqn ? dbx(`/explore/data/${parts(fqn)}`, tab ? `activeTab=${tab}` : "") : "",
    /** Catalog Explorer: a registered model version. */
    modelVersion: (fqn: string, version: number | string) =>
      fqn ? dbx(`/explore/data/models/${parts(fqn)}/version/${version}`) : "",
    model: (fqn: string, tab?: "lineage" | "permissions") =>
      fqn ? dbx(`/explore/data/models/${parts(fqn)}`, tab ? `activeTab=${tab}` : "") : "",
    /** Unity Gateway model service page (Catalog Explorer), e.g. the Permissions tab to grant EXECUTE. */
    modelService: (fqn: string, tab?: "permissions" | "routing" | "metrics" | "lineage") =>
      fqn ? dbx(`/explore/model-services/${parts(fqn)}`, tab ? `activeTab=${tab}` : "") : "",
    gatewayHome: () => dbx("/ml/ai-gateway"),
    mlflowRun: (experimentId: string, runId: string) =>
      experimentId && runId ? dbx(`/ml/experiments/${experimentId}/runs/${runId}`) : "",
    jobRun: (jobId: string | number | undefined, runId: string | number) =>
      jobId ? dbx(`/jobs/${jobId}/runs/${runId}`) : "",
    /** Fireworks console: a model (account/model id), and the deployments list. */
    fwModel: (name: string | null | undefined) => {
      const m = /^accounts\/([^/]+)\/models\/([^/#]+)/.exec(name ?? "");
      return m ? `https://app.fireworks.ai/models/${m[1]}/${m[2]}` : "";
    },
    fwDeployments: () => "https://app.fireworks.ai/dashboard/deployments",
    fwAccount,
  };
}
