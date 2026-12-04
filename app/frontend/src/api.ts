// Thin fetch wrapper for the FastAPI backend. Same origin, so the Databricks Apps proxy adds the user's token.

export type TrainingSettings = {
  base_model: string;
  epochs: number;
  lora_rank: number;
  learning_rate: number;
  batch_size: number;
  max_seq_len: number;
};

export type AppConfig = {
  version: string;
  user_agent: string;
  ft_schema: string;
  fw_account: string;
  warehouse_id: string;
  jobs: Record<string, string>;
  jobs_configured: boolean;
  user_token_present: boolean;
  local_dev: boolean;
  training_defaults: TrainingSettings;
  workspace_host?: string;
  workspace_id?: string;
};

export type TableInfo = { name: string; full_name: string; table_type: string | null; supported: boolean };
export type Column = { name: string; type: string | null; nullable: boolean | null };
export type PreviewRow = { id: string | null; prompt: string | null; response: string | null };
export type Preview = {
  table: string;
  mapping: { id: string | null; prompt: string; response: string };
  id_generated: boolean;
  rows: PreviewRow[];
  jsonl: string[];
  null_rows: number;
  note: string;
};

// Step 4: runs, estimate, serve, chat.

export type MappingBody = { table: string; id_col: string; prompt_col: string; response_col: string; base_model: string };
export type TrainBody = MappingBody & Omit<TrainingSettings, "base_model"> & { drop_snapshot?: boolean };

export type ModelEstimate = { usd: number; usd_per_m_tokens: number; minutes: [number, number] | null; minutes_note: string };

export type Estimate = {
  rows: number;
  training_tokens: number;
  usd_per_m_tokens: number | null;
  usd: number | null;
  minutes?: [number, number] | null;
  per_model?: Record<string, ModelEstimate>;
  note: string;
  max_tokens_per_row: number;
  rows_over_max_seq_len_likely: boolean;
};

export type Started = { run_id: number; job: string; url: string; attached?: boolean; message?: string };

export type RunSummary = {
  run_id: number; start_time: number | null; end_time?: number | null; state: string | null; result: string | null;
  params: Record<string, string>; url: string;
};

export type TaskInfo = {
  task: string; attempt: number | null; state: string | null; result: string | null;
  start_time: number | null; end_time: number | null; error?: string | null; log_tail?: string | null;
  state_message?: string | null; depends_on?: string[]; condition?: boolean;
};

// details is the JSON the job step wrote; its shape depends on the step.
export type StepRow = { step: string; at: string; details: any };

export type RunDetail = {
  run_id: number; job: string; run_tag: string; url: string; state: string | null; result: string | null;
  start_time?: number | null; end_time?: number | null;
  params: Record<string, string>; tasks: TaskInfo[]; steps: StepRow[];
  /** Preflight only: how step 1 will pin the data (copy to a snapshot table, or the source's Delta version). */
  pin?: { mode: "copy" | "version"; reason: string } | null;
  /** Set when Databricks skipped this run because another run of the job was going (the concurrency limit). */
  skipped?: { active_run_id: number | null; same_params: boolean; message: string } | null;
  /** Latest live progress lines the job wrote to ft_progress, newest first (at most 5). */
  progress?: ProgressRow[];
};

export type ProgressRow = { task: string | null; phase: string; message: string; pct: number | null; at: string };

export type ServePath = "live_merge" | "addon" | "serverless_lora" | "none" | "untested";

export type ModelInfo = {
  short: string; name: string; id: string; usd_per_m: number; serve_path: ServePath; serve_note: string;
  needs_access: boolean; serve_usd_30min: number | null; tested_minutes: [number, number] | null;
  available: boolean; unavailable_reason: string; context_length: number | null; state: string | null;
  checked_at: string | null; default: boolean;
};

export type SetupCheck = { id: "account" | "key" | "reach"; label: string; ok: boolean | null; detail: string; fix: string };
export type SetupReply = { ok: boolean; jobs_configured: boolean; checks: SetupCheck[] };

export type ModelsReply = {
  models: ModelInfo[];
  lookup: {
    running_run_id: number | null; started_now: boolean; checked_at: string | null;
    /** The last finished lookup, when it failed: the job's own error (no key, key rejected, no network). */
    last_failed?: { run_id: number; url: string; error: string | null; ended: number } | null;
  };
  price_source: string; gpu_hour_usd: number;
  /** List USD per GPU hour by GPU name (H100, B300...), from fireworks.ai/pricing; gpu_hour_usd when unknown. */
  gpu_prices?: Record<string, number>; gpu_price_label?: string;
};

export type ServeOutcome = {
  outcome: "served" | "failed" | "no_shape" | "planned" | "not_served"; error?: string | null;
  ready_seconds?: number | null; mode?: string | null; shape?: string | null; deleted?: boolean; kept?: boolean;
  delete_error?: string | null; deployment?: string; gpu_seconds?: number | null;
  shape_details?: { gpus?: number; gpu?: string } | null;
};

export type CompareRun = {
  run_id: string; base_model: string; model_name: string | null; output_model: string | null; model_state: string | null;
  state: string | null; result: string | null; start_time: number | null; source: string | null; rows: number | null;
  epochs: number | null; lora_rank: number | null; train_seconds: number | null;
  estimate: { training_tokens: number; usd: number | null } | null;
  measured: { training_tokens: number; usd: number | null } | null;
  first_loss: number | null; final_loss: number | null; loss_source: string | null;
  serve_path: ServePath; serve_note: string; serve: ServeOutcome; answers: Record<string, string>;
  final_eval_loss: number | null; curve: Curve; registered: Registered | null; promoted_checkpoint: Checkpoint | null;
};

export type Curve = Record<string, [number, number][]>;
export type Checkpoint = {
  checkpoint: string; step: number | null; epoch: number | null; train_loss: number | null;
  checkpoint_eval_loss: number | null; eval_loss: number | null; promoted: boolean; session: string | null;
  created_at: string | null; pick_reason: string | null;
};
export type Registered = {
  experiment: string; mlflow_run_id: string; mlflow_run_url: string; uc_model: string; version: number;
  alias: string | null; model_url: string; champion_version?: number;
};
export type Training = { curve: Curve; checkpoints: Checkpoint[]; registered: Registered | null };

export type Gateway = {
  service: string; configured: boolean | null; current_target: string | null; current_source: string | null; checked_at?: string | null;
  current_deployment: string | null; current_run_tag: string | null; deployment_state: "up" | "deleted" | null;
  points_here: boolean; kept_target: string | null; base_url: string; inference_table: string;
  grant_command: string; setup_command: string;
};

export type Records = {
  run_tag: string; schema: string; gaps: string[];
  source: { table: string | null; version: number | null; mode: string; requested_by: string | null };
  snapshot: { table: string | null; version: number | null; sha256: string | null; rows: number | null; dropped: boolean };
  train: { run_tag: string; done: boolean; base_model: string | null; requested_by: string | null };
  fireworks_model: { name: string | null; state: string | null };
  lineage: { recorded: boolean; object: string | null; edges: number | null; expected_edges: number };
  uc_model: { name: string | null; version: number | null; champion: number | null; is_champion: boolean;
              mlflow_run_url: string | null; model_url: string | null; experiment_id: string | null; mlflow_run_id: string | null };
  gateway: Gateway; inference_table: string;
  usage: { calls: number; last_call: string | null; callers: number; p50_ms: number | null; errors: number } | null;
  recent_calls: { requester: string; at: string; status: number | null; latency_ms: number | null; prompt: string | null }[] | null;
  audit: { step: string; at: string; by: string | null }[];
  progress: { task: string | null; phase: string; message: string; at: string; job_run: string }[];
};
export type ChatMessage = { role: "system" | "user" | "assistant"; content: string };
export type ChatReply = { content: string | null; ms: number; service: string; usage: Record<string, number> | null };

/** Error with the HTTP status, so callers can special-case 502/503 (deployment scaled to zero). */
export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) { super(message); this.status = status; }
}

async function call<T>(method: "GET" | "POST", path: string, params: Record<string, string | number> = {},
                       body?: unknown): Promise<T> {
  const qs = new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)])).toString();
  const res = await fetch(qs ? `${path}?${qs}` : path, body === undefined ? { method } : {
    method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data?.detail;
    const msg = typeof d === "string" ? d
      : Array.isArray(d) ? d.map((x: { loc?: unknown[]; msg?: string }) => `${(x.loc ?? []).slice(1).join(".")}: ${x.msg}`).join("; ")
      : `${res.status} ${res.statusText}`;
    throw new ApiError(msg, res.status);
  }
  return data as T;
}

const get = <T,>(path: string, params: Record<string, string | number> = {}) => call<T>("GET", path, params);
const post = <T,>(path: string, body: unknown) => call<T>("POST", path, {}, body);

/** Job life-cycle states after which a run won't change. */
export const TERMINAL = new Set(["TERMINATED", "SKIPPED", "INTERNAL_ERROR"]);

export const api = {
  config: () => get<AppConfig>("/api/config"),
  setup: () => get<SetupReply>("/api/setup"),
  me: () => get<{ user_name: string; display_name: string }>("/api/me"),
  catalogs: () => get<{ catalogs: string[] }>("/api/catalogs"),
  schemas: (catalog: string) => get<{ schemas: string[] }>("/api/schemas", { catalog }),
  tables: (catalog: string, schema: string) => get<{ tables: TableInfo[] }>("/api/tables", { catalog, schema }),
  columns: (table: string) => get<{ columns: Column[] }>("/api/columns", { table }),
  preview: (table: string, id_col: string, prompt_col: string, response_col: string, limit = 20) =>
    get<Preview>("/api/preview", { table, id_col, prompt_col, response_col, limit }),
  estimate: (b: TrainBody) => post<Estimate>("/api/estimate", b),
  preflight: (b: MappingBody) => post<Started>("/api/preflight", b),
  gatewayConnect: (run_tag: string, confirm: boolean) =>
    post<Started>("/api/gateway/connect", { run_tag, confirm, confirm_spend: confirm }),
  records: (runTag: string) => get<Records>(`/api/runs/${encodeURIComponent(runTag)}/records`),
  recordAction: (run_tag: string, action: "lineage" | "register" | "champion", version?: number) =>
    post<{ run_id: number; message?: string }>("/api/runs/records/action", { run_tag, action, version, confirm: true }),
  train: (b: TrainBody) => post<Started>("/api/train", { ...b, confirm_cost: true }),
  runs: (limit = 20) => get<{ runs: RunSummary[] }>("/api/runs", { limit }),
  run: (runId: string | number) => get<RunDetail>(`/api/runs/${encodeURIComponent(String(runId))}`),
  runEstimate: (runId: string) => get<Omit<Estimate, "max_tokens_per_row" | "rows_over_max_seq_len_likely">>(
    `/api/runs/${encodeURIComponent(runId)}/estimate`),
  servePlan: (run_tag: string) => post<Started>("/api/serve", { run_tag, confirm: false, keep: false, confirm_cost: false }),
  serveDeploy: (run_tag: string, keep: boolean, untested_ok = false) =>
    post<Started>("/api/serve", { run_tag, confirm: true, keep, confirm_cost: true, untested_ok }),
  models: () => get<ModelsReply>("/api/models"),
  lookupModels: () => post<{ run_id: number }>("/api/models/lookup", {}),
  training: (runId: string) => get<Training>(`/api/runs/${encodeURIComponent(runId)}/training`),
  compare: (runs: string[]) => get<{ runs: CompareRun[] }>("/api/compare", { runs: runs.join(",") }),
  gateway: (run_tag: string) => get<Gateway>("/api/gateway", run_tag ? { run_tag } : {}),
  chat: (run_tag: string, messages: ChatMessage[], max_tokens = 256) =>
    post<ChatReply>("/api/chat", { run_tag, messages, max_tokens }),
  teardown: (run_tag: string) => post<Started>("/api/teardown", { run_tag, confirm: true }),
  leftovers: (run_tag: string) => post<Started>("/api/teardown", { run_tag, list_only: true }),
};
