import { useCallback, useEffect, useMemo, useState } from "react";
import { api, AppConfig, Column, Estimate, MappingBody, Preview, TableInfo, TrainBody, TrainingSettings } from "./api";
import { SetupCard, SidebarHelp } from "./help";
import { ComparePage, ModelPicker } from "./models";
import { DeploymentsPage, fmtUsd, RunDetailPage, RunJobs, RunsPage, TrainStep } from "./runs";
import { go, Icon, Route, useRoute } from "./ui";

const STEPS = ["Data", "Columns", "Settings", "Preflight and train"] as const;

function useLoad<T>(fn: (() => Promise<T>) | null, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    if (!fn) { setData(null); setError(null); return; }
    let live = true;
    setLoading(true); setError(null);
    fn().then((d) => live && setData(d))
      .catch((e: Error) => live && setError(e.message))
      .finally(() => live && setLoading(false));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return { data, error, loading };
}

function Status({ loading, error }: { loading: boolean; error: string | null }) {
  if (loading) return <p className="muted">Loading...</p>;
  if (error) return <p className="error">{error}</p>;
  return null;
}

function Select({ label, value, options, onChange, placeholder, disabled }: {
  label: string; value: string; options: { value: string; label: string; disabled?: boolean }[];
  onChange: (v: string) => void; placeholder?: string; disabled?: boolean;
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)} disabled={disabled}>
        <option value="">{placeholder ?? "Select..."}</option>
        {options.map((o) => <option key={o.value} value={o.value} disabled={o.disabled}>{o.label}</option>)}
      </select>
    </label>
  );
}

// ---------------------------------------------------------------- Step 1: catalog -> schema -> table

function DataStep({ table, setTable }: { table: string; setTable: (t: string) => void }) {
  const [catalog, setCatalog] = useState(table.split(".")[0] ?? "");
  const [schema, setSchema] = useState(table.split(".")[1] ?? "");
  const cats = useLoad(() => api.catalogs(), []);
  const schemas = useLoad(catalog ? () => api.schemas(catalog) : null, [catalog]);
  const tables = useLoad(catalog && schema ? () => api.tables(catalog, schema) : null, [catalog, schema]);
  const tableInfo: TableInfo | undefined = tables.data?.tables.find((t) => t.full_name === table);

  return (
    <section className="panel">
      <h2>Pick a table</h2>
      <p className="muted">Listed with your own Unity Catalog permissions.</p>
      <div className="row">
        <Select label="Catalog" value={catalog} options={(cats.data?.catalogs ?? []).map((c) => ({ value: c, label: c }))}
          onChange={(v) => { setCatalog(v); setSchema(""); setTable(""); }} />
        <Select label="Schema" value={schema} disabled={!catalog}
          options={(schemas.data?.schemas ?? []).map((s) => ({ value: s, label: s }))}
          onChange={(v) => { setSchema(v); setTable(""); }} />
        <Select label="Table" value={table} disabled={!schema}
          options={(tables.data?.tables ?? []).map((t) => ({
            value: t.full_name, label: t.supported ? t.name : `${t.name} (unsupported name)`, disabled: !t.supported,
          }))}
          onChange={setTable} />
      </div>
      <Status loading={cats.loading || schemas.loading || tables.loading}
        error={cats.error || schemas.error || tables.error} />
      {tableInfo && tableInfo.table_type && tableInfo.table_type !== "MANAGED" && tableInfo.table_type !== "EXTERNAL" && (
        <p className="warn">This is a {tableInfo.table_type.toLowerCase()}. Training snapshots work from tables; check preflight.</p>
      )}
    </section>
  );
}

// ---------------------------------------------------------------- Step 2: column mapping + preview

export type Mapping = { id: string; prompt: string; response: string };

function ColumnsStep({ table, mapping, setMapping }: {
  table: string; mapping: Mapping; setMapping: (m: Mapping) => void;
}) {
  const cols = useLoad(table ? () => api.columns(table) : null, [table]);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  // Each role takes only the column types preflight accepts (id: an integer; prompt and response: strings), so a
  // column can't land in the wrong role. Unknown types stay selectable; preflight checks them.
  const columns = cols.data?.columns ?? [];
  const typeOf = (c: Column) => (c.type ?? "").toLowerCase();
  const fits = (c: Column, want: string[]) => !c.type || want.includes(typeOf(c));
  const optionsFor = (want: string[], taken: string[]) => columns.map((c: Column) => ({
    value: c.name, disabled: !fits(c, want) || taken.includes(c.name),
    label: `${c.name}  ${c.type ?? ""}${!fits(c, want) ? `  (needs ${want[0] === "string" ? "a string" : "an integer"})` : ""}`,
  }));
  const INT = ["int", "bigint", "smallint"], STR = ["string"];
  // Suggest the obvious mapping once the columns load (only while nothing is picked yet).
  useEffect(() => {
    if (!columns.length || mapping.id || mapping.prompt || mapping.response) return;
    const pick = (names: string[], want: string[]) =>
      columns.find((c) => names.includes(c.name.toLowerCase()) && fits(c, want))?.name ?? "";
    const m = { id: pick(["id"], INT), prompt: pick(["prompt", "question", "instruction", "input"], STR),
                response: pick(["response", "answer", "completion", "output"], STR) };
    if (m.id || m.prompt || m.response) setMapping(m);
  }, [cols.data]);  // eslint-disable-line react-hooks/exhaustive-deps
  const ready = mapping.prompt && mapping.response && mapping.prompt !== mapping.response;

  const runPreview = () => {
    setLoading(true); setError(null);
    api.preview(table, mapping.id, mapping.prompt, mapping.response)
      .then(setPreview).catch((e: Error) => setError(e.message)).finally(() => setLoading(false));
  };

  if (!table) return <section className="panel"><h2>Map columns</h2><p className="muted">Pick a table first.</p></section>;
  return (
    <section className="panel">
      <h2>Map columns</h2>
      <p className="muted">{table}</p>
      <div className="row">
        <Select label="ID (optional)" value={mapping.id} placeholder="None: generate"
          options={optionsFor(INT, [mapping.prompt, mapping.response])}
          onChange={(v) => setMapping({ ...mapping, id: v })} />
        <Select label="Prompt (user message)" value={mapping.prompt}
          options={optionsFor(STR, [mapping.id, mapping.response])}
          onChange={(v) => setMapping({ ...mapping, prompt: v })} />
        <Select label="Response (assistant reply)" value={mapping.response}
          options={optionsFor(STR, [mapping.id, mapping.prompt])}
          onChange={(v) => setMapping({ ...mapping, response: v })} />
      </div>
      <Status loading={cols.loading} error={cols.error} />
      <button className="btn primary" disabled={!ready || loading} onClick={runPreview}>
        {loading ? "Running..." : "Preview 20 rows"}
      </button>
      {error && <p className="error">{error}</p>}
      {preview && (
        <>
          <p className="muted">{preview.note}{preview.null_rows ? ` ${preview.null_rows} row(s) with a null prompt or response are skipped.` : ""}</p>
          <div className="scroll">
            <table>
              <thead><tr><th>id{preview.id_generated ? " (generated)" : ""}</th><th>prompt</th><th>response</th></tr></thead>
              <tbody>
                {preview.rows.map((r, i) => (
                  <tr key={i}><td>{r.id}</td><td>{r.prompt ?? <em>null</em>}</td><td>{r.response ?? <em>null</em>}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          <h3>JSONL that will be trained on</h3>
          <pre className="jsonl">{preview.jsonl.join("\n")}</pre>
        </>
      )}
    </section>
  );
}

// ---------------------------------------------------------------- Step 3: training settings

function SettingsStep({ settings, setSettings, defaultModel, estimate, estimateError, estimating, mapped }: {
  settings: TrainingSettings; setSettings: (s: TrainingSettings) => void; defaultModel: string;
  estimate: Estimate | null; estimateError: string | null; estimating: boolean; mapped: boolean;
}) {
  const num = (k: keyof TrainingSettings) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setSettings({ ...settings, [k]: e.target.value === "" ? "" : Number(e.target.value) } as TrainingSettings);
  return (
    <section className="panel">
      <h2>Training settings</h2>
      <ModelPicker value={settings.base_model} onChange={(id) => setSettings({ ...settings, base_model: id })} estimate={estimate} />
      <div className="grid">
        <label className="field"><span>Epochs</span><input type="number" min={1} value={settings.epochs} onChange={num("epochs")} /></label>
        <label className="field"><span>LoRA rank</span><input type="number" min={1} value={settings.lora_rank} onChange={num("lora_rank")} /></label>
        <label className="field"><span>Learning rate</span><input type="number" step="any" value={settings.learning_rate} onChange={num("learning_rate")} /></label>
        <label className="field"><span>Batch size</span><input type="number" min={1} value={settings.batch_size} onChange={num("batch_size")} /></label>
        <label className="field"><span>Max sequence length</span><input type="number" min={128} value={settings.max_seq_len} onChange={num("max_seq_len")} /></label>
      </div>
      {defaultModel && settings.base_model !== defaultModel && (
        <p className="muted small">Not the default model: the app trains it with the cookbook's own tokenizer and renderer
          for this model (README, "Choosing a base model").</p>
      )}
      <div className="card estimate">
        <strong>Estimate</strong> {estimating && <span className="muted small">updating...</span>}
        {!mapped && <p className="muted">Pick a table and map the prompt and response columns to see an estimate.</p>}
        {mapped && estimateError && <p className="error">{estimateError}</p>}
        {mapped && estimate && (
          <>
            <div className="stats">
              <div><span className="muted small">Rows</span><strong>{estimate.rows.toLocaleString()}</strong></div>
              <div><span className="muted small">Training tokens</span><strong>{estimate.training_tokens.toLocaleString()}</strong></div>
              <div><span className="muted small">Estimated cost</span><strong>{fmtUsd(estimate.usd)}</strong>
                <span className="muted small">{estimate.usd_per_m_tokens ? `$${estimate.usd_per_m_tokens} per 1M tokens` : "no list price in the app for this model"}</span></div>
              <div><span className="muted small">Estimated time</span><strong>{estimate.minutes ? `${estimate.minutes[0]}${estimate.minutes[1] !== estimate.minutes[0] ? `-${estimate.minutes[1]}` : ""} min` : "N/A"}</strong>
                <span className="muted small">{estimate.minutes ? "rough, from tested runs" : "not measured for this model"}</span></div>
              <div><span className="muted small">Longest row</span><strong>{estimate.max_tokens_per_row.toLocaleString()} tokens</strong></div>
            </div>
            {estimate.rows_over_max_seq_len_likely && (
              <p className="warn">Some rows are likely longer than the max sequence length ({settings.max_seq_len.toLocaleString()} tokens)
                and would be dropped. Raise it or shorten the rows.</p>
            )}
            <p className="muted small">{estimate.note}</p>
          </>
        )}
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- jobs started per run (per-viewer convenience)

const JOBS_STORAGE_NAME = "fwft.runJobs.v1";

function loadJobs(): Record<string, RunJobs> {
  try { return JSON.parse(localStorage.getItem(JOBS_STORAGE_NAME) ?? "{}") ?? {}; } catch { return {}; }
}

function saveJobs(j: Record<string, RunJobs>) {
  try { localStorage.setItem(JOBS_STORAGE_NAME, JSON.stringify(j)); } catch { /* private window: keep in memory only */ }
}

// ---------------------------------------------------------------- shell: sidebar, breadcrumb, pages

const NAV: { group: string; items: { label: string; href: string; icon: () => React.ReactNode; match: (r: Route) => boolean }[] }[] = [
  { group: "Create", items: [{ label: "New fine-tune", href: "#/new", icon: Icon.plus, match: (r) => r.page === "new" }] },
  { group: "Runs", items: [
    { label: "Training runs", href: "#/runs", icon: Icon.list, match: (r) => r.page === "runs" || r.page === "run" },
    { label: "Compare", href: "#/compare", icon: Icon.columns, match: (r) => r.page === "compare" },
  ] },
  { group: "Manage", items: [{ label: "Deployments", href: "#/deployments", icon: Icon.rocket, match: (r) => r.page === "deployments" }] },
];

function Breadcrumb({ route }: { route: Route }) {
  const parts: { label: string; href?: string }[] = [{ label: "Training", href: "#/runs" }];
  if (route.page === "new") parts.push({ label: "New fine-tune" });
  if (route.page === "runs") parts.push({ label: "Runs" });
  if (route.page === "run") parts.push({ label: "Runs", href: "#/runs" }, { label: route.id });
  if (route.page === "deployments") parts.push({ label: "Deployments" });
  if (route.page === "compare") parts.push({ label: "Compare" });
  const back = [...parts].reverse().find((p, i) => i > 0 && p.href);
  return (
    <nav className="crumbs" aria-label="Breadcrumb">
      {back ? <a className="crumb-back" href={back.href} aria-label="Back">{Icon.back()}</a> : <span className="crumb-back" />}
      {parts.map((p, i) => (
        <span key={i} className="crumb">
          {i > 0 && <span className="crumb-sep">/</span>}
          {p.href && i < parts.length - 1 ? <a href={p.href}>{p.label}</a> : <span className={i === parts.length - 1 ? "current" : ""}>{p.label}</span>}
        </span>
      ))}
    </nav>
  );
}

export default function App() {
  const route = useRoute();
  const [navOpen, setNavOpen] = useState(false);
  const [step, setStep] = useState(0);
  const [table, setTable] = useState("");
  const [mapping, setMapping] = useState<Mapping>({ id: "", prompt: "", response: "" });
  const [settings, setSettings] = useState<TrainingSettings | null>(null);
  const [preflightRun, setPreflightRun] = useState("");
  const [jobs, setJobsState] = useState<Record<string, RunJobs>>(loadJobs);
  const cfg = useLoad<AppConfig>(() => api.config(), []);
  const me = useLoad(() => api.me(), []);

  useEffect(() => { if (cfg.data && !settings) setSettings(cfg.data.training_defaults); }, [cfg.data, settings]);
  useEffect(() => { setMapping({ id: "", prompt: "", response: "" }); }, [table]);
  useEffect(() => { setNavOpen(false); }, [route]);

  const setRunJobs = useCallback((runTag: string, j: RunJobs) => {
    setJobsState((all) => { const next = { ...all, [runTag]: j }; saveJobs(next); return next; });
  }, []);

  const mappingBody: MappingBody | null = useMemo(() => {
    if (!table || !mapping.prompt || !mapping.response || mapping.prompt === mapping.response || !settings?.base_model) return null;
    return { table, id_col: mapping.id, prompt_col: mapping.prompt, response_col: mapping.response, base_model: settings.base_model };
  }, [table, mapping, settings?.base_model]);
  // A preflight checks one table, mapping and model: forget it when any of them changes, so its result (and the
  // copy / no-copy note) never shows for a different table.
  const mappingKey = mappingBody ? JSON.stringify(mappingBody) : "";
  useEffect(() => { setPreflightRun(""); }, [mappingKey]);
  const trainBody: TrainBody | null = useMemo(() => {
    if (!mappingBody || !settings) return null;
    const { epochs, lora_rank, learning_rate, batch_size, max_seq_len } = settings;
    const nums = { epochs, lora_rank, learning_rate, batch_size, max_seq_len };
    if (Object.values(nums).some((v) => typeof v !== "number" || Number.isNaN(v))) return null;
    return { ...mappingBody, ...nums };
  }, [mappingBody, settings]);

  // Estimate: debounced, free (one warehouse query as the user).
  const [estimate, setEstimate] = useState<Estimate | null>(null);
  const [estimateError, setEstimateError] = useState<string | null>(null);
  const [estimating, setEstimating] = useState(false);
  const trainKey = trainBody ? JSON.stringify(trainBody) : "";
  useEffect(() => {
    setEstimateError(null);
    if (!trainBody) { setEstimate(null); return; }
    let live = true;
    const t = setTimeout(() => {
      setEstimating(true);
      api.estimate(trainBody).then((e) => live && setEstimate(e))
        .catch((e: Error) => { if (live) { setEstimate(null); setEstimateError(e.message); } })
        .finally(() => live && setEstimating(false));
    }, 700);
    return () => { live = false; clearTimeout(t); setEstimating(false); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [trainKey]);

  const onTrainStarted = (runId: string) => {
    // The preflight run from the wizard belongs to this training run's progress.
    setRunJobs(runId, preflightRun ? { preflight: preflightRun } : {});
    go(`/runs/${runId}`);
  };

  const who = me.data ? me.data.display_name || me.data.user_name : me.error ? "not signed in" : "";

  return (
    <div className="app">
      <aside className={`sidebar${navOpen ? " open" : ""}`}>
        <div className="sidebar-top">
          <a href="#/runs" className="logo" aria-label="Fireworks fine-tuning home">
            <img src="/brand/Fireworks_Logo_Lockup_Core_Ember_RGB.svg" alt="Fireworks" />
          </a>
          <button className="icon-btn nav-toggle" aria-label={navOpen ? "Close menu" : "Open menu"} aria-expanded={navOpen}
            onClick={() => setNavOpen((o) => !o)}>{navOpen ? Icon.x(18) : Icon.menu()}</button>
        </div>
        <div className="sidebar-brand eyebrow">Fine-tuning on Databricks</div>
        <div className="workspace-chip" title="Fine-tuning schema">
          <span className="chip-label">Unity Catalog</span>
          <span className="mono">{cfg.data?.ft_schema || "schema not set"}</span>
        </div>
        <nav className="nav">
          {NAV.map((g) => (
            <div key={g.group} className="nav-group">
              <div className="nav-header">{g.group}</div>
              {g.items.map((it) => (
                <a key={it.href} href={it.href} className={`nav-item${it.match(route) ? " active" : ""}`}>
                  {it.icon()}<span>{it.label}</span>
                </a>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <SidebarHelp />
          {who && <div className="who">{who}</div>}
          <div className="muted small">v{cfg.data?.version ?? ""}</div>
        </div>
      </aside>

      <div className="content">
        <header className="topbar"><Breadcrumb route={route} /></header>
        <main className="page">
          <SetupCard cfg={cfg.data} />

          {route.page === "new" && (
            <>
              <div className="page-head">
                <div>
                  <h1>New fine-tune</h1>
                  <p className="muted">Pick a Unity Catalog table you can read, train a model you own on Fireworks, and serve it
                    through Unity Gateway.</p>
                </div>
              </div>
              <nav className="tabs" aria-label="Steps">
                {STEPS.map((s, i) => (
                  <button key={s} className={`tab${i === step ? " active" : ""}${i < step ? " done" : ""}`} onClick={() => setStep(i)}>
                    <span className="num">{i < step ? Icon.check(12) : i + 1}</span>{s}
                  </button>
                ))}
              </nav>
              {step === 0 && <DataStep table={table} setTable={setTable} />}
              {step === 1 && <ColumnsStep table={table} mapping={mapping} setMapping={setMapping} />}
              {step === 2 && settings && <SettingsStep settings={settings} setSettings={setSettings}
                defaultModel={cfg.data?.training_defaults.base_model ?? ""} estimate={estimate} estimateError={estimateError}
                estimating={estimating} mapped={!!mappingBody} />}
              {step === 3 && <TrainStep mappingBody={mappingBody} trainBody={trainBody} estimate={estimate}
                estimateError={estimateError} preflightRun={preflightRun} setPreflightRun={setPreflightRun}
                onStarted={onTrainStarted} />}
              <div className="wizard-foot">
                <button className="btn outline" disabled={step === 0} onClick={() => setStep(step - 1)}>Back</button>
                {step < STEPS.length - 1 && <button className="btn primary" onClick={() => setStep(step + 1)}>Next</button>}
              </div>
            </>
          )}
          {route.page === "runs" && <RunsPage />}
          {route.page === "run" && (
            <RunDetailPage key={route.id} runTag={route.id} cfg={cfg.data}
              jobs={jobs[route.id] ?? {}} setJobs={(j) => setRunJobs(route.id, j)} />
          )}
          {route.page === "deployments" && <DeploymentsPage cfg={cfg.data} />}
          {route.page === "compare" && <ComparePage initial={route.runs} />}
        </main>
      </div>
    </div>
  );
}
