// Model picker (wizard step 3), serve-path pills, and the Compare page.
// Prices and serve paths come from the backend catalog; availability from the Fireworks models API lookup.
import { useEffect, useMemo, useState } from "react";
import { api, CompareRun, Curve, Estimate, ModelInfo, ModelsReply, Registered, RunSummary, ServeOutcome, ServePath, TERMINAL, Training } from "./api";
import { Ext, FireworksErrorHelp, RequestAccess } from "./help";
import { Card, errMsg, fmtDateTime, fmtUsd, IdPill, JobPill, StatusPill, tail, Tone } from "./ui";

// ---------------------------------------------------------------- data

/** GET /api/models; polls while the free lookup job runs. */
export function useModels() {
  const [data, setData] = useState<ModelsReply | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = () => {
      api.models().then((d) => {
        if (!live) return;
        setData(d); setError(null);
        if (d.lookup.running_run_id) timer = setTimeout(load, 15_000);
      }).catch((e) => live && setError(errMsg(e)));
    };
    load();
    return () => { live = false; if (timer) clearTimeout(timer); };
  }, [tick]);
  const lookup = () => api.lookupModels().then(() => setTick((t) => t + 1)).catch((e) => setError(errMsg(e)));
  return { data, error, lookup };
}

export const fmtContext = (n: number | null | undefined) =>
  n ? (n >= 1024 ? `${Math.round(n / 1024).toLocaleString()}K` : n.toLocaleString()) : "N/A";

export const fmtMinutes = (m: [number, number] | null | undefined) =>
  !m ? "not measured" : m[0] === m[1] ? `about ${m[0]} min` : `${m[0]} to ${m[1]} min`;

const fmtLoss = (v: number) => (v !== 0 && Math.abs(v) < 0.001 ? v.toExponential(2) : v.toFixed(4));

const fmtSeconds = (s: number | null | undefined) =>
  s == null ? null : s < 120 ? `${s} s` : s < 3600 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;

// ---------------------------------------------------------------- serve path

const PATH: Record<ServePath, [Tone, string]> = {
  live_merge: ["ok", "Live merge"],
  addon: ["ok", "Addon"],
  serverless_lora: ["warn", "Serverless LoRA"],
  none: ["bad", "No serve path"],
  untested: ["neutral", "Serve untested"],
};

export function ServePathPill({ path, needsAccess }: { path: ServePath; needsAccess?: boolean }) {
  const [tone, label] = PATH[path] ?? PATH.untested;
  return <StatusPill tone={tone}>{label}{needsAccess ? ", needs access" : ""}</StatusPill>;
}

/** Why Deploy is off for this model, in plain words, or null when it may deploy. */
export function deployBlock(m: ModelInfo | undefined): string | null {
  if (!m) return null;
  if (m.serve_path === "none") return `${m.name} can't be deployed yet. ${m.serve_note}`;
  if (m.serve_path === "serverless_lora") return `${m.name} serves as a serverless LoRA, not a deployment. ${m.serve_note}`;
  return null;
}

const OUTCOME: Record<ServeOutcome["outcome"], [Tone, string]> = {
  served: ["ok", "Served"], failed: ["bad", "Failed"], no_shape: ["bad", "No shape"], planned: ["neutral", "Planned only"],
  not_served: ["neutral", "Not served"],
};

export function OutcomePill({ o }: { o: ServeOutcome }) {
  const [tone, label] = OUTCOME[o.outcome] ?? OUTCOME.not_served;
  return <StatusPill tone={tone}>{label}</StatusPill>;
}

// ---------------------------------------------------------------- picker

export function ModelPicker({ value, onChange, estimate }: {
  value: string; onChange: (id: string) => void; estimate: Estimate | null;
}) {
  const { data, error, lookup } = useModels();
  const running = data?.lookup.running_run_id;
  return (
    <div className="picker">
      <div className="picker-head">
        <div>
          <span className="field-label">Base model</span>
          <p className="muted small">
            {running ? "Looking the models up in the Fireworks models API (free, a minute or two)..."
              : data?.lookup.checked_at ? `Checked against the Fireworks models API ${fmtDateTime(Date.parse(`${data.lookup.checked_at.replace(" ", "T").slice(0, 19)}Z`))}.`
                : "Not looked up yet."}
            {" "}Prices: serverless training list prices per 1M train tokens (docs, 2026-12-01).
          </p>
        </div>
        <button className="btn outline sm" disabled={!!running} onClick={lookup}>{running ? "Looking up..." : "Look up again"}</button>
      </div>
      {error && <p className="error small">{error}</p>}
      {!running && data?.lookup.last_failed && (
        <div className="warn small">
          The last model lookup failed{data.lookup.last_failed.error ? `: ${data.lookup.last_failed.error}` : "."} Fix that, then
          click Look up again.{" "}
          <Ext href={data.lookup.last_failed.url}>Open job run</Ext>
          <FireworksErrorHelp text={data.lookup.last_failed.error} />
        </div>
      )}
      <div className="model-grid" role="radiogroup" aria-label="Base model">
        {(data?.models ?? []).map((m) => {
          const est = estimate?.per_model?.[m.short];
          const selected = m.id === value;
          const pick = () => { if (m.available) onChange(m.id); };
          // A div, not a button, so the "Request access" link inside is valid and clickable on a disabled card.
          return (
            <div key={m.id} role="radio" aria-checked={selected} aria-disabled={!m.available} tabIndex={m.available ? 0 : -1}
              className={`model-card${selected ? " selected" : ""}`} onClick={pick}
              onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } }}>
              <div className="model-card-head">
                <strong>{m.name}</strong>
                {m.default && <span className="status">Default</span>}
              </div>
              <div className="mono muted small model-id">{tail(m.id)}</div>
              <dl className="model-stats">
                <div><dt>Model context</dt><dd>{fmtContext(m.context_length)}</dd></div>
                <div><dt>Per 1M tokens</dt><dd>${m.usd_per_m.toLocaleString(undefined, { maximumFractionDigits: 3 })}</dd></div>
                <div><dt>Est. cost</dt><dd>{est ? fmtUsd(est.usd) : "N/A"}</dd></div>
                <div><dt>Est. time</dt><dd title={est?.minutes_note}>{est ? fmtMinutes(est.minutes) : "N/A"}</dd></div>
              </dl>
              <div className="model-serve">
                <ServePathPill path={m.serve_path} needsAccess={m.needs_access} />
                {m.serve_usd_30min != null && <span className="muted small">{fmtUsd(m.serve_usd_30min)} per GPU per 30 min while up</span>}
              </div>
              <p className="small model-note">{m.serve_note}</p>
              {!m.available && <p className="small error">Unavailable: {m.unavailable_reason}</p>}
              {(m.needs_access || (!m.available && /\(404\)|HTTP 403/.test(m.unavailable_reason)))
                && <RequestAccess />}
            </div>
          );
        })}
        {!data && !error && <p className="muted">Loading models...</p>}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- compare page

export function ComparePage({ initial }: { initial: string[] }) {
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [picked, setPicked] = useState<string[]>(initial);
  const [rows, setRows] = useState<CompareRun[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const models = useModels();
  const names = useMemo(() => Object.fromEntries((models.data?.models ?? []).map((m) => [m.id, m.name])), [models.data]);

  useEffect(() => { api.runs(25).then((r) => setRuns(r.runs)).catch((e) => setError(errMsg(e))); }, []);
  const key = picked.join(",");
  useEffect(() => {
    if (window.location.hash !== `#/compare${key ? `/${key}` : ""}`) window.history.replaceState(null, "", `#/compare${key ? `/${key}` : ""}`);
    if (!picked.length) { setRows(null); return; }
    let live = true;
    setLoading(true); setError(null);
    api.compare(picked).then((r) => live && setRows(r.runs)).catch((e) => live && setError(errMsg(e)))
      .finally(() => live && setLoading(false));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const toggle = (id: string) => setPicked((p) => p.includes(id) ? p.filter((x) => x !== id) : p.length >= 4 ? p : [...p, id]);
  const prompts = useMemo(() => [...new Set((rows ?? []).flatMap((r) => Object.keys(r.answers)))], [rows]);

  const metric = (label: string, cell: (r: CompareRun) => React.ReactNode) => (
    <tr key={label}><th scope="row">{label}</th>{rows!.map((r) => <td key={r.run_id}>{cell(r) ?? <span className="muted">N/A</span>}</td>)}</tr>
  );

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Compare runs</h1>
          <p className="muted">Pick 2 to 4 training runs. Everything here comes from <code>ft_runs</code> and the job runs; nothing is started.</p>
        </div>
      </div>
      {error && <p className="error">{error}</p>}

      <Card title="Runs" right={<span className="muted small">{picked.length} of 4 picked</span>}>
        <div className="tablecard flat">
          <table className="datatable">
            <thead><tr><th aria-label="Pick" /><th>Run</th><th>Base model</th><th>Status</th><th>Started</th></tr></thead>
            <tbody>
              {runs?.map((r) => {
                const id = String(r.run_id);
                const on = picked.includes(id);
                const full = !on && picked.length >= 4;
                return (
                  <tr key={id} className={full ? "" : "clickable"} onClick={() => !full && toggle(id)}>
                    <td><input type="checkbox" checked={on} disabled={full} onChange={() => toggle(id)} onClick={(e) => e.stopPropagation()}
                      aria-label={`Compare run ${id}`} /></td>
                    <td className="mono small">{id}</td>
                    <td className="small">{names[r.params.base_model ?? ""] ?? tail(r.params.base_model)}</td>
                    <td><JobPill state={r.state} result={r.result} /></td>
                    <td className="small nowrap">{fmtDateTime(r.start_time)}</td>
                  </tr>
                );
              })}
              {!runs && !error && <tr><td colSpan={5} className="muted">Loading...</td></tr>}
              {runs && !runs.length && <tr><td colSpan={5} className="muted">No training runs yet.</td></tr>}
            </tbody>
          </table>
        </div>
        {picked.length === 1 && <p className="muted small">Pick another run to compare side by side.</p>}
      </Card>

      {loading && <p className="muted">Loading...</p>}
      {rows && rows.length > 0 && (
        <>
          <div className="tablecard compare">
            <table>
              <thead>
                <tr><th />{rows.map((r) => (
                  <th key={r.run_id}>
                    <a className="runname" href={`#/runs/${r.run_id}`}>{r.model_name ?? tail(r.base_model)}</a>
                    <div><IdPill value={r.run_id} /></div>
                  </th>))}</tr>
              </thead>
              <tbody>
                {metric("Status", (r) => <JobPill state={r.state} result={r.result} />)}
                {metric("Base model", (r) => r.base_model ? <IdPill value={r.base_model} display={tail(r.base_model)} /> : null)}
                {metric("Output model", (r) => r.output_model ? <IdPill value={r.output_model} display={tail(r.output_model)} /> : null)}
                {metric("Dataset", (r) => r.source ? <IdPill value={r.source} display={tail(r.source.split(".").pop())} /> : null)}
                {metric("Rows", (r) => r.rows != null ? Number(r.rows).toLocaleString() : null)}
                {metric("Epochs", (r) => r.epochs)}
                {metric("Train time", (r) => fmtSeconds(r.train_seconds))}
                {metric("Estimated cost", (r) => r.estimate ? <>{fmtUsd(r.estimate.usd)} <span className="muted small">{r.estimate.training_tokens.toLocaleString()} tokens</span></> : null)}
                {metric("Measured cost", (r) => r.measured ? <>{fmtUsd(r.measured.usd)} <span className="muted small">{r.measured.training_tokens.toLocaleString()} tokens</span></>
                  : <span className="muted small">not recorded (runs before this version)</span>)}
                {metric("Final train loss", (r) => r.final_loss != null ? <><span className="mono">{fmtLoss(r.final_loss)}</span>
                  {r.first_loss != null && <span className="muted small"> from {fmtLoss(r.first_loss)}</span>}
                  {r.loss_source === "job log" && <div className="muted small">read from the job log</div>}</> : null)}
                {metric("Final eval loss", (r) => r.final_eval_loss != null ? <span className="mono">{fmtLoss(r.final_eval_loss)}</span>
                  : <span className="muted small">no eval set (runs before eval tracking)</span>)}
                {metric("Loss curve", (r) => <LossChart curve={r.curve} height={110} />)}
                {metric("Best checkpoint (promoted)", (r) => r.promoted_checkpoint ? <><span className="mono small">step {r.promoted_checkpoint.step}</span>
                  {r.promoted_checkpoint.pick_reason && <div className="muted small">{r.promoted_checkpoint.pick_reason}</div>}</> : null)}
                {metric("MLflow and UC model", (r) => <RegistryLinks r={r.registered} />)}
                {metric("Serve path", (r) => <><ServePathPill path={r.serve_path} /><div className="muted small">{r.serve_note}</div></>)}
                {metric("Serve outcome", (r) => <><OutcomePill o={r.serve} />
                  {r.serve.error && <div className="error small">{r.serve.error}</div>}
                  {r.serve.outcome === "served" || r.serve.outcome === "failed"
                    ? <div className="muted small">{r.serve.kept ? "kept up" : r.serve.deleted ? "deployment deleted" : "deletion not recorded"}</div> : null}</>)}
                {metric("Time to ready", (r) => fmtSeconds(r.serve.ready_seconds))}
              </tbody>
            </table>
          </div>

          <h2>Smoke test answers</h2>
          {prompts.length ? (
            <div className="tablecard compare">
              <table>
                <thead><tr><th>Prompt</th>{rows.map((r) => <th key={r.run_id}>{r.model_name ?? tail(r.base_model)}</th>)}</tr></thead>
                <tbody>
                  {prompts.map((p) => (
                    <tr key={p}><th scope="row" className="prompt">{p}</th>
                      {rows.map((r) => <td key={r.run_id} className="answer">{r.answers[p] ?? <span className="muted">not asked</span>}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <p className="muted">None of these runs has smoke test answers yet (Deploy + smoke test records them).</p>}
          <p className="muted small">Smoke tests ask three rows the model was trained on: a check that it answers, not an evaluation.</p>
        </>
      )}
      {!picked.length && <p className="muted">Pick runs above.</p>}
      {rows && rows.some((r) => !TERMINAL.has(r.state ?? "")) && <p className="muted small">Some runs are still going; reopen the page for fresh numbers.</p>}
    </>
  );
}

// ---------------------------------------------------------------- loss curve, checkpoints, registry links

// Two series, validated with the dataviz palette checker (light surface): train solid, eval dashed + markers.
const SERIES: { key: string; label: string; color: string; dash?: string }[] = [
  { key: "train/loss", label: "Train loss", color: "#8B2B6E" },
  { key: "eval/loss", label: "Eval loss", color: "#C47A12", dash: "5 4" },
];

export function LossChart({ curve, height = 140 }: { curve: Curve; height?: number }) {
  const series = SERIES.filter((s) => (curve[s.key] ?? []).length);
  const [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null);
  if (!series.length) return <p className="muted small">No loss curve recorded for this run.</p>;
  const pts = series.flatMap((s) => curve[s.key]);
  const W = 360, H = height, L = 40, R = 8, T = 8, B = 22;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1), y1 = Math.max(...ys), y0 = Math.min(0, ...ys);
  const sx = (x: number) => L + ((x - x0) / (x1 - x0)) * (W - L - R);
  const sy = (y: number) => T + (1 - (y - y0) / (y1 - y0 || 1)) * (H - T - B);
  const fmt = (v: number) => (v !== 0 && Math.abs(v) < 0.001 ? v.toExponential(1) : v.toFixed(v < 10 ? 3 : 1));
  return (
    <div className="losschart">
      <div className="legend">
        {series.map((s) => (
          <span key={s.key} className="legend-item">
            <svg width="18" height="8" aria-hidden="true"><line x1="0" y1="4" x2="18" y2="4" stroke={s.color} strokeWidth="2" strokeDasharray={s.dash} /></svg>
            {s.label}
          </span>
        ))}
      </div>
      <div className="chartwrap">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Loss by step: ${series.map((s) => s.label).join(", ")}`}
          onMouseLeave={() => setHover(null)}>
          {[y0, (y0 + y1) / 2, y1].map((v) => (
            <g key={v}>
              <line x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} className="grid" />
              <text x={L - 4} y={sy(v) + 3} textAnchor="end" className="tick">{fmt(v)}</text>
            </g>
          ))}
          <text x={L} y={H - 6} className="tick">step {x0}</text>
          <text x={W - R} y={H - 6} textAnchor="end" className="tick">step {x1}</text>
          {series.map((s) => (
            <g key={s.key}>
              <polyline fill="none" stroke={s.color} strokeWidth="2" strokeDasharray={s.dash} strokeLinejoin="round"
                points={curve[s.key].map(([x, y]) => `${sx(x)},${sy(y)}`).join(" ")} />
              {curve[s.key].length <= 12 && curve[s.key].map(([x, y]) => (
                <circle key={x} cx={sx(x)} cy={sy(y)} r="3" fill={s.color} stroke="var(--card)" strokeWidth="2" />
              ))}
              {curve[s.key].map(([x, y]) => (
                <circle key={`h${x}`} cx={sx(x)} cy={sy(y)} r="8" fill="transparent"
                  onMouseEnter={() => setHover({ x: sx(x), y: sy(y), text: `${s.label}, step ${x}: ${fmt(y)}` })} />
              ))}
            </g>
          ))}
          {hover && <circle cx={hover.x} cy={hover.y} r="4" fill="none" stroke="var(--text)" strokeWidth="1.5" />}
        </svg>
        {hover && <div className="charttip" style={{ left: `${(hover.x / W) * 100}%`, top: `${(hover.y / H) * 100}%` }}>{hover.text}</div>}
      </div>
    </div>
  );
}

export function RegistryLinks({ r }: { r: Registered | null | undefined }) {
  if (!r) return <span className="muted small">not registered yet</span>;
  return (
    <span className="inline wrap">
      <a className="link-quiet small" href={r.mlflow_run_url} target="_blank" rel="noreferrer">MLflow run</a>
      <a className="link-quiet small" href={r.model_url} target="_blank" rel="noreferrer">{tail(r.uc_model.replace(/\./g, "/"))} v{r.version}</a>
      {r.alias && <span className="status">{r.alias}</span>}
      {!r.alias && r.champion_version && <span className="muted small">champion is now v{r.champion_version}</span>}
    </span>
  );
}

export function TrainingCard({ runTag }: { runTag: string }) {
  const [t, setT] = useState<Training | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    api.training(runTag).then((d) => live && setT(d)).catch((e) => live && setError(errMsg(e)));
    return () => { live = false; };
  }, [runTag]);
  if (error) return <Card title="Training"><p className="error small">{error}</p></Card>;
  if (!t) return <Card title="Training"><p className="muted small">Loading...</p></Card>;
  const promoted = t.checkpoints.find((c) => c.promoted);
  return (
    <Card title="Training" right={<RegistryLinks r={t.registered} />}>
      <LossChart curve={t.curve} />
      {t.checkpoints.length > 0 && (
        <div className="tablecard flat">
          <table className="datatable">
            <thead><tr><th>Checkpoint</th><th>Step</th><th>Epoch</th><th>Train loss</th><th>Checkpoint eval</th><th>Eval loss</th><th /></tr></thead>
            <tbody>
              {t.checkpoints.map((c) => (
                <tr key={c.checkpoint}>
                  <td><IdPill value={c.checkpoint} display={c.checkpoint.replace(/^run-[0-9a-f]{8}[0-9a-f]*-/, "")} /></td>
                  <td className="mono small">{c.step ?? ""}</td>
                  <td className="mono small">{c.epoch ?? ""}</td>
                  <td className="mono small">{c.train_loss != null ? fmtLoss(c.train_loss) : "N/A"}</td>
                  <td className="mono small">{c.checkpoint_eval_loss != null ? fmtLoss(c.checkpoint_eval_loss) : <span className="muted">unscored</span>}</td>
                  <td className="mono small">{c.eval_loss != null ? fmtLoss(c.eval_loss) : <span className="muted">N/A</span>}</td>
                  <td>{c.promoted && <StatusPill tone="ok">Promoted</StatusPill>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {promoted?.pick_reason && <p className="muted small">Picked: {promoted.pick_reason}.</p>}
      {!t.checkpoints.length && <p className="muted small">No checkpoints recorded for this run (runs before checkpoint tracking: backfill with the register job).</p>}
    </Card>
  );
}
