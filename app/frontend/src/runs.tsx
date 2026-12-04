// Runs: preflight + train (wizard step 4), the runs list, the run detail page, deployments, chat.
// Every call that spends money sits behind a Confirm box. Nothing here renders a secret (the API returns none).
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api, ApiError, AppConfig, ChatMessage, Estimate, Gateway, MappingBody, RunDetail, RunSummary, StepRow, TERMINAL,
  TrainBody,
} from "./api";
import {
  Card, errMsg, fmtDate, fmtDateTime, fmtDuration, fmtTime, fmtUsd, go, Icon, IdPill, JobPill, jobTone, KV,
  Menu, MenuItem, parseAt, StatusPill, tail, Tone, useCopy,
} from "./ui";
import { deployBlock, OutcomePill, ServePathPill, TrainingCard, useModels } from "./models";
import { EndpointCard, EndpointFlow, serveSummary } from "./endpoint";
import { GovernanceTab } from "./governance";
import { linksFor } from "./links";
import { AskFireworks, FireworksErrorHelp, RequestAccess, SalesLine } from "./help";

export { fmtUsd };

const GPU_COST = "GPU billed per GPU hour while a replica runs ($8 to $20 list by GPU type, see fireworks.ai/pricing); scales to zero after 10 idle minutes.";

/** List USD per GPU hour for a shape's acceleratorType (e.g. NVIDIA_B300_288GB); the backend's fallback when unknown. */
export function gpuHourUsd(gpu: string | undefined, prices?: Record<string, number>, fallback = 8): number {
  const t = String(gpu ?? "").toUpperCase();
  const hit = Object.entries(prices ?? {}).sort((a, b) => b[0].length - a[0].length).find(([name]) => t.includes(name));
  return hit ? hit[1] : fallback;
}

/** Job runs started from this browser for one training run (the serve/teardown/preflight jobs' own run ids). */
export type RunJobs = { preflight?: string; serve?: string; teardown?: string; leftovers?: string; gateway?: string };

// ---------------------------------------------------------------- polling

/** Polls GET /api/runs/{id} until the run is terminal or the component unmounts. refresh() re-reads without a blank. */
export function useRunPoll(runId: string | undefined, intervalMs: number) {
  const [data, setData] = useState<RunDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const lastId = useRef<string | undefined>(undefined);
  useEffect(() => {
    if (lastId.current !== runId) { setData(null); setError(null); lastId.current = runId; }
    if (!runId) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = () => {
      api.run(runId).then((d) => {
        if (!live) return;
        setData(d); setError(null);
        if (!d.state || !TERMINAL.has(d.state)) timer = setTimeout(load, intervalMs);
      }).catch((e) => {
        if (!live) return;
        setError(errMsg(e));
        // Transient errors (warehouse waking up, proxy hiccup) keep polling; a 4xx means the id is wrong.
        if (!(e instanceof ApiError && e.status >= 400 && e.status < 500)) timer = setTimeout(load, intervalMs);
      });
    };
    load();
    return () => { live = false; if (timer) clearTimeout(timer); };
  }, [runId, intervalMs, tick]);
  const refresh = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, refresh };
}

const isLive = (r: RunDetail | null | undefined) => !!r && !TERMINAL.has(r.state ?? "");

// ---------------------------------------------------------------- shared bits

/** A yes/no box. `spend` marks a confirm that bills (train, deploy): it adds the line for credits or a quote. */
export function Confirm({ title, children, confirmLabel, onConfirm, onCancel, busy, spend }: {
  title: string; children: React.ReactNode; confirmLabel: string;
  onConfirm: () => void; onCancel: () => void; busy?: boolean; spend?: boolean;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onCancel(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onCancel]);
  return (
    <div className="overlay" role="dialog" aria-modal="true" aria-label={title}>
      <div className="modal">
        <h3>{title}</h3>
        <div className="modal-body">{children}{spend && <SalesLine />}</div>
        <div className="actions">
          <button className="btn" onClick={onCancel} disabled={busy}>Cancel</button>
          <button className="btn primary" onClick={onConfirm} disabled={busy}>{busy ? "Starting..." : confirmLabel}</button>
        </div>
      </div>
    </div>
  );
}

/** The run's Databricks state in words, with the running task. Serverless startup is the slow, silent part. */
function activityOf(run: RunDetail): string | null {
  if (!isLive(run)) return null;
  if (run.state === "QUEUED") return "Queued: waiting for another run of this job to finish";
  if (run.state === "TERMINATING") return "Finishing";
  const running = run.tasks.find((t) => t.state === "RUNNING" && !t.condition);
  const pending = run.tasks.find((t) => (t.state === "PENDING" || t.state === "QUEUED") && !t.condition);
  if (run.state === "PENDING" || (!running && pending) || !run.tasks.length) {
    const mins = pending?.start_time ? Math.floor((Date.now() - pending.start_time) / 60000) : 0;
    return `Starting serverless compute${pending ? ` for ${pending.task}` : ""}${mins >= 1 ? ` (waiting ${mins} min; Databricks says "${pending?.state_message || "pending"}")` : ""}`;
  }
  if (!running) return "Running";
  const heard = (run.progress ?? []).some((p) => p.task === running.task);
  return heard ? `Running ${running.task}` : `Running ${running.task}: starting up and installing packages`;
}

const fmtClock = (at: string) => {
  const ms = parseAt(at);
  return ms ? new Date(ms).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit", second: "2-digit" }) : at;
};

/** Live lines from ft_progress (newest first), a step bar for training, and why the first minutes are quiet. */
function LiveProgress({ run }: { run: RunDetail }) {
  const live = isLive(run);
  const rows = run.progress ?? [];
  const activity = activityOf(run);
  const latest = rows[0];
  const bar = live && latest && latest.pct != null && ["training", "checkpoint", "session"].includes(latest.phase) ? latest.pct : null;
  if (!live && !rows.length) return null;
  return (
    <div className="live">
      {activity && <p className="live-state small"><span className="live-dot" aria-hidden="true" />{activity}</p>}
      {bar != null && (
        <div className="live-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(bar)}
          aria-label="Training steps">
          <span style={{ width: `${Math.max(2, Math.min(100, bar))}%` }} />
        </div>
      )}
      {live && !rows.length && (
        <p className="muted small">Nothing to show yet: serverless compute takes about 1 to 3 minutes to start and
          install packages before the job writes its first progress line.</p>
      )}
      {rows.length > 0 && (
        <ul className="live-lines small">
          {rows.map((p, i) => (
            <li key={`${p.at}-${i}`} className={i === 0 && live ? "latest" : ""}>
              <span className="muted mono">{fmtClock(p.at)}</span>
              {p.task && <code>{p.task}</code>}
              <span>{p.message || p.phase}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** One job run. Live: its progress lines and tasks. Finished: tasks and errors, with the raw log behind "Show log"
 *  (open by default only where the log is the result, like the wizard's preflight). */
function JobRunCard({ run, label, openLog, children }: {
  run: RunDetail; label: string; openLog?: boolean; children?: React.ReactNode;
}) {
  const live = isLive(run);
  const hasLog = (run.progress?.length ?? 0) > 0 || run.tasks.some((t) => t.log_tail);
  return (
    <div className="jobrun">
      <div className="jobrun-head">
        <span className="jobrun-label">{label}</span>
        <IdPill value={String(run.run_id)} />
        <JobPill state={run.state} result={run.result} />
        {run.end_time ? <span className="muted small">{fmtDateTime(run.end_time)}</span> : null}
        <a className="link-quiet" href={run.url} target="_blank" rel="noreferrer">Open job run {Icon.external()}</a>
      </div>
      {run.skipped ? <p className="muted small">{run.skipped.message}</p> : live ? (
        <><LiveProgress run={run} /><Tasks run={run} />{children}</>
      ) : (
        <>
          <Tasks run={run} />
          {children}
          {hasLog && (
            <details className="small jobrun-log" open={openLog}>
              <summary>Show log</summary>
              <LiveProgress run={run} />
              <TaskLogs run={run} />
            </details>
          )}
        </>
      )}
    </div>
  );
}

function TaskLogs({ run }: { run: RunDetail }) {
  return (
    <>
      {run.tasks.filter((t) => t.log_tail).map((t) => (
        <div key={`log-${t.task}`} className="tasklog">
          <strong className="small">{t.task}</strong>
          <pre className="log">{t.log_tail!.trim()}</pre>
        </div>
      ))}
    </>
  );
}

function Tasks({ run }: { run: RunDetail }) {
  if (!run.tasks.length) return <p className="muted small">Waiting for the job to start tasks...</p>;
  return (
    <>
      <ul className="tasks">
        {run.tasks.filter((t) => !t.condition).map((t) => (
          <li key={`${t.task}-${t.attempt}`}>
            <JobPill state={t.state} result={t.result} /> <code>{t.task}</code>
            {t.state === "BLOCKED" && t.depends_on?.some((d) => !/^should_/.test(d))
              ? <span className="muted small"> after {t.depends_on.filter((d) => !/^should_/.test(d)).join(", ")}</span> : null}
            {t.attempt ? <span className="muted small"> attempt {t.attempt + 1}</span> : null}
            {t.start_time ? <span className="muted small"> {fmtDateTime(t.start_time)}</span> : null}
          </li>
        ))}
      </ul>
      {run.tasks.filter((t) => t.error).map((t) => (
        <div key={`err-${t.task}`} className="tasklog">
          <strong className="small">{t.task}</strong>
          <pre className="log error">{t.error}</pre>
          <FireworksErrorHelp text={t.error} />
        </div>
      ))}
    </>
  );
}

function lastStep(steps: StepRow[] | undefined, name: string) {
  return [...(steps ?? [])].reverse().find((s) => s.step === name);
}

function detailsOf(row: StepRow | undefined): Record<string, any> {
  return row && typeof row.details === "object" && row.details ? row.details : {};
}

// ---------------------------------------------------------------- wizard step 4: preflight and train

export function TrainStep({ mappingBody, trainBody, estimate, estimateError, preflightRun, setPreflightRun, onStarted }: {
  mappingBody: MappingBody | null; trainBody: TrainBody | null; estimate: Estimate | null; estimateError: string | null;
  preflightRun: string; setPreflightRun: (t: string) => void; onStarted: (runId: string) => void;
}) {
  const pre = useRunPoll(preflightRun, 5_000);
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState<"" | "preflight" | "train">("");
  const [error, setError] = useState<string | null>(null);
  const [trainBusy, setTrainBusy] = useState(false);  // 409: a training run is already going
  const [preNote, setPreNote] = useState<string | null>(null);
  // Off by default (the job's drop_snapshot default is false), and off again for a different table or mapping.
  const [dropSnapshot, setDropSnapshot] = useState(false);
  const mappingKey = mappingBody ? JSON.stringify(mappingBody) : "";
  useEffect(() => { setDropSnapshot(false); setPreNote(null); }, [mappingKey]);

  const startPreflight = () => {
    if (!mappingBody) return;
    setBusy("preflight"); setError(null); setPreNote(null);
    api.preflight(mappingBody).then((r) => { setPreflightRun(String(r.run_id)); if (r.attached) setPreNote(r.message ?? null); })
      .catch((e) => setError(errMsg(e))).finally(() => setBusy(""));
  };
  // Databricks skipped the run (another preflight held the concurrency limit): show the one that's going instead.
  const skipped = pre.data?.skipped;
  useEffect(() => {
    if (!skipped) return;
    setPreNote(skipped.message);
    if (skipped.same_params && skipped.active_run_id) setPreflightRun(String(skipped.active_run_id));
  }, [skipped?.active_run_id, skipped?.message]);  // eslint-disable-line react-hooks/exhaustive-deps
  const startTrain = () => {
    if (!trainBody) return;
    setBusy("train"); setError(null); setTrainBusy(false);
    api.train({ ...trainBody, drop_snapshot: dropSnapshot && isCopy }).then((r) => { setConfirming(false); setDropSnapshot(false); onStarted(String(r.run_id)); })
      .catch((e) => { setError(errMsg(e)); setTrainBusy(e instanceof ApiError && e.status === 409); setConfirming(false); })
      .finally(() => setBusy(""));
  };
  const preDone = !!pre.data?.state && TERMINAL.has(pre.data.state);
  const preLive = !!preflightRun && (!pre.data || isLive(pre.data));  // started, not finished: one at a time
  const isCopy = pre.data?.pin?.mode !== "version";

  return (
    <section className="panel">
      <h2>Preflight and train</h2>
      {!mappingBody && <p className="warn">Pick a table and map the prompt and response columns first.</p>}
      {mappingBody && (
        <KV compact rows={[
          ["Dataset", <IdPill value={mappingBody.table} />],
          ["Columns", <span className="mono">prompt: {mappingBody.prompt_col} / response: {mappingBody.response_col} / id: {mappingBody.id_col || "generated"}</span>],
          ["Base model", <IdPill value={mappingBody.base_model} display={tail(mappingBody.base_model)} />],
        ]} />
      )}

      <div className="substep">
        <div className="substep-head">
          <div>
            <h3>1. Preflight</h3>
            <p className="muted small">Checks the Fireworks key, the base model and the table as the job identity. Free. Takes 2 to 4
              minutes, most of it serverless startup and package installs.</p>
          </div>
          <button className="btn" disabled={!mappingBody || busy !== "" || preLive} onClick={startPreflight}>
            {busy === "preflight" ? "Starting..." : preLive ? "Preflight running..." : "Run preflight (free)"}
          </button>
        </div>
        {preNote && <p className="muted small">{preNote}</p>}
        {pre.error && <p className="error">{pre.error}</p>}
        {pre.data?.pin && <PinNote pin={pre.data.pin} />}
        {pre.data && <JobRunCard run={pre.data} label="Preflight" openLog={preDone} />}
      </div>

      <div className="substep">
        <div className="substep-head">
          <div>
            <h3>2. Train</h3>
            <p className="muted small">About 50 minutes. Bills training tokens and serverless compute.
              {estimate && <> Estimate: {estimate.training_tokens.toLocaleString()} tokens, {fmtUsd(estimate.usd)}.</>}</p>
          </div>
          <button className="btn primary" disabled={!trainBody || busy !== ""} onClick={() => setConfirming(true)}>Train...</button>
        </div>
        <label className="inline small check-row">
          <input type="checkbox" autoComplete="off" checked={dropSnapshot && isCopy} disabled={!isCopy}
            onChange={(e) => setDropSnapshot(e.target.checked)} />
          <span>Drop the snapshot copy after the run is recorded (<code>drop_snapshot</code>). ft_runs keeps its sha256
            and version.{pre.data?.pin?.mode === "version" && " This table isn't copied, so there is nothing to drop."}</span>
        </label>
        {error && <p className="error">{error}{trainBusy && <> <a href="#/runs">Open Training runs</a></>}</p>}
      </div>

      {confirming && trainBody && (
        <Confirm title="Start training?" confirmLabel="Start training (bills)" busy={busy === "train"} spend
          onCancel={() => setConfirming(false)} onConfirm={startTrain}>
          <p>Fine-tune <code>{trainBody.base_model}</code> on <code>{trainBody.table}</code>.</p>
          {estimate ? (
            <p>Estimate: <strong>{estimate.rows.toLocaleString()} rows</strong>, about <strong>{estimate.training_tokens.toLocaleString()} training tokens</strong>,
              {" "}<strong>{fmtUsd(estimate.usd)}</strong>{estimate.usd_per_m_tokens ? ` at $${estimate.usd_per_m_tokens} per 1M tokens` : " (no list price for this model in the app)"}.</p>
          ) : <p className="warn">{estimateError ? `No estimate: ${estimateError}` : "No estimate yet."}</p>}
          <p>About 50 minutes, bills training tokens and serverless compute.</p>
          {estimate?.rows_over_max_seq_len_likely && <p className="warn">Some rows are likely longer than max_seq_len and would be dropped.</p>}
          {dropSnapshot && isCopy && <p>The snapshot copy is dropped after lineage and registration.</p>}
        </Confirm>
      )}
    </section>
  );
}

/** How step 1 will pin the data, from the preflight log. */
function PinNote({ pin }: { pin: { mode: "copy" | "version"; reason: string } }) {
  return (
    <p className="inline small pin-note">
      <StatusPill tone={pin.mode === "version" ? "ok" : "neutral"}>
        {pin.mode === "version" ? "No copy: pinned by Delta version" : "Copied to a snapshot table"}</StatusPill>
      <span className="muted">{pin.reason}</span>
    </p>
  );
}

// ---------------------------------------------------------------- runs list

export function RunsPage() {
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = () => {
      setLoading(true);
      api.runs(20).then((r) => {
        if (!live) return;
        setRuns(r.runs); setError(null);
        if (r.runs.some((x) => !TERMINAL.has(x.state ?? ""))) timer = setTimeout(load, 30_000);  // poll while any is live
      }).catch((e) => live && setError(errMsg(e))).finally(() => live && setLoading(false));
    };
    load();
    return () => { live = false; if (timer) clearTimeout(timer); };
  }, [tick]);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Training runs</h1>
          <p className="muted">Fine-tuning runs of the train job, newest first.</p>
        </div>
        <div className="head-actions">
          <button className="btn outline" onClick={() => setTick((t) => t + 1)} disabled={loading}>{loading ? "Loading..." : "Refresh"}</button>
          <a className="btn primary" href="#/new">{Icon.plus()} New fine-tune</a>
        </div>
      </div>
      {error && <p className="error">{error}</p>}
      <div className="tablecard">
        <table className="datatable">
          <thead><tr><th>Run</th><th>Dataset</th><th>Base model</th><th>Status</th><th>Started</th><th>Duration</th></tr></thead>
          <tbody>
            {runs?.map((r) => {
              const id = String(r.run_id);
              return (
                <tr key={id} className="clickable" onClick={() => go(`/runs/${id}`)}>
                  <td>
                    <a className="runname" href={`#/runs/${id}`} onClick={(e) => e.stopPropagation()}>uc-loop-{id}</a>
                    <div className="mono muted small">{id}</div>
                  </td>
                  <td className="mono small">{r.params.source_table ?? ""}</td>
                  <td className="mono small">{tail(r.params.base_model)}</td>
                  <td><JobPill state={r.state} result={r.result} /></td>
                  <td className="small nowrap">{fmtDateTime(r.start_time)}</td>
                  <td className="small nowrap muted">{fmtDuration(r.start_time, r.end_time) || (r.result ? "" : "running")}</td>
                </tr>
              );
            })}
            {runs && !runs.length && <tr><td colSpan={6} className="muted">No training runs yet. <a href="#/new">Start a fine-tune</a>.</td></tr>}
            {!runs && !error && <tr><td colSpan={6} className="muted">Loading...</td></tr>}
          </tbody>
        </table>
      </div>
    </>
  );
}

// ---------------------------------------------------------------- deployments (derived from ft_runs rows)

type DeployState = "Deployed" | "Deleted" | "Failed" | "Deploying";
type Dep = {
  id: string; shape: string; mode: string; gpu: string; at: string; state: DeployState;
  readySeconds?: number; error?: string; deletedAt?: string;
};

function deploymentsOf(steps: StepRow[]): Dep[] {
  let plan: Record<string, any> = {};
  const out: Dep[] = [];
  const find = (id: unknown) => out.find((d) => d.id === String(id)) ?? out[out.length - 1];
  for (const r of steps) {
    const d = detailsOf(r);
    if (r.step === "serve_plan") plan = d;
    else if (r.step === "deploy_start") {
      const sd = plan.shape_details ?? {};
      out.push({ id: String(d.deployment ?? ""), shape: String(d.shape ?? plan.shape ?? ""), mode: String(d.mode ?? plan.mode ?? ""),
        gpu: sd.gpus ? `${sd.gpus} x ${String(sd.gpu ?? "GPU").replace(/_/g, " ")}` : "", at: r.at, state: "Deploying" });
    } else if (r.step === "serve") {
      const dep = find(d.deployment);
      if (dep && dep.state !== "Deleted") { dep.state = "Deployed"; dep.readySeconds = d.ready_seconds; }
    } else if (r.step === "serve_failed") {
      const dep = find(d.deployment);
      if (dep && dep.state !== "Deleted") { dep.state = "Failed"; dep.error = String(d.error ?? ""); }
    } else if (r.step === "deploy_deleted") {
      const dep = find(d.deployment);
      if (dep) { dep.state = "Deleted"; dep.deletedAt = r.at; }
    } else if (r.step === "teardown") {
      for (const id of (d.deleted ?? []) as string[]) {
        const dep = out.find((x) => x.id === id);
        if (dep) { dep.state = "Deleted"; dep.deletedAt = r.at; }
      }
    }
  }
  return out;
}

const DEP_TONE: Record<DeployState, Tone> = { Deployed: "ok", Deleted: "neutral", Failed: "bad", Deploying: "live" };

function DeploymentsTable({ deps, runLink }: { deps: (Dep & { run?: string })[]; runLink?: boolean }) {
  return (
    <div className="tablecard">
      <table className="datatable">
        <thead><tr><th>Deployment</th>{runLink && <th>Run</th>}<th>State</th><th>Shape</th><th>Created</th><th></th></tr></thead>
        <tbody>
          {deps.map((d) => (
            <tr key={`${d.run ?? ""}${d.id}`}>
              <td><IdPill value={d.id} display={tail(d.id)} /></td>
              {runLink && <td><a className="mono small" href={`#/runs/${d.run}`}>{d.run}</a></td>}
              <td><StatusPill tone={DEP_TONE[d.state]}>{d.state}</StatusPill>
                {d.error && <div className="error small">{d.error}</div>}</td>
              <td className="small">{d.gpu || <span className="muted">N/A</span>}
                {d.mode && <div className="muted small mono">{d.mode}</div>}</td>
              <td className="small nowrap">{fmtDateTime(parseAt(d.at))}
                {d.deletedAt && <div className="muted small">deleted {fmtDateTime(parseAt(d.deletedAt))}</div>}</td>
              <td className="small nowrap">{d.state !== "Deleted" && <a className="link-quiet" href="https://app.fireworks.ai/dashboard/deployments"
                target="_blank" rel="noreferrer">Fireworks {Icon.external()}</a>}</td>
            </tr>
          ))}
          {!deps.length && <tr><td colSpan={runLink ? 5 : 4} className="muted">No deployments yet. Use Deploy to plan one (free) or deploy (bills GPU).</td></tr>}
        </tbody>
      </table>
    </div>
  );
}

export function DeploymentsPage({ cfg }: { cfg?: AppConfig | null }) {
  const links = linksFor(cfg);
  const [gw, setGw] = useState<Gateway | null>(null);
  useEffect(() => { api.gateway("").then(setGw).catch(() => undefined); }, []);
  const [rows, setRows] = useState<(Dep & { run: string })[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    setLoading(true); setError(null);
    api.runs(10).then(async (r) => {
      const details = await Promise.all(r.runs.map((x) => api.run(x.run_id).catch(() => null)));
      if (!live) return;
      setRows(details.flatMap((d) => d ? deploymentsOf(d.steps).map((x) => ({ ...x, run: String(d.run_id) })) : [])
        .sort((a, b) => (parseAt(b.at) ?? 0) - (parseAt(a.at) ?? 0)));
    }).catch((e) => live && setError(errMsg(e))).finally(() => live && setLoading(false));
    return () => { live = false; };
  }, [tick]);
  const up = rows?.filter((d) => d.state === "Deployed").length ?? 0;
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Deployments</h1>
          <p className="muted">Fireworks deployments recorded by the last 10 training runs. Open a run to chat with it or tear it down.</p>
        </div>
        <div className="head-actions">
          <button className="btn outline" onClick={() => setTick((t) => t + 1)} disabled={loading}>{loading ? "Loading..." : "Refresh"}</button>
        </div>
      </div>
      {error && <p className="error">{error}</p>}
      {rows && up > 0 && <p className="warn">{up} deployment(s) still up. They scale to zero when idle; tear them down from the run's Actions menu.</p>}
      {rows ? <DeploymentsTable deps={rows} runLink /> : !error && <p className="muted">Loading...</p>}
      <div style={{ marginTop: 16 }}><EndpointCard gw={gw} links={links} /></div>
    </>
  );
}

// ---------------------------------------------------------------- run detail

type StepState = "done" | "running" | "failed" | "pending";
type ProgressItem = { label: string; state: StepState; note?: React.ReactNode; when?: string };

function Progress({ items }: { items: ProgressItem[] }) {
  return (
    <ol className="progress">
      {items.map((it) => (
        <li key={it.label} className={it.state}>
          <span className="pdot">{it.state === "done" ? Icon.check(12) : it.state === "failed" ? Icon.x(12) : null}</span>
          <div className="pbody">
            <span className="plabel">{it.label}</span>
            {it.note && <span className="pnote">{it.note}</span>}
          </div>
          <span className="pwhen">{it.when ?? "N/A"}</span>
        </li>
      ))}
    </ol>
  );
}

function taskState(run: RunDetail | null, task: string): StepState | null {
  const t = [...(run?.tasks ?? [])].reverse().find((x) => x.task === task);
  if (!t) return null;
  if (t.result === "SUCCESS") return "done";
  if (t.result) return "failed";
  if (t.state === "RUNNING" || t.state === "TERMINATING") return "running";
  return null;
}

function ResourcePill({ value }: { value: string }) {
  const { copied, copy } = useCopy(value);
  return (
    <span className="respill" title={value}>
      <span className="respill-text">{value}</span>
      <button type="button" className="icon-btn" onClick={copy} aria-label={copied ? "Copied" : "Copy resource path"}>
        {copied ? <span className="copied">{Icon.check()} Copied</span> : Icon.copy()}
      </button>
    </span>
  );
}

export function RunDetailPage({ runTag, jobs, setJobs, cfg }: {
  runTag: string; jobs: RunJobs; setJobs: (j: RunJobs) => void; cfg: AppConfig | null;
}) {
  // 5 s while a job runs (live progress lines); polling stops when the run ends.
  const train = useRunPoll(runTag, 5_000);
  const serve = useRunPoll(jobs.serve, 5_000);
  const td = useRunPoll(jobs.teardown, 5_000);
  const pre = useRunPoll(jobs.preflight, 5_000);
  const lo = useRunPoll(jobs.leftovers, 5_000);
  const [confirm, setConfirm] = useState<"" | "test" | "keep" | "teardown" | "gateway">("");
  const [view, setView] = useState<"overview" | "governance">("overview");
  const links = linksFor(cfg);
  const gwJob = useRunPoll(jobs.gateway, 5_000);
  const connecting = isLive(gwJob.data) && gwJob.data?.params?.confirm === "--confirm";
  const gwChecking = isLive(gwJob.data) && !connecting;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [gw, setGw] = useState<Gateway | null>(null);
  const [gwError, setGwError] = useState<string | null>(null);
  const [est, setEst] = useState<{ usd: number | null; training_tokens: number } | null>(null);
  const catalog = useModels();

  // The serve and teardown jobs write their rows under this run_tag, so every poll returns the same steps; the
  // longest list is the freshest.
  const steps = useMemo(() => [train.data, serve.data, td.data, lo.data].reduce<StepRow[]>(
    (best, r) => (r && r.run_tag === runTag && r.steps.length > best.length ? r.steps : best), []),
  [train.data, serve.data, td.data, lo.data, runTag]);

  const snapRow = lastStep(steps, "snapshot"), startRow = lastStep(steps, "train_start");
  const doneRow = lastStep(steps, "train_done"), linRow = lastStep(steps, "lineage");
  const snap = detailsOf(snapRow), tstart = detailsOf(startRow), tdone = detailsOf(doneRow), lin = detailsOf(linRow);
  const params = train.data?.params ?? {};
  const deps = useMemo(() => deploymentsOf(steps), [steps]);
  const servingRun = isLive(serve.data);
  const tearingDown = isLive(td.data);
  const serveDone = !!serve.data && !servingRun;

  useEffect(() => {
    let live = true;
    setGwError(null);
    api.gateway(runTag).then((g) => live && setGw(g)).catch((e) => live && setGwError(errMsg(e)));
    return () => { live = false; };
  }, [runTag, serveDone, gwJob.data?.result]);

  const hasStart = !!startRow;
  useEffect(() => {
    setEst(null);
    if (!hasStart) return;
    let live = true;
    api.runEstimate(runTag).then((e) => live && setEst(e)).catch(() => undefined);
    return () => { live = false; };
  }, [runTag, hasStart]);

  const start = (kind: "plan" | "test" | "keep" | "teardown" | "preflight" | "gateway") => {
    setBusy(true); setError(null);
    const base = String(detailsOf(lastStep(steps, "train_start")).base_model ?? train.data?.params?.base_model ?? "");
    const info = catalog.data?.models.find((m) => m.id === base);
    const untested = !info || info.serve_path === "untested";
    const p = kind === "gateway" ? api.gatewayConnect(runTag, true) : kind === "teardown" ? api.teardown(runTag)
      : kind === "preflight" ? api.preflight({
        table: params.source_table ?? "", id_col: params.id_col ?? "", prompt_col: params.prompt_col ?? "",
        response_col: params.response_col ?? "", base_model: params.base_model ?? "" })
      : kind === "plan" ? api.servePlan(runTag) : api.serveDeploy(runTag, kind === "keep", untested);
    p.then((r) => {
      const id = String(r.run_id);
      setJobs({ ...jobs, [kind === "teardown" ? "teardown" : kind === "preflight" ? "preflight" : kind === "gateway" ? "gateway" : "serve"]: id });
      setConfirm("");
    }).catch((e) => { setError(errMsg(e)); setConfirm(""); }).finally(() => setBusy(false));
  };

  if (train.error && !train.data) {
    return (
      <>
        <h1>Run {runTag}</h1>
        <p className="error">{train.error}</p>
        <p><a href="#/runs">Back to training runs</a></p>
      </>
    );
  }
  if (!train.data) return <p className="muted">Loading run {runTag}...</p>;

  const run = train.data;
  const outputModel = String(tdone.model ?? "");
  const title = outputModel ? tail(outputModel) : String(tstart.output_model ?? "") || `Run ${runTag}`;
  const [tone, label] = jobTone(run.state, run.result);
  const statusLabel = run.result === "SUCCESS" && tdone.state ? String(tdone.state) : label;
  const baseModel = String(tstart.base_model ?? params.base_model ?? "");
  const deployed = deps.some((d) => d.state === "Deployed");
  const modelInfo = catalog.data?.models.find((m) => m.id === baseModel);
  const blocked = deployBlock(modelInfo);
  const untested = !modelInfo || modelInfo.serve_path === "untested";
  const outcomeRow = lastStep(steps, "serve_outcome");
  const serveTaskError = serve.data?.tasks.find((t) => t.error)?.error ?? null;
  const latestServe = lastStep(steps, "serve");
  const answers = (detailsOf(latestServe).answers ?? {}) as Record<string, string>;
  const createdBy = String(snap.requested_by ?? params.requested_by ?? "");
  const lastAt = steps.length ? parseAt(steps[steps.length - 1].at) : null;
  const updatedAt = Math.max(lastAt ?? 0, run.end_time ?? 0) || null;

  // Progress: preflight (only known if started from this browser), then the job's steps as ft_runs recorded them.
  const preState: StepState = pre.data ? (pre.data.result === "SUCCESS" ? "done" : pre.data.result ? "failed" : "running") : "pending";
  const stepOf = (row: StepRow | undefined, task: string, runningRow?: StepRow): StepState =>
    row ? "done" : taskState(run, task) === "failed" ? "failed" : runningRow || taskState(run, task) === "running" ? "running" : "pending";
  const serveFailed = lastStep(steps, "serve_failed");
  const deployStart = lastStep(steps, "deploy_start");
  const servePlan = lastStep(steps, "serve_plan");
  // A serve job that is running now wins over an earlier run's outcome.
  const serveMode = serve.data?.params?.confirm !== "--confirm" ? "Planning"
    : serve.data?.params?.keep === "--keep" ? "Deploying, keep up" : "Deploying, test";
  const serveLine = servingRun ? (serve.data?.progress ?? [])[0]?.message : undefined;
  const serveState: StepState = servingRun ? "running" : latestServe ? "done"
    : serveFailed && (!deployStart || parseAt(serveFailed.at)! >= parseAt(deployStart.at)!) ? "failed"
      : servingRun || (deployStart && !serveDone) ? "running" : "pending";
  const items: ProgressItem[] = [
    { label: "Preflight", state: preState,
      note: pre.data ? (pre.data.result === "SUCCESS" ? "Passed" : pre.data.result ? "Failed" : "Running") : "Not run from this browser",
      when: pre.data?.end_time ? fmtTime(pre.data.end_time) : undefined },
    { label: "Snapshot", state: stepOf(snapRow, "snapshot"), note: snapRow ? `${snap.row_count ?? "?"} rows` : undefined,
      when: snapRow ? fmtTime(parseAt(snapRow.at)) : undefined },
    { label: "Train", state: stepOf(doneRow, "train", startRow),
      note: doneRow ? String(tdone.state ?? "done") : startRow ? `${tstart.rows ?? "?"} rows, ${tstart.epochs ?? "?"} epochs` : undefined,
      when: doneRow ? fmtTime(parseAt(doneRow.at)) : startRow ? `started ${fmtTime(parseAt(startRow.at))}` : undefined },
    { label: "Lineage", state: stepOf(linRow, "lineage"),
      note: linRow && Array.isArray(lin.edges) ? `${lin.edges.length} edge(s)` : undefined,
      when: linRow ? fmtTime(parseAt(linRow.at)) : undefined },
    { label: "Serve", state: serveState,
      note: servingRun ? `${serveMode}: ${serveLine ?? "starting (serverless startup takes 1 to 3 minutes)"}`
        : latestServe ? (deployed ? "Deployed" : "Smoke-tested, deleted") : serveState === "failed" ? "Deploy failed"
        : servePlan && serveState === "pending" ? "Planned only" : undefined,
      when: servingRun ? (serve.data?.start_time ? `started ${fmtTime(serve.data.start_time)}` : undefined)
        : latestServe ? fmtTime(parseAt(latestServe.at)) : undefined },
  ];
  // The running step shows the job's latest progress line (ft_progress), so the card moves while a run is live.
  const liveLine = isLive(run) ? (run.progress ?? [])[0] : undefined;
  const runningItem = items.find((it) => it.state === "running");
  if (liveLine && runningItem && runningItem.label !== "Serve") runningItem.note = liveLine.message;

  // The shape the serve job picked last (plan or deploy), for the real GPU count and hourly cost.
  const shapeRow = [...steps].reverse().find((s) => (s.step === "serve_outcome" || s.step === "serve_plan")
    && detailsOf(s).shape_details?.gpus);
  const shapeSd = shapeRow ? detailsOf(shapeRow).shape_details : null;
  const shapeCost = shapeSd ? `${shapeSd.gpus} x ${String(shapeSd.gpu ?? "GPU").replace(/_/g, " ")}: about ${fmtUsd(gpuHourUsd(shapeSd.gpu, catalog.data?.gpu_prices, catalog.data?.gpu_hour_usd) * shapeSd.gpus)} per hour while a replica runs (${fmtUsd(gpuHourUsd(shapeSd.gpu, catalog.data?.gpu_prices, catalog.data?.gpu_hour_usd))} per GPU hour, list)` : null;

  const statusDetails = [
    doneRow ? `model ${String(tdone.state ?? "").toLowerCase() || "trained"}` : run.result ? `job ${run.result.toLowerCase()}` : "training",
    linRow ? "lineage recorded" : null,
    deps.length ? `${deps.filter((d) => d.state === "Deployed").length} of ${deps.length} deployment(s) up` : null,
    Array.isArray(tdone.sessions_left_open) && tdone.sessions_left_open.length
      ? `${tdone.sessions_left_open.length} training session(s) left open; close yours in the Fireworks console` : null,
  ].filter(Boolean).join("; ");

  const canPreflight = !!params.source_table && !!params.prompt_col && !!params.response_col;

  return (
    <>
      <div className="detail-head">
        <div className="detail-title">
          <h1>{title}</h1>
          <div className="title-meta">
            <ResourcePill value={outputModel || `jobs/${cfg?.jobs.train ?? "train"}/runs/${run.run_id}`} />
            <StatusPill tone={tone}>{statusLabel}</StatusPill>
          </div>
        </div>
        <div className="head-actions">
          <Menu button={(open, toggle) => (
            <button className="btn outline" aria-expanded={open} onClick={toggle}>{Icon.pencil()} Actions {Icon.chevron()}</button>
          )}>
            {(close) => (
              <>
                <MenuItem disabled={!canPreflight || busy || isLive(pre.data)} hint="free"
                  onClick={() => { close(); start("preflight"); }}>Run preflight</MenuItem>
                <MenuItem href={run.url} onClick={close}>Open job run</MenuItem>
                <div className="menu-sep" />
                <MenuItem disabled={busy || tearingDown} onClick={() => { close(); setConfirm("teardown"); }}>Tear down...</MenuItem>
              </>
            )}
          </Menu>
          <Menu button={(open, toggle) => (
            <button className="btn primary" aria-expanded={open} onClick={toggle} disabled={busy || servingRun}>
              {Icon.rocket()} {servingRun ? (serve.data?.params?.confirm === "--confirm" ? "Deploying..." : "Planning...") : "Deploy"}
            </button>
          )}>
            {(close) => (
              <>
                <MenuItem disabled={busy || servingRun} hint="free" onClick={() => { close(); start("plan"); }}>Plan (pick a shape)</MenuItem>
                <MenuItem disabled={busy || servingRun || !doneRow || !!blocked} hint={blocked ? "not available" : "bills GPU"} onClick={() => { close(); setConfirm("keep"); }}><strong>Deploy and keep up...</strong></MenuItem>
                <MenuItem disabled={busy || servingRun || !doneRow || !!blocked} hint={blocked ? "not available" : "bills GPU"} onClick={() => { close(); setConfirm("test"); }}>Test: deploy, smoke test, delete...</MenuItem>
                {blocked && <p className="menu-note">{blocked}</p>}
              </>
            )}
          </Menu>
        </div>
      </div>

      {error && <p className="error">{error}</p>}
      {train.error && <p className="error small">{train.error}</p>}
      {blocked && <p className="warn small">Deploy is off for this run. {blocked}</p>}

      {(confirm === "test" || confirm === "keep") && (
        <Confirm title={confirm === "keep" ? "Deploy and keep it up?" : "Deploy, smoke test, then delete?"}
          confirmLabel="Deploy (bills GPU)" busy={busy} spend onCancel={() => setConfirm("")}
          onConfirm={() => start(confirm)}>
          {untested && (
            <>
              <p className="warn">Serving {modelInfo?.name ?? "this base model"} is <strong>untested</strong> in this loop: the deploy
                may fail, and the GPU time until it does is billed. The serve job deletes a failed deployment.</p>
              <AskFireworks>Not sure this model can be served on your account?</AskFireworks>
            </>
          )}
          <p>{shapeCost ? `Last picked shape: ${shapeCost}. Scales to zero after 10 idle minutes.` : GPU_COST}
            {!shapeCost && modelInfo?.serve_usd_30min != null ? ` About ${fmtUsd(modelInfo.serve_usd_30min)} per 30 minutes for one GPU.` : ""}</p>
          {confirm === "keep"
            ? <p><strong>Stays up for callers.</strong> It scales to zero after 10 idle minutes ($0 while idle; the next call waits about 3 to 4
                minutes while a replica starts), and Fireworks deletes it after 7 days with no traffic. Clean it up sooner with
                Actions, Tear down, when you're done with it.</p>
            : <p>Deploys, asks three prompts from the training snapshot, then deletes the deployment. Usually 10 to 20 minutes of GPU time.</p>}
        </Confirm>
      )}
      {confirm === "teardown" && (
        <Confirm title="Delete this run's deployments?" confirmLabel="Delete deployments" busy={busy}
          onCancel={() => setConfirm("")} onConfirm={() => start("teardown")}>
          <p>Deletes every deployment recorded for run <code>{runTag}</code> that still exists{deps.length ? `: ${deps.map((d) => d.id).join(", ")}` : ""}. Chat through the gateway stops working until you deploy again.</p>
          {gw?.points_here && <p className="warn">Unity Gateway (<code>{gw.service}</code>) points at this deployment: the endpoint
            stops answering until you deploy again and reconnect.</p>}
          <p className="muted small">Nothing else is touched: snapshots, the model, the gateway service and lineage stay (see the README's Clean up section).</p>
        </Confirm>
      )}

      {confirm === "gateway" && gw && (
        <Confirm title="Connect to Unity Gateway?" confirmLabel="Connect" busy={busy} onCancel={() => setConfirm("")}
          onConfirm={() => start("gateway")}>
          <p>Points the Unity Gateway model service <code>{gw.service}</code> at this run's deployment
            {gw.kept_target ? <> <code>{tail(gw.kept_target.split("#")[1] ?? "")}</code></> : null}
            {gw.current_target && gw.current_target !== gw.kept_target ? " (it routes somewhere else now)" : ""}.</p>
          <p><strong>This lets anyone with EXECUTE on <code>{gw.service}</code> spend the Fireworks key through this deployment.</strong> Calls
            are rate-limited and logged to <code>{gw.inference_table}</code>.</p>
          <p className="muted small">Free. Runs as the job identity (the app's service principal gets no gateway rights). Grants are a
            separate step on the model service's Permissions tab.</p>
        </Confirm>
      )}

      <nav className="tabs" aria-label="Run views">
        <button className={`tab${view === "overview" ? " active" : ""}`} onClick={() => setView("overview")}>Overview</button>
        <button className={`tab${view === "governance" ? " active" : ""}`} onClick={() => setView("governance")}>Governance</button>
      </nav>
      {view === "governance" && <GovernanceTab runTag={runTag} links={links} trainJobId={cfg?.jobs.train}
        onConnect={() => setConfirm("gateway")} onTeardown={() => setConfirm("teardown")} />}

      <div className="detail-grid" hidden={view !== "overview"}>
        <div className="detail-main">
          {doneRow && <EndpointFlow trained={!!doneRow} keptTarget={gw?.kept_target ?? null} gw={gw} links={links} busy={busy}
            servingRun={servingRun} servingLabel={serveMode === "Planning" ? "Planning (free)..." : serveMode === "Deploying, test" ? "Smoke test running..." : "Deploying..."} connecting={connecting} blocked={blocked} shapeCost={shapeCost}
            servingNote={servingRun ? `${serveMode === "Deploying, test" ? "A smoke test (deploy, 3 prompts, delete) is running; Deploy and keep up opens when it ends" : serveMode === "Planning" ? "A free plan is running; Deploy and keep up opens when it ends" : serveMode}: ${serveLine ?? "starting"}` : null}
            onDeployKeep={() => setConfirm("keep")} onConnect={() => setConfirm("gateway")} />}
          {(isLive(run) || run.tasks.some((t) => t.error) || pre.data || serve.data || td.data || gwJob.data) && (
            <Card title="Job activity" right={isLive(run) || servingRun || tearingDown ? <span className="muted small">refreshing</span> : undefined}>
              {pre.error && <p className="error small">{pre.error}</p>}
              {serve.error && <p className="error small">{serve.error}</p>}
              {td.error && <p className="error small">{td.error}</p>}
              {/* Running jobs first, then the most recent; finished jobs keep their raw log behind "Show log". */}
              {[
                (isLive(run) || run.tasks.some((t) => t.error)) ? { key: "train", label: "Train", r: run, extra: null } : null,
                pre.data ? { key: "pre", label: "Preflight", r: pre.data, extra: null } : null,
                serve.data ? { key: "serve", label: serveMode === "Planning" ? "Serve (plan)" : `Serve (${serveMode.replace("Deploying, ", "")})`, r: serve.data, extra: (
                  <>
                    {servingRun && serveMode === "Planning" &&
                      <p className="muted small">A plan takes a few minutes: serverless startup and package installs take 1 to 3
                        minutes, then it checks each deployment shape that fits. It creates nothing.</p>}
                    {servingRun && !serve.data.tasks.some((t) => t.start_time) &&
                      <p className="muted small">Waiting for the serve job to start.</p>}
                    {!servingRun && (() => {
                      const sum = serveSummary(detailsOf(outcomeRow));
                      return sum && <p className={`serve-summary ${sum.tone}`}>{sum.text}</p>;
                    })()}
                  </>) } : null,
                gwJob.data ? { key: "gw", label: "Unity Gateway", r: gwJob.data, extra: null } : null,
                td.data ? { key: "td", label: "Teardown", r: td.data, extra: null } : null,
              ].filter((x): x is NonNullable<typeof x> => !!x)
                .sort((a, b) => Number(isLive(b.r)) - Number(isLive(a.r)) || (b.r.start_time ?? 0) - (a.r.start_time ?? 0))
                .map((x) => <JobRunCard key={x.key} run={x.r} label={x.label}>{x.extra}</JobRunCard>)}
            </Card>
          )}

          {doneRow && <TrainingCard runTag={runTag} />}

          {snapRow && <LeftoversCard row={lastStep(steps, "leftovers")} job={lo.data} error={lo.error}
            onCheck={() => api.leftovers(runTag).then((r) => setJobs({ ...jobs, leftovers: String(r.run_id) }))
              .catch((e) => setError(errMsg(e)))} />}

          <section className="block">
            <h2>Deployments</h2>
            {modelInfo && (
              <p className="inline small serve-path-line"><span className="muted">Serve path for {modelInfo.name}</span>
                <ServePathPill path={modelInfo.serve_path} needsAccess={modelInfo.needs_access} /></p>
            )}
            <DeploymentsTable deps={deps} />
            <ServeResult outcome={detailsOf(outcomeRow)} at={outcomeRow?.at} jobError={serve.data && !servingRun && serve.data.result !== "SUCCESS" ? serveTaskError : null}
              jobUrl={serve.data?.url} />
            {servePlan && !deployStart && (() => {
              const p = detailsOf(servePlan); const sd = p.shape_details ?? {};
              return p.shape
                ? <p className="muted small">Planned shape <code>{tail(String(p.shape).split("/versions/")[0])}</code>{sd.gpus ? `: ${sd.gpus} x ${sd.gpu ?? "GPU"}` : ""}. About {fmtUsd(8 * (sd.gpus || 1))} per hour while a replica runs.</p>
                : <p className="error small">No deployment shape fits this model; nothing was created. <RequestAccess label="Ask Fireworks for a shape" /></p>;
            })()}
            {deployed && <p className="warn small">A deployment is still up (kept). It scales to zero when idle; tear it down from Actions.</p>}
          </section>

          {Object.keys(answers).length > 0 && (
            <Card title="Smoke test" right={<span className="muted small">ready in {detailsOf(latestServe).ready_seconds ?? "?"}s</span>}>
              <p className="muted small">Three prompts from the training snapshot. A check that it answers, not an evaluation.</p>
              {Object.entries(answers).map(([q, a]) => (
                <div key={q} className="qa"><div className="q">{q}</div><div className="a">{a}</div></div>
              ))}
            </Card>
          )}

          {deployed ? <Chat runTag={runTag} /> : null}

          {gwError && <p className="error small">{gwError}</p>}
          <EndpointCard gw={gw} links={links} runTag={runTag} checking={gwChecking}
            onCheck={() => api.gatewayConnect(runTag, false).then((r) => setJobs({ ...jobs, gateway: String(r.run_id) }))
              .catch((e) => setGwError(errMsg(e)))} />

          <section className="block">
            <h2>Run lineage</h2>
            <KV rows={[
              ["Base model", baseModel ? <IdPill value={baseModel} display={tail(baseModel)} /> : null],
              ["LoRA rank", tstart.lora_rank ?? params.lora_rank],
              ["Source table", snap.source ? <IdPill value={String(snap.source)} /> : null],
              ["Pinned by", snap.mode === "version" ? `the source's Delta version ${snap.source_version} (no copy)`
                : snapRow ? "a snapshot copy" : null],
              ["Snapshot table", snap.snapshot && snap.mode !== "version" ? <IdPill value={String(snap.snapshot)} /> : null],
              ["Snapshot sha256", snap.sha256 ? <IdPill value={String(snap.sha256)} display={`${String(snap.sha256).slice(0, 12)}...`} /> : null],
              ["Snapshot version", snap.snapshot_version != null ? String(snap.snapshot_version) : null],
              ["Column mapping", snap.mapping ? <span className="mono small">{Object.entries(snap.mapping as Record<string, string>).map(([k, v]) => `${k} <- ${v}`).join(", ")}</span> : null],
              ["Lineage metadata", lin.external_metadata ? <IdPill value={String(lin.external_metadata)} /> : null],
              ["Lineage edges", Array.isArray(lin.edges) ? `${lin.edges.length} (${(lin.edges as { from: string }[]).map((e) => tail(e.from.split(".").pop())).join(", ")})` : null],
            ]} />
          </section>

          <section className="block">
            <h2>Metadata</h2>
            <KV rows={[
              ["Created by", createdBy || null],
              ["Created at", fmtDateTime(run.start_time, true)],
              ["Updated at", fmtDateTime(updatedAt, true)],
              ["Status details", statusDetails],
              ["Job run", <span className="inline"><IdPill value={String(run.run_id)} /> <a className="link-quiet" href={run.url} target="_blank" rel="noreferrer">Open {Icon.external()}</a></span>],
              ["Trainer", tdone.trainer ? <IdPill value={String(tdone.trainer)} display={tail(tdone.trainer)} /> : null],
            ]} />
          </section>
        </div>

        <aside className="detail-side">
          <Card title="Progress"><Progress items={items} /></Card>
          <Card title="Details">
            <KV compact rows={[
              ["Base model", baseModel ? <IdPill value={baseModel} display={tail(baseModel)} /> : null],
              ["Output model", outputModel ? <IdPill value={outputModel} display={tail(outputModel)} />
                : tstart.output_model ? <IdPill value={String(tstart.output_model)} /> : null],
              ["Dataset", params.source_table ? <IdPill value={params.source_table} /> : null],
              ["Rows", snap.row_count != null ? Number(snap.row_count).toLocaleString() : null],
              ["Created by", createdBy || null],
              ["Created on", fmtDate(run.start_time)],
              ["Estimated cost", est ? <span>{fmtUsd(est.usd)} <span className="muted small">{est.training_tokens.toLocaleString()} tokens</span></span> : null],
            ]} />
          </Card>
          <Card title="Configuration">
            <KV compact rows={[
              ["Epochs", tstart.epochs ?? params.epochs],
              ["LoRA rank", tstart.lora_rank ?? params.lora_rank],
              ["Learning rate", tstart.learning_rate ?? params.learning_rate],
              ["Batch size", tstart.batch_size ?? params.batch_size],
              ["Max context length", tstart.max_seq_len ?? params.max_seq_len],
              ["Renderer", tstart.renderer ?? params.renderer ?? null],
            ]} />
          </Card>
        </aside>
      </div>
    </>
  );
}

/** The last serve run's result in plain words: the job's own error on failure, and whether the deployment was deleted. */
/** "What this run left behind", from the last teardown list_only row (free; deletes nothing). */
function LeftoversCard({ row, job, error, onCheck }: {
  row: StepRow | undefined; job: RunDetail | null; error: string | null; onCheck: () => void;
}) {
  const d = detailsOf(row);
  const checking = isLive(job);
  const snapT = d.snapshot_table ?? {};
  const deps = Object.entries((d.deployments ?? {}) as Record<string, string>);
  const versions = (d.uc_model_versions ?? []) as any[];
  const runs = (d.mlflow_runs ?? []) as any[];
  const yes = (b: any) => (b === true ? "exists" : b === false ? "gone" : String(b ?? "?"));
  return (
    <Card title="What this run left behind" right={
      <button className="btn small" disabled={checking} onClick={onCheck}>{checking ? "Checking..." : "Check (free)"}</button>}>
      <p className="muted small">Lists only; deletes nothing. README, "Clean up", says how to remove each item.
        {row ? ` Checked ${fmtDateTime(parseAt(row.at))}.` : " Not checked yet: takes a few minutes of serverless compute."}</p>
      {error && <p className="error small">{error}</p>}
      {job && !checking && job.result !== "SUCCESS" && <JobRunCard run={job} label="Check" />}
      {row && (
        <KV compact rows={[
          ["Snapshot table", snapT.mode === "version"
            ? <span>none (pinned to <code>{String(snapT.source)}</code> version {String(snapT.source_version)})</span>
            : snapT.name ? <span><IdPill value={String(snapT.name)} /> {yes(snapT.exists)}</span> : null],
          ["Deployments", deps.length ? <span className="chip-list">{deps.map(([n, s]) => <span key={n} className="inline"><IdPill value={n} display={tail(n)} /> {s}</span>)}</span> : "none recorded"],
          ["UC model versions", versions.length ? <span className="chip-list">{versions.map((v) => (
            <span key={v.version} className="inline">{v.url ? <a href={v.url} target="_blank" rel="noreferrer">v{v.version}</a> : `v${v.version}`}
              {" "}{yes(v.exists)}{v.aliases?.length ? ` (${v.aliases.join(", ")})` : ""}</span>))}</span> : "none"],
          ["MLflow run", runs.length ? <span className="chip-list">{runs.map((r) => (
            <span key={r.run_id} className="inline">{r.url ? <a href={r.url} target="_blank" rel="noreferrer">{String(r.run_id).slice(0, 8)}</a> : r.run_id}
              {" "}{r.lifecycle_stage}</span>))}</span> : "none"],
        ]} />
      )}
    </Card>
  );
}

function ServeResult({ outcome, at, jobError, jobUrl }: {
  outcome: Record<string, any>; at?: string; jobError: string | null; jobUrl?: string;
}) {
  const o = outcome.outcome as string | undefined;
  if (!o && !jobError) return null;
  const failed = o === "failed" || o === "no_shape" || (!o && !!jobError);
  return (
    <div className={`serve-result${failed ? " failed" : ""}`}>
      <div className="inline">
        <strong className="small">Last serve</strong>
        {o ? <OutcomePill o={{ outcome: o as any }} /> : <StatusPill tone="bad">Failed</StatusPill>}
        {at && <span className="muted small">{fmtDateTime(parseAt(at))}</span>}
        {jobUrl && <a className="link-quiet small" href={jobUrl} target="_blank" rel="noreferrer">Open job run {Icon.external()}</a>}
      </div>
      {(outcome.error || jobError) && <pre className="log error">{String(outcome.error ?? jobError)}</pre>}
      <FireworksErrorHelp text={String(outcome.error ?? jobError ?? "")} />
      {o === "no_shape" && <p className="small">No deployment shape fits this model. Nothing was created, nothing to tear down.
        {" "}<RequestAccess label="Ask Fireworks which shapes your account can use" /></p>}
      {(o === "served" || o === "failed") && (
        outcome.kept ? <p className="small">Kept up as asked. Tear it down from Actions when done.</p>
          : outcome.deleted ? <p className="small ok-text">{Icon.check()} Teardown ran: the deployment was deleted{outcome.gpu_seconds ? ` after about ${Math.round(outcome.gpu_seconds / 60)} min of GPU time` : ""}.</p>
            : <p className="small error">The deployment was not deleted{outcome.delete_error ? `: ${outcome.delete_error}` : ""}. Run Actions, Tear down.</p>
      )}
      {!o && jobError && <p className="small muted">The serve job failed before it recorded an outcome. If it created a deployment, Actions, Tear down deletes it.</p>}
    </div>
  );
}

// ---------------------------------------------------------------- gateway + chat

function Chat({ runTag }: { runTag: string }) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastMs, setLastMs] = useState<number | null>(null);
  const live = useRef(true);
  useEffect(() => { live.current = true; return () => { live.current = false; }; }, []);

  const send = () => {
    const text = input.trim();
    if (!text || busy) return;
    const next: ChatMessage[] = [...messages, { role: "user", content: text }].slice(-40) as ChatMessage[];
    setMessages(next); setInput(""); setBusy(true); setError(null);
    api.chat(runTag, next).then((r) => {
      if (!live.current) return;
      setMessages([...next, { role: "assistant", content: r.content ?? "" }]); setLastMs(r.ms);
    }).catch((e) => {
      if (!live.current) return;
      setError(e instanceof ApiError && (e.status === 502 || e.status === 503)
        ? "The deployment is probably scaled to zero and waking up. Retry in about 4 minutes."
        : errMsg(e));
      setMessages(messages); setInput(text);  // put the message back so Retry is one keypress
    }).finally(() => live.current && setBusy(false));
  };

  return (
    <Card title="Chat" right={
      <span className="inline">
        {lastMs != null && <span className="muted small">last answer {lastMs.toLocaleString()} ms</span>}
        {messages.length > 0 && <button className="btn outline sm" onClick={() => { setMessages([]); setLastMs(null); setError(null); }}>Clear</button>}
      </span>}>
      <div className="chatlog">
        {messages.length === 0 && <p className="muted small">Goes through the Unity Gateway model service as you: your EXECUTE grant, its rate limit and inference table apply.</p>}
        {messages.map((m, i) => <div key={i} className={`msg ${m.role}`}>{m.content}</div>)}
        {busy && <div className="msg assistant muted">...</div>}
      </div>
      {error && <p className="error small">{error}</p>}
      <div className="chatinput">
        <textarea rows={2} value={input} placeholder="Message (Enter to send, Shift+Enter for a new line)"
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(); } }} />
        <button className="btn primary" onClick={send} disabled={busy || !input.trim()}>Send</button>
      </div>
    </Card>
  );
}
