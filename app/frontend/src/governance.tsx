// Governance tab of a run: the chain of records the loop built (with deep links), usage through Unity Gateway,
// the audit log, and free actions behind a confirm.
import { useCallback, useEffect, useState } from "react";
import { api, Records } from "./api";
import { Links } from "./links";
import { Card, errMsg, fmtDateTime, Icon, parseAt, StatusPill, tail, Tone } from "./ui";

type Node = { label: string; value: string; state: string; tone: Tone; href?: string; linkText?: string };

function chain(r: Records, links: Links, trainJobId?: string): Node[] {
  const g = r.gateway;
  const nodes: Node[] = [
    { label: "Source table", value: r.source.table ?? "not recorded", tone: r.source.table ? "ok" : "bad",
      state: r.source.version != null ? `version ${r.source.version}` : "", href: r.source.table ? links.table(r.source.table, "lineage") : "",
      linkText: "Lineage" },
    r.source.mode === "version"
      ? { label: "Pinned by", value: "Delta version (no copy)", tone: "ok", state: `version ${r.source.version}`,
          href: r.source.table ? links.table(r.source.table, "history") : "", linkText: "History" }
      : { label: "Snapshot", value: r.snapshot.table ?? "not recorded", tone: r.snapshot.dropped ? "neutral" : r.snapshot.table ? "ok" : "bad",
          state: r.snapshot.dropped ? "dropped (sha256 kept)" : r.snapshot.rows != null ? `${r.snapshot.rows} rows` : "",
          href: r.snapshot.table && !r.snapshot.dropped ? links.table(r.snapshot.table, "permissions") : "", linkText: "Permissions" },
    { label: "Train job run", value: r.run_tag, tone: r.train.done ? "ok" : "warn", state: r.train.done ? "done" : "not finished",
      href: links.jobRun(trainJobId, r.run_tag), linkText: "Job run" },
    { label: "Fireworks model", value: r.fireworks_model.name ? tail(r.fireworks_model.name) : "not trained",
      tone: r.fireworks_model.state === "READY" ? "ok" : r.fireworks_model.name ? "warn" : "bad",
      state: r.fireworks_model.state ?? "", href: links.fwModel(r.fireworks_model.name), linkText: "Fireworks console" },
    { label: "Lineage", value: r.lineage.object ?? "not recorded", tone: r.lineage.recorded && (r.lineage.edges ?? 0) >= r.lineage.expected_edges ? "ok" : "bad",
      state: r.lineage.recorded ? `${r.lineage.edges ?? "?"} of ${r.lineage.expected_edges} edge(s)` : "missing",
      href: r.source.table ? links.table(r.source.table, "lineage") : "", linkText: "Lineage tab" },
    { label: "UC model version", value: r.uc_model.name ? `${tail(r.uc_model.name)} v${r.uc_model.version}` : "not registered",
      tone: r.uc_model.version ? "ok" : "bad",
      state: r.uc_model.is_champion ? "champion" : r.uc_model.champion ? `champion is v${r.uc_model.champion}` : "",
      href: r.uc_model.name && r.uc_model.version ? links.modelVersion(r.uc_model.name, r.uc_model.version) : "", linkText: "Catalog Explorer" },
    { label: "Deployment", value: g.kept_target ? tail(g.kept_target.split("#")[1] ?? "") : "none up",
      tone: g.kept_target ? "ok" : "neutral", state: g.kept_target ? "up" : "not deployed",
      href: links.fwDeployments(), linkText: "Fireworks deployments" },
    { label: "Unity Gateway", value: tail(g.service), tone: g.points_here ? "ok" : g.configured ? "neutral" : "warn",
      state: g.points_here ? "routes to this run" : g.current_run_tag ? `routes to run ${g.current_run_tag}${g.deployment_state === "deleted" ? " (deleted)" : ""}`
        : g.configured === false ? "not set up" : "not checked",
      href: links.modelService(g.service), linkText: "Model service" },
    { label: "Inference table", value: tail(r.inference_table), tone: r.usage ? "ok" : "neutral",
      state: r.usage ? `${r.usage.calls} call(s) from this run` : "not readable",
      href: links.table(r.inference_table), linkText: "Table" },
  ];
  return nodes;
}

type Action = "lineage" | "register" | "champion" | "";

export function GovernanceTab({ runTag, links, trainJobId, onConnect, onTeardown }: {
  runTag: string; links: Links; trainJobId?: string; onConnect: () => void; onTeardown: () => void;
}) {
  const [r, setR] = useState<Records | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<Action>("");
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const load = useCallback(() => {
    api.records(runTag).then((x) => { setR(x); setError(null); }).catch((e) => setError(errMsg(e)));
  }, [runTag]);
  useEffect(load, [load]);

  const act = (a: Exclude<Action, "">) => {
    setBusy(true); setNote(null);
    api.recordAction(runTag, a, a === "champion" ? r?.uc_model.version ?? undefined : undefined)
      .then((x) => { setNote(x.message ?? `Started job run ${x.run_id}. Refresh in a few minutes.`); setConfirm(""); })
      .catch((e) => { setError(errMsg(e)); setConfirm(""); }).finally(() => setBusy(false));
  };

  if (error && !r) return <p className="error">{error}</p>;
  if (!r) return <p className="muted">Loading the records for this run...</p>;
  const nodes = chain(r, links, trainJobId);
  return (
    <>
      <Card title="What this run built" right={<button className="btn outline sm" onClick={load}>Refresh</button>}>
        {r.gaps.length > 0 && <ul className="gaps">{r.gaps.map((g) => <li key={g} className="warn small">{g}</li>)}</ul>}
        <ol className="chain">
          {nodes.map((n) => (
            <li key={n.label} className="chain-node">
              <span className="eyebrow small">{n.label}</span>
              <span className="mono small chain-value" title={n.value}>{n.value}</span>
              {n.state && <StatusPill tone={n.tone}>{n.state}</StatusPill>}
              {n.href && <a className="link-quiet small" href={n.href} target="_blank" rel="noreferrer">{n.linkText} {Icon.external()}</a>}
            </li>
          ))}
        </ol>
        <p className="muted small">Read from this run's ft_runs rows and Unity Gateway, as you. Lineage edges live in Unity
          Catalog: the Lineage tab of the source table shows them.</p>
      </Card>

      <Card title="Actions">
        {note && <p className="small">{note}</p>}
        {error && <p className="error small">{error}</p>}
        <div className="action-row">
          <button className="btn outline sm" disabled={busy || !r.train.done} onClick={() => setConfirm("lineage")}>Re-run lineage...</button>
          <button className="btn outline sm" disabled={busy || !r.train.done} onClick={() => setConfirm("register")}>Re-register...</button>
          <button className="btn outline sm" disabled={busy || !r.uc_model.version || r.uc_model.is_champion} onClick={() => setConfirm("champion")}>Make champion...</button>
          <button className="btn outline sm" disabled={busy || !r.gateway.kept_target || r.gateway.points_here} onClick={onConnect}>Connect gateway...</button>
          <button className="btn outline sm" disabled={busy} onClick={onTeardown}>Tear down...</button>
        </div>
        {confirm && (
          <div className="overlay" role="dialog" aria-modal="true">
            <div className="modal">
              <h3>{confirm === "lineage" ? "Re-run lineage?" : confirm === "register" ? "Register a new version?" : "Make this version champion?"}</h3>
              <div className="modal-body">
                {confirm === "lineage" && <p>Re-runs only the lineage task of train job run {runTag}: the external metadata object for the
                  Fireworks model and its edges from the source (and snapshot). Free.</p>}
                {confirm === "register" && <p>Registers a new version of {r.uc_model.name ?? "the UC model"} from this run's MLflow run; older
                  versions of this run get a deprecated tag. Register also moves <code>champion</code> to the new version (the current rule). Free.</p>}
                {confirm === "champion" && <p>Moves the <code>champion</code> alias of {r.uc_model.name} to version {r.uc_model.version}
                  {r.uc_model.champion ? ` (now v${r.uc_model.champion})` : ""}. Anything that loads <code>@champion</code> picks it up. Free.</p>}
              </div>
              <div className="actions">
                <button className="btn" onClick={() => setConfirm("")} disabled={busy}>Cancel</button>
                <button className="btn primary" onClick={() => act(confirm as Exclude<Action, "">)} disabled={busy}>{busy ? "Starting..." : "Confirm"}</button>
              </div>
            </div>
          </div>
        )}
      </Card>

      <Card title="Usage through Unity Gateway" right={<a className="link-quiet small" href={links.table(r.inference_table)} target="_blank" rel="noreferrer">Inference table {Icon.external()}</a>}>
        {!r.usage ? <p className="muted small">Can't read {r.inference_table} as you (no grant, or no calls yet). Ask for SELECT on it.</p> : (
          <>
            <div className="stats">
              <div><span className="muted small">Calls</span><strong>{r.usage.calls.toLocaleString()}</strong></div>
              <div><span className="muted small">Callers</span><strong>{r.usage.callers}</strong></div>
              <div><span className="muted small">p50 latency</span><strong>{r.usage.p50_ms != null ? `${r.usage.p50_ms.toLocaleString()} ms` : "N/A"}</strong></div>
              <div><span className="muted small">Errors</span><strong>{r.usage.errors}</strong></div>
              <div><span className="muted small">Last call</span><strong className="small">{r.usage.last_call ? fmtDateTime(parseAt(r.usage.last_call)) : "N/A"}</strong></div>
            </div>
            <p className="muted small">Calls tagged with this run (the app's chat tags each call with <code>run_tag</code>). Calls from
              other clients aren't tagged; the inference table has them all.</p>
            {r.recent_calls && r.recent_calls.length > 0 && (
              <div className="tablecard"><table className="datatable">
                <thead><tr><th>Time</th><th>Requester</th><th>Status</th><th>Latency</th><th>Prompt</th></tr></thead>
                <tbody>{r.recent_calls.map((c, i) => (
                  <tr key={i}><td className="small nowrap">{fmtDateTime(parseAt(c.at))}</td><td className="small">{c.requester}</td>
                    <td><StatusPill tone={c.status && c.status < 400 ? "ok" : "bad"}>{c.status ?? "?"}</StatusPill></td>
                    <td className="small nowrap">{c.latency_ms != null ? `${c.latency_ms.toLocaleString()} ms` : ""}</td>
                    <td className="small">{c.prompt}</td></tr>))}</tbody>
              </table></div>
            )}
          </>
        )}
      </Card>

      <Card title="Audit log">
        <p className="muted small">Every step this run recorded in ft_runs, oldest first, with who asked for it.</p>
        <div className="tablecard"><table className="datatable">
          <thead><tr><th>Time</th><th>Step</th><th>Requested by</th></tr></thead>
          <tbody>{r.audit.map((a, i) => (
            <tr key={i}><td className="small nowrap">{fmtDateTime(parseAt(a.at))}</td><td><code>{a.step}</code></td><td className="small">{a.by ?? ""}</td></tr>))}</tbody>
        </table></div>
        {r.progress.length > 0 && (
          <details className="small"><summary>Progress lines ({r.progress.length}, newest first)</summary>
            <ul className="live-lines">{r.progress.map((p, i) => (
              <li key={i}><span className="muted mono">{fmtDateTime(parseAt(p.at))}</span>{p.task && <code>{p.task}</code>}<span>{p.message}</span></li>))}</ul>
          </details>
        )}
      </Card>
    </>
  );
}
