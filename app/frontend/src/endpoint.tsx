// Getting an endpoint: 1 Train -> 2 Deploy on Fireworks (keep up) -> 3 Register in Unity Catalog (Unity Gateway),
// the "Your endpoint" card, and what a finished serve job did, in words.
import { Gateway } from "./api";
import { Ext } from "./help";
import { FIREWORKS, Links } from "./links";
import { Card, CopyButton, fmtDateTime, Icon, IdPill, KV, parseAt, StatusPill, tail } from "./ui";

/** What a finished serve job did, from its serve_outcome row. */
export function serveSummary(o: Record<string, any> | null | undefined): { tone: "ok" | "neutral" | "bad" | "warn"; text: string } | null {
  if (!o || !o.outcome) return null;
  const sd = o.shape_details ?? {};
  const gpu = sd.gpus ? `${sd.gpus} x ${String(sd.gpu ?? "GPU").replace(/_/g, " ")}` : "a GPU";
  const how = o.mode === "addon" ? "addon" : "live merge";
  if (o.outcome === "planned")
    return { tone: "neutral", text: `Plan only: nothing deployed. It would use ${how} on ${gpu}, about $${(4 * (sd.gpus || 1)).toFixed(2)} per 30 minutes while a replica runs. Use Deploy > Deploy and keep up to get an endpoint.` };
  if (o.outcome === "no_shape") return { tone: "bad", text: "No deployment shape fits this model; nothing was created." };
  if (o.outcome === "failed")
    return { tone: "bad", text: `Deploy failed${o.error ? `: ${String(o.error).slice(0, 160)}` : ""}. ${o.deleted ? "The deployment was deleted." : "Run Tear down to delete it."}` };
  if (o.outcome === "served" && o.kept)
    return { tone: "ok", text: `Deployment ${tail(String(o.deployment ?? ""))} is up on ${gpu}. Next: step 3, Register in Unity Catalog, to reach it from Databricks.` };
  if (o.outcome === "served") return { tone: "ok", text: "Smoke-tested, then deleted (nothing left running)." };
  return null;
}

type StepState = "done" | "ready" | "blocked";

function FlowStep({ n, title, state, children, action }: {
  n: number; title: string; state: StepState; children: React.ReactNode; action?: React.ReactNode;
}) {
  return (
    <li className={`flow-step ${state}`}>
      <span className="flow-num">{state === "done" ? Icon.check(12) : n}</span>
      <div className="flow-body">
        <strong>{title}</strong>
        <div className="muted small">{children}</div>
      </div>
      <div className="flow-action">{action}</div>
    </li>
  );
}

/** The three steps to an endpoint, one button each. */
export function EndpointFlow({ trained, keptTarget, gw, links, busy, servingRun, servingLabel, connecting, blocked, shapeCost, servingNote, onDeployKeep, onConnect }: {
  trained: boolean; keptTarget: string | null; gw: Gateway | null; links: Links; busy: boolean; servingRun: boolean; servingLabel?: string;
  connecting: boolean; blocked: string | null; shapeCost?: string | null; servingNote?: string | null;
  onDeployKeep: () => void; onConnect: () => void;
}) {
  const connected = !!gw?.points_here;
  const serviceUrl = gw ? links.modelService(gw.service) : "";
  return (
    <Card title="Get an endpoint" className="flow-card">
      <ol className="flow">
        <FlowStep n={1} title="Train" state={trained ? "done" : "blocked"}>
          {trained ? "The fine-tuned model is on Fireworks." : "Waiting for training to finish."}
        </FlowStep>
        <FlowStep n={2} title="Deploy on Fireworks (keep up)" state={keptTarget ? "done" : trained ? "ready" : "blocked"}
          action={!keptTarget && (
            <button className="btn primary sm" disabled={!trained || busy || servingRun || !!blocked} onClick={onDeployKeep}>
              {servingRun ? (servingLabel ?? "Deploying...") : "Deploy and keep up..."}</button>)}>
          {keptTarget ? <>Up: <code>{tail(keptTarget.split("#")[1] ?? "")}</code>. Scales to zero after 10 idle minutes; the first call after that waits 3 to 4 minutes.{" "}
            <a href={links.fwDeployments()} target="_blank" rel="noreferrer">Fireworks deployments {Icon.external()}</a></>
            : blocked ?? servingNote ?? `Bills GPU time only while a replica runs (${shapeCost ?? "$8 to $20 per GPU hour list, by GPU type"}): it scales to zero after 10 idle minutes, and Fireworks deletes it after 7 days with no traffic.`}
          {!keptTarget && (
            <div className="help-line">GPU prices: <Ext href={FIREWORKS.pricing}>fireworks.ai/pricing</Ext>. Need capacity, a shape or a
              quote? <Ext href={FIREWORKS.contact}>Contact Fireworks</Ext></div>
          )}
        </FlowStep>
        <FlowStep n={3} title="Register in Unity Catalog" state={connected ? "done" : keptTarget ? "ready" : "blocked"}
          action={!connected && (
            <button className="btn primary sm" disabled={!keptTarget || busy || connecting} onClick={onConnect}>
              {connecting ? "Connecting..." : "Connect to Unity Gateway..."}</button>)}>
          {connected ? <>Unity Gateway model service <code>{gw!.service}</code> routes to this deployment.</>
            : <>Points the model service <code>{gw?.service ?? "fireworks_ft_chat"}</code> at this deployment, with a rate limit and an inference table. Free.</>}
        </FlowStep>
      </ol>
      {connected && serviceUrl && (
        <a className="btn primary" href={serviceUrl} target="_blank" rel="noreferrer">See Unity Catalog endpoint {Icon.external()}</a>
      )}
    </Card>
  );
}

/** Where Unity Gateway routes and how to call it. Used on the run page and the Deployments page. */
export function EndpointCard({ gw, links, runTag, onCheck, checking }: {
  gw: Gateway | null; links: Links; runTag?: string; onCheck?: () => void; checking?: boolean;
}) {
  if (!gw) return null;
  const service = gw.service;
  const snippet = `from openai import OpenAI

client = OpenAI(
    base_url="${gw.base_url}",
    api_key="<databricks-token>",  # a user token, or a service principal's OAuth token for apps
)
r = client.chat.completions.create(
    model="${service}",
    messages=[{"role": "user", "content": "Hello"}],
)
print(r.choices[0].message.content)`;
  const state = gw.configured === false ? <StatusPill tone="neutral">Not set up</StatusPill>
    : !gw.current_deployment ? <StatusPill tone="neutral">Not checked yet</StatusPill>
    : gw.deployment_state === "deleted" ? <StatusPill tone="bad">Deployment deleted</StatusPill>
    : <StatusPill tone="ok">Up (scales to zero when idle)</StatusPill>;
  return (
    <Card title="Your endpoint" right={<a className="link-quiet" href={links.modelService(service)} target="_blank" rel="noreferrer">Open in Unity Gateway {Icon.external()}</a>}>
      <KV compact rows={[
        ["Base URL", <><span className="mono small">{gw.base_url}</span> <CopyButton text={gw.base_url} label="URL" /></>],
        ["Model", <><span className="mono small">{service}</span> <CopyButton text={service} label="model" /></>],
        ["Auth", <span className="small">A Databricks token: a user's, or a service principal's OAuth token for apps.</span>],
        ["Routes to", <span className="inline">
          {gw.current_deployment && <IdPill value={gw.current_deployment} display={tail(gw.current_deployment)} />} {state}
          {gw.current_run_tag && gw.current_run_tag !== runTag && <span className="small"> from run <a href={`#/runs/${gw.current_run_tag}`}>{gw.current_run_tag}</a></span>}
          {gw.current_source && gw.current_source !== "model service" && <span className="muted small"> ({gw.current_source}{gw.checked_at ? ` ${fmtDateTime(parseAt(gw.checked_at))}` : ""})</span>}
          {onCheck && <button className="btn outline sm" disabled={checking} onClick={onCheck}>{checking ? "Checking..." : "Check now (free)"}</button>}
        </span>],
        ["Logged to", <a className="mono small" href={links.table(gw.inference_table)} target="_blank" rel="noreferrer">{gw.inference_table}</a>],
      ]} />
      {!gw.current_deployment && gw.configured !== false && (
        <p className="muted small">The app can't read Unity Gateway services with your token, so it shows what the gateway job last
          recorded. {onCheck ? "Check now runs it without changing anything, or " : ""}<a href={links.modelService(service, "routing")} target="_blank" rel="noreferrer">open the Routing tab {Icon.external()}</a>.</p>
      )}
      {gw.deployment_state === "deleted" && (
        <p className="warn small">The gateway still points at a deleted deployment, so calls fail. Deploy and keep one up, then
          Connect to Unity Gateway from that run.</p>
      )}
      <h4 className="small">Let someone call it</h4>
      <p className="small">Grant <code>EXECUTE</code> on the model service (and <code>USE CATALOG</code>, <code>USE SCHEMA</code>).
        Anyone with EXECUTE can spend the Fireworks key through this deployment; calls are rate-limited and logged.{" "}
        <a href={links.modelService(service, "permissions")} target="_blank" rel="noreferrer">Open the Permissions tab {Icon.external()}</a></p>
      <div className="copybox"><pre className="log">{gw.grant_command}</pre><CopyButton text={gw.grant_command} label="command" /></div>
      <h4 className="small">Call it from Python</h4>
      <div className="copybox"><pre className="log">{snippet}</pre><CopyButton text={snippet} label="snippet" /></div>
    </Card>
  );
}
