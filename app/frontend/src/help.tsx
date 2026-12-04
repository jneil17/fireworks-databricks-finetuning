// Small, quiet ways to reach Fireworks: the sidebar footer, cost confirms, access errors, model access, the Setup
// card. Every URL comes from FIREWORKS in links.ts.
import { useEffect, useState } from "react";
import { api, AppConfig, SetupReply } from "./api";
import { FIREWORKS, isFireworksAccessError } from "./links";
import { Icon } from "./ui";

/** An outside link. mailto opens the mail app; web links open a new tab. */
export function Ext({ href, children, className = "help-link" }: { href: string; children: React.ReactNode; className?: string }) {
  const web = href.startsWith("http");
  return (
    <a className={className} href={href} {...(web ? { target: "_blank", rel: "noreferrer" } : {})}
      onClick={(e) => e.stopPropagation()}>
      {children}{web && Icon.external()}
    </a>
  );
}

/** Sidebar footer: sales for questions, contact / Discord / docs for help. */
export function SidebarHelp() {
  return (
    <div className="side-help">
      <div><span className="muted">Questions?</span> <Ext href={FIREWORKS.sales}>Talk to Fireworks</Ext></div>
      <div className="side-help-links">
        <span className="muted">Get help:</span>
        <Ext href={FIREWORKS.contact}>Contact</Ext>
        <Ext href={FIREWORKS.discord}>Discord</Ext>
        <Ext href={FIREWORKS.docs}>Docs</Ext>
      </div>
    </div>
  );
}

/** One line under a cost confirm. */
export function SalesLine() {
  return (
    <p className="help-line small">Need credits or a quote? <Ext href={FIREWORKS.sales}>{FIREWORKS.salesEmail}</Ext>
      {" "}<span className="muted">(prices: <Ext href={FIREWORKS.pricing}>fireworks.ai/pricing</Ext>)</span></p>
  );
}

/** Under an error that is Fireworks refusing the key or rate limiting; nothing for other errors. */
export function FireworksErrorHelp({ text }: { text: string | null | undefined }) {
  if (!isFireworksAccessError(text)) return null;
  return (
    <p className="help-line small">Key, access or rate limit problem on the Fireworks side?{" "}
      <Ext href={FIREWORKS.contact}>Contact Fireworks</Ext> or ask on <Ext href={FIREWORKS.discord}>Discord</Ext>.</p>
  );
}

/** For a model the account can't use yet, or no deployment shape that fits. */
export function RequestAccess({ label = "Request access from Fireworks" }: { label?: string }) {
  return <Ext href={FIREWORKS.contact} className="help-link small">{label}</Ext>;
}

/** A short "questions? ask Fireworks" line, for spots where the loop itself can't tell (untested serve paths). */
export function AskFireworks({ children }: { children: React.ReactNode }) {
  return (
    <p className="help-line small">{children} <Ext href={FIREWORKS.contact}>Ask Fireworks</Ext></p>
  );
}

const CHECK_HELP: Record<string, [string, string]> = {
  account: ["Find your account id", FIREWORKS.settings],
  key: ["Get help", FIREWORKS.contact],
  reach: ["Get help", FIREWORKS.contact],
};

/** Setup problems (account id, key secret, Fireworks reachable, job ids). Shows only when something is wrong. */
export function SetupCard({ cfg }: { cfg: AppConfig | null }) {
  const [s, setS] = useState<SetupReply | null>(null);
  useEffect(() => {
    let live = true;
    api.setup().then((d) => live && setS(d)).catch(() => undefined);  // best effort: no card if it can't load
    return () => { live = false; };
  }, []);
  const jobsMissing = (s ? !s.jobs_configured : cfg ? !cfg.jobs_configured : false);
  const bad = (s?.checks ?? []).filter((c) => c.ok === false);
  if (!jobsMissing && !bad.length) return null;
  return (
    <section className="setup-card" aria-label="Setup">
      <div className="setup-head">
        <strong>Setup</strong>
        <span className="muted small">Fix these before training. New to Fireworks? <Ext href={FIREWORKS.docs}>Docs</Ext>
          {" "}or <Ext href={FIREWORKS.contact}>contact Fireworks</Ext>.</span>
      </div>
      <ul className="setup-list">
        {jobsMissing && (
          <li><span className="setup-mark bad">{Icon.x(12)}</span>
            <div><span>App jobs</span>
              <div className="muted small">Some job ids are not configured. Deploy with the bundle so the app gets its job resources.</div></div>
          </li>
        )}
        {(s?.checks ?? []).map((c) => (
          <li key={c.id}>
            <span className={`setup-mark ${c.ok === false ? "bad" : c.ok ? "ok" : ""}`}>
              {c.ok === false ? Icon.x(12) : c.ok ? Icon.check(12) : null}</span>
            <div>
              <span>{c.label}</span>{c.ok == null && <span className="muted small"> not checked yet</span>}
              {c.ok === false && (
                <>
                  {c.detail && <div className="small">{c.detail}</div>}
                  <div className="muted small">{c.fix} {CHECK_HELP[c.id] && <Ext href={CHECK_HELP[c.id][1]}>{CHECK_HELP[c.id][0]}</Ext>}</div>
                </>
              )}
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
