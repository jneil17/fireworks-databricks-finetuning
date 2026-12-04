// Shared console-style pieces: hash routing, icons, copy pills, status pills, cards, key-value rows, menus.
import { useEffect, useRef, useState } from "react";

// ---------------------------------------------------------------- routing (hash, so refresh keeps the page)

export type Route =
  | { page: "new" }
  | { page: "runs" }
  | { page: "run"; id: string }
  | { page: "deployments" }
  | { page: "compare"; runs: string[] };

export function parseHash(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  if (parts[0] === "new") return { page: "new" };
  if (parts[0] === "deployments") return { page: "deployments" };
  if (parts[0] === "compare") return { page: "compare", runs: (parts[1] ?? "").split(",").filter((x) => /^\d+$/.test(x)).slice(0, 4) };
  if (parts[0] === "runs" && parts[1] && /^\d+$/.test(parts[1])) return { page: "run", id: parts[1] };
  return { page: "runs" };
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseHash(window.location.hash));
  useEffect(() => {
    const on = () => { setRoute(parseHash(window.location.hash)); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

export const go = (path: string) => { window.location.hash = path; };

// ---------------------------------------------------------------- formatting

export function fmtUsd(v: number | null | undefined) {
  return v == null ? "unknown" : `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

/** ft_runs `at` values are UTC timestamps without a zone ("2026-12-01 15:32:49.141973"). */
export function parseAt(at: string | undefined | null): number | null {
  if (!at) return null;
  const t = Date.parse(`${at.replace(" ", "T").slice(0, 23)}Z`);
  return Number.isNaN(t) ? null : t;
}

export function fmtDate(ms: number | null | undefined) {
  return ms ? new Date(ms).toLocaleDateString(undefined, { weekday: "long", year: "numeric", month: "long", day: "numeric" }) : "N/A";
}

export function fmtDateTime(ms: number | null | undefined, long = false) {
  if (!ms) return "N/A";
  return new Date(ms).toLocaleString(undefined, long
    ? { weekday: "long", year: "numeric", month: "long", day: "numeric", hour: "numeric", minute: "2-digit", second: "2-digit", timeZoneName: "short" }
    : { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

export function fmtTime(ms: number | null | undefined) {
  return ms ? new Date(ms).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" }) : "N/A";
}

export function fmtDuration(startMs: number | null | undefined, endMs: number | null | undefined) {
  if (!startMs || !endMs || endMs < startMs) return "";
  const m = Math.round((endMs - startMs) / 60000);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

/** Last path segment: accounts/x/models/foo -> foo. */
export function tail(s: unknown) {
  const t = String(s ?? "");
  return t.split("/").pop() || t;
}

export function errMsg(e: unknown) {
  return e instanceof Error ? e.message : String(e);
}

// ---------------------------------------------------------------- icons (outline, 1.5px stroke)

function Svg({ children, size = 16 }: { children: React.ReactNode; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.5}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{children}</svg>
  );
}

export const Icon = {
  copy: () => <Svg size={14}><rect x="8" y="8" width="12" height="12" rx="2" /><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2" /></Svg>,
  check: (size = 14) => <Svg size={size}><path d="M5 12.5l4.5 4.5L19 7.5" /></Svg>,
  plus: () => <Svg><path d="M12 5v14M5 12h14" /></Svg>,
  list: () => <Svg><path d="M9 6h11M9 12h11M9 18h11" /><circle cx="4.5" cy="6" r="0.6" /><circle cx="4.5" cy="12" r="0.6" /><circle cx="4.5" cy="18" r="0.6" /></Svg>,
  rocket: () => <Svg><path d="M5 15c-1.5 1.5-2 5-2 5s3.5-.5 5-2" /><path d="M9 15l-3-3c1-3.5 4.5-8 12-8 0 7.5-4.5 11-8 12z" /><circle cx="14.5" cy="9.5" r="1.5" /></Svg>,
  pencil: () => <Svg size={14}><path d="M4 20h4L19 9l-4-4L4 16v4z" /><path d="M13.5 6.5l4 4" /></Svg>,
  chevron: () => <Svg size={14}><path d="M6 9l6 6 6-6" /></Svg>,
  back: () => <Svg size={14}><path d="M15 6l-6 6 6 6" /></Svg>,
  external: () => <Svg size={12}><path d="M7 17L17 7M9 7h8v8" /></Svg>,
  x: (size = 14) => <Svg size={size}><path d="M6 6l12 12M18 6L6 18" /></Svg>,
  menu: () => <Svg><path d="M4 7h16M4 12h16M4 17h16" /></Svg>,
  columns: () => <Svg><rect x="3.5" y="4.5" width="17" height="15" rx="2" /><path d="M9.5 4.5v15M14.5 4.5v15" /></Svg>,
};

// ---------------------------------------------------------------- copy

export function useCopy(text: string) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
  const copy = () => {
    navigator.clipboard?.writeText(text).then(() => {
      setCopied(true);
      if (timer.current) clearTimeout(timer.current);
      timer.current = setTimeout(() => setCopied(false), 1500);
    }).catch(() => undefined);
  };
  return { copied, copy };
}

export function CopyButton({ text, label }: { text: string; label?: string }) {
  const { copied, copy } = useCopy(text);
  return (
    <button type="button" className="icon-btn" onClick={copy} title={copied ? "Copied" : `Copy ${label ?? ""}`.trim()}
      aria-label={copied ? "Copied" : `Copy ${label ?? text}`}>
      {copied ? <span className="copied">{Icon.check()} Copied</span> : Icon.copy()}
    </button>
  );
}

/** Mono pill with a copy icon. `display` shortens what is shown; the full value is copied. */
export function IdPill({ value, display, wide }: { value: string; display?: string; wide?: boolean }) {
  if (!value) return <span className="muted">N/A</span>;
  return (
    <span className={`idpill${wide ? " wide" : ""}`} title={value}>
      <span className="idpill-text">{display ?? value}</span>
      <CopyButton text={value} />
    </span>
  );
}

// ---------------------------------------------------------------- status pills

export type Tone = "ok" | "bad" | "neutral" | "live" | "warn";

export function StatusPill({ tone, children }: { tone: Tone; children: React.ReactNode }) {
  return <span className={`status ${tone}`}>{children}</span>;
}

/** A Databricks job run state as a pill: Completed / Failed / Running. */
export function jobTone(state: string | null | undefined, result: string | null | undefined): [Tone, string] {
  if (result === "SUCCESS") return ["ok", "Completed"];
  if (result === "CANCELED" || result === "CANCELLED") return ["neutral", "Canceled"];
  if (state === "SKIPPED" || result === "SKIPPED" || result === "EXCLUDED") return ["warn", "Skipped"];
  if (result) return ["bad", result === "TIMEDOUT" ? "Timed out" : "Failed"];
  if (state === "BLOCKED") return ["neutral", "Waiting"];
  if (state === "PENDING") return ["neutral", "Starting"];
  if (state === "QUEUED" || !state) return ["neutral", "Pending"];
  if (state === "TERMINATING") return ["neutral", "Finishing"];
  if (state === "INTERNAL_ERROR") return ["bad", "Error"];
  return ["live", "Running"];
}

export function JobPill({ state, result }: { state: string | null | undefined; result: string | null | undefined }) {
  const [tone, label] = jobTone(state, result);
  return <StatusPill tone={tone}>{label}</StatusPill>;
}

// ---------------------------------------------------------------- layout bits

export function Card({ title, right, children, className }: {
  title?: React.ReactNode; right?: React.ReactNode; children: React.ReactNode; className?: string;
}) {
  return (
    <div className={`card${className ? ` ${className}` : ""}`}>
      {(title || right) && <div className="card-head">{title && <h3>{title}</h3>}{right}</div>}
      {children}
    </div>
  );
}

export function KV({ rows, compact }: { rows: [string, React.ReactNode][]; compact?: boolean }) {
  return (
    <dl className={`kv${compact ? " compact" : ""}`}>
      {rows.map(([k, v]) => (
        <div key={k} className="kv-row"><dt>{k}</dt><dd>{v ?? <span className="muted">N/A</span>}</dd></div>
      ))}
    </dl>
  );
}

/** Dropdown menu; closes on outside click and Escape. */
export function Menu({ button, children, align = "right" }: {
  button: (open: boolean, toggle: () => void) => React.ReactNode; children: (close: () => void) => React.ReactNode;
  align?: "left" | "right";
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", onDoc);
    window.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("mousedown", onDoc); window.removeEventListener("keydown", onKey); };
  }, [open]);
  return (
    <div className="menu-wrap" ref={ref}>
      {button(open, () => setOpen((o) => !o))}
      {open && <div className={`menu ${align}`} role="menu">{children(() => setOpen(false))}</div>}
    </div>
  );
}

export function MenuItem({ onClick, disabled, children, hint, href }: {
  onClick?: () => void; disabled?: boolean; children: React.ReactNode; hint?: string; href?: string;
}) {
  const body = <><span>{children}</span>{hint && <span className="menu-hint">{hint}</span>}</>;
  if (href) return <a className="menu-item" role="menuitem" href={href} target="_blank" rel="noreferrer" onClick={onClick}>{body}</a>;
  return <button type="button" className="menu-item" role="menuitem" disabled={disabled} onClick={onClick}>{body}</button>;
}
