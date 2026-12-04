# Security

## Reporting a vulnerability

Report security issues privately through https://fireworks.ai/contact. Please don't open a public issue or pull
request for a vulnerability.

Include what you found, how to reproduce it, and the version or commit you tested. We'll confirm we received it
and keep you posted while we fix it.

## Never post keys

Never paste a Fireworks API key, a Databricks token or any other credential into an issue, a pull request, a log
or a screenshot. If one was exposed, rotate it right away: create a new Fireworks key, store it with
`scripts/store_fireworks_key.sh <catalog>.<schema>`, then delete the old key in the Fireworks console.

## How this project handles the key

- The Fireworks key lives only in a Unity Catalog secret. The jobs read it at run time and never print or store it.
- The Unity Gateway provider references the secret; the app and the scripts never read it.
- Nothing in this repository should contain a key, a token, a workspace URL or a job run id.
  `scripts/scan_public.sh` checks for them and runs in CI.
