# Getting help

New to Fireworks? Start here.

| You need | Where |
| --- | --- |
| Credits, a quote, or pricing questions | sales@fireworks.ai |
| Access to a model, a deployment shape, higher rate limits, or help with an error | https://fireworks.ai/contact |
| Quick questions from other users and the Fireworks team | Discord, https://discord.gg/fireworks-ai |
| Docs | https://docs.fireworks.ai |
| Prices | https://fireworks.ai/pricing |

The app shows the same links in its sidebar, on cost confirms, and next to errors that only Fireworks can fix.

## Common problems

- **Fireworks API key not found.** Run `bash scripts/store_fireworks_key.sh <catalog>.<schema>`. It prompts for
  the key with input hidden and stores it in Unity Catalog. Never paste the key into a chat or a file.
- **Fireworks rejected the API key (401 or 403).** Store a valid key with the same script, and check that
  `fw_account` is the account the key belongs to (Fireworks console, Settings).
- **Rate limited (429).** Wait a minute and retry. For higher limits, contact Fireworks.
- **A model shows as unavailable, or no deployment shape fits.** Your account may need access: contact Fireworks.
- **Can't reach api.fireworks.ai.** Allow `api.fireworks.ai` in the workspace's serverless network policy.

For problems with this repo itself (the jobs, the app, the bundle), open an issue on the repository.
